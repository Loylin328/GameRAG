"""RAG 问答核心：混合检索 → 生成 → 逐段引用核验 → 通过则带引用返回，否则拒答。"""

import re
import time
from typing import List, Optional

from base import Config, logger
from game_rag.core.bm25_index import BodyBM25Index
from game_rag.core.llm_provider import get_llm
from game_rag.core.models import get_models
from game_rag.core.prompts import RAGPrompts
from game_rag.core.retriever import HybridRetriever
from game_rag.core.vector_store import VectorStore
from game_rag.core.verifier import CitationVerifier

INSUFFICIENT_RE = re.compile(r"(信息不足|无法回答|无法确认|没有足够|未收录|未提及|没有提到|无法提供)")


class RAGSystem:
    def __init__(self, vector_store: Optional[VectorStore] = None):
        self.vector_store = vector_store or VectorStore()
        self.models = get_models()
        self.bm25_index = BodyBM25Index()
        self.bm25_index.build(self.vector_store.query_all())
        self.retriever = HybridRetriever(self.vector_store, self.bm25_index)
        self.verifier = CitationVerifier()
        self.prompt = RAGPrompts.answer_prompt()
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    @staticmethod
    def _format_history(history: Optional[list]) -> str:
        if not history:
            return ""
        lines = []
        for h in history[-3:]:
            q = (h.get("question") or "").strip()
            a = (h.get("answer") or "").strip()
            if len(a) > 200:
                a = a[:200] + "…"
            lines.append(f"Q: {q}\nA: {a}")
        return "\n".join(lines)

    def _refuse(self, reason: str, verification=None, extra=None) -> dict:
        result = {
            "answer": Config.REFUSAL_MESSAGE,
            "refused": True,
            "match_type": "rag",
            "sources": [],
            "verification": verification,
            "refusal_reason": reason,
        }
        if extra:
            result.update(extra)
        return result

    def generate_answer(
        self,
        query: str,
        game_id: str,
        version: str,
        history: Optional[list] = None,
        mode: str = "full",
    ) -> dict:
        start = time.time()
        # 1. 混合检索：BGE-M3 向量 + BM25 → RRF → BGE-Reranker → 父块
        parents = self.retriever.retrieve(
            query=query,
            game_id=game_id,
            version=version,
            mode=mode,
            top_k_parents=Config.CANDIDATE_M,
        )
        retrieval_time = time.time() - start

        if not parents:
            return self._refuse("未检索到相关攻略", extra={"timings": {"retrieval": round(retrieval_time, 3)}})

        top_score = parents[0].get("rerank_score") or 0.0
        if Config.VERIFY_ENABLED and top_score < Config.VERIFY_MIN_RERANK_SCORE:
            logger.info(f"重排分数过低拒答: query={query!r} top_score={top_score:.4f}")
            return self._refuse(
                f"证据相关性不足: {top_score:.3f} < {Config.VERIFY_MIN_RERANK_SCORE}",
                extra={"timings": {"retrieval": round(retrieval_time, 3)}, "top_rerank_score": round(top_score, 4)},
            )

        # 2. 构造上下文并生成回答
        context = RAGPrompts.format_context(parents)
        prompt_text = self.prompt.format(
            history=self._format_history(history),
            context=context,
            question=query,
        )
        gen_start = time.time()
        answer, last_err = None, None
        for attempt in range(1, 3):
            try:
                answer = (self.llm.invoke(prompt_text).content or "").strip()
                last_err = None
                break
            except Exception as e:
                last_err = e
                logger.warning(f"LLM 调用失败(第{attempt}次): {e}")
                if attempt < 2:
                    time.sleep(1.5)
        if last_err is not None:
            logger.error(f"LLM 调用失败: {last_err}")
            return self._refuse(f"生成失败: {last_err}", extra={"timings": {"retrieval": round(retrieval_time, 3)}})
        gen_time = time.time() - gen_start

        if not answer or INSUFFICIENT_RE.search(answer):
            logger.info(f"模型判断证据不足: query={query!r} answer={answer!r}")
            return self._refuse(
                "模型判断攻略片段不足以回答",
                extra={"timings": {"retrieval": round(retrieval_time, 3), "generation": round(gen_time, 3)}},
            )

        # 3. 逐句核验引用：关键信息覆盖 + 数字一致性 + 语义相似度；通过后由程序写入引用编号
        verification = None
        if Config.VERIFY_ENABLED:
            verification = self.verifier.verify_and_cite(answer, parents)
            if not verification["passed"]:
                logger.info(f"引用核验未通过拒答: query={query!r} reason={verification['reason']}")
                return self._refuse(
                    f"引用核验未通过: {verification['reason']}",
                    verification=verification,
                    extra={"timings": {
                        "retrieval": round(retrieval_time, 3),
                        "generation": round(gen_time, 3),
                    }},
                )
            answer = verification["answer_cited"]

        # 4. 组装引用来源（保留原编号，便于与回答中的 [n] 对应）
        cited = set()
        if verification:
            for c in verification["claims"]:
                if c["supported"] and c.get("source_index"):
                    cited.add(c["source_index"])
        else:
            cited = set(range(1, len(parents) + 1))

        sources = []
        for i, p in enumerate(parents, start=1):
            if i not in cited:
                continue
            sources.append({
                "index": i,
                "parent_id": p["parent_id"],
                "doc_id": p["doc_id"],
                "doc_title": p["doc_title"],
                "game_id": p["game_id"],
                "version": p["version"],
                "section": p["section"],
                "category": p.get("category", ""),
                "source_file": p.get("source_file", ""),
                "score": round(float(p.get("rerank_score") or p.get("score") or 0.0), 4),
                "rrf_score": round(float(p.get("rrf_score") or 0.0), 5),
                "dense_rank": p.get("dense_rank"),
                "bm25_rank": p.get("bm25_rank"),
            })

        result = {
            "answer": answer,
            "refused": False,
            "match_type": "rag",
            "sources": sources,
            "verification": verification,
            "timings": {
                "retrieval": round(retrieval_time, 3),
                "generation": round(gen_time, 3),
                "verification": round(time.time() - start - retrieval_time - gen_time, 3),
            },
            "top_rerank_score": round(top_score, 4),
        }
        logger.info(
            f"RAG 回答成功 query={query!r} game={game_id} version={version} "
            f"sources={len(sources)} answer={answer[:60]!r}"
        )
        return result
