"""集成问答系统：FAQ 两级匹配优先，未命中走 RAG；负责会话历史持久化。"""

import json
import time
import uuid
from typing import Optional

from base import Config, logger
from game_rag.core.catalog import resolve_game_version
from game_rag.core.rag_system import RAGSystem
from game_rag.core.vector_store import VectorStore
from game_rag.faq.faq_matcher import FaqMatcher
from game_rag.faq.mysql_client import MysqlClient
from game_rag.faq.redis_client import RedisClient


class IntegratedQASystem:
    def __init__(self):
        self.mysql = MysqlClient()
        self.redis = RedisClient()
        self.faq_matcher = FaqMatcher(self.mysql, self.redis)
        self.vector_store = VectorStore()
        self.rag_system = RAGSystem(self.vector_store)
        self.stats = {"total": 0, "faq_exact": 0, "faq_bm25": 0, "rag": 0, "refused": 0}

    def _faq_result(self, hit: dict, game_id: str, version: str) -> dict:
        f = hit["faq"]
        return {
            "answer": hit["answer"],
            "refused": False,
            "match_type": hit["match_type"],
            "sources": [{
                "index": 1,
                "type": "faq",
                "faq_id": f["id"],
                "doc_title": f"常见问题：{f['question']}",
                "question": f["question"],
                "version": version if f["version"] == "all" else f["version"],
                "requested_version": version,
                "game_id": game_id,
                "category": f.get("category", ""),
                "source": f.get("source", "常见问题"),
                "score": hit["confidence"],
            }],
            "verification": None,
            "confidence": hit["confidence"],
            "faq": f,
            "timings": {"faq": 0.0},
        }

    def query(
        self,
        query: str,
        game_id: str,
        version: Optional[str] = None,
        session_id: Optional[str] = None,
        use_cache: bool = False,
    ) -> dict:
        start = time.time()
        game_id, version = resolve_game_version(game_id, version)
        session_id = session_id or str(uuid.uuid4())

        # 1. FAQ 两级匹配：Redis 精确 → BM25 模糊
        hit = self.faq_matcher.match(query, game_id, version)
        if hit:
            result = self._faq_result(hit, game_id, version)
            result["timings"] = {"faq": round(time.time() - start, 3)}
            logger.info(f"FAQ 直接回答[{hit['match_type']}] query={query!r}")
        else:
            # 2. 未命中 FAQ → 走 RAG
            history = self.mysql.get_history(session_id, limit=3) if session_id else []
            result = self.rag_system.generate_answer(query, game_id, version, history=history)

        # 运行统计
        self.stats["total"] += 1
        if result["match_type"] == "faq_exact":
            self.stats["faq_exact"] += 1
        elif result["match_type"] == "faq_bm25":
            self.stats["faq_bm25"] += 1
        else:
            self.stats["rag"] += 1
        if result.get("refused"):
            self.stats["refused"] += 1

        result["game_id"] = game_id
        result["version"] = version
        result["session_id"] = session_id
        result["processing_time"] = round(time.time() - start, 3)

        # 3. 会话历史
        if session_id:
            self.mysql.add_conversation(
                session_id=session_id,
                question=query,
                answer=result["answer"],
                game_id=game_id,
                version=version,
                match_type=result["match_type"],
                refused=result.get("refused", False),
                sources_json=json.dumps(result.get("sources", []), ensure_ascii=False),
            )
        return result

    def get_history(self, session_id: str) -> list:
        return self.mysql.get_history(session_id, limit=5)

    def clear_history(self, session_id: str) -> bool:
        return self.mysql.clear_history(session_id)

    def get_stats(self) -> dict:
        stats = dict(self.stats)
        faq_hits = stats["faq_exact"] + stats["faq_bm25"]
        stats["faq_hit_rate"] = round(faq_hits / stats["total"], 4) if stats["total"] else 0.0
        stats["refusal_rate"] = round(stats["refused"] / stats["total"], 4) if stats["total"] else 0.0
        stats["chunks"] = self.vector_store.count()
        stats["faq_count"] = len(self.faq_matcher.faqs)
        return stats

    def close(self):
        self.mysql.close()
