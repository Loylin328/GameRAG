"""混合检索：BGE-M3 稠密向量 + BM25 → RRF 融合 → BGE-Reranker 重排 → 回溯父块。"""

from typing import List, Optional

from base import Config, logger
from game_rag.core.bm25_index import BodyBM25Index
from game_rag.core.models import get_models
from game_rag.core.vector_store import VectorStore


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25_index: BodyBM25Index):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.models = get_models()

    @staticmethod
    def rrf_fuse(dense_hits: List[dict], bm25_hits: List[dict], rrf_k: int) -> List[dict]:
        """Reciprocal Rank Fusion: score = Σ 1/(k + rank)。"""
        merged = {}
        for rank, hit in enumerate(dense_hits, start=1):
            item = dict(hit)
            item["dense_rank"] = rank
            item["rrf_score"] = 1.0 / (rrf_k + rank)
            merged[hit["id"]] = item
        for rank, hit in enumerate(bm25_hits, start=1):
            if hit["id"] in merged:
                item = merged[hit["id"]]
                item["bm25_score"] = hit.get("bm25_score", 0.0)
                item["bm25_rank"] = rank
                item["rrf_score"] += 1.0 / (rrf_k + rank)
            else:
                item = dict(hit)
                item["bm25_rank"] = rank
                item["rrf_score"] = 1.0 / (rrf_k + rank)
                merged[hit["id"]] = item
        return sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)

    @staticmethod
    def _dedupe_parents(child_hits: List[dict], score_key: str, top_k: int) -> List[dict]:
        """按子块排序结果回溯父块，按 parent_id 去重并保留最高分的匹配子块。"""
        parents, seen = [], set()
        for hit in child_hits:
            pid = hit.get("parent_id")
            if not pid or pid in seen:
                continue
            seen.add(pid)
            parents.append({
                "parent_id": pid,
                "content": hit.get("parent_content", ""),
                "game_id": hit.get("game_id", ""),
                "version": hit.get("version", ""),
                "doc_id": hit.get("doc_id", ""),
                "doc_title": hit.get("doc_title", ""),
                "section": hit.get("section", ""),
                "category": hit.get("category", ""),
                "source_file": hit.get("source_file", ""),
                "matched_child_id": hit.get("id", ""),
                "matched_child_text": hit.get("text", ""),
                "score": hit.get(score_key, 0.0),
                "rrf_score": hit.get("rrf_score"),
                "rerank_logit": hit.get("rerank_logit"),
                "rerank_score": hit.get("rerank_score"),
                "dense_score": hit.get("dense_score"),
                "bm25_score": hit.get("bm25_score"),
                "dense_rank": hit.get("dense_rank"),
                "bm25_rank": hit.get("bm25_rank"),
            })
            if len(parents) >= top_k:
                break
        return parents

    def _hybrid_child_hits(self, query: str, game_id: str, version: Optional[str]) -> List[dict]:
        """稠密 + BM25 → RRF → BGE-Reranker，返回按重排分数降序的子块候选。"""
        dense_hits = self.vector_store.dense_search(query, game_id, version, top_k=Config.DENSE_TOP_K)
        bm25_hits = self.bm25_index.search(query, game_id, version, top_k=Config.BM25_TOP_K)
        fused = self.rrf_fuse(dense_hits, bm25_hits, Config.RRF_K)
        pool = fused[:Config.RERANK_POOL]
        if not pool:
            return []
        scores = self.models.rerank(query, [h["text"] for h in pool])
        for hit, logit in zip(pool, scores):
            hit["rerank_logit"] = logit
            hit["rerank_score"] = self.models.sigmoid(logit)
        pool.sort(key=lambda x: x["rerank_logit"], reverse=True)
        return pool

    def retrieve_children(
        self,
        query: str,
        game_id: str,
        version: Optional[str] = None,
        mode: str = "full",
        top_k: int = 5,
    ) -> List[dict]:
        """返回排序后的子块（用于检索排序评测）。mode 含义同 retrieve。"""
        if mode in ("bm25", "bm25_no_version"):
            search_version = version if mode == "bm25" else None
            hits = self.bm25_index.search(query, game_id, search_version, top_k=max(Config.BM25_TOP_K, top_k))
            return hits[:top_k]
        if mode == "full_no_version":
            version = None
        pool = self._hybrid_child_hits(query, game_id, version)
        return pool[:top_k]

    def retrieve(
        self,
        query: str,
        game_id: str,
        version: Optional[str] = None,
        mode: str = "full",
        top_k_parents: int = None,
    ) -> List[dict]:
        """检索入口，返回按 parent_id 去重后的父块。
        mode:
          - full: 稠密 + BM25 → RRF → Reranker（在线默认）
          - bm25: 仅 BM25（版本过滤基线）
          - bm25_no_version: 仅 BM25 且不过滤版本（版本消融基线）
          - full_no_version: 混合检索但不过滤版本（版本消融）
        """
        top_k_parents = top_k_parents or Config.CANDIDATE_M

        if mode in ("bm25", "bm25_no_version"):
            search_version = version if mode == "bm25" else None
            hits = self.bm25_index.search(query, game_id, search_version, top_k=Config.BM25_TOP_K)
            return self._dedupe_parents(hits, "bm25_score", top_k_parents)

        if mode == "full_no_version":
            version = None
        pool = self._hybrid_child_hits(query, game_id, version)
        if not pool:
            return []
        parents = self._dedupe_parents(pool, "rerank_score", top_k_parents)
        logger.info(
            f"检索完成 query={query!r} game={game_id} version={version} mode={mode} "
            f"pool={len(pool)} parents={len(parents)}"
        )
        return parents
