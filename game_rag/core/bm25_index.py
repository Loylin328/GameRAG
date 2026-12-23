"""BM25 关键词检索：按 (game_id, version) 分组构建索引，支持跨版本检索（消融对比）。"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from base import Config, logger
from game_rag.utils.text import tokenize


class BodyBM25Index:
    def __init__(self):
        # (game_id, version) -> {"chunks": [...], "bm25": BM25Okapi}
        self.groups: Dict[Tuple[str, str], dict] = {}
        self.by_game: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    def build(self, chunks: List[dict]):
        grouped = defaultdict(list)
        for c in chunks:
            grouped[(c["game_id"], c["version"])].append(c)
        self.groups = {}
        self.by_game = defaultdict(list)
        for key, items in grouped.items():
            tokenized = [tokenize(c["text"]) for c in items]
            self.groups[key] = {
                "chunks": items,
                "tokenized": tokenized,
                "bm25": BM25Okapi(tokenized),
            }
            self.by_game[key[0]].append(key[1])
        for g in self.by_game:
            self.by_game[g].sort()
        logger.info(
            f"BM25 索引构建完成: {sum(len(v['chunks']) for v in self.groups.values())} 个子块, "
            f"{len(self.groups)} 个分组"
        )

    def is_ready(self) -> bool:
        return bool(self.groups)

    def search(
        self,
        query: str,
        game_id: str,
        version: Optional[str] = None,
        top_k: int = None,
    ) -> List[dict]:
        """返回按 BM25 分数降序的候选子块（score>0）。version=None 时跨该游戏全部版本。"""
        top_k = top_k or Config.BM25_TOP_K
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        candidates = []
        keys = [(game_id, version)] if version else [(game_id, v) for v in self.by_game.get(game_id, [])]
        for key in keys:
            group = self.groups.get(key)
            if not group:
                continue
            scores = group["bm25"].get_scores(query_tokens)
            for idx, score in enumerate(scores):
                if score > 0:
                    chunk = dict(group["chunks"][idx])
                    chunk["bm25_score"] = float(score)
                    candidates.append(chunk)
        candidates.sort(key=lambda x: x["bm25_score"], reverse=True)
        for rank, c in enumerate(candidates[:top_k], start=1):
            c["bm25_rank"] = rank
        return candidates[:top_k]

    def stats(self) -> dict:
        return {
            f"{g}@{v}": len(v["chunks"]) for (g, v), v in self.groups.items()
        }
