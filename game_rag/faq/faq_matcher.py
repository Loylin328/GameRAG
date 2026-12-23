"""FAQ 两级匹配：先 Redis 精确命中，再 BM25 模糊匹配。"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from base import Config, logger
from game_rag.faq.mysql_client import MysqlClient
from game_rag.faq.redis_client import RedisClient
from game_rag.utils.text import normalize_query, tokenize


class FaqMatcher:
    def __init__(self, mysql_client: MysqlClient, redis_client: RedisClient):
        self.mysql = mysql_client
        self.redis = redis_client
        self.faqs: List[dict] = []
        self.by_id: Dict[int, dict] = {}
        self._bm25_cache: Dict[Tuple[str, str], dict] = {}
        self._load_and_build_redis_index()

    def _load_and_build_redis_index(self):
        faqs = self.redis.get_faq_cache()
        if not faqs:
            faqs = self.mysql.fetch_all_faqs()
            if faqs:
                self.redis.set_faq_cache(faqs)
        self.faqs = faqs or []
        self.by_id = {int(f["id"]): f for f in self.faqs}

        # 重建 Redis 精确匹配索引：gamerag:faq:exact:{md5(norm(question))} -> [faq_id...]
        self.redis.clear_faq_exact_keys()
        grouped = defaultdict(list)
        for f in self.faqs:
            grouped[normalize_query(f["question"])].append(int(f["id"]))
        for norm_q, ids in grouped.items():
            self.redis.set_faq_exact(norm_q, ids)
        logger.info(f"FAQ 精确索引构建完成: {len(self.faqs)} 条问题, {len(grouped)} 个归一化键")

    def _candidates(self, game_id: Optional[str], version: Optional[str]) -> List[dict]:
        result = []
        for f in self.faqs:
            if game_id and f["game_id"] not in (game_id, "all"):
                continue
            if version and f["version"] not in (version, "all"):
                continue
            result.append(f)
        return result

    @staticmethod
    def _payload(f: dict, match_type: str, confidence: float) -> dict:
        return {
            "match_type": match_type,
            "answer": f["answer"],
            "confidence": round(float(confidence), 4),
            "faq": {
                "id": f["id"],
                "question": f["question"],
                "game_id": f["game_id"],
                "version": f["version"],
                "category": f.get("category", ""),
                "source": f.get("source", "常见问题"),
            },
        }

    # ---------- 第一级：Redis 精确匹配 ----------
    def _exact_search(self, query: str, game_id: Optional[str], version: Optional[str]) -> Optional[dict]:
        try:
            ids = self.redis.get_faq_exact(query)
        except Exception as e:
            logger.warning(f"Redis 精确匹配失败，跳过: {e}")
            return None
        if not ids:
            return None
        for faq_id in ids:
            f = self.by_id.get(int(faq_id))
            if not f:
                continue
            if game_id and f["game_id"] not in (game_id, "all"):
                continue
            if version and f["version"] not in (version, "all"):
                continue
            return self._payload(f, "faq_exact", 1.0)
        return None

    # ---------- 第二级：BM25 模糊匹配 ----------
    def _get_bm25(self, game_id: Optional[str], version: Optional[str]) -> Optional[dict]:
        key = (game_id or "*", version or "*")
        if key in self._bm25_cache:
            return self._bm25_cache[key]
        cands = self._candidates(game_id, version)
        if not cands:
            self._bm25_cache[key] = None
            return None
        tokenized = [tokenize(f["question"]) for f in cands]
        self._bm25_cache[key] = {
            "faqs": cands,
            "tokenized": tokenized,
            "bm25": BM25Okapi(tokenized),
        }
        return self._bm25_cache[key]

    def _bm25_search(self, query: str, game_id: Optional[str], version: Optional[str]) -> Optional[dict]:
        group = self._get_bm25(game_id, version)
        if not group:
            return None
        q_tokens = tokenize(query)
        if not q_tokens:
            return None
        scores = np.asarray(group["bm25"].get_scores(q_tokens), dtype=np.float64)
        if scores.size == 0 or float(scores.max()) <= 0:
            return None
        # softmax 置信度
        exp = np.exp(scores - np.max(scores))
        probs = exp / exp.sum()
        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        best_faq = group["faqs"][best_idx]
        doc_tokens = set(group["tokenized"][best_idx])
        q_set = set(q_tokens)
        overlap = len(q_set & doc_tokens) / max(1, len(q_set))
        logger.info(
            f"FAQ BM25 匹配: query={query!r} best={best_faq['question']!r} "
            f"bm25={scores[best_idx]:.3f} softmax={confidence:.3f} overlap={overlap:.2f}"
        )
        if confidence < Config.FAQ_BM25_THRESHOLD:
            return None
        if overlap < Config.FAQ_MIN_TOKEN_OVERLAP:
            return None
        return self._payload(best_faq, "faq_bm25", confidence)

    # ---------- 对外入口 ----------
    def match(self, query: str, game_id: Optional[str] = None, version: Optional[str] = None) -> Optional[dict]:
        if not query or not query.strip():
            return None
        hit = self._exact_search(query, game_id, version)
        if hit:
            logger.info(f"FAQ 精确命中: {query!r} -> {hit['faq']['question']!r}")
            return hit
        hit = self._bm25_search(query, game_id, version)
        return hit
