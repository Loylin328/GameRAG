"""Redis 访问层：FAQ 精确匹配索引、答案缓存（带 key 前缀，避免与其他项目冲突）。"""

import hashlib
import json
from typing import List, Optional

import redis

from base import Config, logger
from game_rag.utils.text import normalize_query


class RedisClient:
    def __init__(self):
        self.prefix = Config.REDIS_KEY_PREFIX
        self.client = redis.Redis(
            host=Config.REDIS_HOST,
            port=Config.REDIS_PORT,
            password=Config.REDIS_PASSWORD or None,
            db=Config.REDIS_DB,
            decode_responses=True,
            socket_timeout=3,
            socket_connect_timeout=3,
        )
        self.client.ping()
        logger.info(f"Redis 连接成功: {Config.REDIS_HOST}:{Config.REDIS_PORT}/{Config.REDIS_DB}")

    def _key(self, *parts) -> str:
        return ":".join([self.prefix, *[str(p) for p in parts]])

    @staticmethod
    def _norm_hash(norm_text: str) -> str:
        return hashlib.md5(norm_text.encode("utf-8")).hexdigest()

    # ---------- 通用 ----------
    def set_json(self, key: str, value, ttl: Optional[int] = None):
        self.client.set(key, json.dumps(value, ensure_ascii=False), ex=ttl)

    def get_json(self, key: str):
        raw = self.client.get(key)
        return json.loads(raw) if raw else None

    # ---------- FAQ 精确匹配 ----------
    def clear_faq_exact_keys(self):
        pattern = self._key("faq", "exact", "*")
        keys = list(self.client.scan_iter(match=pattern, count=500))
        if keys:
            self.client.delete(*keys)
        return len(keys)

    def set_faq_exact(self, normalized_question: str, faq_ids: List[int]):
        key = self._key("faq", "exact", self._norm_hash(normalized_question))
        self.set_json(key, faq_ids)

    def get_faq_exact(self, query: str) -> Optional[List[int]]:
        norm = normalize_query(query)
        if not norm:
            return None
        key = self._key("faq", "exact", self._norm_hash(norm))
        return self.get_json(key)

    # ---------- FAQ 问题列表缓存（第二级 BM25 用） ----------
    def set_faq_cache(self, faqs: list):
        self.set_json(self._key("faq", "questions"), faqs)

    def get_faq_cache(self) -> Optional[list]:
        return self.get_json(self._key("faq", "questions"))

    # ---------- 问答答案缓存 ----------
    def set_answer(self, query: str, answer: str, game_id: str = "", version: str = ""):
        norm = normalize_query(f"{game_id}|{version}|{query}")
        if not norm:
            return
        self.client.set(self._key("answer", self._norm_hash(norm)), answer, ex=Config.REDIS_TTL)

    def get_answer(self, query: str, game_id: str = "", version: str = "") -> Optional[str]:
        norm = normalize_query(f"{game_id}|{version}|{query}")
        if not norm:
            return None
        return self.client.get(self._key("answer", self._norm_hash(norm)))
