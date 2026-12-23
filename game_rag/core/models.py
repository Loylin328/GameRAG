"""模型注册中心：BGE-M3 向量模型与 BGE-Reranker 重排模型（全局单例，线程安全推理）。"""

import threading
from typing import List

import numpy as np
from sentence_transformers import CrossEncoder
from milvus_model.hybrid import BGEM3EmbeddingFunction

from base import Config, logger

_LOCK = threading.Lock()
_instance = None


class ModelRegistry:
    def __init__(self):
        self.device = Config.DEVICE
        logger.info(f"加载 BGE-M3 嵌入模型: {Config.EMBEDDING_MODEL_PATH} (device={self.device})")
        self.embedder = BGEM3EmbeddingFunction(
            Config.EMBEDDING_MODEL_PATH,
            use_fp16=(self.device == "cuda"),
            device=self.device,
        )
        self.dense_dim = int(self.embedder.dim["dense"])
        logger.info(f"加载 BGE-Reranker 重排模型: {Config.RERANK_MODEL_PATH}")
        self.reranker = CrossEncoder(Config.RERANK_MODEL_PATH, device=self.device, max_length=512)
        logger.info("模型加载完成")

    def encode_dense(self, texts: List[str]) -> np.ndarray:
        """文本 → L2 归一化后的稠密向量 (n, dim)，用于 Milvus 检索与余弦相似度。"""
        if not texts:
            return np.zeros((0, self.dense_dim), dtype=np.float32)
        with _LOCK:
            emb = self.embedder(list(texts))
        dense = np.asarray(emb["dense"], dtype=np.float32)
        if dense.ndim == 1:
            dense = dense.reshape(1, -1)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return dense / norms

    def encode_sparse_not_used(self):  # pragma: no cover
        return None

    def rerank(self, query: str, docs: List[str]) -> List[float]:
        """返回 query-doc 相关性 logit 分数（未经过 sigmoid）。"""
        if not docs:
            return []
        pairs = [[query, d] for d in docs]
        with _LOCK:
            scores = self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        return [float(s) for s in np.asarray(scores).reshape(-1)]

    @staticmethod
    def sigmoid(x: float) -> float:
        if x >= 0:
            z = np.exp(-x)
            return float(1.0 / (1.0 + z))
        z = np.exp(x)
        return float(z / (1.0 + z))

    def cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        """a: (n, dim), b: (m, dim) → 余弦相似度矩阵 (n, m)。"""
        return np.matmul(a, b.T)


def get_models() -> ModelRegistry:
    global _instance
    if _instance is None:
        with _LOCK:
            if _instance is None:
                _instance = ModelRegistry()
    return _instance
