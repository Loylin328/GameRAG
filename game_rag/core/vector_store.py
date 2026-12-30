"""Milvus 向量库：按 game_id + version 过滤的子块稠密向量检索与父块回溯。"""

import json
from typing import List, Optional

from pymilvus import MilvusClient, DataType

from base import Config, logger
from game_rag.core.models import get_models

OUTPUT_FIELDS = [
    "id", "text", "parent_id", "parent_content", "game_id", "version",
    "doc_id", "doc_title", "section", "category", "source_file", "updated_at",
]


def build_filter_expr(game_id: Optional[str] = None, version: Optional[str] = None) -> str:
    parts = []
    if game_id:
        parts.append(f"game_id == {json.dumps(game_id, ensure_ascii=False)}")
    if version and version != "all":
        parts.append(f"version == {json.dumps(version, ensure_ascii=False)}")
    return " && ".join(parts)


class VectorStore:
    def __init__(self):
        self.uri = f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}"
        self.db_name = Config.MILVUS_DATABASE
        self.collection_name = Config.MILVUS_COLLECTION
        self._ensure_database()
        self.client = MilvusClient(uri=self.uri, db_name=self.db_name)
        self.models = get_models()
        self.dense_dim = self.models.dense_dim
        self._ensure_collection()

    def _ensure_database(self):
        client = MilvusClient(uri=self.uri)
        try:
            databases = client.list_databases()
            if self.db_name not in databases:
                client.create_database(self.db_name)
                logger.info(f"已创建 Milvus 数据库: {self.db_name}")
        finally:
            client.close()

    def _ensure_collection(self):
        if self.client.has_collection(self.collection_name):
            logger.info(f"加载已有集合: {self.collection_name}")
            self.client.load_collection(self.collection_name)
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("text", DataType.VARCHAR, max_length=8192)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.dense_dim)
        schema.add_field("parent_id", DataType.VARCHAR, max_length=128)
        schema.add_field("parent_content", DataType.VARCHAR, max_length=8192)
        schema.add_field("game_id", DataType.VARCHAR, max_length=64)
        schema.add_field("version", DataType.VARCHAR, max_length=32)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
        schema.add_field("doc_title", DataType.VARCHAR, max_length=512)
        schema.add_field("section", DataType.VARCHAR, max_length=512)
        schema.add_field("category", DataType.VARCHAR, max_length=128)
        schema.add_field("source_file", DataType.VARCHAR, max_length=512)
        schema.add_field("updated_at", DataType.VARCHAR, max_length=32)

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_index",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
        )
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        logger.info(f"已创建集合: {self.collection_name}")

    def drop_collection(self):
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)
            logger.info(f"已删除集合: {self.collection_name}")
        self._ensure_collection()

    def add_chunks(self, chunks: List[dict], batch_size: int = 64) -> int:
        """子块文本向量化并 upsert 到 Milvus。"""
        if not chunks:
            return 0
        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            dense = self.models.encode_dense([c["text"] for c in batch])
            rows = []
            for i, c in enumerate(batch):
                rows.append({
                    "id": c["id"],
                    "text": c["text"],
                    "dense_vector": dense[i].tolist(),
                    "parent_id": c["parent_id"],
                    "parent_content": c["parent_content"],
                    "game_id": c["game_id"],
                    "version": c["version"],
                    "doc_id": c["doc_id"],
                    "doc_title": c["doc_title"],
                    "section": c["section"],
                    "category": c.get("category", "综合"),
                    "source_file": c.get("source_file", ""),
                    "updated_at": c.get("updated_at", ""),
                })
            self.client.upsert(self.collection_name, rows)
            total += len(rows)
        self.client.load_collection(self.collection_name)
        logger.info(f"向量库 upsert {total} 个子块")
        return total

    def delete_ids(self, ids: List[str], batch_size: int = 500) -> int:
        """按主子块 id 批量删除（增量同步清理已移除/重切后的旧子块）。"""
        ids = [str(i) for i in ids if i]
        if not ids:
            return 0
        for start in range(0, len(ids), batch_size):
            batch = ids[start:start + batch_size]
            self.client.delete(collection_name=self.collection_name, ids=batch)
        self.client.load_collection(self.collection_name)
        logger.info(f"向量库删除 {len(ids)} 个子块")
        return len(ids)

    def dense_search(
        self,
        query: str,
        game_id: Optional[str] = None,
        version: Optional[str] = None,
        top_k: int = None,
    ) -> List[dict]:
        """Milvus 稠密向量检索，按 game_id/version 标量过滤。"""
        top_k = top_k or Config.DENSE_TOP_K
        query_vec = self.models.encode_dense([query])[0]
        expr = build_filter_expr(game_id, version)
        res = self.client.search(
            collection_name=self.collection_name,
            data=[query_vec.tolist()],
            anns_field="dense_vector",
            filter=expr,
            limit=top_k,
            output_fields=OUTPUT_FIELDS,
            search_params={"metric_type": "COSINE", "params": {"ef": 64}},
        )
        hits = []
        if not res:
            return hits
        for rank, hit in enumerate(res[0], start=1):
            entity = hit.get("entity", {})
            item = {k: entity.get(k, "") for k in OUTPUT_FIELDS}
            item["dense_score"] = float(hit.get("distance", 0.0))
            item["dense_rank"] = rank
            hits.append(item)
        return hits

    def query_all(self, game_id: Optional[str] = None, version: Optional[str] = None) -> List[dict]:
        """拉取全部子块（用于构建 BM25 索引）。"""
        expr = build_filter_expr(game_id, version)
        rows = self.client.query(
            collection_name=self.collection_name,
            filter=expr,
            output_fields=OUTPUT_FIELDS,
            limit=16384,
        )
        return list(rows)

    def count(self) -> int:
        try:
            rows = self.client.query(
                collection_name=self.collection_name,
                filter="",
                output_fields=["count(*)"],
            )
            return int(rows[0].get("count(*)", 0)) if rows else 0
        except Exception:
            return 0
