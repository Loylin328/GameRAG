"""增量同步：按文档 / 子块内容哈希对比上次入库状态，只重算发生变化的子块。"""

import hashlib
import json
import os
import time
from typing import Any, Dict, List, Tuple

from base import Config, logger
from game_rag.core.chunking import build_chunks_from_document


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def load_json(path: str, default: Any) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: str, data: Any):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def doc_key(doc: dict) -> str:
    return f"{doc['game_id']}|{doc['version']}|{doc['doc_id']}"


def doc_hash(doc: dict) -> str:
    """文档指纹：正文 + 标题/分类/更新时间等元数据任一变化都会触发重切。"""
    payload = "\n".join([
        str(doc.get("doc_id", "")), str(doc.get("title", "")),
        str(doc.get("category", "")), str(doc.get("updated_at", "")),
        str(doc.get("text", "")),
    ])
    return sha256(payload)


def chunk_hash(chunk: dict) -> str:
    """子块指纹：包含父块上下文与元数据，保证写入 Milvus 的字段变化也能被同步。"""
    payload = "\n".join([
        str(chunk.get("text", "")), str(chunk.get("parent_content", "")),
        str(chunk.get("section", "")), str(chunk.get("doc_title", "")),
        str(chunk.get("category", "")), str(chunk.get("updated_at", "")),
    ])
    return sha256(payload)


# --------------------------------------------------------------------------- #
# 变更计划
# --------------------------------------------------------------------------- #
def build_plan(docs: List[dict], state: dict, rebuild: bool = False) -> dict:
    """对比当前文档与上次入库状态，产出增量计划。

    返回字段：
      new / changed / unchanged / removed 各文档级条目
      upsert_chunks: 需要写入 Milvus 的子块
      delete_chunk_ids: 需要从 Milvus 删除的过期子块 id
      doc_chunks: doc_key -> 当前全部子块
    """
    prev_docs = {} if rebuild else (state.get("docs") or {})
    plan = {
        "new": [], "changed": [], "unchanged": [], "removed": [],
        "upsert_chunks": [], "delete_chunk_ids": [], "doc_chunks": {},
    }
    current_keys = set()

    for doc in docs:
        key = doc_key(doc)
        current_keys.add(key)
        chunks = build_chunks_from_document(doc, Config)
        plan["doc_chunks"][key] = chunks
        new_map = {c["id"]: chunk_hash(c) for c in chunks}
        old = prev_docs.get(key)

        if rebuild or old is None:
            plan["new"].append({
                "key": key, "doc_id": doc["doc_id"], "title": doc.get("title", ""),
                "source_file": doc.get("source_file", ""), "version": doc["version"],
                "chunk_count": len(chunks), "game_id": doc["game_id"],
            })
            plan["upsert_chunks"].extend(chunks)
            continue

        old_map = old.get("chunks") or {}
        if old.get("doc_hash") != doc_hash(doc) or old_map != new_map:
            changed_chunks, sections = [], []
            for c in chunks:
                if old_map.get(c["id"]) != new_map[c["id"]]:
                    changed_chunks.append(c)
                    sec = c.get("section") or "正文"
                    if sec not in sections:
                        sections.append(sec)
            removed_ids = [cid for cid in old_map if cid not in new_map]
            plan["changed"].append({
                "key": key, "doc_id": doc["doc_id"], "title": doc.get("title", ""),
                "source_file": doc.get("source_file", ""), "version": doc["version"],
                "game_id": doc["game_id"], "changed_chunks": changed_chunks,
                "removed_ids": removed_ids, "sections": sections,
                "chunk_count": len(chunks),
            })
            plan["upsert_chunks"].extend(changed_chunks)
            plan["delete_chunk_ids"].extend(removed_ids)
        else:
            plan["unchanged"].append({"key": key, "doc_id": doc["doc_id"], "chunk_count": len(chunks)})

    for key, old in prev_docs.items():
        if key not in current_keys:
            ids = list((old.get("chunks") or {}).keys())
            plan["removed"].append({
                "key": key, "doc_id": old.get("doc_id", key), "title": old.get("title", ""),
                "source_file": old.get("source_file", ""), "chunk_ids": ids,
            })
            plan["delete_chunk_ids"].extend(ids)

    return plan


def snapshot_state(docs: List[dict], plan: dict, now: str) -> dict:
    """根据当前文档生成新的入库状态（已删除文档不再保留）。"""
    entries = {}
    for doc in docs:
        key = doc_key(doc)
        chunks = plan["doc_chunks"][key]
        entries[key] = {
            "game_id": doc["game_id"],
            "version": doc["version"],
            "doc_id": doc["doc_id"],
            "title": doc.get("title", ""),
            "category": doc.get("category", ""),
            "source_file": doc.get("source_file", ""),
            "updated_at": doc.get("updated_at", ""),
            "doc_hash": doc_hash(doc),
            "chunks": {c["id"]: chunk_hash(c) for c in chunks},
            "last_synced_at": now,
        }
    return {"version": 1, "updated_at": now, "docs": entries}


def build_manifest(docs: List[dict], plan: dict, now: str) -> dict:
    entries = []
    for doc in docs:
        key = doc_key(doc)
        chunks = plan["doc_chunks"][key]
        entries.append({
            "game_id": doc["game_id"],
            "version": doc["version"],
            "doc_id": doc["doc_id"],
            "title": doc.get("title", ""),
            "category": doc.get("category", ""),
            "source_file": doc.get("source_file", ""),
            "updated_at": doc.get("updated_at", ""),
            "status": "active",
            "parent_count": len({c["parent_id"] for c in chunks}),
            "chunk_count": len(chunks),
            "doc_hash": doc_hash(doc)[:16],
        })
    entries.sort(key=lambda x: (x["game_id"], x["version"], x["doc_id"]))
    return {
        "generated_at": now,
        "total_docs": len(entries),
        "total_chunks": sum(e["chunk_count"] for e in entries),
        "docs": entries,
    }


# --------------------------------------------------------------------------- #
# 展示与报告
# --------------------------------------------------------------------------- #
def format_plan_lines(plan: dict, docs_total: int) -> List[str]:
    lines = [
        f"变更检查: 文档 {docs_total} 篇 | 无变化 {len(plan['unchanged'])} | 修改 {len(plan['changed'])} | "
        f"新增 {len(plan['new'])} | 删除 {len(plan['removed'])}"
    ]
    for item in plan["new"]:
        lines.append(f"  + {item['source_file']}（{item['chunk_count']} 个子块）")
    for item in plan["changed"]:
        secs = "、".join(item["sections"]) or "仅元数据"
        lines.append(
            f"  ~ {item['source_file']} | 更新子块 {len(item['changed_chunks'])}，"
            f"删除 {len(item['removed_ids'])} | 影响章节: {secs}"
        )
    for item in plan["removed"]:
        lines.append(f"  - {item['key']}（删除 {len(item['chunk_ids'])} 个子块）")
    if not (plan["new"] or plan["changed"] or plan["removed"]):
        lines.append("  （无文档变更，无需重新向量化）")
    return lines


def build_report(plan: dict, docs_total: int, started_at: float, rebuild: bool,
                 dry_run: bool, embedded: int, deleted: int, collection_count: int = None) -> dict:
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rebuild": rebuild,
        "dry_run": dry_run,
        "docs_total": docs_total,
        "unchanged_docs": len(plan["unchanged"]),
        "changed_docs": [
            {"source_file": x["source_file"], "version": x["version"], "sections": x["sections"],
             "changed_chunks": len(x["changed_chunks"]), "removed_chunks": len(x["removed_ids"])}
            for x in plan["changed"]
        ],
        "new_docs": [{"source_file": x["source_file"], "version": x["version"], "chunks": x["chunk_count"]}
                     for x in plan["new"]],
        "removed_docs": [{"doc_id": x["doc_id"], "removed_chunks": len(x["chunk_ids"])} for x in plan["removed"]],
        "chunks_to_upsert": len(plan["upsert_chunks"]),
        "chunks_to_delete": len(plan["delete_chunk_ids"]),
        "chunks_embedded": embedded,
        "chunks_deleted": deleted,
        "collection_count": collection_count,
        "elapsed_sec": round(time.time() - started_at, 2),
    }
