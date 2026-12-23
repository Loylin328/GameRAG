"""文档加载：data/guides/{game_id}/{version}/{doc}.md"""

import os
import re
from typing import List

from base import Config, logger
from game_rag.core.chunking import build_chunks_from_document


def parse_markdown_document(file_path: str, game_id: str, version: str) -> dict:
    with open(file_path, "r", encoding="utf-8") as f:
        raw = f.read()
    lines = raw.splitlines()
    meta = {}
    title = ""
    body_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(">"):
            m = re.match(r">\s*([\w\u4e00-\u9fa5]+)\s*:\s*(.+)", stripped)
            if m:
                meta[m.group(1).strip()] = m.group(2).strip()
            continue
        if stripped.startswith("# ") and not title:
            title = stripped[2:].strip()
            continue
        body_lines.append(line)
    body = "\n".join(body_lines).strip()
    file_stem = os.path.splitext(os.path.basename(file_path))[0]
    return {
        "game_id": meta.get("game_id", game_id),
        "version": meta.get("version", version),
        "doc_id": meta.get("doc_id", f"{game_id}_{version}_{file_stem}"),
        "title": title or file_stem,
        "category": meta.get("category", "综合"),
        "updated_at": meta.get("updated_at", ""),
        "source_file": os.path.relpath(file_path, Config.GUIDES_DIR).replace("\\", "/"),
        "text": body,
    }


def load_documents(guides_dir: str = None) -> List[dict]:
    guides_dir = guides_dir or Config.GUIDES_DIR
    docs = []
    if not os.path.isdir(guides_dir):
        logger.error(f"攻略目录不存在: {guides_dir}")
        return docs
    for game_id in sorted(os.listdir(guides_dir)):
        game_dir = os.path.join(guides_dir, game_id)
        if not os.path.isdir(game_dir):
            continue
        for version in sorted(os.listdir(game_dir)):
            version_dir = os.path.join(game_dir, version)
            if not os.path.isdir(version_dir):
                continue
            for fname in sorted(os.listdir(version_dir)):
                if not fname.endswith((".md", ".txt")):
                    continue
                path = os.path.join(version_dir, fname)
                try:
                    docs.append(parse_markdown_document(path, game_id, version))
                except Exception as e:
                    logger.error(f"加载文档失败 {path}: {e}")
    logger.info(f"加载攻略文档 {len(docs)} 篇")
    return docs


def process_documents(documents: List[dict] = None) -> List[dict]:
    """加载并切分为子块（携带父块内容与过滤字段）。"""
    documents = documents if documents is not None else load_documents()
    all_chunks = []
    for doc in documents:
        chunks = build_chunks_from_document(doc, Config)
        all_chunks.extend(chunks)
    logger.info(f"切分得到子块 {len(all_chunks)} 个，父块 {len(set(c['parent_id'] for c in all_chunks))} 个")
    return all_chunks
