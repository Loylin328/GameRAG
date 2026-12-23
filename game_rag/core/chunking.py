"""分层切分：父块 800-1200 字，子块 200-300 字（带重叠），用动态规划保证每块都在区间内。"""

import re
from typing import List, Optional, Tuple


def _dp_partition(units: List[str], min_size: int, max_size: int, target: int) -> Optional[List[List[str]]]:
    """在句子边界上动态规划，找到使各块长度接近 target 的合法切分。"""
    n = len(units)
    lens = [len(u) for u in units]
    prefix = [0] * (n + 1)
    for i, l in enumerate(lens):
        prefix[i + 1] = prefix[i] + l
    INF = float("inf")
    dp = [INF] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0
    for i in range(1, n + 1):
        for j in range(i - 1, -1, -1):
            size = prefix[i] - prefix[j]
            if size > max_size:
                break
            if size < min_size:
                continue
            if dp[j] == INF:
                continue
            cost = dp[j] + (size - target) ** 2
            if cost < dp[i]:
                dp[i] = cost
                prev[i] = j
    if dp[n] == INF:
        return None
    chunks, i = [], n
    while i > 0:
        j = prev[i]
        chunks.append(units[j:i])
        i = j
    chunks.reverse()
    return chunks


def _fallback_partition(text: str, min_size: int, max_size: int, target: int) -> List[str]:
    """动态规划无解时，按字符均匀切分并尽量保证在 [min_size, max_size] 内。"""
    n = len(text)
    if n <= max_size:
        return [text]
    parts = max(1, (n + target - 1) // target)
    while parts > 1 and n // parts < min_size:
        parts -= 1
    while (n + parts - 1) // parts > max_size:
        parts += 1
    base = n // parts
    extra = n % parts
    chunks, start = [], 0
    for i in range(parts):
        size = base + (1 if i < extra else 0)
        chunks.append(text[start:start + size])
        start += size
    return chunks


def _units_to_chunks(units: List[str], min_size: int, max_size: int, target: int) -> List[str]:
    parts = _dp_partition(units, min_size, max_size, target)
    if parts is None:
        return _fallback_partition("".join(units), min_size, max_size, target)
    chunks = ["".join(p).strip() for p in parts]
    # 理论上都在区间内；兜底过滤空块
    return [c for c in chunks if c]


def _starts_with_heading(chunk: str) -> bool:
    return bool(re.match(r"^\s*#{1,6}\s+", chunk))


def _section_of_chunk(chunk: str, last_section: str) -> str:
    headings = re.findall(r"^\s*##\s+(.+?)\s*$", chunk, flags=re.M)
    if headings:
        return headings[0].strip()
    return last_section or "正文"


def split_parent_chunks(
    text: str,
    min_size: int = 800,
    max_size: int = 1200,
    target: int = 1000,
) -> List[dict]:
    """把文档切成 800-1200 字的父块，返回 [{'text':..., 'section':...}]。"""
    from game_rag.utils.text import split_units

    units = split_units(text, max_unit_len=max(100, max_size // 3))
    if not units:
        return []
    chunks = _units_to_chunks(units, min_size, max_size, target)
    result = []
    last_section = "正文"
    for chunk_text in chunks:
        heading_match = re.search(r"^\s*##\s+(.+?)\s*$", chunk_text, flags=re.M)
        if heading_match:
            last_section = heading_match.group(1).strip()
        result.append({"text": chunk_text, "section": last_section})
    return result


def split_child_chunks(
    parent_text: str,
    min_size: int = 200,
    max_size: int = 300,
    overlap: int = 40,
    target: int = 250,
    parent_section: str = "正文",
):
    """把父块切成 200-300 字的子块；相邻子块保留 overlap 字左右的重叠。
    返回 [(child_text, section), ...]，section 取子块覆盖到的最后一个二级标题。"""
    from game_rag.utils.text import split_units

    units = split_units(parent_text, max_unit_len=max(60, max_size // 2))
    if not units:
        return []
    parts = _dp_partition(units, min_size, max_size, target)
    if parts is None:
        base = [(t, parent_section) for t in _fallback_partition("".join(units), min_size, max_size, target)]
    else:
        base = []
        current_section = parent_section
        for unit_group in parts:
            chunk_section = current_section
            for u_idx, u in enumerate(unit_group):
                for m in re.finditer(r"^\s*##\s+(.+?)\s*$", u.strip(), flags=re.M):
                    heading = m.group(1).strip()
                    if u_idx == 0 and m.start() == 0:
                        chunk_section = heading
                    current_section = heading
            base.append(("".join(unit_group).strip(), chunk_section))

    children = []
    prev_tail = ""
    for i, (chunk, section) in enumerate(base):
        if i > 0 and overlap > 0 and prev_tail:
            allow = max_size - len(chunk)
            add = min(overlap, allow, len(prev_tail))
            if add > 0:
                chunk = prev_tail[-add:] + chunk
        children.append((chunk, section))
        prev_tail = chunk[-(overlap + 20):] if len(chunk) > overlap + 20 else chunk
    return children


def build_chunks_from_document(doc: dict, cfg) -> List[dict]:
    """文档 → 父块列表，每个父块含若干子块，全部满足字数约束。"""
    parents = split_parent_chunks(
        doc["text"],
        min_size=cfg.PARENT_CHUNK_MIN,
        max_size=cfg.PARENT_CHUNK_MAX,
        target=cfg.PARENT_CHUNK_TARGET,
    )
    all_children = []
    for p_idx, parent in enumerate(parents):
        parent_id = f"{doc['doc_id']}_p{p_idx}"
        parent_text = parent["text"]
        children = split_child_chunks(
            parent_text,
            min_size=cfg.CHILD_CHUNK_MIN,
            max_size=cfg.CHILD_CHUNK_MAX,
            overlap=cfg.CHILD_CHUNK_OVERLAP,
            target=(cfg.CHILD_CHUNK_MIN + cfg.CHILD_CHUNK_MAX) // 2,
            parent_section=parent["section"],
        )
        for c_idx, (child_text, child_section) in enumerate(children):
            all_children.append({
                "id": f"{parent_id}_c{c_idx}",
                "text": child_text,
                "parent_id": parent_id,
                "parent_content": parent_text,
                "game_id": doc["game_id"],
                "version": doc["version"],
                "doc_id": doc["doc_id"],
                "doc_title": doc["title"],
                "section": child_section,
                "category": doc.get("category", "综合"),
                "source_file": doc["source_file"],
                "updated_at": doc.get("updated_at", ""),
            })
    return all_children
