"""数据源监控：抓取配置的官网接口/公告页，发现新版本或新公告后输出更新清单。

用法：
    python scripts/watch_sources.py                      # 检查 sources.json 中全部来源
    python scripts/watch_sources.py --force              # 忽略缓存，强制重新解析
    python scripts/watch_sources.py --url <URL> --game genshin --regex "(\\d+\\.\\d+)\\s*版本"
    python scripts/watch_sources.py --list-news --game genshin   # 额外查看最近检出的公告明细

支持两种来源（sources.json 中 type 字段）：
- api：请求返回 JSON，按 items_path 取列表，读取 id/title/date 字段，可从标题抽取版本号并对比上次记录发现新公告；
- html：请求页面 HTML，用 version_regex 匹配版本号（适合服务端渲染页面或公告详情页，不适合纯 JS 渲染页）。

说明：
- 状态（已见公告 id、页面哈希、各源版本号）保存在 game_rag/data/.state/watch_state.json；
- 只负责“发现变更 + 出清单”，攻略正文仍由人工审核后写入 guides/{game}/{version}/；
- 抓取失败不会中断其他来源，退出码仍为 0，便于定时任务周期执行。
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from base import Config, logger  # noqa: E402
from game_rag.core.catalog import get_versions  # noqa: E402
from game_rag.core.document_loader import load_documents  # noqa: E402
from game_rag.core.incremental import load_json, save_json  # noqa: E402

DEFAULT_VERSION_REGEX = r"(\d+\.\d+)\s*(?:版本|更新)"
USER_AGENT = "Mozilla/5.0 (compatible; GameRAG-SourceWatcher/1.1)"
SEEN_LIMIT = 500


# --------------------------------------------------------------------------- #
def sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def version_key(version: str):
    nums = [int(x) for x in re.findall(r"\d+", version or "")]
    return (nums, version or "")


def build_url(source: dict) -> str:
    url = source.get("url", "")
    params = source.get("params") or {}
    if params:
        sep = "&" if "?" in url else "?"
        url = url + sep + urllib.parse.urlencode(params)
    return url


def fetch_text(source: dict, timeout: int = 15) -> str:
    url = build_url(source)
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json,text/html;q=0.9,*/*;q=0.8"}
    headers.update(source.get("headers") or {})
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        charset = resp.headers.get_content_charset() or "utf-8"
    try:
        return raw.decode(charset, errors="ignore")
    except LookupError:
        return raw.decode("utf-8", errors="ignore")


def get_by_path(obj, path: str, default=None):
    cur = obj
    for part in (path or "").split("."):
        if not part:
            continue
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return default
    return cur


def clean_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(text or ""))).strip()


def extract_versions(text: str, pattern: str):
    try:
        regex = re.compile(pattern)
    except re.error:
        regex = re.compile(DEFAULT_VERSION_REGEX)
    found = set()
    for m in regex.finditer(text or ""):
        value = m.group(1) if m.lastindex else m.group(0)
        if value and re.fullmatch(r"\d+\.\d+", value.strip()):
            found.add(value.strip())
    return sorted(found, key=version_key)


def newer_versions(found, latest):
    if not latest:
        return sorted(found, key=version_key)
    return sorted({v for v in found if version_key(v) > version_key(latest)}, key=version_key)


def source_cache_key(game_id: str, source: dict) -> str:
    return f"{game_id}|{source.get('name', '')}|{source.get('url', '')}"


# --------------------------------------------------------------------------- #
# 更新清单
# --------------------------------------------------------------------------- #
def build_update_checklist(game_id: str, new_version: str) -> list:
    """依据当前最新版本文件，生成新版本待更新文档与章节清单。"""
    lines = []
    versions = get_versions(game_id)
    latest = versions[-1] if versions else None
    if not latest:
        return [f"[{game_id}] 当前知识库没有历史版本，可直接新建目录 guides/{game_id}/{new_version}/"]

    docs = [d for d in load_documents() if d["game_id"] == game_id and d["version"] == latest]
    lines.append(f"[{game_id}] 发现新版本 {new_version}（当前知识库最新 {latest}），待更新文件：")
    if docs:
        for d in docs:
            headings = [h.strip() for h in re.findall(r"^##\s+(.+?)\s*$", d["text"], flags=re.M)]
            chapters = " / ".join(headings) if headings else "（无二级标题）"
            lines.append(
                f"  - guides/{game_id}/{new_version}/{os.path.basename(d['source_file'])}"
                f"  ← 参考 guides/{d['source_file']}（{len(d['text'])} 字）\n"
                f"      章节：{chapters}"
            )
    lines.append("  执行步骤：")
    lines.append(f"    1) 复制 guides/{game_id}/{latest}/ 为 guides/{game_id}/{new_version}/，按版本公告只改有变化的章节")
    lines.append(f"       并更新文档头：> version: {new_version}、> updated_at: {time.strftime('%Y-%m-%d')}")
    lines.append("    2) python main.py --data --dry-run   # 查看变更文档/章节/子块清单")
    lines.append("    3) python main.py --data             # 只重算变化子块，未变化文档直接跳过")
    lines.append("    4) python eval/run_eval.py --stage retrieval  # 新版本回归评测")
    return lines


# --------------------------------------------------------------------------- #
# 各类型来源检测
# --------------------------------------------------------------------------- #
def check_api_source(game_id: str, source: dict, cache_key: str, cached: dict, state: dict,
                     latest: str, timeout: int, regex: str) -> dict:
    text = fetch_text(source, timeout=timeout)
    payload = json.loads(text)
    items_raw = get_by_path(payload, source.get("items_path", ""), default=None)
    if not isinstance(items_raw, list):
        if isinstance(payload, dict) and isinstance(payload.get("list"), list):
            items_raw = payload["list"]
        elif isinstance(payload, list):
            items_raw = payload
        else:
            raise ValueError("接口返回中未找到列表字段，请检查 items_path")

    id_field = source.get("id_field", "id")
    title_field = source.get("title_field", "title")
    date_field = source.get("date_field", "date")
    items = []
    for it in items_raw:
        if not isinstance(it, dict):
            continue
        title = clean_html(it.get(title_field, ""))
        raw_date = str(it.get(date_field, "") or "")
        items.append({
            "id": str(it.get(id_field, "")),
            "title": title,
            "date": raw_date[:19].replace("T", " "),
            "versions": extract_versions(title, regex),
        })
    items.sort(key=lambda x: x["date"], reverse=True)

    all_versions = sorted({v for it in items for v in it["versions"]}, key=version_key)
    old_seen = cached.get("seen_ids")
    first_run = old_seen is None
    new_items = [] if first_run else [it for it in items if it["id"] and it["id"] not in set(old_seen or [])]

    merged_seen = list(dict.fromkeys([it["id"] for it in items if it["id"]] + list(old_seen or [])))
    state[cache_key] = {
        "game_id": game_id, "name": source.get("name", ""), "url": source.get("url", ""),
        "type": "api", "versions": all_versions, "seen_ids": merged_seen[:SEEN_LIMIT],
        "item_count": len(items), "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return {
        "found_versions": all_versions,
        "items": items,
        "new_items": new_items[:20],
        "new_item_count": len(new_items),
        "first_run": first_run,
        "item_count": len(items),
        "status": "api_ok",
    }


def check_html_source(game_id: str, source: dict, cache_key: str, cached: dict, state: dict,
                      latest: str, timeout: int, regex: str, force: bool) -> dict:
    text = fetch_text(source, timeout=timeout)
    page_hash = sha256(text)
    if cached.get("page_hash") == page_hash and not force:
        found = cached.get("versions", [])
        status = "page_unchanged"
    else:
        found = extract_versions(text, regex)
        state[cache_key] = {
            "game_id": game_id, "name": source.get("name", ""), "url": source.get("url", ""),
            "type": "html", "page_hash": page_hash, "versions": found,
            "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if found:
            status = "fetched"
        elif page_hash != cached.get("page_hash"):
            status = "page_changed_no_version"
        else:
            status = "no_version_found"
    return {
        "found_versions": found, "items": [], "new_items": [], "new_item_count": 0,
        "first_run": False, "item_count": 0, "status": status,
    }


def check_one(game_id: str, source: dict, state: dict, timeout: int, force: bool) -> dict:
    url = build_url(source)
    name = source.get("name", url)
    regex = source.get("version_regex") or DEFAULT_VERSION_REGEX
    cache_key = source_cache_key(game_id, source)
    cached = state.get(cache_key) or {}
    versions = get_versions(game_id)
    latest = versions[-1] if versions else None

    result = {
        "game_id": game_id, "name": name, "url": source.get("url", url),
        "type": source.get("type", "html"), "latest": latest,
        "found_versions": [], "new_versions": [], "items": [], "new_items": [],
        "new_item_count": 0, "first_run": False, "item_count": 0, "status": "ok", "error": None,
    }
    try:
        if result["type"] == "api":
            info = check_api_source(game_id, source, cache_key, cached, state, latest, timeout, regex)
        else:
            info = check_html_source(game_id, source, cache_key, cached, state, latest, timeout, regex, force)
    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)[:180]
        return result

    result.update(info)
    result["new_versions"] = newer_versions(info["found_versions"], latest)
    return result


# --------------------------------------------------------------------------- #
def print_summary(results: list, checklist: dict, show_news: bool = False):
    print(f"版本监控完成：检查来源 {len(results)} 个，时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    for r in results:
        tag = {
            "api_ok": "接口已解析", "fetched": "页面已解析", "page_unchanged": "页面未变化",
            "no_version_found": "未识别到版本号", "page_changed_no_version": "页面有变化但未识别到版本号",
            "error": "抓取失败",
        }.get(r["status"], r["status"])
        line = f"  - [{r['game_id']}] {r['name']} | {tag}"
        if r["status"] == "error":
            line += f"：{r['error']}"
        else:
            line += f" | 当前知识库最新 {r['latest'] or '—'}"
            if r["found_versions"]:
                recent = "、".join(r["found_versions"][-5:])
                line += f" | 来源识别版本（近期）：{recent}"
            if r["type"] == "api":
                line += f" | 接口返回 {r.get('item_count', 0)} 条公告"
        print(line)
        if r["new_versions"]:
            print(f"      >>> 发现高于知识库的版本：{', '.join(r['new_versions'])}")
        if r.get("first_run"):
            print(f"      （首次建立该来源已见公告基线，共 {r['item_count']} 条，不逐条列为新公告）")
        elif r["new_item_count"]:
            print(f"      >>> 新增公告 {r['new_item_count']} 条（最近 {min(5, len(r['new_items']))} 条）：")
            for it in r["new_items"][:5]:
                print(f"          [{it['date'][:16]}] {it['title'][:80]}")
        elif show_news and r["items"]:
            print("      （最近公告）")
            for it in r["items"][:10]:
                print(f"          [{it['date'][:16]}] {it['title'][:80]}")

    no_version_new = [r for r in results if r["status"] == "page_changed_no_version"]
    if no_version_new:
        print("\n注意：以下页面内容已变化，但原始 HTML 中未识别到版本号（可能是 JS 动态渲染页），"
              "建议改配其数据接口或直接人工查看：")
        for r in no_version_new:
            print(f"  - [{r['game_id']}] {r['name']}：{r['url']}")

    if not checklist:
        print("未发现高于当前知识库的新版本，无需更新。")
        return
    print("\n" + "=" * 68)
    for game_id, vers in checklist.items():
        for line in build_update_checklist(game_id, vers):
            print(line)
        print("-" * 68)


def main():
    parser = argparse.ArgumentParser(description="游戏公告源监控：发现新版本/新公告并输出更新清单")
    parser.add_argument("--config", default=Config.SOURCES_FILE, help="监控源配置（默认 game_rag/data/sources.json）")
    parser.add_argument("--timeout", type=int, default=15, help="单来源抓取超时秒数")
    parser.add_argument("--force", action="store_true", help="忽略页面哈希缓存，强制重新解析")
    parser.add_argument("--url", default=None, help="临时检测单个 URL（配合 --game/--regex）")
    parser.add_argument("--game", default="genshin", help="--url 模式下对应的 game_id")
    parser.add_argument("--regex", default=None, help="--url 模式下版本号正则")
    parser.add_argument("--name", default="临时检测源", help="--url 模式下来源名称")
    parser.add_argument("--list-news", action="store_true", help="额外打印各接口最近公告明细")
    args = parser.parse_args()

    state = load_json(Config.WATCH_STATE_FILE, {})
    results, checklist = [], {}

    if args.url:
        cfg = {"games": {args.game: {"sources": [{
            "name": args.name, "type": "html", "url": args.url,
            "version_regex": args.regex or DEFAULT_VERSION_REGEX,
        }]}}}
    else:
        cfg = load_json(args.config, {})
        if not cfg or not cfg.get("games"):
            print(f"未找到有效监控配置：{args.config}")
            return 1

    for game_id, game_cfg in cfg.get("games", {}).items():
        for source in game_cfg.get("sources", []) or []:
            r = check_one(game_id, source, state, args.timeout, args.force)
            results.append(r)
            if r["new_versions"]:
                # 仅对检测到的最高版本生成待更新清单，避免跨多个版本重复输出
                checklist[game_id] = max(r["new_versions"], key=version_key)

    save_json(Config.WATCH_STATE_FILE, state)
    print_summary(results, checklist, show_news=args.list_news)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        logger.error(f"版本监控失败: {e}")
        print(f"版本监控失败：{e}")
        sys.exit(1)
