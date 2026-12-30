"""根据官方版本更新说明自动生成/更新攻略正文（新内容新增、变化内容修改）。

用法：
    python scripts/auto_update_guides.py --game genshin                 # 自动检测官网最新版本并生成新版本攻略
    python scripts/auto_update_guides.py --game genshin --version 7.3   # 指定版本
    python scripts/auto_update_guides.py --game genshin --version 7.3 --output-dir logs/_auto_preview  # 预览到临时目录
    python scripts/auto_update_guides.py --game genshin --version 7.3 --in-place   # 原地修订当前版本
    python scripts/auto_update_guides.py --game genshin --version 7.3 --ingest     # 生成后自动增量入库

流程：
1. 调官网新闻接口找到目标版本的「版本更新说明」公告并拉取正文；
2. 以当前最新版本攻略为底稿，逐篇让大模型结合公告改写：新增相关章节、修改冲突数值/规则、保留未变化内容；
3. 强校验输出格式与切分字数区间（父块 800-1200 / 子块 200-300），不通过自动重试；
4. 写入 guides/{game}/{version}/，输出每篇的新增/修改/删除章节清单；
5. 可选调用增量入库（未变化文档跳过，只重算新版本或变更子块）。

说明：
- 只做正文级自动改写，不会自动改 FAQ / 评测集；新版本 FAQ 建议后续按同样流程补充；
- 默认生成新版本目录，旧版本保留可查；`--in-place` 会原地覆盖当前版本文件（自动备份到 logs/backup_*）。
"""

import argparse
import difflib
import html as html_lib
import json
import os
import re
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (ROOT, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from base import Config, logger  # noqa: E402
from game_rag.core.catalog import get_versions, game_name  # noqa: E402
from game_rag.core.chunking import build_chunks_from_document  # noqa: E402
from game_rag.core.document_loader import load_documents  # noqa: E402
from game_rag.core.incremental import load_json, save_json  # noqa: E402
from game_rag.core.llm_provider import get_llm  # noqa: E402
import watch_sources as ws  # noqa: E402

AUTO_REPORT_FILE = os.path.join(ROOT, "logs", "auto_update_report.json")


# --------------------------------------------------------------------------- #
# 公告获取
# --------------------------------------------------------------------------- #
def find_api_source(game_id: str):
    cfg = load_json(Config.SOURCES_FILE, {})
    sources = (((cfg.get("games") or {}).get(game_id) or {}).get("sources") or [])
    for s in sources:
        if s.get("type") == "api" and "getContentList" in (s.get("url") or ""):
            return s
    raise RuntimeError(f"{game_id} 未在 sources.json 配置 type=api 的官网新闻接口，无法自动拉取更新说明")


def fetch_notice_list(api_source: dict, timeout: int = 20):
    payload = json.loads(ws.fetch_text(api_source, timeout=timeout))
    raw = ws.get_by_path(payload, api_source.get("items_path", ""), default=None)
    if not isinstance(raw, list):
        raise RuntimeError("新闻接口返回格式异常，请检查 sources.json 的 items_path")
    id_field = api_source.get("id_field", "iInfoId")
    title_field = api_source.get("title_field", "sTitle")
    date_field = api_source.get("date_field", "dtStartTime")
    items = []
    for it in raw:
        if not isinstance(it, dict):
            continue
        items.append({
            "id": str(it.get(id_field, "")),
            "title": ws.clean_html(it.get(title_field, "")),
            "date": str(it.get(date_field, "") or ""),
        })
    return items


def pick_notice_version(items, target_version=None):
    """在公告列表中挑选目标版本的更新说明，返回 (version, notice_item)。"""
    candidates = []
    for it in items:
        title = it["title"]
        versions = re.findall(r"(\d+\.\d+)", title)
        if not versions:
            continue
        is_notice = any(k in title for k in ("更新说明", "更新公告", "更新维护预告", "版本更新"))
        if not is_notice:
            continue
        for v in versions:
            if target_version and v != target_version:
                continue
            # 优先级：更新说明 > 更新公告 > 更新维护预告
            score = 3 if "更新说明" in title else (2 if "更新公告" in title else 1)
            candidates.append((score, ws.version_key(v), v, it))
    if target_version:
        same = [c for c in candidates if c[2] == target_version]
        if not same:
            return target_version, None
        same.sort(key=lambda x: (x[0], x[3]["date"]), reverse=True)
        return target_version, same[0][3]
    if not candidates:
        return None, None
    candidates.sort(key=lambda x: (x[1], x[0], x[3]["date"]), reverse=True)
    _, _, v, it = candidates[0]
    return v, it


def fetch_notice_text(api_source: dict, info_id: str, timeout: int = 20):
    detail_source = dict(api_source)
    detail_source["url"] = api_source["url"].replace("getContentList", "getContent")
    detail_source["params"] = {
        "iAppId": (api_source.get("params") or {}).get("iAppId", 43),
        "iInfoId": info_id,
        "sLangKey": (api_source.get("params") or {}).get("sLangKey", "zh-cn"),
    }
    payload = json.loads(ws.fetch_text(detail_source, timeout=timeout))
    data = payload.get("data") or {}
    title = ws.clean_html(data.get("sTitle", ""))
    raw_html = data.get("sContent", "") or ""
    return title, html_to_text(raw_html)


def html_to_text(raw: str) -> str:
    text = re.sub(r"(?i)<br\s*/?>", "\n", raw or "")
    text = re.sub(r"(?i)</(p|div|li|h\d|tr)>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text)
    lines = []
    for line in text.splitlines():
        line = line.replace("\u3000", " ").strip()
        if not line or re.fullmatch(r"[-=_\s•·]+", line):
            continue
        lines.append(line)
    # 合并过密空行并去掉连续重复行
    out, prev = [], None
    for line in lines:
        if line == prev:
            continue
        out.append(line)
        prev = line
    return "\n".join(out).strip()


# --------------------------------------------------------------------------- #
# 提示词与校验
# --------------------------------------------------------------------------- #
PROMPT_TEMPLATE = """你是资深游戏攻略编辑，负责把上一版本攻略更新为新版本攻略。只能使用下面两份材料，禁止使用材料之外的知识或编造数值。

【目标版本】{game_name} {new_version}（上一版本文档为 {base_version}）
【官方更新说明《{notice_title}》】
{notice_text}

【上一版本攻略文档（file: {filename}）】
{base_md}

【任务要求】
1. 输出一篇完整的新版攻略 Markdown，保持原文档风格：
   - 先写一级标题（含游戏名、版本号、主题，可根据新版本内容调整副标题）；
   - 正文包含 5-7 个 `## 二级标题` 章节，章节之间可用 `---` 分隔；每个章节 2-4 段完整说明文字；
   - 本攻略主题是「{topic_hint}」，只筛选官方更新说明中与该主题相关的内容（不相关内容不要写）。
2. 更新规则（重点）：
   - **保留旧文档已有的二级标题和顺序**（标题里的旧版本号可改为新版本号），在对应章节里修改/补充内容；只有新内容在原章节实在放不下时，才新增 `##` 章节；
   - 新角色、新武器、新圣遗物、新机制、新地图/秘境/敌人/任务/系统等：与主题相关的，补充进已有章节或新增章节；
   - 与更新说明冲突的旧数值、旧规则：必须改写为新版本说法；
   - 更新说明未涉及且不冲突的旧内容：保留；
   - 严禁编造具体数值、阈值、倍率、掉落物或机制细节：官方更新说明和旧文档里没有的数字不要写（包括面板目标、充能要求等），缺少数据时只写机制和养成方向，不要用“官方说明指出”描述推测内容。
3. 篇幅：正文总字数 1500-2600 字；每段 100-220 字，语句完整可读。
4. 只输出 Markdown 正文（一级标题 + 章节），不要输出代码块围栏、不要输出解释或说明。
"""

TOPIC_HINT = {
    "build": "角色养成、配装、武器与圣遗物选择、面板目标",
    "combat": "战斗机制、元素反应、配队与输出循环、敌人与深渊/玩法环境",
    "exploration_event": "地图探索、任务、秘境、活动与系统玩法",
}


def postprocess_markdown(text: str, base_title: str, new_version: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```(?:markdown|md)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    # 去掉模型自我介绍式前言，从第一个一级标题开始
    m_h1 = re.search(r"(?m)^#\s+.+$", text)
    if m_h1 and m_h1.start() > 0:
        prefix = text[:m_h1.start()]
        if "```" in prefix or not prefix.strip().startswith("# "):
            text = text[m_h1.start():]
    # 移除原有元数据块（统一由脚本写入）
    lines = [ln for ln in text.splitlines() if not re.match(r"^\s*>\s*(game_id|version|doc_id|category|updated_at)\s*:", ln)]
    text = "\n".join(lines).strip()
    m_h1 = re.search(r"(?m)^#\s+(.+)$", text)
    if m_h1:
        title = m_h1.group(1).strip()
    else:
        title = re.sub(r"\d+\.\d+", new_version, base_title or "攻略").strip()
        text = f"# {title}\n\n{text}"
    return text, title


def split_sections(text: str):
    sections, current, buf = [], None, []
    for line in (text or "").splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            if current is not None:
                sections.append((current, "\n".join(buf).strip()))
            current, buf = m.group(1).strip(), []
        elif current is not None:
            buf.append(line)
    if current is not None:
        sections.append((current, "\n".join(buf).strip()))
    return sections


def diff_sections(base_text: str, new_text: str) -> dict:
    base = dict(split_sections(base_text))
    new_list = split_sections(new_text)
    new = dict(new_list)
    added = [h for h, _ in new_list if h not in base]
    removed = [h for h, _ in split_sections(base_text) if h not in new]
    modified, unchanged = [], 0
    for h, content in new_list:
        if h not in base:
            continue
        if base[h] == content:
            unchanged += 1
        else:
            ratio = difflib.SequenceMatcher(None, base[h], content).ratio()
            modified.append({"heading": h, "similarity": round(ratio, 3)})
    return {
        "added_sections": added,
        "removed_sections": removed,
        "modified_sections": modified,
        "unchanged_sections": unchanged,
    }


def validate_chunks(doc: dict):
    """复用正式切分逻辑，检查父块/子块字数是否越界。"""
    chunks = build_chunks_from_document(doc, Config)
    bad_parent, bad_child = [], []
    seen_parents = {}
    for c in chunks:
        seen_parents[c["parent_id"]] = c["parent_content"]
        if not (Config.CHILD_CHUNK_MIN <= len(c["text"]) <= Config.CHILD_CHUNK_MAX):
            bad_child.append({"id": c["id"], "len": len(c["text"])})
    for pid, content in seen_parents.items():
        if not (Config.PARENT_CHUNK_MIN <= len(content) <= Config.PARENT_CHUNK_MAX):
            bad_parent.append({"parent_id": pid, "len": len(content)})
    return chunks, bad_parent, bad_child


def invoke_llm(prompt: str, retries: int = 2) -> str:
    llm = get_llm()
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            return (llm.invoke(prompt).content or "").strip()
        except Exception as e:
            last_err = e
            logger.warning(f"LLM 调用失败(第{attempt}次): {e}")
            time.sleep(2)
    raise RuntimeError(f"LLM 调用失败: {last_err}")


def build_doc_file(title: str, meta: dict, body: str) -> str:
    body = re.sub(r"(?m)^---\s*$", "---", body.strip())
    header = [
        f"# {title}",
        "",
        f"> game_id: {meta['game_id']}",
        f"> version: {meta['version']}",
        f"> doc_id: {meta['doc_id']}",
        f"> category: {meta['category']}",
        f"> updated_at: {meta['updated_at']}",
    ]
    return "\n".join(header) + "\n\n" + body + "\n"


# --------------------------------------------------------------------------- #
def auto_update(game_id: str, version: str = None, output_dir: str = None,
                in_place: bool = False, notice_id: str = None,
                docs_filter: list = None, force: bool = False, ingest_after: bool = False):
    started = time.time()
    api_source = find_api_source(game_id)
    versions = get_versions(game_id)
    if not versions:
        raise RuntimeError(f"知识库中没有 {game_id} 的历史版本，无法自动更新")
    latest = versions[-1]

    items = fetch_notice_list(api_source)
    target_version, notice = pick_notice_version(items, version)
    if notice_id:
        notice = next((it for it in items if it["id"] == str(notice_id)), None)
        if not notice:
            raise RuntimeError(f"公告列表中未找到 iInfoId={notice_id}")
        if not version:
            m = re.search(r"(\d+\.\d+)", notice["title"])
            target_version = m.group(1) if m else None
    if not notice:
        raise RuntimeError(f"未在官网新闻列表中找到 {target_version or '最新'} 版本的更新说明公告")
    if not target_version:
        raise RuntimeError("无法确定目标版本，请用 --version 指定")

    if in_place:
        if target_version != latest:
            raise RuntimeError(f"--in-place 只能修订当前最新版本 {latest}，当前目标版本为 {target_version}")
        base_version = latest
    else:
        if target_version == latest:
            raise RuntimeError(f"目标版本 {target_version} 与当前最新版本相同；如需原地修订请加 --in-place")
        base_version = latest

    notice_title, notice_text = fetch_notice_text(api_source, notice["id"])
    notice_text = notice_text[:14000]
    print(f"官方公告：{notice_title}（iInfoId={notice['id']}，正文 {len(notice_text)} 字）")
    print(f"底稿版本：{game_id} {base_version} → 目标版本：{target_version}（{'原地修订' if in_place else '新建版本目录'}）")

    base_docs = [d for d in load_documents() if d["game_id"] == game_id and d["version"] == base_version]
    if docs_filter:
        base_docs = [d for d in base_docs if any(f in d["source_file"] for f in docs_filter)]
    if not base_docs:
        raise RuntimeError("没有找到可更新的底稿文档")

    out_root = output_dir or Config.GUIDES_DIR
    if output_dir:
        out_root = os.path.abspath(output_dir)
    out_dir = os.path.join(out_root, game_id, target_version)

    targets = []
    for d in base_docs:
        filename = os.path.basename(d["source_file"])
        out_path = os.path.join(out_dir, filename)
        if os.path.exists(out_path) and not force:
            raise RuntimeError(f"目标文件已存在：{out_path}（确认覆盖请加 --force）")
        targets.append((d, filename, out_path))

    # 原地修订前先备份
    backup_dir = None
    if in_place:
        backup_dir = os.path.join(ROOT, "logs", f"backup_{game_id}_{base_version}_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(backup_dir, exist_ok=True)
        for d, filename, out_path in targets:
            if os.path.exists(out_path):
                shutil.copy2(out_path, os.path.join(backup_dir, filename))
        print(f"已备份原文件到：{backup_dir}")

    today = time.strftime("%Y-%m-%d")
    report = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "game_id": game_id,
        "base_version": base_version,
        "target_version": target_version,
        "in_place": in_place,
        "notice": {"id": notice["id"], "title": notice_title, "date": notice.get("date", "")},
        "output_dir": out_dir,
        "docs": [],
    }

    os.makedirs(out_dir, exist_ok=True)
    for d, filename, out_path in targets:
        base_md = open(os.path.join(Config.GUIDES_DIR, d["source_file"]), encoding="utf-8").read()
        stem = os.path.splitext(filename)[0]
        new_doc_id = d["doc_id"] if in_place else d["doc_id"].replace(f"_{base_version}_", f"_{target_version}_")
        if not in_place and new_doc_id == d["doc_id"]:
            new_doc_id = f"{game_id}_{target_version}_{stem}"
        meta = {
            "game_id": game_id,
            "version": target_version,
            "doc_id": new_doc_id,
            "category": d.get("category", "综合"),
            "updated_at": today,
        }
        topic_hint = TOPIC_HINT.get(stem, f"{d.get('category', '游戏')}相关内容")
        prompt = PROMPT_TEMPLATE.format(
            game_name=game_name(game_id), new_version=target_version, base_version=base_version,
            notice_title=notice_title, notice_text=notice_text, filename=d["source_file"],
            base_md=base_md, topic_hint=topic_hint,
        )

        final_md, title, chunks, diff, attempts = None, None, None, None, 0
        feedback = ""
        for attempt in range(1, 3):
            attempts = attempt
            gen = invoke_llm(prompt + feedback)
            md_text, gen_title = postprocess_markdown(gen, d["title"], target_version)
            body = md_text
            lines = body.splitlines()
            if lines and lines[0].startswith("# "):
                body = "\n".join(lines[1:]).strip()
            doc_like = {
                "game_id": meta["game_id"], "version": meta["version"], "doc_id": meta["doc_id"],
                "title": gen_title, "category": meta["category"], "updated_at": meta["updated_at"],
                "source_file": f"{game_id}/{target_version}/{filename}", "text": body,
            }
            chunks, bad_parent, bad_child = validate_chunks(doc_like)
            if not bad_parent and not bad_child:
                final_md, title = build_doc_file(gen_title, meta, body), gen_title
                diff = diff_sections(d["text"], body)
                break
            feedback = (
                "\n\n【上次输出未通过切分校验，请重写并修正】\n"
                f"父块越界：{bad_parent[:2]}（要求 {Config.PARENT_CHUNK_MIN}-{Config.PARENT_CHUNK_MAX} 字）\n"
                f"子块越界：{bad_child[:2]}（要求 {Config.CHILD_CHUNK_MIN}-{Config.CHILD_CHUNK_MAX} 字）\n"
                "请保持章节内段落完整、每段 100-220 字，避免过短残句或超长段落；只输出 Markdown。"
            )
            logger.warning(f"{filename} 第 {attempt} 次生成切分越界，重试")

        if final_md is None:
            raise RuntimeError(f"{filename} 连续生成仍无法满足切分字数约束（父/子块越界）")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(final_md)
        parent_count = len({c["parent_id"] for c in chunks})
        item = {
            "file": os.path.relpath(out_path, ROOT).replace("\\", "/"),
            "doc_id": meta["doc_id"],
            "title": title,
            "chars": len(final_md),
            "parent_count": parent_count,
            "chunk_count": len(chunks),
            "attempts": attempts,
            "diff": diff,
        }
        report["docs"].append(item)
        after_heading = diff["added_sections"]
        modified_heading = [m["heading"] for m in diff["modified_sections"]]
        print(f"\n[已生成] {item['file']}（{item['chars']} 字，{parent_count} 父块 / {len(chunks)} 子块，尝试 {attempts} 次）")
        print(f"  标题：{title}")
        print(f"  新增章节 {len(after_heading)}：" + ("；".join(after_heading) if after_heading else "无"))
        print(f"  修改章节 {len(modified_heading)}：" + ("；".join(modified_heading) if modified_heading else "无"))
        print(f"  保留章节 {diff['unchanged_sections']}，删除章节 {len(diff['removed_sections'])}")
        if backup_dir:
            item["backup_dir"] = os.path.relpath(backup_dir, ROOT).replace("\\", "/")

    report["elapsed_sec"] = round(time.time() - started, 2)
    save_json(AUTO_REPORT_FILE, report)
    print(f"\n自动更新完成：共 {len(report['docs'])} 篇，耗时 {report['elapsed_sec']}s；报告：{AUTO_REPORT_FILE}")

    if ingest_after:
        if output_dir:
            print("提示：--output-dir 为预览目录，未执行入库。")
        else:
            from main import ingest
            print("\n开始增量入库（仅新增/变化文档会重算子块）...")
            ingest()
    else:
        print("\n下一步：先预览变更，再增量入库：")
        print("  python main.py --data --dry-run")
        print("  python main.py --data")
    return report


def main():
    parser = argparse.ArgumentParser(description="根据官方版本更新说明自动新增/修改攻略正文")
    parser.add_argument("--game", default="genshin", help="game_id，默认 genshin")
    parser.add_argument("--version", default=None, help="目标版本号；不传则自动取官网公告中的最新版本")
    parser.add_argument("--notice-id", default=None, help="指定公告 iInfoId（默认按版本查找「版本更新说明」）")
    parser.add_argument("--output-dir", default=None, help="输出根目录（默认直接写入 guides/），可用于预览")
    parser.add_argument("--in-place", action="store_true", help="原地修订当前最新版本（会先备份原文件）")
    parser.add_argument("--docs", default=None, help="仅更新指定文件，逗号分隔（如 build_guide.md,combat_guide.md）")
    parser.add_argument("--force", action="store_true", help="允许覆盖已存在的目标文件")
    parser.add_argument("--ingest", action="store_true", help="生成完成后自动执行增量入库")
    args = parser.parse_args()

    filters = [x.strip() for x in args.docs.split(",") if x.strip()] if args.docs else None
    auto_update(
        game_id=args.game, version=args.version, output_dir=args.output_dir,
        in_place=args.in_place, notice_id=args.notice_id, docs_filter=filters,
        force=args.force, ingest_after=args.ingest,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"自动更新攻略失败: {e}")
        print(f"自动更新失败：{e}")
        sys.exit(1)
