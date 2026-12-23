"""把评测集中的 RAG 问题改写成玩家口语化提问（保留 gold 标注不变）。

用法：
    python scripts/paraphrase_eval.py            # 生成/续跑口语化改写
    python scripts/paraphrase_eval.py --force    # 基于 original_query 全部重写

说明：
- 每条保留 `original_query`（书面化原问题），`query` 为口语化改写；
- 改写结果按 id 缓存到 eval/paraphrase_cache.jsonl，可断点续跑；
- 仅处理 subset == "rag" 的条目，FAQ / 不可回答条目保持不变。
"""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from base import Config, logger  # noqa: E402
from game_rag.core.llm_provider import get_llm  # noqa: E402

CACHE_FILE = os.path.join(ROOT, "eval", "paraphrase_cache.jsonl")

PROMPT_TEMPLATE = """把下面的游戏攻略问题改写成真实玩家在论坛/客服里的口语提问：
1. 保留角色名、怪物名、地名等专有名词（可用常见简称），但把属性、技能、材料、装备等术语换成玩家口语、黑话或同义说法（如元素战技→E技能/小技能，元素爆发→大招/Q，圣遗物→装备，遗器→装备，暴击伤害→爆伤，效果命中→命中，击破特攻→击破，光锥→武器，星魂→命座，充能效率→充能，周本→周常本）；
2. 不要照抄原句句式和原文里的书面搭配，可以加“啊/呀/呢/请问/大佬”等口语词，语气自然；
3. 意思和想要的信息保持不变，不新增数字和条件，不要产生歧义；
4. 只输出改写后的问句一行，不要解释、不要加引号。
游戏：{game_id} 版本：{version}
原问题：{q}"""


def clean(text: str) -> str:
    line = (text or "").strip().split("\n")[0].strip()
    line = line.strip("\"'“”‘’ ")
    line = re.sub(r"^(改写后的问题|改写后|问题|回答)[:：]\s*", "", line)
    return line.strip()


def load_cache():
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    cache[row["id"]] = row
                except Exception:
                    continue
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    eval_path = Config.EVAL_FILE
    with open(eval_path, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    cache = {} if args.force else load_cache()
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    if args.force and os.path.exists(CACHE_FILE):
        os.remove(CACHE_FILE)

    pending = []
    for it in items:
        if it.get("subset") != "rag":
            continue
        if it["id"] in cache and cache[it["id"]].get("paraphrase"):
            continue
        src = it.get("original_query") or it["query"]
        pending.append((it, src))

    if pending:
        llm = get_llm()

        def work(pair):
            it, src = pair
            prompt = PROMPT_TEMPLATE.format(game_id=it["game_id"], version=it["version"], q=src)
            try:
                text = clean(llm.invoke(prompt).content)
            except Exception as e:
                logger.error(f"改写失败 {it['id']}: {e}")
                return None
            if not text or len(text) < 4:
                return None
            return {"id": it["id"], "original_query": src, "paraphrase": text}

        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(work, pending):
                done += 1
                if row:
                    cache[row["id"]] = row
                    with open(CACHE_FILE, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if done % 10 == 0 or done == len(pending):
                    print(f"[paraphrase] {done}/{len(pending)}")

    # 合并回评测集
    updated = 0
    for it in items:
        if it.get("subset") != "rag":
            continue
        row = cache.get(it["id"])
        if row and row.get("paraphrase"):
            it.setdefault("original_query", it["query"])
            it["query"] = row["paraphrase"]
            updated += 1
    with open(eval_path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"评测集已更新口语化问题: {updated} 条 RAG 条目 -> {eval_path}")


if __name__ == "__main__":
    main()
