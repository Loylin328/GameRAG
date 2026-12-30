import argparse
import os
import sys
import time
import traceback

current_file = os.path.abspath(__file__)
project_root = os.path.dirname(current_file)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from base import Config, logger
from game_rag.core.document_loader import load_documents
from game_rag.core.incremental import (
    build_manifest, build_plan, build_report, format_plan_lines,
    load_json, save_json, snapshot_state,
)
from game_rag.core.vector_store import VectorStore
from game_rag.faq.mysql_client import MysqlClient
from game_rag.faq.redis_client import RedisClient
from game_rag.faq.faq_matcher import FaqMatcher


def init_faq_only():
    """只初始化 FAQ（MySQL 导入 + Redis 精确索引）。"""
    mysql = MysqlClient()
    redis = RedisClient()
    n = mysql.import_faq_csv(Config.FAQ_CSV)
    redis.set_faq_cache(mysql.fetch_all_faqs())
    FaqMatcher(mysql, redis)
    print(f"FAQ 初始化完成: {n} 条")
    mysql.close()


def ingest(data_dir: str = None, rebuild: bool = False, dry_run: bool = False):
    """离线数据处理（增量）：FAQ 入库 → 文档哈希对比 → 只重算变化子块入 Milvus。

    - 默认增量：按文档/子块内容哈希与上次状态比对，未变化文档完全跳过（不加载模型、不写库）
    - --rebuild：删除重建 Milvus 集合并全量重算
    - --dry-run：只输出变更清单，不写 MySQL/Redis/Milvus/状态文件
    """
    started = time.time()
    logger.info("========== 开始离线数据处理（增量模式） ==========")

    # 1. 文档加载 + 增量计划（纯切分，不加载模型）
    docs = load_documents(data_dir) if data_dir else load_documents()
    state = load_json(Config.INGEST_STATE_FILE, {"version": 1, "docs": {}})
    plan = build_plan(docs, state, rebuild=rebuild)

    parent_map, bad_child = {}, []
    for chunks in plan["doc_chunks"].values():
        for c in chunks:
            parent_map.setdefault(c["parent_id"], c["parent_content"])
            if not (Config.CHILD_CHUNK_MIN <= len(c["text"]) <= Config.CHILD_CHUNK_MAX):
                bad_child.append(c["id"])
    bad_parent = [p for p, t in parent_map.items()
                  if not (Config.PARENT_CHUNK_MIN <= len(t) <= Config.PARENT_CHUNK_MAX)]
    all_chunks = [c for chunks in plan["doc_chunks"].values() for c in chunks]
    logger.info(
        f"切分统计: 文档 {len(docs)} 篇, 父块 {len(parent_map)} 个, 子块 {len(all_chunks)} 个, "
        f"越界父块 {len(bad_parent)}, 越界子块 {len(bad_child)}"
    )
    if bad_parent or bad_child:
        raise RuntimeError(f"切分越界: parents={bad_parent[:3]}, children={bad_child[:3]}")

    plan_lines = format_plan_lines(plan, len(docs))
    for line in plan_lines:
        print(line)

    if dry_run:
        print("DRY-RUN：未写入 FAQ / Milvus / 状态文件。")
        report = build_report(plan, len(docs), started, rebuild, True, 0, 0, None)
        save_json(Config.INGEST_REPORT_FILE, report)
        return report

    # 2. FAQ：MySQL + Redis（数量小，直接幂等导入）
    mysql = MysqlClient()
    n_faq = mysql.import_faq_csv(Config.FAQ_CSV)
    redis = RedisClient()
    redis.set_faq_cache(mysql.fetch_all_faqs())
    FaqMatcher(mysql, redis)
    mysql.close()

    # 3. Milvus：仅当有变更（或全量重建）时才加载模型并写库
    store, embedded, deleted, count = None, 0, 0, None
    if rebuild:
        store = VectorStore()
        store.drop_collection()
        embedded = store.add_chunks(plan["upsert_chunks"])
    elif plan["upsert_chunks"] or plan["delete_chunk_ids"]:
        store = VectorStore()
        if plan["delete_chunk_ids"]:
            deleted = store.delete_ids(plan["delete_chunk_ids"])
        if plan["upsert_chunks"]:
            embedded = store.add_chunks(plan["upsert_chunks"])
    if store is not None:
        count = store.count()
    else:
        count = sum(len(chunks) for chunks in plan["doc_chunks"].values())

    # 4. 更新入库状态 / 清单 / 报告
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(Config.INGEST_STATE_FILE, snapshot_state(docs, plan, now))
    save_json(Config.MANIFEST_FILE, build_manifest(docs, plan, now))
    report = build_report(plan, len(docs), started, rebuild, False, embedded, deleted, count)
    save_json(Config.INGEST_REPORT_FILE, report)

    if not (plan["upsert_chunks"] or plan["delete_chunk_ids"]):
        print(f"增量同步完成：无文档变更，跳过全部子块重算；知识库共 {count} 个子块（{report['elapsed_sec']}s）。")
    else:
        mode = "全量重建" if rebuild else "增量更新"
        print(
            f"{mode}完成：FAQ {n_faq} 条，文档 {len(docs)} 篇（无变化 {len(plan['unchanged'])}，修改 {len(plan['changed'])}，"
            f"新增 {len(plan['new'])}，删除 {len(plan['removed'])}）；"
            f"重算子块 {embedded} 个 / 当前共 {count} 个，删除旧子块 {deleted} 个（{report['elapsed_sec']}s）。"
        )
    return report


def interactive_query():
    from game_rag.qa_system import IntegratedQASystem
    from game_rag.core.catalog import get_games

    qa = IntegratedQASystem()
    games = get_games()
    print("可用游戏:")
    for g in games:
        print(f"  - {g['game_id']} {g['name']} 版本: {g['versions']}")
    while True:
        query = input("\n请输入问题（exit 退出）: ").strip()
        if query.lower() in ("exit", "quit"):
            break
        game_id = input("游戏ID: ").strip()
        version = input("版本号（直接回车用最新版本）: ").strip() or None
        try:
            res = qa.query(query, game_id, version)
            print(f"\n[{res['match_type']}{' 拒答' if res.get('refused') else ''}] {res['answer']}")
            for s in res.get("sources", []):
                print(f"  [{s['index']}]《{s['doc_title']}》 版本 {s['version']} · {s.get('section','')} (score={s.get('score')})")
        except Exception as e:
            print("查询失败:", e)


def cmd_run():
    parser = argparse.ArgumentParser(description="GameRAG 启动入口")
    parser.add_argument("--data", action="store_true", help="离线数据处理（默认增量：只更新变化的文档/子块）")
    parser.add_argument("--faq", action="store_true", help="只初始化 FAQ")
    parser.add_argument("--rebuild", action="store_true", help="清空并重建 Milvus 集合（全量重算）")
    parser.add_argument("--dry-run", action="store_true", help="只输出变更清单，不写入 MySQL/Redis/Milvus/状态")
    parser.add_argument("--dir", default=None, help="自定义攻略目录")
    parser.add_argument("--query", action="store_true", help="命令行交互问答")
    args = parser.parse_args()
    if args.faq:
        init_faq_only()
    elif args.data:
        ingest(data_dir=args.dir, rebuild=args.rebuild, dry_run=args.dry_run)
    else:
        interactive_query()


if __name__ == "__main__":
    try:
        cmd_run()
    except Exception:
        logger.error(traceback.format_exc())
        raise
