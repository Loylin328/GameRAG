import argparse
import os
import sys
import traceback

current_file = os.path.abspath(__file__)
project_root = os.path.dirname(current_file)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from base import Config, logger
from game_rag.core.document_loader import load_documents, process_documents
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


def ingest(data_dir: str = None, rebuild: bool = False):
    """离线数据处理：FAQ 入库 → 攻略文档切分 → BGE-M3 向量化入 Milvus。"""
    logger.info("========== 开始离线数据处理 ==========")
    # 1. FAQ：MySQL + Redis
    mysql = MysqlClient()
    n_faq = mysql.import_faq_csv(Config.FAQ_CSV)
    redis = RedisClient()
    redis.set_faq_cache(mysql.fetch_all_faqs())
    FaqMatcher(mysql, redis)
    mysql.close()

    # 2. 攻略文档加载与分层切分
    docs = load_documents(data_dir) if data_dir else load_documents()
    chunks = process_documents(docs)
    parent_map = {}
    for c in chunks:
        parent_map.setdefault(c["parent_id"], c["parent_content"])
    bad_parent = [p for p, t in parent_map.items() if not (Config.PARENT_CHUNK_MIN <= len(t) <= Config.PARENT_CHUNK_MAX)]
    bad_child = [c["id"] for c in chunks if not (Config.CHILD_CHUNK_MIN <= len(c["text"]) <= Config.CHILD_CHUNK_MAX)]
    logger.info(
        f"切分统计: 文档 {len(docs)} 篇, 父块 {len(parent_map)} 个, 子块 {len(chunks)} 个, "
        f"越界父块 {len(bad_parent)}, 越界子块 {len(bad_child)}"
    )
    if bad_parent or bad_child:
        raise RuntimeError(f"切分越界: parents={bad_parent[:3]}, children={bad_child[:3]}")

    # 3. Milvus 入库
    store = VectorStore()
    if rebuild:
        store.drop_collection()
    added = store.add_chunks(chunks)
    print(
        f"数据处理完成: FAQ {n_faq} 条, 文档 {len(docs)} 篇, 父块 {len(parent_map)} 个, "
        f"子块 {added} 个, Milvus 集合 {Config.MILVUS_COLLECTION} 当前约 {store.count()} 条"
    )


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
    parser.add_argument("--data", action="store_true", help="离线数据处理（FAQ + 攻略入库）")
    parser.add_argument("--faq", action="store_true", help="只初始化 FAQ")
    parser.add_argument("--rebuild", action="store_true", help="清空并重建 Milvus 集合")
    parser.add_argument("--dir", default=None, help="自定义攻略目录")
    parser.add_argument("--query", action="store_true", help="命令行交互问答")
    args = parser.parse_args()
    if args.faq:
        init_faq_only()
    elif args.data:
        ingest(data_dir=args.dir, rebuild=args.rebuild)
    else:
        interactive_query()


if __name__ == "__main__":
    try:
        cmd_run()
    except Exception:
        logger.error(traceback.format_exc())
        raise
