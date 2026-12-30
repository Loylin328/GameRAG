"""离线评测脚本：FAQ 直达率、检索排序（NDCG@5 vs 版本过滤+BM25 基线）、引用支持率与拒答率。

用法：
    python eval/run_eval.py                 # 运行全部阶段并生成报告
    python eval/run_eval.py --stage faq     # 仅 FAQ 直达率
    python eval/run_eval.py --stage retrieval
    python eval/run_eval.py --stage answer
    python eval/run_eval.py --stage report  # 仅根据已有结果汇总
    python eval/run_eval.py --limit 10      # 调试：每个子集最多 N 条
    python eval/run_eval.py --no-resume     # 忽略已有结果重跑

中间结果逐条落盘到 eval/results_*.jsonl，中断后默认续跑。
"""

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from base import Config, logger  # noqa: E402

EVAL_DIR = os.path.join(ROOT, "eval")
RESULT_FILES = {
    "faq": os.path.join(EVAL_DIR, "results_faq.jsonl"),
    "retrieval": os.path.join(EVAL_DIR, "results_retrieval.jsonl"),
    "answer": os.path.join(EVAL_DIR, "results_answer.jsonl"),
}
MODES = ["bm25", "full", "bm25_no_version"]


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def load_eval_set():
    items = []
    with open(Config.EVAL_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_jsonl(path):
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                rows[row["id"]] = row
            except Exception:
                continue
    return rows


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def ndcg_at_k(ranked_docs, gold_docs, k=5):
    gold = set(gold_docs or [])
    if not gold:
        return None
    dcg = 0.0
    for i, doc in enumerate(ranked_docs[:k]):
        if doc in gold:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def _norm_text(s):
    return re.sub(r"[\s，。；：、,.;:!?！？「」『』《》()（）\"'“”‘’]", "", s or "")


def _bigrams(s):
    s = _norm_text(s)
    return {s[i:i + 2] for i in range(max(0, len(s) - 1))}


def build_gold_children(items):
    """由人工标注的 gold_evidence 定位到包含该证据句的子块（gold child id）。"""
    from game_rag.core.document_loader import load_documents, process_documents

    chunks = process_documents(load_documents())
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c)

    gold_map, unresolved = {}, []
    for it in items:
        if it.get("subset") != "rag":
            continue
        gold_docs = it.get("gold_doc_ids") or []
        evidences = it.get("gold_evidence") or []
        matched = []
        for doc_id in gold_docs:
            for c in by_doc.get(doc_id, []):
                text = _norm_text(c["text"])
                if any(e and _norm_text(e) and (_norm_text(e) in text or text in _norm_text(e)) for e in evidences):
                    matched.append(c)
        if not matched and evidences:
            # 回退：在 gold 文档中找与证据句字符二元组重合度最高的子块
            ev_grams = set()
            for e in evidences:
                ev_grams |= _bigrams(e)
            best, best_score = None, 0
            for doc_id in gold_docs:
                for c in by_doc.get(doc_id, []):
                    score = len(ev_grams & _bigrams(c["text"]))
                    if score > best_score:
                        best, best_score = c, score
            if best is not None and best_score >= 3:
                matched = [best]
        if matched:
            gold_map[it["id"]] = [c["id"] for c in matched]
        else:
            gold_map[it["id"]] = []
            unresolved.append(it["id"])
    return gold_map, unresolved


def rank_metrics(hits, item, gold_child_ids, k=5):
    """子块级检索指标：NDCG@5 / Recall@5 / Hit@5 / MRR@5，以及检索结果的版本错误率。"""
    gold_set = set(gold_child_ids or [])
    top = hits[:k]
    ranked_ids = [h.get("id") for h in top]

    recall = len(set(ranked_ids) & gold_set) / len(gold_set) if gold_set else None
    hit = 1.0 if (set(ranked_ids) & gold_set) else 0.0
    mrr = 0.0
    for i, cid in enumerate(ranked_ids):
        if cid in gold_set:
            mrr = 1.0 / (i + 1)
            break

    version_errors, checked = 0, 0
    if item.get("version") not in (None, "all"):
        for h in top:
            checked += 1
            if h.get("version") != item["version"]:
                version_errors += 1
    ver_err = (version_errors / checked) if checked else 0.0

    return {
        "ranked_ids": ranked_ids,
        "ndcg5": ndcg_at_k(ranked_ids, gold_set, k),
        "recall5": recall,
        "hit5": hit,
        "mrr5": mrr,
        "version_error_rate": round(ver_err, 4),
        "n_returned": len(top),
    }


def mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def pct(x, digits=1):
    return f"{x * 100:.{digits}f}%"


# --------------------------------------------------------------------------- #
# 阶段 1：FAQ 两级匹配
# --------------------------------------------------------------------------- #
def stage_faq(items, resume=True, limit=None):
    from game_rag.faq.faq_matcher import FaqMatcher
    from game_rag.faq.mysql_client import MysqlClient
    from game_rag.faq.redis_client import RedisClient

    path = RESULT_FILES["faq"]
    done = load_jsonl(path) if resume else {}
    if not resume and os.path.exists(path):
        os.remove(path)

    mysql = MysqlClient()
    redis = RedisClient()
    matcher = FaqMatcher(mysql, redis)

    subsets = ["faq", "rag", "unanswerable"]
    counts = Counter()
    for item in items:
        if item["id"] in done:
            continue
        sub = item["subset"]
        if limit is not None and counts[sub] >= limit:
            continue
        t0 = time.time()
        hit = matcher.match(item["query"], item["game_id"], item["version"])
        elapsed = round(time.time() - t0, 4)
        row = {
            "id": item["id"],
            "subset": sub,
            "game_id": item["game_id"],
            "version": item["version"],
            "query": item["query"],
            "expected_faq": bool(item.get("expected_faq")),
            "matched": bool(hit),
            "match_type": hit["match_type"] if hit else None,
            "confidence": hit["confidence"] if hit else None,
            "matched_question": hit["faq"]["question"] if hit else None,
            "matched_version": hit["faq"]["version"] if hit else None,
            "elapsed": elapsed,
        }
        append_jsonl(path, row)
        done[item["id"]] = row
        counts[sub] += 1

    mysql.close()
    rows = list(done.values())
    faq_rows = [r for r in rows if r["subset"] == "faq"]
    other_rows = [r for r in rows if r["subset"] != "faq"]
    direct_rows = [r for r in rows if r["matched"]]

    summary = {
        "total_queries": len(rows),
        "direct_answered": len(direct_rows),
        "direct_answer_rate": round(len(direct_rows) / len(rows), 4) if rows else 0.0,
        "faq_subset_total": len(faq_rows),
        "faq_subset_hits": sum(1 for r in faq_rows if r["matched"]),
        "faq_subset_hit_rate": round(sum(1 for r in faq_rows if r["matched"]) / len(faq_rows), 4) if faq_rows else 0.0,
        "faq_exact": sum(1 for r in rows if r["match_type"] == "faq_exact"),
        "faq_bm25": sum(1 for r in rows if r["match_type"] == "faq_bm25"),
        "non_faq_total": len(other_rows),
        "non_faq_false_hits": sum(1 for r in other_rows if r["matched"]),
        "non_faq_false_hit_rate": round(sum(1 for r in other_rows if r["matched"]) / len(other_rows), 4) if other_rows else 0.0,
        "avg_faq_latency": round(mean([r["elapsed"] for r in direct_rows]), 4),
    }
    print("[FAQ]", json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


# --------------------------------------------------------------------------- #
# 阶段 2：检索排序对比
# --------------------------------------------------------------------------- #
def stage_retrieval(items, resume=True, limit=None):
    """子块级检索排序评测：基线（版本过滤 + BM25） vs 混合检索（BGE-M3 + BM25 → RRF → Reranker） vs 无版本过滤消融。"""
    from game_rag.core.bm25_index import BodyBM25Index
    from game_rag.core.retriever import HybridRetriever
    from game_rag.core.vector_store import VectorStore

    path = RESULT_FILES["retrieval"]
    if not resume:
        if os.path.exists(path):
            os.remove(path)
        done = {}
    else:
        # 旧版（父块级）结果结构与当前版本不兼容时自动重跑
        loaded = load_jsonl(path)
        done = {k: v for k, v in loaded.items() if "gold_child_ids" in v}

    rag_items = [it for it in items if it["subset"] == "rag"]
    gold_map, unresolved = build_gold_children(rag_items)
    if unresolved:
        print(f"[retrieval] 未定位到 gold 子块的条目: {unresolved}")
    if limit:
        rag_items = rag_items[:limit]

    pending = [it for it in rag_items if it["id"] not in done]
    if pending:
        vs = VectorStore()
        bm25 = BodyBM25Index()
        bm25.build(vs.query_all())
        retriever = HybridRetriever(vs, bm25)
        for idx, item in enumerate(pending, start=1):
            gold_children = gold_map.get(item["id"], [])
            row = {
                "id": item["id"],
                "query": item["query"],
                "original_query": item.get("original_query"),
                "game_id": item["game_id"],
                "version": item["version"],
                "gold_doc_ids": item.get("gold_doc_ids") or [],
                "gold_child_ids": gold_children,
                "modes": {},
            }
            for mode in MODES:
                t0 = time.time()
                try:
                    hits = retriever.retrieve_children(
                        item["query"], item["game_id"], item["version"], mode=mode, top_k=5
                    )
                    elapsed = round(time.time() - t0, 4)
                    metrics = rank_metrics(hits, item, gold_children, k=5)
                    metrics["elapsed"] = elapsed
                    metrics["results"] = [
                        {
                            "id": h.get("id"),
                            "doc_id": h.get("doc_id"),
                            "version": h.get("version"),
                            "section": h.get("section"),
                            "rerank_score": h.get("rerank_score"),
                            "bm25_score": h.get("bm25_score"),
                            "dense_score": h.get("dense_score"),
                        }
                        for h in hits[:5]
                    ]
                    row["modes"][mode] = metrics
                except Exception as e:
                    logger.error(f"检索评测失败 id={item['id']} mode={mode}: {e}")
                    row["modes"][mode] = {"error": str(e)}
            append_jsonl(path, row)
            done[item["id"]] = row
            if idx % 10 == 0 or idx == len(pending):
                print(f"[retrieval] {idx}/{len(pending)} done")

    rows = list(done.values())
    summary = {}
    for mode in MODES:
        ok = [r["modes"][mode] for r in rows if mode in r["modes"] and "error" not in r["modes"][mode]]
        summary[mode] = {
            "n": len(ok),
            "ndcg@5": round(mean([m["ndcg5"] for m in ok]), 4),
            "recall@5": round(mean([m["recall5"] for m in ok]), 4),
            "hit@5": round(mean([m["hit5"] for m in ok]), 4),
            "mrr@5": round(mean([m["mrr5"] for m in ok]), 4),
            "version_error_rate": round(mean([m["version_error_rate"] for m in ok]), 4),
            "avg_latency": round(mean([m["elapsed"] for m in ok]), 4),
        }
    summary["ndcg@5_gain_vs_bm25_pp"] = round(
        (summary["full"]["ndcg@5"] - summary["bm25"]["ndcg@5"]) * 100, 2
    )
    print("[retrieval]", json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


# --------------------------------------------------------------------------- #
# 阶段 3：端到端回答（RAG + 不可回答拒答）
# --------------------------------------------------------------------------- #
def stage_answer(items, resume=True, limit=None):
    from game_rag.core.bm25_index import BodyBM25Index
    from game_rag.core.rag_system import RAGSystem
    from game_rag.core.vector_store import VectorStore

    path = RESULT_FILES["answer"]
    done = load_jsonl(path) if resume else {}
    if not resume and os.path.exists(path):
        os.remove(path)

    targets = [it for it in items if it["subset"] in ("rag", "unanswerable")]
    if limit:
        rag = [it for it in targets if it["subset"] == "rag"][:limit]
        unans = [it for it in targets if it["subset"] == "unanswerable"][:max(1, limit // 2)]
        targets = rag + unans

    pending = [it for it in targets if it["id"] not in done]
    if pending:
        vs = VectorStore()
        rag_system = RAGSystem(vs)
        for idx, item in enumerate(pending, start=1):
            t0 = time.time()
            try:
                res = rag_system.generate_answer(item["query"], item["game_id"], item["version"])
                verification = res.get("verification") or {}
                sources = res.get("sources") or []
                row = {
                    "id": item["id"],
                    "subset": item["subset"],
                    "query": item["query"],
                    "game_id": item["game_id"],
                    "version": item["version"],
                    "gold_doc_ids": item.get("gold_doc_ids") or [],
                    "refused": bool(res.get("refused")),
                    "refusal_reason": res.get("refusal_reason"),
                    "answer": res.get("answer"),
                    "verification_passed": bool(verification.get("passed")),
                    "support_ratio": verification.get("support_ratio"),
                    "total_claims": verification.get("total_claims"),
                    "supported_claims": verification.get("supported_claims"),
                    "avg_semantic": verification.get("avg_semantic"),
                    "claims": verification.get("claims"),
                    "top_rerank_score": res.get("top_rerank_score"),
                    "sources": [
                        {"doc_id": s.get("doc_id"), "version": s.get("version"), "section": s.get("section"),
                         "score": s.get("score")}
                        for s in sources
                    ],
                    "source_version_errors": sum(
                        1 for s in sources if s.get("version") != item["version"]
                    ),
                    "timings": res.get("timings"),
                    "elapsed": round(time.time() - t0, 3),
                }
            except Exception as e:
                logger.error(f"回答评测失败 id={item['id']}: {e}")
                row = {
                    "id": item["id"], "subset": item["subset"], "query": item["query"],
                    "game_id": item["game_id"], "version": item["version"],
                    "error": str(e), "elapsed": round(time.time() - t0, 3),
                }
            append_jsonl(path, row)
            done[item["id"]] = row
            status = "ERR" if row.get("error") else ("REFUSE" if row.get("refused") else "OK")
            print(f"[answer] {idx}/{len(pending)} {item['id']} {status} {row.get('elapsed')}s")

    rows = list(done.values())
    rag_rows = [r for r in rows if r["subset"] == "rag" and "error" not in r]
    unans_rows = [r for r in rows if r["subset"] == "unanswerable" and "error" not in r]

    returned = [r for r in rag_rows if not r["refused"]]
    refusals = Counter()
    for r in rag_rows:
        if r["refused"]:
            reason = r.get("refusal_reason") or "未知"
            if reason.startswith("引用核验未通过"):
                refusals["引用核验未通过"] += 1
            elif reason.startswith("证据相关性不足"):
                refusals["重排分数过低"] += 1
            elif reason.startswith("模型判断"):
                refusals["模型判断证据不足"] += 1
            elif reason.startswith("未检索到"):
                refusals["未检索到相关攻略"] += 1
            else:
                refusals[reason[:30]] += 1

    returned_support_rate = round(
        sum(1 for r in returned if r.get("verification_passed")) / len(returned), 4
    ) if returned else 0.0
    generated_attempts = [r for r in rag_rows if r.get("verification_passed") or r["refused"]]
    verify_attempted = [
        r for r in rag_rows
        if r.get("verification_passed") or (r.get("refusal_reason") or "").startswith("引用核验未通过")
    ]

    summary = {
        "rag_total": len(rag_rows),
        "rag_answered": len(returned),
        "rag_answered_rate": round(len(returned) / len(rag_rows), 4) if rag_rows else 0.0,
        "rag_refused": len(rag_rows) - len(returned),
        "rag_refusal_rate": round(1 - len(returned) / len(rag_rows), 4) if rag_rows else 0.0,
        "refusal_breakdown": dict(refusals),
        "returned_citation_support_rate": returned_support_rate,
        "returned_source_version_error_rate": round(
            sum(r.get("source_version_errors", 0) for r in returned)
            / max(1, sum(len(r.get("sources") or []) for r in returned)), 4
        ),
        "verifier_attempted": len(verify_attempted),
        "verifier_passed_after_gate": round(
            sum(1 for r in verify_attempted if r.get("verification_passed")) / len(verify_attempted), 4
        ) if verify_attempted else 0.0,
        "avg_claim_support_ratio_answered": round(
            mean([r.get("support_ratio") for r in returned]), 4
        ),
        "avg_semantic_answered": round(mean([r.get("avg_semantic") for r in returned]), 4),
        "unanswerable_total": len(unans_rows),
        "unanswerable_refused": sum(1 for r in unans_rows if r["refused"]),
        "unanswerable_refusal_rate": round(
            sum(1 for r in unans_rows if r["refused"]) / len(unans_rows), 4
        ) if unans_rows else 0.0,
        "avg_answer_latency": round(mean([r.get("elapsed") for r in rag_rows]), 2),
        "p95_answer_latency": round(
            sorted([r.get("elapsed", 0) for r in rag_rows])[int(0.95 * (len(rag_rows) - 1))], 2
        ) if rag_rows else 0.0,
    }
    print("[answer]", json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


# --------------------------------------------------------------------------- #
# 阶段 4：生成报告
# --------------------------------------------------------------------------- #
def stage_report(items):
    faq_rows = list(load_jsonl(RESULT_FILES["faq"]).values())
    ret_rows = list(load_jsonl(RESULT_FILES["retrieval"]).values())
    ans_rows = list(load_jsonl(RESULT_FILES["answer"]).values())

    report = {"eval_set_size": len(items), "config": {
        "dense_top_k": Config.DENSE_TOP_K, "bm25_top_k": Config.BM25_TOP_K, "rrf_k": Config.RRF_K,
        "rerank_pool": Config.RERANK_POOL, "candidate_m": Config.CANDIDATE_M,
        "semantic_threshold": Config.VERIFY_SEMANTIC_THRESHOLD,
        "key_info_threshold": Config.VERIFY_KEY_INFO_THRESHOLD,
        "min_supported_ratio": Config.VERIFY_MIN_SUPPORTED_RATIO,
        "min_rerank_score": Config.VERIFY_MIN_RERANK_SCORE,
        "faq_bm25_threshold": Config.FAQ_BM25_THRESHOLD,
        "faq_min_token_overlap": Config.FAQ_MIN_TOKEN_OVERLAP,
        "device": Config.DEVICE,
    }}

    # FAQ 汇总
    if faq_rows:
        faq_subset = [r for r in faq_rows if r["subset"] == "faq"]
        other = [r for r in faq_rows if r["subset"] != "faq"]
        direct = [r for r in faq_rows if r["matched"]]
        report["faq"] = {
            "total": len(faq_rows),
            "direct_answered": len(direct),
            "direct_answer_rate": round(len(direct) / len(faq_rows), 4),
            "exact": sum(1 for r in faq_rows if r["match_type"] == "faq_exact"),
            "bm25": sum(1 for r in faq_rows if r["match_type"] == "faq_bm25"),
            "faq_subset_total": len(faq_subset),
            "faq_subset_hit_rate": round(sum(1 for r in faq_subset if r["matched"]) / max(1, len(faq_subset)), 4),
            "non_faq_false_hit_rate": round(sum(1 for r in other if r["matched"]) / max(1, len(other)), 4),
        }

    # 检索汇总
    ret_rows = [r for r in ret_rows if "gold_child_ids" in r]
    if ret_rows:
        modes = {}
        for mode in MODES:
            ok = [r["modes"][mode] for r in ret_rows if mode in r["modes"] and "error" not in r["modes"][mode]]
            if not ok:
                continue
            modes[mode] = {
                "n": len(ok),
                "ndcg@5": round(mean([m["ndcg5"] for m in ok]), 4),
                "recall@5": round(mean([m["recall5"] for m in ok]), 4),
                "hit@5": round(mean([m["hit5"] for m in ok]), 4),
                "mrr@5": round(mean([m["mrr5"] for m in ok]), 4),
                "version_error_rate": round(mean([m["version_error_rate"] for m in ok]), 4),
                "avg_latency": round(mean([m["elapsed"] for m in ok]), 4),
            }
        if "bm25" in modes and "full" in modes:
            modes["full"]["ndcg@5_gain_vs_baseline_pp"] = round(
                (modes["full"]["ndcg@5"] - modes["bm25"]["ndcg@5"]) * 100, 2
            )
            modes["full"]["recall@5_gain_vs_baseline_pp"] = round(
                (modes["full"]["recall@5"] - modes["bm25"]["recall@5"]) * 100, 2
            )
        report["retrieval"] = modes

    # 回答汇总
    if ans_rows:
        rag_rows = [r for r in ans_rows if r["subset"] == "rag" and "error" not in r]
        unans_rows = [r for r in ans_rows if r["subset"] == "unanswerable" and "error" not in r]
        returned = [r for r in rag_rows if not r["refused"]]
        refusals = Counter()
        for r in rag_rows:
            if r["refused"]:
                reason = r.get("refusal_reason") or "未知"
                if reason.startswith("引用核验未通过"):
                    refusals["引用核验未通过"] += 1
                elif reason.startswith("证据相关性不足"):
                    refusals["重排分数过低"] += 1
                elif reason.startswith("模型判断"):
                    refusals["模型判断证据不足"] += 1
                elif reason.startswith("未检索到"):
                    refusals["未检索到相关攻略"] += 1
                else:
                    refusals[reason[:30]] += 1
        verify_attempted = [
            r for r in rag_rows
            if r.get("verification_passed") or (r.get("refusal_reason") or "").startswith("引用核验未通过")
        ]
        # 标注一致性指标：
        # 1) 回答与人工标注证据句一致（归一化后 gold_evidence 是否出现在回答中）
        # 2) 引用来源命中人工标注 gold_doc_ids
        # 3) 可回答/不可回答判定与人工标注一致率
        items_by_id = {it["id"]: it for it in items}

        def _norm(s):
            return re.sub(r"[\s，。；：、,.;:!?！？「」『』《》()（）\"\'“”‘’]", "", s or "")

        evidence_hit, source_doc_hit = [], []
        for r in returned:
            it = items_by_id.get(r["id"]) or {}
            ev = it.get("gold_evidence") or []
            if ev:
                ans_norm = _norm(r.get("answer") or "")
                evidence_hit.append(1.0 if any(_norm(e) and _norm(e) in ans_norm for e in ev) else 0.0)
            gold_docs = set(it.get("gold_doc_ids") or [])
            src_docs = {s.get("doc_id") for s in (r.get("sources") or []) if s.get("doc_id")}
            if gold_docs:
                source_doc_hit.append(1.0 if (gold_docs & src_docs) else 0.0)
        unans_refused = sum(1 for r in unans_rows if r["refused"])
        decision_consistent = len(returned) + unans_refused
        decision_total = len(rag_rows) + len(unans_rows)
        report["answer"] = {
            "rag_total": len(rag_rows),
            "answered": len(returned),
            "answered_rate": round(len(returned) / max(1, len(rag_rows)), 4),
            "refused": len(rag_rows) - len(returned),
            "refusal_rate": round(1 - len(returned) / max(1, len(rag_rows)), 4),
            "refusal_breakdown": dict(refusals),
            "returned_citation_support_rate": round(
                sum(1 for r in returned if r.get("verification_passed")) / max(1, len(returned)), 4
            ),
            "returned_source_version_error_rate": round(
                sum(r.get("source_version_errors", 0) for r in returned)
                / max(1, sum(len(r.get("sources") or []) for r in returned)), 4
            ),
            "verifier_pass_rate_before_gate": round(
                sum(1 for r in verify_attempted if r.get("verification_passed")) / max(1, len(verify_attempted)), 4
            ) if verify_attempted else 0.0,
            "avg_claim_support_ratio_answered": round(mean([r.get("support_ratio") for r in returned]), 4),
            "avg_semantic_answered": round(mean([r.get("avg_semantic") for r in returned]), 4),
            "unanswerable_total": len(unans_rows),
            "unanswerable_refused": unans_refused,
            "unanswerable_refusal_rate": round(
                unans_refused / max(1, len(unans_rows)), 4
            ) if unans_rows else 0.0,
            "answer_evidence_hit_rate": round(mean(evidence_hit), 4) if evidence_hit else None,
            "returned_source_doc_hit_rate": round(mean(source_doc_hit), 4) if source_doc_hit else None,
            "decision_consistent": decision_consistent,
            "decision_total": decision_total,
            "decision_consistency_rate": round(decision_consistent / max(1, decision_total), 4),
            "avg_answer_latency": round(mean([r.get("elapsed") for r in rag_rows]), 2),
            "p95_answer_latency": round(
                sorted([r.get("elapsed", 0) for r in rag_rows])[int(0.95 * (len(rag_rows) - 1))], 2
            ) if rag_rows else 0.0,
        }

    os.makedirs(EVAL_DIR, exist_ok=True)
    with open(os.path.join(EVAL_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# GameRAG 离线评测报告\n")
    lines.append(f"- 评测集规模：{len(items)} 条（人工标注：FAQ {sum(1 for i in items if i['subset']=='faq')} / "
                 f"RAG {sum(1 for i in items if i['subset']=='rag')} / 不可回答 {sum(1 for i in items if i['subset']=='unanswerable')}）")
    lines.append(f"- 运行设备：{Config.DEVICE}\n")

    if "faq" in report:
        fq = report["faq"]
        lines.append("## 1. FAQ 两级匹配\n")
        lines.append("| 指标 | 数值 |")
        lines.append("| --- | --- |")
        lines.append(f"| 全量查询直接命中率 | {pct(fq['direct_answer_rate'])}（{fq['direct_answered']}/{fq['total']}） |")
        lines.append(f"| Redis 精确命中 | {fq['exact']} 条 |")
        lines.append(f"| BM25 模糊命中 | {fq['bm25']} 条 |")
        lines.append(f"| FAQ 子集命中率 | {pct(fq['faq_subset_hit_rate'])}（{fq['faq_subset_total']} 条） |")
        lines.append(f"| 非 FAQ 查询误命中率 | {pct(fq['non_faq_false_hit_rate'])} |\n")

    if "retrieval" in report:
        r = report["retrieval"]
        lines.append("## 2. 检索排序对比（RAG 子集，子块级 Top-5）\n")
        lines.append("| 方案 | NDCG@5 | Recall@5 | Hit@5 | MRR@5 | 版本错误率 | 平均耗时(s) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        labels = {
            "bm25": "基线：版本过滤 + BM25",
            "full": "本文：BGE-M3+BM25 → RRF → BGE-Reranker（版本过滤）",
            "bm25_no_version": "消融：BM25（不过滤版本）",
            "full_no_version": "消融：混合检索（不过滤版本）",
        }
        for mode in ["bm25", "full", "bm25_no_version", "full_no_version"]:
            if mode in r:
                m = r[mode]
                lines.append(
                    f"| {labels[mode]} | {m['ndcg@5']:.4f} | {m['recall@5']:.4f} | {m['hit@5']:.4f} | "
                    f"{m['mrr@5']:.4f} | {pct(m['version_error_rate'])} | {m['avg_latency']:.3f} |"
                )
        if "full" in r and "ndcg@5_gain_vs_baseline_pp" in r["full"]:
            lines.append(f"\n> 混合检索+重排相对基线：NDCG@5 提升 {r['full']['ndcg@5_gain_vs_baseline_pp']:+.2f} 个百分点，"
                         f"Recall@5 提升 {r['full']['recall@5_gain_vs_baseline_pp']:+.2f} 个百分点。\n")

    if "answer" in report:
        a = report["answer"]
        lines.append("## 3. 引用核验、拒答与版本正确性\n")
        lines.append("| 指标 | 数值 |")
        lines.append("| --- | --- |")
        lines.append(f"| RAG 可回答集返回答案数 | {a['answered']}/{a['rag_total']}（{pct(a['answered_rate'])}） |")
        lines.append(f"| 已返回答案的引用支持率 | {pct(a['returned_citation_support_rate'])} |")
        lines.append(f"| 已返回答案的来源版本错误率 | {pct(a['returned_source_version_error_rate'])} |")
        lines.append(f"| 进入核验的答案通过率（拒答过滤前） | {pct(a['verifier_pass_rate_before_gate'])} |")
        lines.append(f"| 返回答案平均逐句支持比例 | {pct(a['avg_claim_support_ratio_answered'])} |")
        lines.append(f"| 返回答案平均语义相似度 | {a['avg_semantic_answered']:.4f} |")
        lines.append(f"| 拒答构成 | {json.dumps(a['refusal_breakdown'], ensure_ascii=False)} |")
        lines.append(f"| 可回答集误拒率 | {pct(a['refusal_rate'])}（{a['refused']}/{a['rag_total']}） |")
        lines.append(f"| 不可回答集拒答率 | {pct(a['unanswerable_refusal_rate'])}（{a['unanswerable_refused']}/{a['unanswerable_total']}） |")
        lines.append(f"| 判定与人工标注一致率（可回答/不可回答） | {pct(a['decision_consistency_rate'])}（{a['decision_consistent']}/{a['decision_total']}） |")
        if a.get("answer_evidence_hit_rate") is not None:
            lines.append(f"| 回答与人工标注证据句一致率 | {pct(a['answer_evidence_hit_rate'])} |")
        if a.get("returned_source_doc_hit_rate") is not None:
            lines.append(f"| 引用来源命中标注文档比例 | {pct(a['returned_source_doc_hit_rate'])} |")
        lines.append(f"| 平均回答耗时 | {a['avg_answer_latency']} s（P95 {a['p95_answer_latency']} s） |\n")

    with open(os.path.join(EVAL_DIR, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return report


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all",
                        choices=["all", "faq", "retrieval", "answer", "report"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    items = load_eval_set()
    resume = not args.no_resume
    if args.stage in ("all", "faq", "report"):
        pass
    if args.stage in ("all", "faq"):
        stage_faq(items, resume=resume, limit=args.limit)
    if args.stage in ("all", "retrieval"):
        stage_retrieval(items, resume=resume, limit=args.limit)
    if args.stage in ("all", "answer"):
        stage_answer(items, resume=resume, limit=args.limit)
    if args.stage in ("all", "report"):
        stage_report(items)


if __name__ == "__main__":
    main()
