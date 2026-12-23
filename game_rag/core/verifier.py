"""引用核验与拒答：逐句把回答匹配回检索到的父块，核对关键信息/数字与语义相似度，
通过后由程序写入引用编号（避免大模型引用编号错位），否则拒答。"""

import re
from typing import List

import numpy as np

from base import Config
from game_rag.core.models import get_models
from game_rag.utils.text import extract_key_terms, extract_numbers

CITATION_RE = re.compile(r"\[(\d+)\]")
_PUNCT_END = "。！？!?；;"


class CitationVerifier:
    def __init__(self):
        self.models = get_models()

    @staticmethod
    def strip_citations(text: str) -> str:
        return CITATION_RE.sub("", text or "")

    @staticmethod
    def _segments(text: str) -> List[dict]:
        """把文本拆成句子片段，区分可核验陈述句与换行/短片段。"""
        segs = []
        for m in re.finditer(r"[^。！？!?；;\n]+[。！？!?；;]?|\n", text):
            raw = m.group(0)
            if not raw.strip():
                segs.append({"raw": raw, "claim": None})
                continue
            trailing = ""
            body = raw
            if body and body[-1] in _PUNCT_END:
                trailing = body[-1]
                body = body[:-1]
            prefix_match = re.match(r"^(\s*(?:[-*•]\s*|\d+[\.、)]\s*)?)", body)
            prefix = prefix_match.group(1) if prefix_match else ""
            core = body[len(prefix):].strip()
            if len(core) >= 6:
                segs.append({"raw": raw, "prefix": prefix, "core": core, "trailing": trailing, "claim": core})
            else:
                segs.append({"raw": raw, "claim": None})
        return segs

    @staticmethod
    def key_info_check(claim: str, source: str):
        """返回 (关键术语覆盖率, 未在原文出现的数字, 未覆盖术语)。"""
        src_nospace = re.sub(r"\s+", "", source or "")
        numbers = extract_numbers(claim)
        missing_numbers = [n for n in numbers if n.replace(" ", "") not in src_nospace]
        terms = extract_key_terms(claim)
        if not terms:
            return 1.0, missing_numbers, []
        missed = [t for t in terms if t.replace(" ", "") not in src_nospace]
        coverage = (len(terms) - len(missed)) / len(terms)
        return coverage, missing_numbers, missed

    def _evaluate_claim(self, claim: str, sources: List[dict], sim_row: np.ndarray) -> dict:
        """在全部父块中为句子找最匹配的证据原文，并判断是否通过核验。"""
        best_fail = None
        best_pass = None
        for j, src in enumerate(sources):
            sem = float(sim_row[j])
            cov, missing, _ = self.key_info_check(claim, src["content"])
            number_ok = (not missing) or (not Config.VERIFY_REJECT_ON_NUMBER_MISMATCH)
            sem_ok = sem >= Config.VERIFY_SEMANTIC_THRESHOLD
            cov_ok = cov >= Config.VERIFY_KEY_INFO_THRESHOLD
            if sem_ok and cov_ok and number_ok:
                score = 0.65 * sem + 0.35 * cov
                if best_pass is None or score > best_pass[0]:
                    best_pass = (score, j + 1, sem, cov)
            else:
                if missing and not number_ok:
                    reason = f"关键数字未在引用原文中出现: {missing}"
                elif not sem_ok:
                    reason = f"语义相似度不足: {sem:.3f} < {Config.VERIFY_SEMANTIC_THRESHOLD}"
                else:
                    reason = f"关键信息覆盖不足: {cov:.2f} < {Config.VERIFY_KEY_INFO_THRESHOLD}"
                cand = (sem, {"semantic": round(sem, 4), "key_info_ratio": round(cov, 4),
                              "missing_numbers": missing, "reason": reason})
                if best_fail is None or cand[0] > best_fail[0]:
                    best_fail = cand

        if best_pass is not None:
            _, source_index, sem, cov = best_pass
            return {
                "claim": claim, "supported": True, "source_index": source_index,
                "semantic": round(sem, 4), "key_info_ratio": round(cov, 4),
                "missing_numbers": [], "reason": "通过",
            }
        detail = {"claim": claim, "supported": False, "source_index": None, "semantic": 0.0,
                  "key_info_ratio": 0.0, "missing_numbers": [], "reason": "无匹配证据"}
        if best_fail is not None:
            detail.update(best_fail[1])
        return detail

    def verify_and_cite(self, answer: str, sources: List[dict]) -> dict:
        """逐句核验并生成带引用编号的答案。"""
        clean = self.strip_citations(answer)
        segs = self._segments(clean)
        claim_segs = [s for s in segs if s["claim"]]
        result = {
            "passed": False,
            "reason": "",
            "answer_cited": clean,
            "total_claims": len(claim_segs),
            "supported_claims": 0,
            "support_ratio": 0.0,
            "avg_semantic": 0.0,
            "min_semantic": 0.0,
            "claims": [],
        }
        if not claim_segs:
            result["reason"] = "回答中没有可核验的陈述"
            return result

        source_texts = [s["content"] for s in sources]
        source_vecs = self.models.encode_dense(source_texts)
        claim_vecs = self.models.encode_dense([s["claim"] for s in claim_segs])
        sim_matrix = np.matmul(claim_vecs, source_vecs.T)

        details = []
        for i, seg in enumerate(claim_segs):
            details.append(self._evaluate_claim(seg["claim"], sources, sim_matrix[i]))

        supported = sum(1 for d in details if d["supported"])
        ratio = supported / len(details)
        sems = [d["semantic"] for d in details]
        result.update({
            "total_claims": len(details),
            "supported_claims": supported,
            "support_ratio": round(ratio, 4),
            "avg_semantic": round(float(np.mean(sems)), 4) if sems else 0.0,
            "min_semantic": round(float(np.min(sems)), 4) if sems else 0.0,
            "claims": details,
        })

        # 重建带引用的答案：仅给通过核验的句子写入 [n]
        detail_iter = iter(details)
        rebuilt = []
        for seg in segs:
            if not seg["claim"]:
                rebuilt.append(seg["raw"])
                continue
            d = next(detail_iter)
            if d["supported"]:
                rebuilt.append(f"{seg['prefix']}{seg['core']}[{d['source_index']}]{seg['trailing']}")
            else:
                rebuilt.append(seg["raw"])
        result["answer_cited"] = "".join(rebuilt)

        threshold = Config.VERIFY_MIN_SUPPORTED_RATIO
        if ratio >= threshold:
            result["passed"] = True
            result["reason"] = "核验通过"
        else:
            result["reason"] = f"支持比例不足: {ratio:.2f} < {threshold}"
        return result
