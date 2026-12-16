"""Comprehensive Multi-Hop Closed-Loop & Foundation Guardrail Evaluation Suite for InspectRAG.

Evaluation Architecture (aligned with Multi-Hop Verification & Diagnosis Task Structure):
- Group A (Multi-Hop Cross-Space & Closed-Loop Core Retrieval Metrics):
  1. Mech-Page-Recall@5, @10 (Hop-2 failure-physics mechanism grounding)
  2. Coupled-Spec-Recall@10 (Coupled-R@10: Tier-3 Hop-3 secondary coupled spec/derating page recall)
  3. Joint-Bridge-Hit@10 (Simultaneous Normative + Mechanistic dual-space hit rate)
  4. 3-Node Closed-Loop Hit@10 (Closure@10: Primary Spec + Mechanism + Coupled Spec full triad hit rate)
  5. Overall Page-MRR@10 & Page-nDCG@10
- Group B (Decomposed Model-Scope Purity & Contamination Metrics):
  6. True Sibling-Model Contamination Rate (True-SMCR↓ / CMCR↓: conflicting component series/vendor specs retrieved)
  7. Answer Wrong-Model Citation Rate (Ans-WMCit↓: responses citing a conflicting sibling-model spec)
  8. General-Standard Supplementation Rate (Gen-Supp: legitimate universal military/aerospace baseline standards)
- Group C (Rubric-Grounded Multi-Hop Diagnostic Quality via deepseek-v4.1-flash-1214 + Citation Parser):
  9. Atomic Keypoint Recall (AKR)
  10. Coupled-Parameter Discovery F1 (CPD-F1)
  11. Mechanistic Causal Coherence (MCC, 0-100)
  12. Context Faithfulness / Non-Hallucination (Faith., 0-100)
  13. Inline Citation F1 (Cit-F1)
- Group D (Stage-I Foundation / Threshold Guardrail Metrics):
  14. Norm-Page-Recall@5, @10
  15. Threshold Extraction Accuracy (TEA)
  16. Compliance Judgment Accuracy (CJA) & Compliance Macro-F1 (Comp-F1)
- Group E (Efficiency, Convergence, Paired Significance & Error Taxonomy):
  17. Avg. Retrieval Hops, Avg. Total Tokens, Avg. End-to-End Latency (s/query)
  18. Paired Wilcoxon Signed-Rank & 2,000-Iteration Bootstrap p-values + 5-Bucket Error Taxonomy
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import f1_score

from src.common.llm_clients import UnifiedModelHub, extract_json_from_text
from src.indexing.bi_bridge_index import (
    UnifiedChunkStore,
    classify_normative_chunk_relation,
    extract_series_codes,
)
from src.method.bi_bridge_rag import parse_structured_footer


_CITATION_RE = re.compile(r"\[\s*([a-z]{2}_(?:spec|manual|mech)_\d{3})\s*,\s*Page\s*(\d+)\s*\]", flags=re.IGNORECASE)


def _page_match(pred_doc: str, pred_pages: List[int], gold_pairs: List[List[Any]], tol: int = 1) -> Set[Tuple[str, int]]:
    """Match predicted (doc_id, pages_spanned) against gold (doc_id, page) allowing +/-1 page for cross-page tables."""
    hits: Set[Tuple[str, int]] = set()
    for g_doc, g_page in gold_pairs:
        if pred_doc == g_doc and any(abs(int(pp) - int(g_page)) <= tol for pp in pred_pages):
            hits.add((str(g_doc), int(g_page)))
    return hits


def compute_deterministic_sample_metrics(
    sample: Dict[str, Any],
    trace: Dict[str, Any],
    store: UnifiedChunkStore,
) -> Dict[str, Any]:
    """Compute all deterministic retrieval, 3-node closure, decomposed contamination, citation, and compliance metrics."""
    gold_norm: List[List[Any]] = sample.get("gold_norm_pages") or []
    gold_mech: List[List[Any]] = sample.get("gold_mech_pages") or []
    gold_all = gold_norm + gold_mech
    gold_norm_set = {(str(d), int(p)) for d, p in gold_norm}
    gold_mech_set = {(str(d), int(p)) for d, p in gold_mech}
    gold_all_set = gold_norm_set | gold_mech_set

    primary_norm_set = {(str(gold_norm[0][0]), int(gold_norm[0][1]))} if gold_norm else set()
    coupled_norm_set = {(str(d), int(p)) for d, p in gold_norm[1:]} if len(gold_norm) >= 2 else set()

    recs = trace.get("retrieved_chunks") or []

    def recall_at_k(target_set: Set[Tuple[str, int]], k: int) -> float:
        if not target_set:
            return 1.0
        hit: Set[Tuple[str, int]] = set()
        for r in recs[:k]:
            p_list = r.get("pages_spanned") or [r.get("page", -1)]
            hit |= _page_match(r["doc_id"], p_list, [[d, p] for d, p in target_set])
        return len(hit) / len(target_set)

    norm_r5 = recall_at_k(gold_norm_set, 5)
    norm_r10 = recall_at_k(gold_norm_set, 10)
    mech_r5 = recall_at_k(gold_mech_set, 5) if gold_mech_set else np.nan
    mech_r10 = recall_at_k(gold_mech_set, 10) if gold_mech_set else np.nan

    # Tier-3 Secondary Coupled Spec Recall@10 & Full 3-Node Closed-Loop Hit@10
    if coupled_norm_set:
        coupled_spec_r10 = recall_at_k(coupled_norm_set, 10)
    else:
        coupled_spec_r10 = np.nan

    if coupled_norm_set and gold_mech_set:
        p_hit = recall_at_k(primary_norm_set, 10) > 0.0
        m_hit = (not np.isnan(mech_r10)) and (mech_r10 > 0.0)
        c_hit = (not np.isnan(coupled_spec_r10)) and (coupled_spec_r10 > 0.0)
        full_closure_10 = 1.0 if (p_hit and m_hit and c_hit) else 0.0
    else:
        full_closure_10 = np.nan

    if gold_mech_set:
        joint_hit10 = 1.0 if (norm_r10 > 0.0 and (not np.isnan(mech_r10) and mech_r10 > 0.0)) else 0.0
    else:
        joint_hit10 = 1.0 if norm_r10 > 0.0 else 0.0

    # MRR@10 & nDCG@10 across all gold pages
    mrr10 = 0.0
    dcg = 0.0
    already_credited: Set[Tuple[str, int]] = set()
    for rank_idx, r in enumerate(recs[:10], 1):
        p_list = r.get("pages_spanned") or [r.get("page", -1)]
        m_hits = _page_match(r["doc_id"], p_list, gold_all) - already_credited
        if m_hits:
            if mrr10 == 0.0:
                mrr10 = 1.0 / rank_idx
            dcg += 1.0 / math.log2(rank_idx + 1)
            already_credited |= m_hits
    idcg = sum(1.0 / math.log2(r_i + 1) for r_i in range(1, min(len(gold_all_set), 10) + 1)) or 1.0
    ndcg10 = min(1.0, dcg / idcg)

    # Fine-Grained Normative Scope Decomposition:
    #   1) Gold-Norm Share: exact ground-truth specification/datasheet document
    #   2) Gen-Supp Share: legitimate universal military/aerospace standards or non-conflicting vendor catalog
    #   3) True-SMCR (CMCR↓): conflicting sibling component series or wrong vendor specification
    gold_norm_docs = set(sample.get("gold_norm_docs") or [str(d) for d, _ in gold_norm])
    gold_fns = [
        store.chunks[store.doc_to_indices[gd][0]].filename
        for gd in gold_norm_docs
        if store.doc_to_indices.get(gd)
    ]
    gold_filenames_joined = " ".join(gold_fns)
    q_series = set(extract_series_codes(f"{sample.get('part_number', '')} {sample.get('query', '')}"))

    norm_recs = [r for r in recs[:10] if r.get("space") in ("normative_spec", "normative_datasheet")]
    n_gold = 0
    n_gen_supp = 0
    n_wrong_sibling = 0
    for r in norm_recs:
        rel = classify_normative_chunk_relation(
            query_series=q_series,
            gold_norm_docs=gold_norm_docs,
            gold_filenames_joined=gold_filenames_joined,
            doc_id=r["doc_id"],
            filename=r.get("filename") or "",
        )
        if rel == "gold":
            n_gold += 1
        elif rel == "general_standard":
            n_gen_supp += 1
        else:
            n_wrong_sibling += 1

    if norm_recs:
        gold_norm_share = n_gold / len(norm_recs)
        gen_supp = n_gen_supp / len(norm_recs)
        true_smcr = n_wrong_sibling / len(norm_recs)
        non_gold_norm_rate = (n_gen_supp + n_wrong_sibling) / len(norm_recs)
    else:
        gold_norm_share = 0.0
        gen_supp = 0.0
        true_smcr = 0.0
        non_gold_norm_rate = 0.0

    cmcr = true_smcr

    # Inline Citation F1 + Answer Wrong-Model Citation Rate (Ans-WMCit↓)
    ans_txt = trace.get("final_answer") or ""
    cited_pairs = [(m.group(1).lower(), int(m.group(2))) for m in _CITATION_RE.finditer(ans_txt)]
    has_wrong_model_cit = False
    if cited_pairs:
        valid_cits = 0
        hit_gold_cits: Set[Tuple[str, int]] = set()
        for cd, cp in cited_pairs:
            m = _page_match(cd, [cp], gold_all, tol=2)
            if m:
                valid_cits += 1
                hit_gold_cits |= m

            doc_cidxs = store.doc_to_indices.get(cd)
            if doc_cidxs:
                c0 = store.chunks[doc_cidxs[0]]
                if c0.space in ("normative_spec", "normative_datasheet"):
                    rel_cit = classify_normative_chunk_relation(
                        query_series=q_series,
                        gold_norm_docs=gold_norm_docs,
                        gold_filenames_joined=gold_filenames_joined,
                        doc_id=cd,
                        filename=c0.filename,
                    )
                    if rel_cit == "wrong_sibling_model":
                        has_wrong_model_cit = True
            elif cd.startswith(("zh_spec_", "zh_manual_", "en_spec_", "en_manual_")) and cd not in gold_norm_docs:
                has_wrong_model_cit = True

        cit_p = valid_cits / len(cited_pairs)
        cit_r = len(hit_gold_cits) / max(1, len(gold_all_set))
        cit_f1 = (2 * cit_p * cit_r / (cit_p + cit_r)) if (cit_p + cit_r) > 0 else 0.0
    else:
        cit_f1 = 0.0

    ans_wm_cit = 1.0 if has_wrong_model_cit else 0.0

    # Compliance Judgment Accuracy (re-parsed deterministically with header-aware parser across all methods)
    sj = parse_structured_footer(ans_txt, hop_traces=trace.get("hop_traces"))
    if not sj.get("extracted_threshold"):
        old_sj = trace.get("structured_judgment") or {}
        sj["extracted_threshold"] = old_sj.get("extracted_threshold", "")
    pred_label = str(sj.get("compliance_judgment", "Unknown")).strip()
    if pred_label not in ("Pass", "Fail", "Derating_Violation"):
        pl_low = pred_label.lower()
        if "derat" in pl_low or "降额" in pl_low:
            pred_label = "Derating_Violation"
        elif "fail" in pl_low or "不合格" in pl_low or "超差" in pl_low:
            pred_label = "Fail"
        elif "pass" in pl_low or "合格" in pl_low:
            pred_label = "Pass"
        else:
            pred_label = "Fail"  # conservative fallback for Macro-F1 label set
    gold_label = sample["gold_compliance_label"]
    cja = 1.0 if pred_label == gold_label else 0.0

    # Threshold number match heuristic (supplemented by Judge verification)
    gold_nums = set(re.findall(r"\d+(?:\.\d+)?", sample.get("gold_threshold_value") or ""))
    pred_nums = set(re.findall(r"\d+(?:\.\d+)?", str(sj.get("extracted_threshold") or "") + " " + ans_txt[:2200]))
    tea_rule = 1.0 if (gold_nums and len(gold_nums & pred_nums) / len(gold_nums) >= 0.6) else 0.0

    return {
        "norm_recall_5": norm_r5,
        "norm_recall_10": norm_r10,
        "mech_recall_5": mech_r5,
        "mech_recall_10": mech_r10,
        "coupled_spec_r10": coupled_spec_r10,
        "full_closure_10": full_closure_10,
        "joint_bridge_hit_10": joint_hit10,
        "page_mrr_10": mrr10,
        "page_ndcg_10": ndcg10,
        "gold_norm_share": gold_norm_share,
        "gen_supp": gen_supp,
        "true_smcr": true_smcr,
        "non_gold_norm_rate": non_gold_norm_rate,
        "cmcr": cmcr,
        "ans_wm_cit": ans_wm_cit,
        "cit_f1": cit_f1,
        "pred_compliance_label": pred_label,
        "gold_compliance_label": gold_label,
        "cja": cja,
        "tea_rule": tea_rule,
        "num_hops": int(trace.get("num_hops", 0)),
        "total_tokens": int(trace.get("prompt_tokens", 0)) + int(trace.get("completion_tokens", 0)),
        "latency_s": float(trace.get("latency_s", 0.0)),
    }


def classify_error_bucket(
    sample_tier: str,
    det_metrics: Dict[str, Any],
    tea_val: float,
    akr_pct: float,
) -> str:
    """Deterministic 5-Bucket Error Taxonomy Classification using true sibling-model contamination."""
    if det_metrics["cja"] >= 1.0 and akr_pct >= 70.0:
        return "Correct"
    if det_metrics["norm_recall_10"] == 0.0:
        return "Table_or_Curve_Retrieval_Miss"
    if det_metrics["true_smcr"] >= 0.5 or det_metrics.get("ans_wm_cit", 0.0) >= 1.0:
        return "Cross_Model_Contamination"
    if sample_tier in ("Tier-2", "Tier-3") and (
        np.isnan(det_metrics["mech_recall_10"]) or det_metrics["mech_recall_10"] == 0.0
    ):
        return "Cross_Space_Bridge_Break"
    if tea_val < 1.0 or det_metrics["cja"] < 1.0:
        return "Arithmetic_or_Unit_Threshold_Error"
    return "Reasoning_Synthesis_Incomplete"


async def judge_single_prediction(
    sample: Dict[str, Any],
    trace: Dict[str, Any],
    det_metrics: Dict[str, Any],
    store: UnifiedChunkStore,
    hub: UnifiedModelHub,
) -> Dict[str, Any]:
    """Rubric-anchored binary atomic keypoint & faithfulness judge via deepseek-v4.1-flash-1214."""
    keypoints = sample.get("atomic_keypoints") or []
    gold_coupled = sample.get("gold_coupled_params") or []
    gold_thresh = sample.get("gold_threshold_value") or ""
    ans = (trace.get("final_answer") or "")[:6500]

    # Build retrieved context digest across all 10 top-K chunks for faithfulness check
    recs = (trace.get("retrieved_chunks") or [])[:10]
    ret_snips = []
    for r in recs:
        ci = store.chunk_by_id.get(r["chunk_id"])
        if ci is not None:
            ret_snips.append(f"[{r['doc_id']}, Page {r['page']}]: {store.chunks[ci].text[:500]}")
    ret_digest = "\n".join(ret_snips) if ret_snips else "(No external context retrieved)"

    kp_numbered = "\n".join(f"{i+1}. {kp}" for i, kp in enumerate(keypoints))
    prompt = (
        "You are an objective scientific evaluation judge for electronic component reliability RAG.\n"
        "Evaluate the Candidate Response strictly against the Ground-Truth Reference and Retrieved Context.\n\n"
        f"[Query]: {sample['query']}\n"
        f"[Gold Standard Threshold]: {gold_thresh}\n"
        f"[Gold Coupled Parameters]: {json.dumps(gold_coupled, ensure_ascii=False)}\n"
        f"[Atomic Keypoints Checklist]:\n{kp_numbered}\n\n"
        f"[Retrieved Context Digest]:\n{ret_digest[:4000]}\n\n"
        f"[Candidate Response]:\n{ans}\n\n"
        "Output strict valid JSON only (no comments):\n"
        "{\n"
        '  "keypoint_hits": [1, 0, 1],\n'
        '  "threshold_exact_match": 1,\n'
        '  "coupled_param_precision": 0.8,\n'
        '  "coupled_param_recall": 0.75,\n'
        '  "mechanistic_coherence_1to5": 4,\n'
        '  "faithfulness_0to1": 0.92\n'
        "}\n"
        "Field rules: `keypoint_hits` must be a binary 1/0 array matching each numbered keypoint in order; "
        "`threshold_exact_match` is 1 if the correct numerical/formula bound is stated (allowing unit equivalence) else 0; "
        "`mechanistic_coherence_1to5` is an integer 1..5; `faithfulness_0to1` is 0.0..1.0."
    )

    try:
        res = await hub.chat_judge([{"role": "user", "content": prompt}], max_tokens=2048)
        obj = extract_json_from_text(res["content"])
    except Exception:
        obj = {}

    kp_hits = obj.get("keypoint_hits") or []
    if isinstance(kp_hits, list) and kp_hits:
        akr = sum(1.0 for x in kp_hits[: len(keypoints)] if x) / max(1, len(keypoints))
    else:
        akr = 0.0

    tea_judge = float(1.0 if obj.get("threshold_exact_match") else det_metrics["tea_rule"])
    cp_p = float(min(1.0, max(0.0, float(obj.get("coupled_param_precision", 0.0)))))
    cp_r = float(min(1.0, max(0.0, float(obj.get("coupled_param_recall", 0.0)))))
    cpd_f1 = (2 * cp_p * cp_r / (cp_p + cp_r)) if (cp_p + cp_r) > 0 else 0.0
    mcc_raw = float(min(5.0, max(1.0, float(obj.get("mechanistic_coherence_1to5", 2.0)))))
    mcc_100 = (mcc_raw - 1.0) / 4.0 * 100.0
    faith_100 = float(min(1.0, max(0.0, float(obj.get("faithfulness_0to1", 0.0))))) * 100.0
    if not recs:
        faith_100 = min(faith_100, akr * 100.0)

    akr_100 = akr * 100.0
    err_bucket = classify_error_bucket(sample["tier"], det_metrics, tea_judge, akr_100)

    return {
        **det_metrics,
        "sample_id": sample["sample_id"],
        "lang": sample["lang"],
        "tier": sample["tier"],
        "component_family": sample["component_family"],
        "curve_dependent": sample.get("modality_flags", {}).get("curve_figure_dependent", False),
        "method_name": trace["method_name"],
        "tea": tea_judge,
        "akr": akr_100,
        "cpd_f1": cpd_f1 * 100.0,
        "mcc": mcc_100,
        "faithfulness": faith_100,
        "error_bucket": err_bucket,
    }


def aggregate_method_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-sample metrics into percentage scale [0-100] summary rows per method.

    Columns are organized so Multi-Hop Closed-Loop Core Metrics & Contamination Purity
    appear clearly alongside Stage-I Foundation / Threshold Guardrails.
    """
    rows = []
    for method, g in df.groupby("method_name", sort=False):
        y_true = g["gold_compliance_label"].tolist()
        y_pred = g["pred_compliance_label"].tolist()
        macro_f1 = (
            f1_score(y_true, y_pred, labels=["Pass", "Fail", "Derating_Violation"], average="macro", zero_division=0)
            * 100.0
        )
        mech_val = round(g["mech_recall_10"].dropna().mean() * 100, 2) if g["mech_recall_10"].notna().any() else 0.0
        coup_val = (
            round(g["coupled_spec_r10"].dropna().mean() * 100, 2)
            if ("coupled_spec_r10" in g and g["coupled_spec_r10"].notna().any())
            else 0.0
        )
        clos_val = (
            round(g["full_closure_10"].dropna().mean() * 100, 2)
            if ("full_closure_10" in g and g["full_closure_10"].notna().any())
            else 0.0
        )
        true_smcr_col = "true_smcr" if "true_smcr" in g else "cmcr"
        ans_wmc_val = round(g["ans_wm_cit"].mean() * 100, 2) if "ans_wm_cit" in g else 0.0
        gen_supp_val = round(g["gen_supp"].mean() * 100, 2) if "gen_supp" in g else 0.0

        rows.append(
            {
                "Method": method,
                # Multi-Hop Closed-Loop Retrieval & Diagnostic Core
                "Mech-R@10": mech_val,
                "Coupled-R@10": coup_val,
                "Joint-Hit@10": round(g["joint_bridge_hit_10"].mean() * 100, 2),
                "Closure@10": clos_val,
                "AKR": round(g["akr"].mean(), 2),
                "CPD-F1": round(g["cpd_f1"].mean(), 2),
                "MCC": round(g["mcc"].mean(), 2),
                # Model-Scope Purity & Decomposed Contamination
                "True-SMCR↓": round(g[true_smcr_col].mean() * 100, 2),
                "Ans-WMCit↓": ans_wmc_val,
                "Gen-Supp": gen_supp_val,
                # Stage-I Foundation / Threshold Guardrails & Grounding
                "Norm-R@5": round(g["norm_recall_5"].mean() * 100, 2),
                "Norm-R@10": round(g["norm_recall_10"].mean() * 100, 2),
                "MRR@10": round(g["page_mrr_10"].mean() * 100, 2),
                "nDCG@10": round(g["page_ndcg_10"].mean() * 100, 2),
                "TEA": round(g["tea"].mean() * 100, 2),
                "CJA": round(g["cja"].mean() * 100, 2),
                "Comp-F1": round(macro_f1, 2),
                "Faith.": round(g["faithfulness"].mean(), 2),
                "Cit-F1": round(g["cit_f1"].mean() * 100, 2),
                # Efficiency
                "Avg-Hops": round(g["num_hops"].mean(), 2),
                "Avg-Tokens": int(round(g["total_tokens"].mean())),
                "Latency(s)": round(g["latency_s"].mean(), 2),
            }
        )
    return pd.DataFrame(rows)


def aggregate_contamination_decomposition_table(df: pd.DataFrame) -> pd.DataFrame:
    """Decompose retrieved normative chunks into Gold-Spec vs. Legitimate General-Standard vs. True Wrong-Sibling Contamination."""
    rows = []
    for method, g in df.groupby("method_name", sort=False):
        if method == "Direct-LLM":
            continue
        gold_share = round(g["gold_norm_share"].mean() * 100, 2)
        gen_supp = round(g["gen_supp"].mean() * 100, 2)
        true_smcr = round(g["true_smcr"].mean() * 100, 2)
        non_gold_total = round(g["non_gold_norm_rate"].mean() * 100, 2)
        ans_wmc = round(g["ans_wm_cit"].mean() * 100, 2)
        rows.append(
            {
                "Method": method,
                "Gold-Norm-Share(%)↑": gold_share,
                "Gen-Supp-Std(%)": gen_supp,
                "True-SMCR(%)↓": true_smcr,
                "Raw-NonGold-Norm(%)": non_gold_total,
                "Ans-WMCit(%)↓": ans_wmc,
            }
        )
    return pd.DataFrame(rows)


def compute_paired_significance(df: pd.DataFrame, ours_name: str = "Bi-Bridge-RAG") -> pd.DataFrame:
    """Compute paired Wilcoxon & 2000-iteration bootstrap p-values of Ours vs. baselines/ablations on key metrics."""
    ours_df = df[df["method_name"] == ours_name].set_index("sample_id")
    stat_rows = []
    key_cols = ["joint_bridge_hit_10", "full_closure_10", "akr", "cpd_f1", "mcc", "true_smcr", "ans_wm_cit", "cja"]
    lower_better = {"true_smcr", "ans_wm_cit"}
    scale_100 = {"joint_bridge_hit_10", "full_closure_10", "true_smcr", "ans_wm_cit", "cja"}

    rng = np.random.default_rng(42)
    for m_name, g in df.groupby("method_name", sort=False):
        if m_name == ours_name:
            continue
        b_df = g.set_index("sample_id")
        common = ours_df.index.intersection(b_df.index)
        if len(common) < 10:
            continue
        row: Dict[str, Any] = {"Comparator": m_name, "N_paired": len(common)}
        for col in key_cols:
            if col not in ours_df.columns or col not in b_df.columns:
                continue
            a_raw = ours_df.loc[common, col].to_numpy(dtype=float)
            b_raw = b_df.loc[common, col].to_numpy(dtype=float)
            valid_mask = ~(np.isnan(a_raw) | np.isnan(b_raw))
            a = a_raw[valid_mask]
            b = b_raw[valid_mask]
            if len(a) < 10:
                continue
            diff = (b - a) if col in lower_better else (a - b)  # positive diff means Ours is better
            try:
                if np.allclose(diff, 0.0):
                    w_p = 1.0
                else:
                    _, w_p = stats.wilcoxon(diff, alternative="greater")
            except Exception:
                w_p = 1.0
            boot_means = np.array([diff[rng.integers(0, len(diff), size=len(diff))].mean() for _ in range(2000)])
            boot_p = float(np.mean(boot_means <= 0.0))
            scale = 100.0 if col in scale_100 else 1.0
            row[f"{col}_delta"] = round(float(diff.mean() * scale), 2)
            row[f"{col}_wilcoxon_p"] = float(f"{w_p:.4g}")
            row[f"{col}_bootstrap_p"] = float(f"{boot_p:.4g}")
        stat_rows.append(row)
    return pd.DataFrame(stat_rows)


def export_publication_tables_and_figures(df_all: pd.DataFrame, out_dir: Path) -> None:
    """Export publication-ready CSV + LaTeX tables and 5 high-DPI academic plots for IEEE ISI."""
    tables_dir = out_dir / "tables"
    figs_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    main_methods = [
        "Direct-LLM",
        "Hybrid-RRF-Rerank",
        "DOS-RAG",
        "StructRAG",
        "HopRAG",
        "HippoRAG-2",
        "HyperGraphRAG",
        "Search-o1",
        "LevelRAG",
        "Bi-Bridge-RAG",
    ]
    ablation_methods = [
        "Bi-Bridge-RAG",
        "Ablation-wo-ScopedReProbing",
        "Ablation-wo-BridgeOntology",
        "Ablation-wo-CausalHypergraph",
        "Ablation-wo-VLMLinearization",
        "Bi-Bridge-Hops-1",
        "Bi-Bridge-Hops-2",
        "Bi-Bridge-Hops-4",
    ]

    df_main = df_all[df_all["method_name"].isin(main_methods)].copy()
    df_main["method_name"] = pd.Categorical(df_main["method_name"], categories=main_methods, ordered=True)
    df_main = df_main.sort_values("method_name")

    # 1. Overall + ZH + EN Main Tables
    for tag, sub in [
        ("overall", df_main),
        ("zh", df_main[df_main["lang"] == "zh"]),
        ("en", df_main[df_main["lang"] == "en"]),
    ]:
        if len(sub) == 0:
            continue
        tbl = aggregate_method_table(sub)
        tbl.to_csv(tables_dir / f"table1_main_results_{tag}.csv", index=False)
        tbl.to_latex(tables_dir / f"table1_main_results_{tag}.tex", index=False, float_format="%.2f")

    # 2. Tier-1 / Tier-2 / Tier-3 Breakdown Table
    tier_rows = []
    for tier in ("Tier-1", "Tier-2", "Tier-3"):
        sub_t = df_main[df_main["tier"] == tier]
        if len(sub_t) == 0:
            continue
        t_agg = aggregate_method_table(sub_t)
        t_agg.insert(0, "Tier", tier)
        tier_rows.append(t_agg)
    if tier_rows:
        df_tiers = pd.concat(tier_rows, ignore_index=True)
        df_tiers.to_csv(tables_dir / "table2_tier_breakdown.csv", index=False)
        df_tiers.to_latex(tables_dir / "table2_tier_breakdown.tex", index=False, float_format="%.2f")

    # 2b. Dedicated Multi-Hop Subset Core Evaluation Table (Tier-2 + Tier-3, N=344 across main + ablations)
    df_mh = df_all[df_all["tier"].isin(["Tier-2", "Tier-3"])].copy()
    if len(df_mh) > 0:
        ordered_all = main_methods + [m for m in ablation_methods if m != "Bi-Bridge-RAG"]
        present_mh = [m for m in ordered_all if m in set(df_mh["method_name"])]
        df_mh = df_mh[df_mh["method_name"].isin(present_mh)].copy()
        df_mh["method_name"] = pd.Categorical(df_mh["method_name"], categories=present_mh, ordered=True)
        df_mh = df_mh.sort_values("method_name")
        tbl_mh = aggregate_method_table(df_mh)
        tbl_mh.to_csv(tables_dir / "table2b_multihop_core_results.csv", index=False)
        tbl_mh.to_latex(tables_dir / "table2b_multihop_core_results.tex", index=False, float_format="%.2f")

    # 3. Component-Family Breakdown Table
    comp_rows = []
    for cf, sub_c in df_main.groupby("component_family"):
        c_agg = aggregate_method_table(sub_c)
        c_agg.insert(0, "ComponentFamily", cf)
        comp_rows.append(c_agg)
    if comp_rows:
        df_comp = pd.concat(comp_rows, ignore_index=True)
        df_comp.to_csv(tables_dir / "table3_component_family_breakdown.csv", index=False)

    # 4. Ablation & Iteration Sensitivity Table
    df_abl = df_all[df_all["method_name"].isin(ablation_methods)].copy()
    if len(df_abl) > 0:
        present_abl = [m for m in ablation_methods if m in set(df_abl["method_name"])]
        df_abl["method_name"] = pd.Categorical(df_abl["method_name"], categories=present_abl, ordered=True)
        df_abl = df_abl.sort_values("method_name")
        tbl_abl = aggregate_method_table(df_abl)
        tbl_abl.to_csv(tables_dir / "table4_ablation_and_hops.csv", index=False)
        tbl_abl.to_latex(tables_dir / "table4_ablation_and_hops.tex", index=False, float_format="%.2f")

    # 5. Statistical Significance Table (Main Baselines + Key Ablations)
    ordered_sig = main_methods + [m for m in ablation_methods if m != "Bi-Bridge-RAG"]
    present_sig = [m for m in ordered_sig if m in set(df_all["method_name"])]
    df_sig = df_all[df_all["method_name"].isin(present_sig)].copy()
    df_sig["method_name"] = pd.Categorical(df_sig["method_name"], categories=present_sig, ordered=True)
    df_sig = df_sig.sort_values("method_name")
    sig_tbl = compute_paired_significance(df_sig, ours_name="Bi-Bridge-RAG")
    sig_tbl.to_csv(tables_dir / "table5_statistical_significance.csv", index=False)

    # 6. Error Taxonomy Distribution Table
    err_ct = pd.crosstab(df_main["method_name"], df_main["error_bucket"], normalize="index") * 100.0
    err_ct.round(2).to_csv(tables_dir / "table6_error_taxonomy_pct.csv")

    # 7. Fine-Grained Contamination Decomposition Table (Main + ScopedReProbing Ablation)
    contam_order = [m for m in main_methods if m != "Direct-LLM"] + ["Ablation-wo-ScopedReProbing"]
    present_contam = [m for m in contam_order if m in set(df_all["method_name"])]
    df_contam = df_all[df_all["method_name"].isin(present_contam)].copy()
    df_contam["method_name"] = pd.Categorical(df_contam["method_name"], categories=present_contam, ordered=True)
    df_contam = df_contam.sort_values("method_name")
    tbl_contam = aggregate_contamination_decomposition_table(df_contam)
    tbl_contam.to_csv(tables_dir / "table7_contamination_decomposition.csv", index=False)
    tbl_contam.to_latex(tables_dir / "table7_contamination_decomposition.tex", index=False, float_format="%.2f")

    # ========================================================================
    # Publication Figures (300 DPI PNG + PDF vector format)
    # ========================================================================
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

    # Figure 1: Tier-wise Multi-Hop Diagnostic AKR & Coupled-Parameter Discovery / Compliance Guardrail
    if tier_rows:
        fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
        top_compare = [
            "Hybrid-RRF-Rerank",
            "StructRAG",
            "HippoRAG-2",
            "HyperGraphRAG",
            "Search-o1",
            "LevelRAG",
            "Bi-Bridge-RAG",
        ]
        palette_map = {
            "Hybrid-RRF-Rerank": "#4c566a",
            "StructRAG": "#5e81ac",
            "HippoRAG-2": "#81a1c1",
            "HyperGraphRAG": "#88c0d0",
            "Search-o1": "#2a9d8f",
            "LevelRAG": "#e9c46a",
            "Bi-Bridge-RAG": "#d62728",
        }
        sub_plot = df_tiers[df_tiers["Method"].isin(top_compare)].copy()
        sub_plot["Method"] = pd.Categorical(sub_plot["Method"], categories=top_compare, ordered=True)

        sns.barplot(data=sub_plot, x="Tier", y="AKR", hue="Method", ax=axes[0], palette=palette_map, edgecolor="white")
        axes[0].set_title("(a) Multi-Hop Atomic Keypoint Recall (AKR %) Across Tiers", fontweight="bold")
        axes[0].set_ylabel("AKR (%)")
        y_min_a = max(0.0, float(sub_plot["AKR"].min()) - 8.0)
        y_max_a = min(100.0, float(sub_plot["AKR"].max()) + 10.0)
        axes[0].set_ylim(y_min_a, y_max_a)
        axes[0].legend(fontsize=8.5, loc="upper right", framealpha=0.92)

        sns.barplot(
            data=sub_plot, x="Tier", y="CPD-F1", hue="Method", ax=axes[1], palette=palette_map, edgecolor="white"
        )
        axes[1].set_title("(b) Coupled-Parameter Discovery (CPD-F1 %) Across Tiers", fontweight="bold")
        axes[1].set_ylabel("CPD-F1 (%)")
        y_min_b = max(0.0, float(sub_plot["CPD-F1"].min()) - 8.0)
        y_max_b = min(100.0, float(sub_plot["CPD-F1"].max()) + 10.0)
        axes[1].set_ylim(y_min_b, y_max_b)
        axes[1].get_legend().remove()
        plt.tight_layout()
        fig.savefig(figs_dir / "fig1_tier_performance.png", dpi=300)
        fig.savefig(figs_dir / "fig1_tier_performance.pdf")
        plt.close(fig)

    # Figure 2: Diagnostic Accuracy (AKR) vs. Token Cost Pareto Frontier
    overall_tbl = aggregate_method_table(df_main)
    if len(overall_tbl) > 0:
        fig, ax = plt.subplots(figsize=(8.4, 5.4))
        offsets = {
            "Direct-LLM": (10, 4),
            "LevelRAG": (-58, 12),
            "Hybrid-RRF-Rerank": (-115, -14),
            "HippoRAG-2": (-72, -18),
            "HopRAG": (10, 8),
            "HyperGraphRAG": (10, -10),
            "DOS-RAG": (10, 4),
            "Search-o1": (10, 4),
            "StructRAG": (-52, 11),
            "Bi-Bridge-RAG": (-45, 11),
        }
        # Compute true empirical Pareto frontier (non-dominated in min tokens, max AKR)
        sorted_pts = overall_tbl.sort_values("Avg-Tokens")
        pareto_rows = []
        best_akr = -1.0
        for _, pr in sorted_pts.iterrows():
            if float(pr["AKR"]) > best_akr:
                pareto_rows.append(pr)
                best_akr = float(pr["AKR"])
        pareto_df = pd.DataFrame(pareto_rows)
        ax.plot(
            pareto_df["Avg-Tokens"],
            pareto_df["AKR"],
            linestyle="--",
            color="#d62728",
            alpha=0.45,
            linewidth=1.6,
            label="Empirical Pareto Frontier",
        )

        for _, r in overall_tbl.iterrows():
            m_name = r["Method"]
            is_ours = m_name == "Bi-Bridge-RAG"
            ax.scatter(
                r["Avg-Tokens"],
                r["AKR"],
                s=230 if is_ours else 100,
                marker="*" if is_ours else "o",
                color="#d62728" if is_ours else "#1f77b4",
                edgecolors="black" if is_ours else "white",
                linewidths=0.8,
                zorder=6 if is_ours else 4,
            )
            dx, dy = offsets.get(m_name, (8, 4))
            ax.annotate(
                f"{m_name} ({r['AKR']:.1f}%)" if is_ours else m_name,
                (r["Avg-Tokens"], r["AKR"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9.2 if is_ours else 8.6,
                fontweight="bold" if is_ours else "normal",
                color="#b01214" if is_ours else "#222222",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7) if abs(dx) > 40 or abs(dy) > 12 else None,
            )
        ax.set_xlim(400, max(22500, float(overall_tbl["Avg-Tokens"].max()) * 1.12))
        ax.set_ylim(max(0.0, float(overall_tbl["AKR"].min()) - 4.0), min(100.0, float(overall_tbl["AKR"].max()) + 4.5))
        ax.set_xlabel("Average Total Tokens per Query (Prompt + Completion)")
        ax.set_ylabel("Atomic Keypoint Recall (AKR %)")
        ax.set_title("Diagnostic Accuracy vs. Inference Token Cost Pareto Frontier", fontweight="bold")
        ax.legend(loc="lower right", fontsize=9)
        plt.tight_layout()
        fig.savefig(figs_dir / "fig2_pareto_tokens_vs_akr.png", dpi=300)
        fig.savefig(figs_dir / "fig2_pareto_tokens_vs_akr.pdf")
        plt.close(fig)

    # Figure 3: Cross-Space Joint Hit vs. Decomposed Contamination (True-SMCR↓ & Ans-WMCit↓)
    if len(overall_tbl) > 0:
        fig, ax1 = plt.subplots(figsize=(11.0, 5.1))
        plot_m = overall_tbl[overall_tbl["Method"] != "Direct-LLM"].copy()
        if "Ablation-wo-ScopedReProbing" in set(df_all["method_name"]):
            wo_srp = aggregate_method_table(df_all[df_all["method_name"] == "Ablation-wo-ScopedReProbing"])
            wo_srp["Method"] = "w/o ScopedReProbing"
            plot_m = pd.concat([plot_m, wo_srp], ignore_index=True)
        x = np.arange(len(plot_m))
        w = 0.27
        b1 = ax1.bar(
            x - w,
            plot_m["Joint-Hit@10"],
            width=w,
            label="Joint-Bridge-Hit@10 (%) ↑ [Higher is Better]",
            color="#2a9d8f",
        )
        b2 = ax1.bar(
            x,
            plot_m["True-SMCR↓"],
            width=w,
            label="True Sibling-Model Contamination (True-SMCR %) ↓",
            color="#e76f51",
        )
        b3 = ax1.bar(
            x + w,
            plot_m["Ans-WMCit↓"],
            width=w,
            label="Answer Wrong-Model Citation (Ans-WMCit %) ↓",
            color="#9b2226",
        )
        for bars, bold_flag in [(b1, True), (b2, False), (b3, False)]:
            for bar in bars:
                h = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.45,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold" if bold_flag else "normal",
                )
        ax1.set_xticks(x)
        ax1.set_xticklabels(plot_m["Method"], rotation=22, ha="right")
        y_top = max(float(plot_m["Joint-Hit@10"].max()), float(plot_m["Ans-WMCit↓"].max()), float(plot_m["True-SMCR↓"].max())) + 6.5
        ax1.set_ylim(0, y_top)
        ax1.set_ylabel("Percentage (%)")
        ax1.set_title("Dual-Space Joint Hit vs. True Wrong-Model Contamination & Wrong Citation", fontweight="bold")
        ax1.legend(loc="upper left", fontsize=8.8)
        plt.tight_layout()
        fig.savefig(figs_dir / "fig3_joint_hit_vs_contamination.png", dpi=300)
        fig.savefig(figs_dir / "fig3_joint_hit_vs_contamination.pdf")
        plt.close(fig)

    # Figure 4: Two-Panel Iteration Sensitivity Curve (T_max = 1, 2, 3, 4)
    hop_map = {
        "Bi-Bridge-Hops-1": 1,
        "Bi-Bridge-Hops-2": 2,
        "Bi-Bridge-RAG": 3,
        "Bi-Bridge-Hops-4": 4,
    }
    sub_hops = df_all[df_all["method_name"].isin(hop_map.keys())].copy()
    if len(sub_hops["method_name"].unique()) >= 3:
        h_tbl = aggregate_method_table(sub_hops)
        h_tbl["MaxHops"] = h_tbl["Method"].map(hop_map)
        h_tbl = h_tbl.sort_values("MaxHops")
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
        axes[0].plot(
            h_tbl["MaxHops"], h_tbl["AKR"], marker="o", linewidth=2.5, color="#1d3557", label="Atomic Keypoint Recall AKR (%)"
        )
        axes[0].plot(
            h_tbl["MaxHops"], h_tbl["CPD-F1"], marker="s", linewidth=2.3, color="#2a9d8f", label="Coupled-Param Discovery CPD-F1 (%)"
        )
        axes[0].plot(
            h_tbl["MaxHops"], h_tbl["CJA"], marker="^", linewidth=2.1, linestyle="--", color="#e76f51", label="Stage-I Guardrail CJA (%)"
        )
        axes[0].axvline(3, linestyle=":", color="#d62728", alpha=0.75, label="Optimal 3-Hop Closure ($T_{\\max}=3$)")
        axes[0].set_xticks([1, 2, 3, 4])
        y0_min = max(0.0, min(float(h_tbl["AKR"].min()), float(h_tbl["CPD-F1"].min()), float(h_tbl["CJA"].min())) - 5.0)
        y0_max = min(100.0, max(float(h_tbl["AKR"].max()), float(h_tbl["CPD-F1"].max()), float(h_tbl["CJA"].max())) + 5.0)
        axes[0].set_ylim(y0_min, y0_max)
        axes[0].set_xlabel("Maximum Allowed Alternating Hops ($T_{\\max}$)")
        axes[0].set_ylabel("Diagnostic & Guardrail Score (%)")
        axes[0].set_title("(a) Multi-Hop Diagnostic Gain with Guardrail Stability", fontweight="bold")
        axes[0].legend(fontsize=8.2, loc="lower right")

        axes[1].plot(
            h_tbl["MaxHops"], h_tbl["Joint-Hit@10"], marker="D", linewidth=2.4, color="#2a9d8f", label="Joint-Bridge-Hit@10 (%) ↑"
        )
        axes[1].plot(
            h_tbl["MaxHops"], h_tbl["Closure@10"], marker="*", markersize=9, linewidth=2.4, color="#1d3557", label="Tier-3 3-Node Closure@10 (%) ↑"
        )
        axes[1].plot(
            h_tbl["MaxHops"], h_tbl["True-SMCR↓"], marker="v", linewidth=2.3, color="#d62728", label="True-SMCR Contamination (%) ↓"
        )
        axes[1].axvline(3, linestyle=":", color="#d62728", alpha=0.75)
        axes[1].set_xticks([1, 2, 3, 4])
        y1_max = max(float(h_tbl["Joint-Hit@10"].max()), float(h_tbl["Closure@10"].max()), float(h_tbl["True-SMCR↓"].max())) + 6.0
        axes[1].set_ylim(-1.5, y1_max)
        axes[1].set_xlabel("Maximum Allowed Alternating Hops ($T_{\\max}$)")
        axes[1].set_ylabel("Percentage (%)")
        axes[1].set_title("(b) Closed-Loop Triadic Hit vs. Sibling Contamination", fontweight="bold")
        axes[1].legend(fontsize=8.3, loc="center right")

        plt.tight_layout()
        fig.savefig(figs_dir / "fig4_hop_convergence.png", dpi=300)
        fig.savefig(figs_dir / "fig4_hop_convergence.pdf")
        plt.close(fig)

    # Figure 5: 5-Bucket Error Taxonomy & Strict Verification Pass Distribution
    if len(err_ct) > 0:
        ordered_cols = [
            "Correct",
            "Cross_Space_Bridge_Break",
            "Table_or_Curve_Retrieval_Miss",
            "Cross_Model_Contamination",
            "Arithmetic_or_Unit_Threshold_Error",
            "Reasoning_Synthesis_Incomplete",
        ]
        present_cols = [c for c in ordered_cols if c in err_ct.columns]
        err_plot = err_ct.reindex([m for m in main_methods if m in err_ct.index])[present_cols]
        col_labels = {
            "Correct": "Strictly Verified Correct",
            "Cross_Space_Bridge_Break": "Cross-Space Bridge Break",
            "Table_or_Curve_Retrieval_Miss": "Table/Curve Retrieval Miss",
            "Cross_Model_Contamination": "True Wrong-Model Contamination",
            "Arithmetic_or_Unit_Threshold_Error": "Threshold/Verdict Error",
            "Reasoning_Synthesis_Incomplete": "Synthesis Incomplete",
        }
        err_colors = ["#2a9d8f", "#e9c46a", "#8ab17d", "#e76f51", "#457b9d", "#b5838d"]
        fig, ax = plt.subplots(figsize=(10.5, 5.2))
        left = np.zeros(len(err_plot))
        y_pos = np.arange(len(err_plot))
        for c_idx, col in enumerate(present_cols):
            vals = err_plot[col].values
            ax.barh(
                y_pos,
                vals,
                left=left,
                label=col_labels.get(col, col),
                color=err_colors[c_idx % len(err_colors)],
                edgecolor="white",
                height=0.68,
            )
            for yi, v in enumerate(vals):
                if v >= 6.5:
                    ax.text(
                        left[yi] + v / 2,
                        yi,
                        f"{v:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=7.8,
                        color="white" if c_idx in (0, 3, 4) else "#222222",
                        fontweight="bold" if col == "Correct" else "normal",
                    )
            left += vals
        ax.set_yticks(y_pos)
        ax.set_yticklabels(err_plot.index)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of Evaluation Samples (%)")
        ax.set_title("Fine-Grained Error Mode Breakdown Across 450 Bilingual Verification Tasks", fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=True, fontsize=8.5)
        plt.tight_layout()
        fig.savefig(figs_dir / "fig5_error_taxonomy.png", dpi=300, bbox_inches="tight")
        fig.savefig(figs_dir / "fig5_error_taxonomy.pdf", bbox_inches="tight")
        plt.close(fig)
