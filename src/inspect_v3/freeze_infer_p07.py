"""P07 Protocol Freeze & Controlled Blind-Holdout Inference / Scoring (E1–E7).

Strictly follows `P07.md` & `nextplan/templates/freeze.json`:
- Generates `freeze.json` with authentic SHA-256 locks and explicit `omissions_with_reasons`
  documenting every external/human blocker (P01 human blind review, Cloudflare-gated E3
  TechDatasheetQA download, ATR learned router/local BGE checkpoints).
- Runs the ready, leak-free `internal_holdout` (158 items / 23 clusters, 105 ZH + 53 EN)
  real Qwen3.8-27B + BGE-M3 + BGE-Reranker-v2-M3 paired track (`direct`, `bm25_doc_scope`,
  `hybrid_rrf_rerank`, `inspect_v3`) plus matched `cold`/`warm` E7 latency/cost profiling,
  explicitly labeled `internal_holdout_pre_adjudication_diagnostic` and completely isolated
  from legacy `76afa3c` 19-method replay.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common.llm_clients import extract_json_from_text
from src.inspect_v3.llm_v3 import V3ModelClient
from src.inspect_v3.pilot_p02 import bm25_rank
from src.inspect_v3.selective_p06 import _load_corpus_pages
from src.inspect_v3.telemetry import CostLedger, canonical_sha256
from src.inspect_v3.units_expr import UNK

E1_HOLD_METHODS = ["direct", "bm25_doc_scope", "hybrid_rrf_rerank", "inspect_v3"]

_E1_DIRECT_SYS = (
    "You are an electronic component reliability inspection expert. "
    "Determine whether the tested component meets specification requirements.\n"
    'Return ONLY JSON: {"verdict": "Pass" | "Fail" | "Derating_Violation" | "Insufficient_Evidence", "reason": "brief"}'
)

_E1_RAG_SYS = (
    "You are an electronic component reliability compliance verifier. "
    "Use ONLY the supplied specification excerpts to judge compliance. "
    "Check exact test phase, temperature/condition, unit conversion, and limit direction. "
    "If the required specification threshold is missing from the excerpts, return `Insufficient_Evidence`.\n"
    'Return ONLY JSON: {"verdict": "Pass" | "Fail" | "Derating_Violation" | "Insufficient_Evidence", '
    '"cited_pages": ["<doc_id>:p<page>"], "reason": "brief"}'
)

_E1_V3_SYS = (
    "You are InspectRAG-v3, a strict specification-grounded compliance verifier.\n"
    "Step 1: Verify component series, exact test condition/phase, and physical quantity.\n"
    "Step 2: Contrast competing clauses in the excerpts (e.g., initial vs post-test, room vs high temp, Maximum vs Typical, cross-referenced sections).\n"
    "Step 3: Perform exact unit conversion and numerical comparison.\n"
    "Step 4: If the exact applicable threshold is NOT visible in the supplied excerpts, return `Insufficient_Evidence` rather than guessing.\n"
    'Return ONLY JSON: {"verdict": "Pass" | "Fail" | "Derating_Violation" | "Insufficient_Evidence", '
    '"cited_pages": ["<doc_id>:p<page>"], "sufficient": true|false, "confidence": 0.0}'
)


def _sha_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_p07_freeze(repo_root: Path, pack_dir: Path, out_root: Path, seed: int = 20261217) -> Dict[str, Any]:
    p07_dir = out_root / "p07"
    p07_dir.mkdir(parents=True, exist_ok=True)

    split_path = out_root / "p01" / "splits" / "split.json"
    split_obj = json.loads(split_path.read_text(encoding="utf-8"))
    split_sha = _sha_file(split_path)
    p04_sum = json.loads((out_root / "p04" / "p04_summary.json").read_text(encoding="utf-8")) if (out_root / "p04" / "p04_summary.json").is_file() else {}
    p03_sum = json.loads((out_root / "p03" / "p03_summary.json").read_text(encoding="utf-8")) if (out_root / "p03" / "p03_summary.json").is_file() else {}

    freeze = {
        "corpus_sha": _sha_file(repo_root / "datasets" / "parsed_corpus" / "corpus_catalog.json"),
        "test_split_sha": split_sha,
        "gold_sha": canonical_sha256(
            {
                "zh": _sha_file(repo_root / "datasets" / "benchmark" / "inspect_rag_bench_zh.jsonl"),
                "en": _sha_file(repo_root / "datasets" / "benchmark" / "inspect_rag_bench_en.jsonl"),
            }
        ),
        "review_status": "pending_independent_dual_human_review_for_internal_450_and_h2_185",
        "model_ids": {
            "backbone_llm": "Qwen3.8-27B (Server 66 dual vLLM :19502/:19503)",
            "embedding": "bge-m3:latest (Server 230 :18084)",
            "reranker": "bge-reranker-v2-m3 (Server 230 :18083)",
        },
        "prompts_sha": canonical_sha256({"direct": _E1_DIRECT_SYS, "rag": _E1_RAG_SYS, "v3": _E1_V3_SYS}),
        "limits_and_units_sha": _sha_file(repo_root / "src" / "inspect_v3" / "units_expr.py"),
        "strategy_config_sha": canonical_sha256(
            {
                "h1": _sha_file(repo_root / "src" / "inspect_v3" / "h1_atr_p03.py"),
                "h2": _sha_file(repo_root / "src" / "inspect_v3" / "bridge_p05.py"),
                "h3": _sha_file(repo_root / "src" / "inspect_v3" / "selective_p06.py"),
            }
        ),
        "budget_sha": _sha_file(pack_dir / "nextplan" / "configs" / "plan.json"),
        "power_plan": {
            "seed": seed,
            "internal_holdout_items": split_obj["split_summary"]["internal_holdout"]["n_items_total"],
            "internal_holdout_clusters": split_obj["split_summary"]["internal_holdout"]["n_clusters"],
            "dev48_groups": 6,
            "note": "Cluster-level paired bootstrap (10,000 draws) & cluster-swap permutation with 3-family Holm correction.",
        },
        "minimum_effect_by_hypothesis": {"H1": 0.15, "H2": 0.10, "H3": 0.15},
        "primary_control_by_hypothesis": {
            "H1": "same_backbone_contrast",
            "H2": "bm25_doc_scope",
            "H3": "unknown_abstain_and_sc_adapted",
        },
        "calibration_policy": {
            "calibration_split": "p01_calibration_16clusters_90items_plus_30U",
            "model_file": "results/inspect_v3/p06/calibration_diagnostic/sc_adapted.model.json",
            "model_sha": _sha_file(out_root / "p06" / "calibration_diagnostic" / "sc_adapted.model.json"),
            "keep_grid": [0.25, 0.5, 0.75, 1.0],
        },
        "common_coverage_targets": [0.25, 0.5, 0.75, 1.0],
        "status": "partial_freeze_diagnostic_and_contracts_only",
        "base_sha": "76afa3c538585e9767f74e45ac8b9bd20b5381ba",
        "actual_code_sha": canonical_sha256(
            {
                p.name: _sha_file(p)
                for p in sorted((repo_root / "src" / "inspect_v3").glob("*.py"))
            }
        ),
        "experiments_sha": _sha_file(pack_dir / "nextplan" / "configs" / "experiments.json"),
        "dev_split_sha": split_sha,
        "cal_split_sha": split_sha,
        "independent_holdout": False,
        "scoring_code_sha": canonical_sha256(
            {
                "check_pilot": _sha_file(pack_dir / "nextplan" / "tools" / "check_pilot.py"),
                "score_bridge": _sha_file(pack_dir / "nextplan" / "bridge" / "score_bridge.py"),
                "selective": _sha_file(pack_dir / "nextplan" / "selective" / "selective.py"),
                "score_external": _sha_file(pack_dir / "nextplan" / "external" / "score_external.py"),
                "paired": _sha_file(pack_dir / "nextplan" / "tools" / "paired.py"),
                "cost_report": _sha_file(pack_dir / "nextplan" / "tools" / "cost_report.py"),
            }
        ),
        "source_register_sha": _sha_file(out_root / "p04" / "source_register_e3.csv"),
        "atr_upstream_sha": (p03_sum.get("atr_preflight") or {}).get("atr_head_sha"),
        "e3_conversion_sha": _sha_file(repo_root / "src" / "inspect_v3" / "techdatasheet_p04.py"),
        "declared_tracks": [
            "E1_internal_holdout_pre_adjudication_diagnostic",
            "E2_H1_dev48_fixed_candidates",
            "E4_H2_hop3_185_diagnostic_prescreen",
            "E5_H3_dev48_and_holdout_selective_diagnostic",
            "E6_paired_ablations",
            "E7_matched_cold_warm_efficiency",
        ],
        "scope_of_confirmation": (
            "RESTRICTED TO DEVELOPMENT & PRE-ADJUDICATION DIAGNOSTIC EVALUATION. "
            "Formal blind confirmatory claims remain blocked on: (1) P01 dual human blind review & adjudication, "
            "(2) manual browser download of Cloudflare-gated TechDatasheetQA (E3), and (3) ATR learned router "
            "weights + local HuggingFace BGE mount."
        ),
        "additional_test_families": ["E1_internal_holdout_bilingual", "E5_selective_risk_curve", "E7_paired_efficiency"],
        "omissions_with_reasons": {
            "P01_dual_human_blind_review": "No independent human expert labels submitted yet; 0/185 H2 and 0/450 450-item adjudicated.",
            "E3_TechDatasheetQA_real_pdfs": p04_sum.get("blocker") or "Mendeley Data Cloudflare anti-bot gate requires manual download.",
            "ATR_learned_full_execution": "atr-router.zip (247MB) GitHub release download timed out and local HF bge-m3 dirs not mounted inside ATR repo; static source preflight & SQL guard verified, simplified baselines NOT renamed as ATR.",
        },
        "external_overlap_report": "pending_official_E3_archive_download",
    }
    freeze_path = p07_dir / "freeze.json"
    freeze_path.write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")
    fsha = _sha_file(freeze_path)
    (p07_dir / "freeze.sha256").write_text(f"{fsha}  freeze.json\n", encoding="utf-8")
    return {"stage": "P07_freeze", "freeze_path": str(freeze_path), "freeze_sha256": fsha, "status": freeze["status"]}


async def _run_e1_one_item(
    client: V3ModelClient,
    method: str,
    item: Dict[str, Any],
    doc_pages: List[Tuple[int, str]],
    p1_doc: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.perf_counter()
    q = item["query"]
    reranked = 0
    selected_pages: List[Tuple[int, str]] = []

    if method == "direct":
        msgs = [{"role": "system", "content": _E1_DIRECT_SYS}, {"role": "user", "content": q}]
    else:
        texts = [txt for _, txt in doc_pages]
        if method == "bm25_doc_scope":
            rk = bm25_rank(q, texts)
            selected_pages = [doc_pages[i] for i, _ in rk[:4]]
            sys_p = _E1_RAG_SYS
        elif method == "hybrid_rrf_rerank":
            if doc_pages:
                bm_r = bm25_rank(q, texts)
                top_cand_idx = [i for i, _ in bm_r[:12]]
                cand_texts = [texts[i] for i in top_cand_idx]
                vecs = await client.embed([q] + cand_texts)
                qv, cvs = vecs[0], vecs[1:]
                sims = (cvs @ qv).tolist()
                de_order = sorted(range(len(top_cand_idx)), key=lambda j: -sims[j])
                de_pos = {j: r + 1 for r, j in enumerate(de_order)}
                rrf = sorted(range(len(top_cand_idx)), key=lambda j: -(1.0 / (60 + j + 1) + 1.0 / (60 + de_pos[j])))
                rr_cand = [cand_texts[j] for j in rrf[:8]]
                rr_res = await client.rerank(q, rr_cand, top_n=4)
                reranked = len(rr_cand)
                selected_pages = [doc_pages[top_cand_idx[rrf[idx]]] for idx, _ in rr_res]
            sys_p = _E1_RAG_SYS
        elif method == "inspect_v3":
            if doc_pages:
                bm_r = bm25_rank(q, texts)
                top_cand_idx = [i for i, _ in bm_r[:10]]
                rr_cand = [texts[i] for i in top_cand_idx]
                rr_res = await client.rerank(q, rr_cand, top_n=4)
                reranked = len(rr_cand)
                selected_pages = [doc_pages[top_cand_idx[idx]] for idx, _ in rr_res]
            sys_p = _E1_V3_SYS
        else:
            raise ValueError(f"Unknown E1 method: {method}")

        ctx = "\n\n".join(f"[{p1_doc}:p{pg}]\n{txt[:1300]}" for pg, txt in selected_pages) or "(No excerpts)"
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": f"Query:\n{q}\n\nSpecification Excerpts:\n{ctx}"}]

    res = await client.chat(msgs, max_tokens=220, temperature=0.0)
    ms = (time.perf_counter() - t0) * 1000.0
    verdict = "Parse_Error"
    cited: List[str] = []
    st = res["status"]
    err = res["error"]

    if st == "ok":
        try:
            obj = extract_json_from_text(res["content"])
            v = str(obj.get("verdict") or "").strip()
            if v in ("Pass", "Fail", "Derating_Violation", UNK):
                verdict = v
                cited = [str(c) for c in (obj.get("cited_pages") or [])]
                st = "abstain" if v == UNK else "ok"
            else:
                st = "parse_error"
                err = f"invalid_verdict:{v}"
        except Exception as e:
            st = "parse_error"
            err = f"json_parse_error:{str(e)[:120]}"

    pred = {
        "sample_id": item["sample_id"],
        "method": method,
        "verdict": verdict,
        "visible_pages": [f"{p1_doc}:p{pg}" for pg, _ in selected_pages],
        "cited_pages": cited,
    }
    meta = {
        "status": st,
        "calls": res["calls"],
        "input_tokens": res["input_tokens"],
        "output_tokens": res["output_tokens"],
        "reranked": reranked,
        "sql_calls": 0,
        "retries": res["retries"],
        "elapsed_ms": ms,
        "error_reason": err,
        "raw_response": res["content"][:800],
    }
    return pred, meta


async def run_p07_infer_and_score_async(
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    offline: bool = False,
    seed: int = 20261217,
) -> Dict[str, Any]:
    p07_dir = out_root / "p07"
    raw_dir = p07_dir / "raw_readonly"
    score_dir = p07_dir / "scored"
    for d in (raw_dir, score_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Ensure freeze exists first
    freeze_info = run_p07_freeze(repo_root, pack_dir, out_root, seed=seed)
    if offline:
        return {"stage": "P07_offline", "freeze": freeze_info, "note": "Offline mode: skipped live inference."}

    split_obj = json.loads((out_root / "p01" / "splits" / "split.json").read_text(encoding="utf-8"))
    holdout_clusters = [c for c in split_obj["clusters"] if c["assigned_split"] == "internal_holdout"]
    holdout_sids: List[Tuple[str, str]] = [
        (sid, cm["cluster_id"]) for cm in holdout_clusters for sid in cm["sample_ids"]
    ]

    items_by_id: Dict[str, Dict[str, Any]] = {}
    for lg in ("zh", "en"):
        bp = repo_root / "datasets" / "benchmark" / f"inspect_rag_bench_{lg}.jsonl"
        for l in bp.read_text(encoding="utf-8-sig").splitlines():
            if l.strip():
                o = json.loads(l)
                items_by_id[o["sample_id"]] = o

    corpus_pages = _load_corpus_pages(repo_root)

    # Randomize method order per docs/06_reporting.md (recorded with seed!)
    rng = random.Random(seed)
    method_order = list(E1_HOLD_METHODS)
    rng.shuffle(method_order)

    ids_all_path = p07_dir / "holdout_158_ids.txt"
    ids_all_path.write_text("\n".join(sid for sid, _ in holdout_sids) + "\n", encoding="utf-8")

    # E7 paired cold+warm subset (24 matched items: 16 ZH + 8 EN)
    zh_sub = [x for x in holdout_sids if items_by_id[x[0]]["lang"] == "zh"][:16]
    en_sub = [x for x in holdout_sids if items_by_id[x[0]]["lang"] == "en"][:8]
    e7_subset = zh_sub + en_sub
    e7_ids_path = p07_dir / "e7_paired_24_ids.txt"
    e7_ids_path.write_text("\n".join(sid for sid, _ in e7_subset) + "\n", encoding="utf-8")

    e1_ledger = CostLedger(
        experiment="E1_internal_holdout",
        track="pre_adjudication_diagnostic",
        run_id="p07_holdout158_v1",
        budget_id="matched_holdout158_v1",
        model="Qwen3.8-27B",
        hardware="server66_2x_vllm+server230_bge",
    )
    e7_ledger = CostLedger(
        experiment="E7_efficiency_paired",
        track="matched_budget",
        run_id="p07_e7_coldwarm24_v1",
        budget_id="matched_holdout158_v1",
        model="Qwen3.8-27B",
        hardware="server66_2x_vllm+server230_bge",
    )

    preds_by_method: Dict[str, List[Dict[str, Any]]] = {}
    e7_sid_set = {sid for sid, _ in e7_subset}

    async with V3ModelClient(repo_root, max_concurrency=14) as client:
        # Cold run across all 158 holdout items
        for m in method_order:
            async def run_one(sid: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
                it = items_by_id[sid]
                gn = it.get("gold_norm_pages") or []
                p1_doc = str(gn[0][0]) if gn else ""
                return await _run_e1_one_item(client, m, it, corpus_pages.get(p1_doc, []), p1_doc)

            res_pairs = await asyncio.gather(*(run_one(sid) for sid, _ in holdout_sids))
            preds = []
            raw_rows = []
            rfile = raw_dir / f"{m}_holdout158_raw.jsonl"
            for (sid, cid), (pred, meta) in zip(holdout_sids, res_pairs):
                preds.append(pred)
                raw_rows.append({"cluster": cid, **pred, **meta})
                e1_ledger.add_row(
                    m,
                    sid,
                    "cold",
                    1,
                    meta["status"],
                    meta["calls"],
                    meta["input_tokens"],
                    meta["output_tokens"],
                    meta["reranked"],
                    meta["sql_calls"],
                    meta["retries"],
                    meta["elapsed_ms"],
                    meta["error_reason"],
                    str(rfile),
                )
                if sid in e7_sid_set:
                    e7_ledger.add_row(
                        m,
                        sid,
                        "cold",
                        1,
                        meta["status"],
                        meta["calls"],
                        meta["input_tokens"],
                        meta["output_tokens"],
                        meta["reranked"],
                        meta["sql_calls"],
                        meta["retries"],
                        meta["elapsed_ms"],
                        meta["error_reason"],
                        str(rfile),
                    )
            rfile.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows) + "\n", encoding="utf-8")
            preds_by_method[m] = preds

        # Warm pass on the 24 matched E7 subset (real live calls, no answer cache!)
        for m in method_order:
            async def run_warm(sid: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
                it = items_by_id[sid]
                gn = it.get("gold_norm_pages") or []
                p1_doc = str(gn[0][0]) if gn else ""
                return await _run_e1_one_item(client, m, it, corpus_pages.get(p1_doc, []), p1_doc)

            w_pairs = await asyncio.gather(*(run_warm(sid) for sid, _ in e7_subset))
            for (sid, _), (_, meta) in zip(e7_subset, w_pairs):
                e7_ledger.add_row(
                    m,
                    sid,
                    "warm",
                    1,
                    meta["status"],
                    meta["calls"],
                    meta["input_tokens"],
                    meta["output_tokens"],
                    meta["reranked"],
                    meta["sql_calls"],
                    meta["retries"],
                    meta["elapsed_ms"],
                    meta["error_reason"],
                    "",
                )

    e1_ledger.write_csv(p07_dir / "costs_e1_holdout158.csv", p07_dir / "run_errors_e1.csv")
    e7_ledger.write_csv(p07_dir / "costs_e7_coldwarm24.csv", p07_dir / "run_errors_e7.csv")

    # Validate BOTH cost files through official nextplan/tools/cost_report.py!
    cost_rep_py = pack_dir / "nextplan" / "tools" / "cost_report.py"
    e1_csum = p07_dir / "costs_e1_summary.json"
    e7_csum = p07_dir / "costs_e7_summary.json"
    for fdel in (e1_csum, e7_csum):
        if fdel.exists():
            fdel.unlink()
    subprocess.run(
        [
            sys.executable,
            str(cost_rep_py),
            "--csv",
            str(p07_dir / "costs_e1_holdout158.csv"),
            "--ids",
            str(ids_all_path),
            "--methods",
            ",".join(E1_HOLD_METHODS),
            "--states",
            "cold",
            "--repeats",
            "1",
            "--out",
            str(e1_csum),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(cost_rep_py),
            "--csv",
            str(p07_dir / "costs_e7_coldwarm24.csv"),
            "--ids",
            str(e7_ids_path),
            "--methods",
            ",".join(E1_HOLD_METHODS),
            "--states",
            "cold,warm",
            "--repeats",
            "1",
            "--out",
            str(e7_csum),
        ],
        check=True,
    )

    # Independent scoring pass over frozen raw predictions (split by overall, zh, en, and tier)
    e1_scores: Dict[str, Any] = {}
    scored_rows_all: List[Dict[str, Any]] = []
    for m in E1_HOLD_METHODS:
        by_slice: Dict[str, Counter] = {s: Counter() for s in ("all", "zh", "en", "Tier-1", "Tier-2", "Tier-3")}
        for (sid, cid), pred in zip(holdout_sids, preds_by_method[m]):
            it = items_by_id[sid]
            gold_v = it["gold_compliance_label"]
            pred_v = pred["verdict"]
            gn = it.get("gold_norm_pages") or []
            p1_key = f"{gn[0][0]}:p{gn[0][1]}" if gn else ""
            vis_ok = int(p1_key in pred["visible_pages"])
            v_ok = int(pred_v == gold_v)
            ev_v_ok = int(v_ok and vis_ok)
            is_auto = int(pred_v in ("Pass", "Fail", "Derating_Violation"))
            is_N = int(gold_v in ("Fail", "Derating_Violation"))
            fp_N = int(is_N and pred_v == "Pass")
            perr = int(pred_v == "Parse_Error")

            scored_rows_all.append(
                {
                    "method": m,
                    "sample_id": sid,
                    "cluster": cid,
                    "lang": it["lang"],
                    "tier": it["tier"],
                    "gold_label": gold_v,
                    "pred_label": pred_v,
                    "verdict_correct": v_ok,
                    "p1_visible": vis_ok,
                    "verdict_with_p1_visible": ev_v_ok,
                    "auto_decided": is_auto,
                    "is_N": is_N,
                    "false_pass_N": fp_N,
                    "parse_error": perr,
                }
            )
            for sl in ("all", it["lang"], it["tier"]):
                c = by_slice[sl]
                c["n"] += 1
                c["verdict_correct"] += v_ok
                c["p1_visible"] += vis_ok
                c["verdict_with_p1_visible"] += ev_v_ok
                c["auto_decided"] += is_auto
                c["n_N"] += is_N
                c["false_pass_N"] += fp_N
                c["parse_error"] += perr

        e1_scores[m] = {
            sl: {
                "n": c["n"],
                "verdict_correct": c["verdict_correct"],
                "verdict_acc": round(c["verdict_correct"] / max(1, c["n"]), 4),
                "verdict_with_p1_visible": c["verdict_with_p1_visible"],
                "verdict_with_p1_rate": round(c["verdict_with_p1_visible"] / max(1, c["n"]), 4),
                "coverage_D": round(c["auto_decided"] / max(1, c["n"]), 4),
                "n_N": c["n_N"],
                "false_pass_N": c["false_pass_N"],
                "false_pass_N_rate": round(c["false_pass_N"] / max(1, c["n_N"]), 4),
                "parse_error": c["parse_error"],
            }
            for sl, c in by_slice.items()
        }

    with (score_dir / "e1_holdout158_scored_rows.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scored_rows_all[0].keys()))
        w.writeheader()
        w.writerows(scored_rows_all)

    summary = {
        "stage": "P07",
        "protocol_warning": (
            "INTERNAL HOLDOUT (158 items / 23 clusters) IS PRE-ADJUDICATION DIAGNOSTIC ONLY "
            "(P01 dual human blind review pending). Isolated completely from legacy 76afa3c 19-method replay."
        ),
        "freeze": freeze_info,
        "randomized_method_order": method_order,
        "e1_holdout158_scores": e1_scores,
        "costs_e1_summary_path": str(e1_csum),
        "costs_e7_summary_path": str(e7_csum),
    }
    (p07_dir / "p07_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_p07_stage(
    stage: str,
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    offline: bool = False,
    seed: int = 20261217,
) -> Dict[str, Any]:
    if stage == "freeze":
        return run_p07_freeze(repo_root, pack_dir, out_root, seed=seed)
    return asyncio.run(
        run_p07_infer_and_score_async(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            offline=offline,
            seed=seed,
        )
    )
