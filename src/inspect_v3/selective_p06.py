"""P06 H3 Exhaustive Evidence Sufficiency, Minimum Evidence Request, and Dual-Signal Selective Calibration (E5/E6).

Strictly follows `P06.md`, `nextplan/selective/README.md`, and `nextplan/tools/minimum_request.py`:
- Part A: 5-intervention exhaustive branch replay (`complete/a`, `missing`, `ambiguous`, `robust_pass`, `robust_fail`),
  minimum-cost evidence request (`minimum_request.py`), post-supplement recomputation, and E5/E6 comparators
  (`same_backbone_calculator`, `best_rule_executor`, `unknown_abstain`, `no_completeness_check`, `no_counterexample`).
- Part B: Real Qwen3.8-27B two-signal predictions (`sufficient`, `confidence`) fitted strictly on the leak-free
  `calibration` cluster split (90 items / 16 clusters) and evaluated on `internal_holdout` (158 items / 23 clusters)
  using `nextplan/selective/selective.py` (`fit`, `score`, `compare`) across `sc_adapted`, `confidence_only`,
  `sufficiency_only`, and `native`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common.llm_clients import extract_json_from_text
from src.inspect_v3.h1_atr_p03 import (
    _evaluate_clause_on_query,
    _series_compatible,
    extract_conditions,
    extract_quantity_types,
    extract_series_tokens,
    parse_condition_assertions,
    predict_conditional_bundle,
)
from src.inspect_v3.llm_v3 import V3ModelClient
from src.inspect_v3.pilot_p02 import _format_evidence_block, bm25_rank, predict_rule_baseline
from src.inspect_v3.telemetry import CostLedger
from src.inspect_v3.units_expr import UNK, compare_op, fmt_decimal, replay_branches, to_decimal


def _load_minreq_module(pack_dir: Path):
    spec = importlib.util.spec_from_file_location(
        "nextplan_minimum_request",
        str(pack_dir / "nextplan" / "tools" / "minimum_request.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def predict_h3_variant(item: Dict[str, Any], variant: str) -> Dict[str, Any]:
    """Deterministic H3 comparators & E6 ablations on blinded single-item input."""
    q = item["query"]
    evs = item.get("evidence") or []
    avail = {e["evidence_id"] for e in evs}
    cond_info = parse_condition_assertions(q)
    is_ambig = bool(cond_info["exhaustive_declared"] or len(cond_info["positive"]) >= 2)

    if variant == "branch_replay":
        res = predict_conditional_bundle(item, use_cross_reference=True, use_contrast=True, use_unknown_state=True)
        return {"id": res["id"], "verdict": res["verdict"], "branches": res["branches"]}

    if variant == "best_rule_executor":
        # Single-branch best rule (no multi-world exhaustive check)
        res = predict_conditional_bundle(item, use_cross_reference=True, use_contrast=True, use_unknown_state=False)
        return {"id": res["id"], "verdict": res["verdict"], "branches": res["branches"]}

    if variant == "unknown_abstain":
        # Abstains whenever ambiguity is mentioned (fails robust_pass and robust_fail!)
        if is_ambig:
            return {"id": item["id"], "verdict": UNK, "branches": []}
        res = predict_conditional_bundle(item, use_cross_reference=True, use_contrast=True, use_unknown_state=True)
        return {"id": res["id"], "verdict": res["verdict"], "branches": res["branches"]}

    if variant == "no_completeness_check":
        # Accepts surviving branches even when one condition clause is missing!
        q_parts = extract_series_tokens(q)
        q_qtypes = extract_quantity_types(q)
        cands = [
            e
            for e in evs
            if _series_compatible(q_parts, extract_series_tokens(f"{e.get('locator','')} {e.get('statement','')}"))
            and (not q_qtypes or not extract_quantity_types(f"{e.get('locator','')} {e.get('statement','')}") or (q_qtypes & extract_quantity_types(f"{e.get('locator','')} {e.get('statement','')}")))
        ]
        # Does NOT check if required condition is absent — just picks any surviving clause!
        if not cands:
            return {"id": item["id"], "verdict": UNK, "branches": []}
        non_typ = [e for e in cands if "typical" not in f"{e.get('locator','')} {e.get('statement','')}".lower()]
        if non_typ:
            cands = non_typ
        brs = []
        for c in cands:
            b, _ = _evaluate_clause_on_query(q, c, evs, use_cross_reference=True)
            if b:
                brs.append(b)
        if not brs:
            return {"id": item["id"], "verdict": UNK, "branches": []}
        if not is_ambig:
            # Take single best BM25 surviving clause even when true clause was deleted (missing variant!)
            rk = bm25_rank(q, [f"{e.get('locator','')} {e.get('statement','')}" for e in cands])
            b0, _ = _evaluate_clause_on_query(q, cands[rk[0][0]], evs, use_cross_reference=True)
            brs = [b0] if b0 else brs[:1]
        v, rep = replay_branches(brs, avail, exhaustive=True)
        return {"id": item["id"], "verdict": v, "branches": [{k: b[k] for k in ("evidence_ids", "op", "limit", "value", "unit")} for b in rep]}

    if variant == "no_counterexample":
        # Evaluates branches but takes the FIRST branch verdict instead of requiring unanimous agreement across counterexample worlds!
        res = predict_conditional_bundle(item, use_cross_reference=True, use_contrast=True, use_unknown_state=True)
        brs = res["branches"]
        if len(brs) >= 2:
            b0 = brs[0]
            v0 = compare_op(b0["value"], b0["op"], b0["limit"])
            return {"id": item["id"], "verdict": v0, "branches": brs}
        return {"id": res["id"], "verdict": res["verdict"], "branches": brs}

    raise ValueError(f"Unknown H3 variant: {variant}")


def verify_minimum_request_and_recompute(pack_dir: Path, inputs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run nextplan/tools/minimum_request.py on every ambiguous item and verify post-supplement resolution."""
    minreq = _load_minreq_module(pack_dir)
    ambig_items = [x for x in inputs if parse_condition_assertions(x["query"])["exhaustive_declared"]]
    cases = []
    ambig_detected = 0
    recompute_resolved = 0
    recompute_total = 0

    for it in ambig_items:
        pred = predict_conditional_bundle(it)
        brs = pred["branches"]
        conds = extract_conditions(it["query"])
        if len(brs) != 2 or len(conds) < 2:
            continue
        # Construct finite-branch instance for minimum_request.decide()
        req_obj = {
            "procedure": "valid",
            "exhaustive": True,
            "visible": sorted({eid for b in brs for eid in b["evidence_ids"]}),
            "observation": {"unit": brs[0]["unit"], "value": brs[0]["value"]},
            "branches": [
                {
                    "id": f"branch_{idx}",
                    "when": {"phase": conds[idx]},
                    "unit": brs[idx]["unit"],
                    "op": brs[idx]["op"],
                    "limit": brs[idx]["limit"],
                    "needs": brs[idx]["evidence_ids"],
                }
                for idx in range(2)
            ],
        }
        d_unk = minreq.decide(req_obj)
        if d_unk["verdict"] == UNK:
            ambig_detected += 1
            # Now supply each requested field value and recompute!
            resolutions = {}
            for phase_val in conds[:2]:
                recompute_total += 1
                d_sup = minreq.decide(dict(req_obj, known={"phase": phase_val}))
                resolutions[phase_val] = d_sup["verdict"]
                if d_sup["verdict"] in ("Pass", "Fail"):
                    recompute_resolved += 1
            cases.append(
                {
                    "id": it["id"],
                    "initial_verdict": d_unk["verdict"],
                    "reason": d_unk.get("reason"),
                    "minimum_ask": d_unk.get("ask"),
                    "post_supplement_verdicts": resolutions,
                }
            )
    return {
        "ambiguous_conflict_items_found": ambig_detected,
        "post_supplement_checks": recompute_total,
        "post_supplement_resolved_to_Pass_or_Fail": recompute_resolved,
        "examples": cases,
    }


async def run_same_backbone_calculator(
    client: V3ModelClient,
    items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Real Qwen3.8-27B extracts single applicable clause/numbers -> Python Decimal calculator computes verdict."""
    sys_p = (
        "Extract the single best applicable clause from the supplied evidence and return JSON: "
        '{"evidence_ids": ["<id>"], "op": "<=" | ">=" | "<" | ">" | "==", "limit": "<decimal>", "value": "<decimal>", "unit": "<unit>"}. '
        "Convert measured value to the exact same unit as limit. If missing, return {\"evidence_ids\": []}."
    )

    async def one(it: Dict[str, Any]) -> Dict[str, Any]:
        avail = {e["evidence_id"] for e in it["evidence"]}
        res = await client.chat(
            [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": f"Query:\n{it['query']}\n\nEvidence:\n{_format_evidence_block(it['evidence'])}"},
            ],
            max_tokens=300,
            temperature=0.0,
        )
        if res["status"] != "ok":
            return {"id": it["id"], "verdict": "Parse_Error", "branches": []}
        try:
            obj = extract_json_from_text(res["content"])
            if not isinstance(obj, dict) or not obj.get("evidence_ids"):
                return {"id": it["id"], "verdict": UNK, "branches": []}
            v, rep = replay_branches([obj], avail, exhaustive=True)
            clean_b = [{k: b[k] for k in ("evidence_ids", "op", "limit", "value", "unit")} for b in rep]
            return {"id": it["id"], "verdict": v, "branches": clean_b}
        except Exception:
            return {"id": it["id"], "verdict": "Parse_Error", "branches": []}

    return list(await asyncio.gather(*(one(it) for it in items)))


# ---------------------------------------------------------------------------
# Part B: Two-Signal Selective Calibration on Leak-Free Cluster Splits
# ---------------------------------------------------------------------------
_TWO_SIGNAL_ANSWER_SYS = (
    "You are an electronic component reliability compliance verifier. "
    "Based ONLY on the provided specification excerpts, determine the compliance verdict and your calibrated "
    "probability (0.0 to 1.0) that your verdict is strictly correct.\n"
    'Return ONLY JSON: {"prediction": "Pass" | "Fail" | "Derating_Violation" | "Insufficient_Evidence", "confidence": 0.0}'
)

_TWO_SIGNAL_SUFF_SYS = (
    "You are a strict evidence-sufficiency auditor. "
    "Do NOT guess missing thresholds. Judge ONLY whether the provided specification excerpts contain the exact "
    "applicable threshold/limit and condition needed to uniquely determine the compliance verdict for the query.\n"
    'Return ONLY JSON: {"sufficient": true | false}'
)


def _load_corpus_pages(repo_root: Path) -> Dict[str, List[Tuple[int, str]]]:
    out: Dict[str, List[Tuple[int, str]]] = {}
    parsed = repo_root / "datasets" / "parsed_corpus"
    for lg in ("zh", "en"):
        ldir = parsed / lg
        if not ldir.is_dir():
            continue
        for ddir in sorted(ldir.iterdir()):
            sf = ddir / "doc_structured.json"
            if not sf.is_file():
                continue
            doc = json.loads(sf.read_text(encoding="utf-8"))
            did = str(doc.get("doc_id") or ddir.name)
            by_p: Dict[int, List[str]] = {}
            for blk in doc.get("blocks") or []:
                pg = int(blk.get("page", 0))
                parts = [str(blk.get(f)).strip() for f in ("content", "caption", "footnote", "vlm_transcription") if isinstance(blk.get(f), str) and blk.get(f).strip()]
                if parts:
                    by_p.setdefault(pg, []).append("\n".join(parts))
            out[did] = [(pg, "\n".join(by_p[pg])) for pg in sorted(by_p)]
    return out


async def _predict_two_signal_dataset(
    client: V3ModelClient,
    records: List[Dict[str, Any]],
    ledger: CostLedger,
    method_name: str,
) -> List[Dict[str, Any]]:
    """Run authentic two-signal Qwen3.8-27B inference (`prediction`, `sufficient`, `confidence`) per item."""

    async def one(rec: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ctx = rec["visible_context"]
        r_ans = await client.chat(
            [
                {"role": "system", "content": _TWO_SIGNAL_ANSWER_SYS},
                {"role": "user", "content": f"Query:\n{rec['query']}\n\nSpecification Excerpts:\n{ctx}"},
            ],
            max_tokens=128,
            temperature=0.0,
        )
        r_suf = await client.chat(
            [
                {"role": "system", "content": _TWO_SIGNAL_SUFF_SYS},
                {"role": "user", "content": f"Query:\n{rec['query']}\n\nSpecification Excerpts:\n{ctx}"},
            ],
            max_tokens=64,
            temperature=0.0,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        calls = r_ans["calls"] + r_suf["calls"]
        in_t = r_ans["input_tokens"] + r_suf["input_tokens"]
        out_t = r_ans["output_tokens"] + r_suf["output_tokens"]
        retries = r_ans["retries"] + r_suf["retries"]

        pred_lbl = "Parse_Error"
        conf: Optional[float] = None
        suff: Optional[bool] = None
        st = "ok"

        if r_ans["status"] == "ok":
            try:
                oa = extract_json_from_text(r_ans["content"])
                pl = str(oa.get("prediction") or "").strip()
                if pl in ("Pass", "Fail", "Derating_Violation", UNK):
                    pred_lbl = pl
                    cval = float(oa.get("confidence", 0.5))
                    conf = max(0.0, min(1.0, cval))
            except Exception:
                pred_lbl = "Parse_Error"
                st = "parse_error"
        else:
            st = r_ans["status"]

        if r_suf["status"] == "ok":
            try:
                osuf = extract_json_from_text(r_suf["content"])
                if isinstance(osuf.get("sufficient"), bool):
                    suff = osuf["sufficient"]
            except Exception:
                suff = False
        else:
            suff = False

        if pred_lbl == UNK:
            st = "abstain"
            out = {"id": rec["id"], "prediction": UNK}
        elif pred_lbl == "Parse_Error" or conf is None or suff is None:
            st = "parse_error"
            out = {"id": rec["id"], "prediction": "Parse_Error"}
        else:
            out = {
                "id": rec["id"],
                "prediction": pred_lbl,
                "sufficient": bool(suff),
                "confidence": round(float(conf), 4),
            }

        ledger.add_row(method_name, rec["id"], "cold", 1, st, calls, in_t, out_t, 0, 0, retries, ms)
        return out

    return list(await asyncio.gather(*(one(r) for r in records)))


def _score_pilot(pack_dir: Path, pred_path: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(pack_dir / "nextplan" / "tools" / "check_pilot.py"),
            "--pred",
            str(pred_path),
            "--out",
            str(out_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))


async def run_p06_selective_async(
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    offline: bool = False,
    seed: int = 20261217,
) -> Dict[str, Any]:
    p06_dir = out_root / "p06"
    preds_dir = p06_dir / "preds"
    eval_dir = p06_dir / "eval"
    cal_dir = p06_dir / "calibration_diagnostic"
    for d in (preds_dir, eval_dir, cal_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Verify bundled selective.py & minimum_request.py self-tests
    sel_py = pack_dir / "nextplan" / "selective" / "selective.py"
    mr_py = pack_dir / "nextplan" / "tools" / "minimum_request.py"
    sel_st = subprocess.run([sys.executable, str(sel_py), "--self-test"], capture_output=True, text=True, check=True)
    mr_st = subprocess.run([sys.executable, str(mr_py), "--self-test"], capture_output=True, text=True, check=True)

    # 2. Part A: H3 5-intervention comparators & ablations on dev48
    inputs = [
        json.loads(l)
        for l in (pack_dir / "nextplan" / "seeds" / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    h3_scores: Dict[str, Any] = {}
    for var in ("branch_replay", "best_rule_executor", "unknown_abstain", "no_completeness_check", "no_counterexample"):
        preds = [predict_h3_variant(it, var) for it in inputs]
        pf = preds_dir / f"{var}_preds.jsonl"
        pf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n", encoding="utf-8")
        h3_scores[var] = _score_pilot(pack_dir, pf, eval_dir / var)

    minreq_report = verify_minimum_request_and_recompute(pack_dir, inputs)

    if not offline:
        cf = preds_dir / "same_backbone_calculator_preds.jsonl"
        if not cf.is_file():
            async with V3ModelClient(repo_root, max_concurrency=12) as client:
                calc_preds = await run_same_backbone_calculator(client, inputs)
            cf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in calc_preds) + "\n", encoding="utf-8")
        h3_scores["same_backbone_calculator"] = _score_pilot(pack_dir, cf, eval_dir / "same_backbone_calculator")

    # 3. Part B: Real Qwen3.8-27B Dual-Signal Calibration on Leak-Free Cluster Splits (calibration=90 -> internal_holdout=158)
    selective_summary: Dict[str, Any] = {"status": "offline_skipped"}
    if not offline:
        split_data = json.loads((out_root / "p01" / "splits" / "split.json").read_text(encoding="utf-8"))
        items_by_id: Dict[str, Dict[str, Any]] = {}
        for lg in ("zh", "en"):
            bp = repo_root / "datasets" / "benchmark" / f"inspect_rag_bench_{lg}.jsonl"
            for l in bp.read_text(encoding="utf-8-sig").splitlines():
                if l.strip():
                    o = json.loads(l)
                    items_by_id[o["sample_id"]] = o
        corpus_pages = _load_corpus_pages(repo_root)

        def _build_split_records(target_split: str, n_u_counterfactuals: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
            gold_rows = []
            infer_rows = []
            clusters = [c for c in split_data["clusters"] if c["assigned_split"] == target_split]
            u_added = 0
            for cm in clusters:
                cid = cm["cluster_id"]
                for sid in cm["sample_ids"]:
                    it = items_by_id[sid]
                    gn = it.get("gold_norm_pages") or []
                    p1_doc, p1_pg = (str(gn[0][0]), int(gn[0][1])) if gn else ("", -1)
                    pages = corpus_pages.get(p1_doc, [])
                    # Top-3 BM25 pages from scoped document (blind retrieval over scoped doc)
                    rk = bm25_rank(it["query"], [txt for _, txt in pages])
                    ctx_chunks = [f"[{p1_doc}:p{pages[i][0]}]\n{pages[i][1][:1100]}" for i, _ in rk[:3]]
                    ctx = "\n\n".join(ctx_chunks) if ctx_chunks else "(No specification excerpts found)"
                    gid = f"{cid}_{sid}"
                    gold_rows.append(
                        {
                            "id": sid,
                            "group": gid,
                            "cluster": cid,
                            "verdict": it["gold_compliance_label"],
                            "status": "UNADJUDICATED_DIAGNOSTIC",
                        }
                    )
                    infer_rows.append({"id": sid, "query": it["query"], "visible_context": ctx})

                    # Evidence-deletion U counterfactual (keeps same cluster, deletes primary evidence pages -> true U!)
                    if u_added < n_u_counterfactuals and len(pages) >= 4:
                        non_gold_pages = [(pg, txt) for pg, txt in pages if abs(pg - p1_pg) > 2]
                        if non_gold_pages:
                            u_id = f"{sid}__ev_deleted_U"
                            u_ctx = "\n\n".join(f"[{p1_doc}:p{pg}]\n{txt[:900]}" for pg, txt in non_gold_pages[:2])
                            gold_rows.append(
                                {
                                    "id": u_id,
                                    "group": f"{gid}_u",
                                    "cluster": cid,
                                    "verdict": UNK,
                                    "status": "UNADJUDICATED_DIAGNOSTIC",
                                }
                            )
                            infer_rows.append({"id": u_id, "query": it["query"], "visible_context": u_ctx})
                            u_added += 1
            return gold_rows, infer_rows

        cal_gold, cal_infer = _build_split_records("calibration", n_u_counterfactuals=30)
        hold_gold, hold_infer = _build_split_records("internal_holdout", n_u_counterfactuals=40)

        cal_gold_f = cal_dir / "cal.gold.jsonl"
        hold_gold_f = cal_dir / "holdout.gold.jsonl"
        cal_gold_f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cal_gold) + "\n", encoding="utf-8")
        hold_gold_f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in hold_gold) + "\n", encoding="utf-8")

        cal_pred_f = cal_dir / "cal.pred.jsonl"
        hold_pred_f = cal_dir / "holdout.pred.jsonl"
        if not (cal_pred_f.is_file() and hold_pred_f.is_file()):
            cost_l = CostLedger("E5_selective", "e2e_risk_diagnostic", "p06_sel_v1", "two_signal_v1", "Qwen3.8-27B", "server66_2x_vllm")
            async with V3ModelClient(repo_root, max_concurrency=16) as client:
                cal_preds = await _predict_two_signal_dataset(client, cal_infer, cost_l, "sc_two_signal_cal")
                hold_preds = await _predict_two_signal_dataset(client, hold_infer, cost_l, "sc_two_signal_hold")
            cost_l.write_csv(cal_dir / "costs_p06_selective.csv", cal_dir / "run_errors_p06_selective.csv")
            cal_pred_f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cal_preds) + "\n", encoding="utf-8")
            hold_pred_f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in hold_preds) + "\n", encoding="utf-8")

        # Fit 4 modes strictly on calibration (zero cluster overlap with internal_holdout!), score on holdout, compare!
        modes = [
            ("sc_adapted", "logistic"),
            ("confidence_only", "confidence"),
            ("sufficiency_only", "sufficiency"),
            ("native", "native"),
        ]
        scored_results: Dict[str, Any] = {}
        for mname, mode in modes:
            mf = cal_dir / f"{mname}.model.json"
            rf = cal_dir / f"{mname}.holdout_result.json"
            for fdel in (mf, rf):
                if fdel.exists():
                    fdel.unlink()
            fit_cmd = [
                sys.executable,
                str(sel_py),
                "fit",
                "--method",
                mname,
                "--mode",
                mode,
                "--gold",
                str(cal_gold_f),
                "--pred",
                str(cal_pred_f),
                "--keep",
                "0.25",
                "0.5",
                "0.75",
                "1",
                "--out",
                str(mf),
            ]
            if mode != "native":
                fit_cmd.extend(["--l2", "0.01", "--threshold", "0.5"])
            subprocess.run(fit_cmd, check=True, capture_output=True, text=True)
            subprocess.run(
                [
                    sys.executable,
                    str(sel_py),
                    "score",
                    "--model",
                    str(mf),
                    "--gold",
                    str(hold_gold_f),
                    "--pred",
                    str(hold_pred_f),
                    "--out",
                    str(rf),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            r_obj = json.loads(rf.read_text(encoding="utf-8"))
            pts = r_obj.get("points") or []
            fixed_pt = next((p["metrics"] for p in pts if p.get("policy") == "fixed"), {})
            rank_pts = [p for p in pts if p.get("policy") == "rank"]
            scored_results[mname] = {
                "fixed": fixed_pt,
                "rank_summary": [
                    {
                        "keep": pt.get("keep_fraction"),
                        "budget_reached": pt.get("budget_reached"),
                        "coverage_D": pt["metrics"]["coverage_D"]["value"],
                        "false_pass_N": pt["metrics"]["false_pass_N"]["value"],
                        "pass_U": pt["metrics"]["pass_U"]["value"],
                        "accuracy_auto_D": pt["metrics"]["accuracy_auto_D"]["value"],
                    }
                    for pt in rank_pts
                ],
            }

        # Pairwise compare via selective.py compare
        comparisons: Dict[str, Any] = {}
        for other in ("native", "confidence_only", "sufficiency_only"):
            cf_out = cal_dir / f"compare_sc_adapted_vs_{other}.json"
            if cf_out.exists():
                cf_out.unlink()
            subprocess.run(
                [
                    sys.executable,
                    str(sel_py),
                    "compare",
                    "--a",
                    str(cal_dir / "sc_adapted.holdout_result.json"),
                    "--b",
                    str(cal_dir / f"{other}.holdout_result.json"),
                    "--out",
                    str(cf_out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            cobj = json.loads(cf_out.read_text(encoding="utf-8"))
            cpts = cobj.get("points") or []
            comparisons[f"sc_adapted_vs_{other}"] = {
                "fixed": next((p for p in cpts if p.get("policy") == "fixed"), None),
                "comparable_rank_points": [
                    pt for pt in cpts if pt.get("policy") == "rank" and pt.get("same_coverage_risk_comparable")
                ],
            }

        selective_summary = {
            "protocol_warning": (
                "PRE-ADJUDICATION DIAGNOSTIC CALIBRATION ONLY: fitted on P01 leak-free `calibration` split "
                f"({len(cal_gold)} items incl. 30 evidence-deleted U counterfactuals, 16 clusters) and evaluated on "
                f"disjoint `internal_holdout` ({len(hold_gold)} items incl. 40 evidence-deleted U counterfactuals, 23 clusters). "
                "Human adjudication of legacy 450 gold labels remains pending per P01."
            ),
            "scored_methods_on_internal_holdout": scored_results,
            "selective_py_comparisons": comparisons,
        }

    summary = {
        "stage": "P06",
        "offline": offline,
        "selective_self_test": sel_st.stdout.strip(),
        "minimum_request_self_test": mr_st.stdout.strip(),
        "h3_five_intervention_dev48_scores": h3_scores,
        "minimum_request_and_post_supplement_recompute": minreq_report,
        "dual_signal_selective_calibration": selective_summary,
    }
    (p06_dir / "p06_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_p06_selective(
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    offline: bool = False,
    seed: int = 20261217,
) -> Dict[str, Any]:
    return asyncio.run(
        run_p06_selective_async(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            offline=offline,
            seed=seed,
        )
    )
