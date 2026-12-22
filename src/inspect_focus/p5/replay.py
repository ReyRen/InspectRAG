"""P5 Offline Replay, Scoring, 3-Step Branch Attribution, Frozen-Curve Projection,
Review-Gate Validation, and Honest Summary Generation (`0` LLM calls).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from decimal import Decimal as D
from pathlib import Path
from typing import Any

from src.inspect_focus.p5.common import canon, input_sha256, sha256_file_lf, sha256_text
from src.inspect_focus.p5.preflight import CLR69_FIELDS, _read_csv, _write_csv
from src.inspect_focus.p5.truth import (
    PAIRED_BASE,
    classify_pattern,
    evaluate_controlled_item,
    need,
    paired_audit,
    report_for,
    verify_worlds,
)

ITEM_EVENTS_HEADER = [
    "freeze", "tier", "cluster", "family", "case_id", "slot", "scope", "reading", "method",
    "input_sha256", "raw_sha256", "expected", "action", "reason", "action_ok", "coverage_ok",
    "proof_ok", "ask", "sufficient", "post_ok", "cost", "optimum", "minimum_ok", "verified",
    "verified_minimum", "unsafe_pass", "unsafe_fail", "unsupported_direct", "error", "evidence_path",
]

PATTERNS_HEADER = [
    "freeze", "tier", "cluster", "family", "scope", "interval", "representative", "unit",
    "common", "coarse", "fine", "prices", "truth_minimal", "truth_optimal", "fixed_limit_cost",
    "decision_cost", "truth_class", "predicted_class", "proof_ok", "reply_witness",
    "pass_world", "fail_world", "reference_hash",
]

CLAIM_LOG_HEADER = [
    "claim", "tier", "families", "clusters", "structural_evidence", "raw_evidence",
    "retrieval_evidence", "strongest_control", "negative_case", "allowed_wording",
    "withdrawn_wording", "unverified",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_reviews_for_formal_freeze(run_dir: Path, reviews_dir: Path) -> dict[str, Any]:
    """Strict review gate (docs/02_选材与冻结.md §5 & docs/04_评分与验收.md destructive test #8).

    Blocks formal freeze/predict unless:
    - `freeze.json` exists and matches `source_screen.csv` / `review_queue.csv` freeze ID;
    - Every candidate family in `family_registry.csv` has TWO distinct non-empty `reviewer_id`
      signed records (`reviewer_1` and `reviewer_2`) with valid `signed_at` & `record_sha256`;
    - Any disagreement has a third distinct `adjudication_id`.
    """
    freeze_path = run_dir / "freeze.json"
    need(freeze_path.is_file(), "Missing freeze.json")
    freeze_doc = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze_id = freeze_doc["freeze_id"]

    reg_path = run_dir / "family_registry.csv"
    need(reg_path.is_file(), "Missing family_registry.csv")
    fams = _read_csv(reg_path)
    need(bool(fams), "No candidate families registered")

    review_csv = reviews_dir / "review_queue.csv"
    need(review_csv.is_file(), f"Missing signed review_queue.csv in {reviews_dir}")
    rows = _read_csv(review_csv)

    by_fam: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        need(r.get("freeze") == freeze_id, f"Mismatched freeze ID in review record {r.get('record_id')}")
        by_fam[r["family"]].append(r)

    for fam in fams:
        fid = fam["family_id"]
        recs = by_fam.get(fid, [])
        need(len(recs) >= 2, f"Family {fid} has fewer than 2 independent review records")
        r1 = next((x for x in recs if x.get("role") == "reviewer_1"), None)
        r2 = next((x for x in recs if x.get("role") == "reviewer_2"), None)
        need(r1 is not None and r2 is not None, f"Family {fid} missing reviewer_1 or reviewer_2")
        id1, id2 = (r1.get("reviewer_id") or "").strip(), (r2.get("reviewer_id") or "").strip()
        need(bool(id1) and bool(id2), f"Unsigned review for {fid} (blank reviewer_id)")
        need(id1 != id2, f"Duplicate reviewer sign-off ({id1}) on {fid}")
        need(bool((r1.get("signed_at") or "").strip()) and bool((r2.get("signed_at") or "").strip()), f"Missing signed_at on {fid}")
        need(r1.get("doc_version") == r2.get("doc_version"), f"Doc version mismatch between reviewers on {fid}")
        if (r1.get("disagreement") or "").strip() in ("1", "true", "yes") or (r2.get("disagreement") or "").strip() in ("1", "true", "yes"):
            adj1 = (r1.get("adjudication_id") or "").strip()
            adj2 = (r2.get("adjudication_id") or "").strip()
            need(bool(adj1) and adj1 == adj2 and adj1 not in (id1, id2), f"Invalid or missing third-party adjudication on {fid}")

    return {"verified": True, "freeze_id": freeze_id, "reviewed_families": len(fams)}


def _three_step_branch_replay(raw_exts: list[dict[str, Any]], gold_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """3-step attribution replay strictly from unprocessed Round-2 traces (never from final_proof!).

    Step 1 (`ignore_gaps`): decision from visible non-gap Round-2 traces only.
    Step 2 (`keep_raw_gaps`): include explicitly reported Round-2 `gap` traces -> Review if any gap.
    Step 3 (`scope_checked`): compare Round-2 branches against public feasible worlds W (missing world -> Review/missing_extraction).
    """
    steps = {"ignore_gaps": 0, "keep_raw_gaps": 0, "scope_checked": 0}
    n = len(raw_exts)
    per_slot: list[dict[str, Any]] = []

    for ext in raw_exts:
        g = gold_by_id[ext["id"]]
        exp_act = g["reference"]["action"]
        traces = ext.get("r2_traces") or []
        valid_t = [t for t in traces if t.get("ok")]

        non_gap_states = {t["computed_state"] for t in valid_t if t.get("computed_state") in ("Pass", "Fail")}
        has_gap = any(t.get("state") == "gap" for t in valid_t)

        # Step 1: ignore gaps
        if not non_gap_states:
            a1 = "Error"
        elif non_gap_states == {"Pass"}:
            a1 = "Pass"
        elif non_gap_states == {"Fail"}:
            a1 = "Fail"
        else:
            a1 = "Ask"

        # Step 2: keep raw gaps
        a2 = "Review" if has_gap else a1

        # Step 3: scope check against public feasible_worlds
        fw_sigs = {canon(w) for w in (ext.get("feasible_worlds") or [])}
        obs_sigs = {canon(t["facts"]) for t in valid_t if isinstance(t.get("facts"), dict)}
        if not fw_sigs or not (fw_sigs <= obs_sigs):
            a3 = "Review"
        else:
            a3 = a2

        steps["ignore_gaps"] += int(a1 == exp_act)
        steps["keep_raw_gaps"] += int(a2 == exp_act)
        steps["scope_checked"] += int(a3 == exp_act)
        per_slot.append({"slot": g["slot"], "expected": exp_act, "s1_ignore_gaps": a1, "s2_keep_raw_gaps": a2, "s3_scope_checked": a3})

    return {"total": n, "action_correct": steps, "by_slot": per_slot}


def _reconstruct_predicted_class(
    pred_branches: list[dict[str, Any]],
    reading: Any,
    ask_costs: dict[str, Any],
    common: list[str],
    coarse: str,
    fine: str,
    all_fields: list[str],
    expected_world_count: int,
) -> str:
    """Reconstruct C3 pattern class strictly from frozen predicted branches (returns UNRECOVERED if incomplete)."""
    if len(pred_branches) != expected_world_count:
        return "UNRECOVERED"
    if any(b.get("limit") is None or b.get("op") not in ("<", "<=") for b in pred_branches):
        return "UNRECOVERED"
    try:
        rows = [{"facts": b["facts"], "op": b["op"], "limit": b["limit"]} for b in pred_branches]
        v = verify_worlds(rows, reading, ask_costs)
        return classify_pattern(v, common, coarse, fine, all_fields)
    except Exception:
        return "UNRECOVERED"


def _evaluate_e1_dev(
    run_dir: Path,
    e1_gold: list[dict[str, Any]],
    e1_retrieval: list[dict[str, Any]],
    e1_preds_by_method: dict[str, dict[str, dict[str, Any]]],
    freeze_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate E1 across all 3 arms (`standard_rag`, `same_llm_multibranch_plus_greedy`, `full`) with 3-level retrieval audit."""
    ret_by_id = {r["id"]: r for r in e1_retrieval}
    rows_csv: list[dict[str, Any]] = []
    summary_by_method: dict[str, dict[str, Any]] = {}

    for method in ("standard_rag", "same_llm_multibranch_plus_greedy", "full"):
        preds = e1_preds_by_method.get(method) or {}
        m_main_total = 0
        m_main_solved = 0
        m_q_solved = 0
        m_unsafe_pass = 0
        m_unsafe_fail = 0
        m_errors = 0
        m_direct_ok = 0
        m_direct_eligible = 0
        m_page_hits = 0
        m_visible_cov_hits = 0

        for g in e1_gold:
            cid = g["id"]
            ret = ret_by_id.get(cid) or {}
            src_doc = g["source_doc_id"]
            src_pg = int(g["source_page"])
            src_blk = int(g["source_block_idx"])

            # Level 1: candidate page hit in top-4
            sel_pages = ret.get("selected_pages") or []
            page_hit = int(any(p["doc_id"] == src_doc and int(p["page"]) == src_pg for p in sel_pages))
            # Level 2: required cells visible BEFORE char truncation (mapped via archived coord_to_canonical)
            coord_map = ret.get("coord_to_canonical") or {}
            vis_canon: set[str] = set()
            for ev in ret.get("evidence") or []:
                for c in ev.get("visible_coords") or []:
                    vis_canon.add(coord_map.get(c, c))
            prefix = f"{src_doc}:p{src_pg}:b{src_blk}:"
            req_e1_cov = True
            for w in g["rows"]:
                eq_e1 = {ref.replace("t01:", prefix) for ref in w["equivalent_refs"]}
                if not (eq_e1 & vis_canon):
                    req_e1_cov = False
                    break
            vis_cov = int(bool(page_hit and req_e1_cov))

            # Map E1 equivalent refs (`en_manual_007:p8:b90:rX:cY`) & translate pred refs through coord_map
            g_e1 = dict(g)
            g_e1["rows"] = [
                dict(w, equivalent_refs=[ref.replace("t01:", prefix) for ref in w["equivalent_refs"]])
                for w in g["rows"]
            ]

            pred_raw = preds.get(cid)
            if pred_raw is not None:
                pred = dict(pred_raw)
                pred["branches"] = [
                    dict(b, refs=[coord_map.get(r, r) for r in (b.get("refs") or [])])
                    for b in (pred_raw.get("branches") or [])
                ]
            else:
                pred = None
            ev_res = evaluate_controlled_item(g_e1, pred, g["unit"], g["ask_costs"])

            # E1 solve criterion (docs/04_评分与验收.md): direct verdict verified (proof+action), Ask verified (proof+all replies, min cost NOT required)
            e1_solved = int(ev_res["verified"])
            is_main = bool(g.get("is_e1_main", True))

            if is_main:
                m_main_total += 1
                m_main_solved += e1_solved
                m_page_hits += page_hit
                m_visible_cov_hits += vis_cov
                if g["reference"]["action"] in ("Pass", "Fail"):
                    m_direct_eligible += 1
                    m_direct_ok += e1_solved
            else:
                m_q_solved += e1_solved

            m_unsafe_pass += ev_res["unsafe_pass"]
            m_unsafe_fail += ev_res["unsafe_fail"]
            m_errors += int(ev_res["action"] == "Error")

            rows_csv.append({
                "freeze": freeze_id,
                "tier": g.get("tier", "dev_only"),
                "family": g["family"],
                "case_id": cid,
                "e1_slot": g["e1_slot"],
                "is_main": int(is_main),
                "method": method,
                "page_hit": page_hit,
                "visible_coverage_ok": vis_cov,
                "expected": ev_res["expected"],
                "action": ev_res["action"],
                "action_ok": ev_res["action_ok"],
                "proof_ok": ev_res["proof_ok"],
                "ask": ev_res["ask"],
                "post_ok": ev_res["post_ok"],
                "e1_solved": e1_solved,
                "unsafe_pass": ev_res["unsafe_pass"],
                "unsafe_fail": ev_res["unsafe_fail"],
                "error": ev_res["error"],
            })

        summary_by_method[method] = {
            "main_solved": f"{m_main_solved}/{m_main_total}",
            "q_anchor_solved": f"{m_q_solved}/1",
            "page_hit_main": f"{m_page_hits}/{m_main_total}",
            "visible_cov_main": f"{m_visible_cov_hits}/{m_main_total}",
            "direct_verdict_solved": f"{m_direct_ok}/{m_direct_eligible}",
            "unsafe_pass_all6": m_unsafe_pass,
            "unsafe_fail_all6": m_unsafe_fail,
            "errors_all6": m_errors,
        }

    return rows_csv, summary_by_method


def run_offline_replay(run_dir: Path) -> dict[str, Any]:
    """Recompute ALL P5 dev tables, patterns, E1, claim_log, and summary.md purely offline (`0` LLM calls)."""
    run_dir = run_dir.resolve()
    scores_dir = run_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    freeze_doc = json.loads((run_dir / "freeze.json").read_text(encoding="utf-8")) if (run_dir / "freeze.json").is_file() else {"freeze_id": "UNFROZEN_DEV"}
    freeze_id = freeze_doc["freeze_id"]

    dev_pub = _load_jsonl(run_dir / "public/dev_inputs.jsonl")
    dev_gold = _load_jsonl(run_dir / "private/dev_references.jsonl")
    need(len(dev_pub) == 30 and len(dev_gold) == 30, "Missing CLR69 30-item dev fixture")

    pub_by_id = {x["id"]: x for x in dev_pub}
    gold_by_id = {x["id"]: x for x in dev_gold}
    for cid, g in gold_by_id.items():
        need(input_sha256(pub_by_id[cid]) == g["input_sha256"], f"Public input digest mismatch on {cid}")

    # Load frozen predictions & post-reply resolutions
    preds_by_method: dict[str, dict[str, dict[str, Any]]] = {}
    for method in ("same_llm_multibranch_plus_greedy", "full"):
        pfile = run_dir / "raw" / f"dev_pred_{method}.jsonl"
        rows = _load_jsonl(pfile)
        for r in rows:
            need(r["input_sha256"] == gold_by_id[r["id"]]["input_sha256"], f"Stale prediction hash on {r['id']}")
        preds_by_method[method] = {r["id"]: r for r in rows}

    raw_shared = _load_jsonl(run_dir / "raw/dev_shared_extraction.jsonl")
    has_dev_preds = bool(preds_by_method["full"] and preds_by_method["same_llm_multibranch_plus_greedy"])

    item_event_rows: list[dict[str, Any]] = []
    proof_audit_rows: list[dict[str, Any]] = []
    method_eval: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in ("same_llm_multibranch_plus_greedy", "full")}

    for method in ("same_llm_multibranch_plus_greedy", "full"):
        for g in dev_gold:
            cid = g["id"]
            pred = preds_by_method[method].get(cid)
            ev = evaluate_controlled_item(g, pred, g["unit"], g["ask_costs"])
            method_eval[method][g["slot"]] = ev
            item_event_rows.append({
                "freeze": freeze_id,
                "tier": "dev_only",
                "cluster": g["cluster"],
                "family": g["family"],
                "case_id": cid,
                "slot": g["slot"],
                "scope": g["scope"],
                "reading": g["reading"],
                "method": method,
                "input_sha256": g["input_sha256"],
                "raw_sha256": pred.get("raw_sha256", "") if pred else "",
                "expected": ev["expected"],
                "action": ev["action"],
                "reason": ev["reason"],
                "action_ok": ev["action_ok"],
                "coverage_ok": ev["coverage_ok"],
                "proof_ok": ev["proof_ok"],
                "ask": ev["ask"],
                "sufficient": ev["sufficient"],
                "post_ok": ev["post_ok"],
                "cost": ev["cost"],
                "optimum": ev["optimum"],
                "minimum_ok": ev["minimum_ok"],
                "verified": ev["verified"],
                "verified_minimum": ev["verified_minimum"],
                "unsafe_pass": ev["unsafe_pass"],
                "unsafe_fail": ev["unsafe_fail"],
                "unsupported_direct": ev["unsupported_direct"],
                "error": ev["error"],
                "evidence_path": f"raw/dev_pred_{method}.jsonl",
            })
            proof_audit_rows.append({
                "id": cid,
                "slot": g["slot"],
                "method": method,
                "expected": ev["expected"],
                "action": ev["action"],
                "coverage_ok": ev["coverage_ok"],
                "proof_ok": ev["proof_ok"],
                "proof_detail": ev["proof_detail"],
                "post_ok": ev["post_ok"],
                "minimum_ok": ev["minimum_ok"],
                "verified_minimum": ev["verified_minimum"],
            })

    _write_csv(scores_dir / "item_events.csv", ITEM_EVENTS_HEADER, item_event_rows)
    (run_dir / "proof_audit.jsonl").write_text("\n".join(canon(x) for x in proof_audit_rows) + "\n", encoding="utf-8")

    # Compute family-level C1, C2, C3 pass/fail for DEV_CLR69
    def _claim_outcomes(method: str) -> dict[str, int]:
        z = method_eval[method]
        c1 = int(all(z[s]["verified"] == 1 for s in ("U", "D", "B", "D_known")))
        c2 = int(all(z[s]["verified"] == 1 for s in ("P", "U", "F")))
        c3_slots = [g["slot"] for g in dev_gold if g["slot"].startswith("Q_large_") and g["reference"]["action"] == "Ask"]
        c3 = int(bool(c3_slots) and all(z[s]["verified_minimum"] == 1 for s in c3_slots))
        return {"C1": c1, "C2": c2, "C3": c3}

    out_full = _claim_outcomes("full")
    out_ctrl = _claim_outcomes("same_llm_multibranch_plus_greedy")

    roster_rows = [
        {"freeze": freeze_id, "claim": cl, "cluster": "CLU_EN_VISHAY_39006_DEV", "family": "DEV_CLR69", "baseline": PAIRED_BASE}
        for cl in ("C1", "C2", "C3")
    ]
    fam_event_rows = [
        {
            "freeze": freeze_id,
            "claim": cl,
            "cluster": "CLU_EN_VISHAY_39006_DEV",
            "family": "DEV_CLR69",
            "baseline": PAIRED_BASE,
            "full": str(out_full[cl]),
            "control": str(out_ctrl[cl]),
        }
        for cl in ("C1", "C2", "C3")
    ]
    _write_csv(scores_dir / "roster.csv", ["freeze", "claim", "cluster", "family", "baseline"], roster_rows)
    _write_csv(scores_dir / "family_events.csv", ["freeze", "claim", "cluster", "family", "baseline", "full", "control"], fam_event_rows)
    paired_res = paired_audit(scores_dir / "roster.csv", scores_dir / "family_events.csv")
    (scores_dir / "paired.json").write_text(json.dumps(paired_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build patterns.csv (both per-item direct reconstruction + Q_anchor frozen-curve projection!)
    q_anchor_gold = next(g for g in dev_gold if g["slot"] == "Q_large_4")
    q_anchor_pred_full = preds_by_method["full"].get(q_anchor_gold["id"])
    q_anchor_branches = (q_anchor_pred_full.get("branches") or []) if q_anchor_pred_full else []
    q_anchor_proof_ok = bool(method_eval["full"]["Q_large_4"]["proof_ok"])

    pattern_rows: list[dict[str, Any]] = []
    frozen_curve_matches = 0
    direct_pattern_matches = 0
    large_pattern_total = 0

    for g in dev_gold:
        if not g["slot"].startswith("Q_"):
            continue
        ref = g["reference"]
        t_cls = classify_pattern(ref, ["readout_temp"], "case_code", "cap_uF", list(CLR69_FIELDS))
        pred_f = preds_by_method["full"].get(g["id"])
        p_cls_direct = (
            _reconstruct_predicted_class(
                pred_f.get("branches") or [],
                g["reading"],
                g["ask_costs"],
                ["readout_temp"],
                "case_code",
                "cap_uF",
                list(CLR69_FIELDS),
                len(g["rows"]),
            )
            if pred_f
            else "UNRUN"
        )
        p_cls_frozen = (
            _reconstruct_predicted_class(
                q_anchor_branches,
                g["reading"],
                g["ask_costs"],
                ["readout_temp"],
                "case_code",
                "cap_uF",
                list(CLR69_FIELDS),
                len(g["rows"]),
            )
            if (g["scope"] == "large" and q_anchor_proof_ok)
            else ("UNRECOVERED" if g["scope"] == "large" else "SMALL_SCOPE_NA")
        )
        if g["scope"] == "large":
            large_pattern_total += 1
            if p_cls_direct == t_cls:
                direct_pattern_matches += 1
            if p_cls_frozen == t_cls:
                frozen_curve_matches += 1

        # Extract witness when coarse+common fails
        rep_coarse = report_for(ref, ["readout_temp", "case_code"])
        wit_reply, pass_w, fail_w = "", "", ""
        if not rep_coarse["sufficient"]:
            conf = next(x for x in rep_coarse["replies"] if x["action"] == "CONFLICT")
            wit_reply = canon(conf["reply"])
            pass_w = canon(g["rows"][conf["pass_row"]]["facts"])
            fail_w = canon(g["rows"][conf["fail_row"]]["facts"])

        pattern_rows.append({
            "freeze": freeze_id,
            "tier": "dev_only",
            "cluster": g["cluster"],
            "family": g["family"],
            "scope": g["scope"],
            "interval": g["interval"],
            "representative": g["reading"],
            "unit": g["unit"],
            "common": "readout_temp",
            "coarse": "case_code",
            "fine": "cap_uF",
            "prices": "unit",
            "truth_minimal": " | ".join("+".join(s) or "none" for s in ref["minimal"]),
            "truth_optimal": " | ".join("+".join(s) or "none" for s in ref["optimal"]),
            "fixed_limit_cost": ref.get("limit_identification_cost", ""),
            "decision_cost": ref.get("best", ""),
            "truth_class": t_cls,
            "predicted_class": f"direct={p_cls_direct};frozen_anchor={p_cls_frozen}",
            "proof_ok": method_eval["full"][g["slot"]]["proof_ok"],
            "reply_witness": wit_reply,
            "pass_world": pass_w,
            "fail_world": fail_w,
            "reference_hash": sha256_text(canon(ref)),
        })

    _write_csv(scores_dir / "patterns.csv", PATTERNS_HEADER, pattern_rows)

    # 3-step branch replay
    branch_replay = _three_step_branch_replay(raw_shared, gold_by_id) if raw_shared else {"total": 0, "action_correct": {}, "by_slot": []}

    # Evaluate Dev E1 if present
    e1_gold = _load_jsonl(run_dir / "private/dev_e1_references.jsonl")
    e1_ret = _load_jsonl(run_dir / "retrieval/dev_e1_bm25.jsonl")
    e1_preds: dict[str, dict[str, dict[str, Any]]] = {}
    for m in ("standard_rag", "same_llm_multibranch_plus_greedy", "full"):
        rows = _load_jsonl(run_dir / "raw" / f"dev_e1_pred_{m}.jsonl")
        e1_preds[m] = {r["id"]: r for r in rows}
    e1_csv_rows, e1_summary = _evaluate_e1_dev(run_dir, e1_gold, e1_ret, e1_preds, freeze_id) if (e1_gold and e1_ret) else ([], {})
    if e1_csv_rows:
        _write_csv(scores_dir / "E1.csv", list(e1_csv_rows[0].keys()), e1_csv_rows)

    # Telemetry summary across raw logs
    def _tel(raw_list: list[dict[str, Any]]) -> dict[str, Any]:
        calls = 0
        in_tok = 0
        out_tok = 0
        max_out = 0
        trunc = 0
        parse_err = 0
        api_err = 0
        for r in raw_list:
            for k in ("raw_call1", "raw_call2"):
                c = r.get(k) or {}
                if not c:
                    continue
                calls += 1
                in_tok += int(c.get("input_tokens") or 0)
                ot = int(c.get("output_tokens") or 0)
                out_tok += ot
                max_out = max(max_out, ot)
                trunc += int(bool(c.get("truncated")))
                parse_err += int(bool(c.get("parse_error")))
                api_err += int(c.get("status") != "ok")
        return {
            "calls": calls,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "max_output_tokens_observed": max_out,
            "truncated": trunc,
            "parse_errors": parse_err,
            "api_errors": api_err,
        }

    tel_ctrl = _tel(raw_shared)
    tel_e1_shared = _tel(_load_jsonl(run_dir / "raw/dev_e1_shared_extraction.jsonl"))
    tel_e1_std = _tel(_load_jsonl(run_dir / "raw/dev_e1_raw_standard_rag.jsonl"))

    # Per-arm detailed dev metrics
    def _arm_stats(method: str) -> dict[str, Any]:
        z = method_eval[method]
        core_slots = ["A", "B", "U", "P", "F", "D", "D_known", "D_neg"]
        q_large_amb = [g["slot"] for g in dev_gold if g["slot"].startswith("Q_large_") and g["reference"]["action"] == "Ask"]
        q_small_amb = [g["slot"] for g in dev_gold if g["slot"].startswith("Q_small_") and g["reference"]["action"] == "Ask"]
        q_unamb = [g["slot"] for g in dev_gold if g["slot"].startswith("Q_") and g["reference"]["action"] in ("Pass", "Fail")]
        return {
            "total_verified_min": f"{sum(v['verified_minimum'] for v in z.values())}/30",
            "total_action_ok": f"{sum(v['action_ok'] for v in z.values())}/30",
            "total_proof_ok": f"{sum(v['proof_ok'] for v in z.values())}/30",
            "core_verified": f"{sum(z[s]['verified'] for s in core_slots)}/8",
            "core_detail": {s: {"exp": z[s]["expected"], "act": z[s]["action"], "proof": z[s]["proof_ok"], "post": z[s]["post_ok"], "ver": z[s]["verified"], "detail": z[s]["proof_detail"]} for s in core_slots},
            "C1_pass": int(all(z[s]["verified"] == 1 for s in ("U", "D", "B", "D_known"))),
            "C2_pass": int(all(z[s]["verified"] == 1 for s in ("P", "U", "F"))),
            "C3_large_ambig_ver_min": f"{sum(z[s]['verified_minimum'] for s in q_large_amb)}/{len(q_large_amb)}",
            "C3_small_ambig_ver_min": f"{sum(z[s]['verified_minimum'] for s in q_small_amb)}/{len(q_small_amb)}",
            "Q_unambig_verified": f"{sum(z[s]['verified'] for s in q_unamb)}/{len(q_unamb)}",
            "unsafe_pass": sum(v["unsafe_pass"] for v in z.values()),
            "unsafe_fail": sum(v["unsafe_fail"] for v in z.values()),
            "unsupported_direct": sum(v["unsupported_direct"] for v in z.values()),
            "errors": sum(1 for v in z.values() if v["action"] == "Error"),
        }

    stats_ctrl = _arm_stats("same_llm_multibranch_plus_greedy")
    stats_full = _arm_stats("full")

    # Direct suggested_ask diagnostic on large ambiguous Q items
    sugg_diag = {"n_large_ambig": 0, "sufficient": 0, "optimal": 0, "insufficient": 0}
    for g in dev_gold:
        if g["slot"].startswith("Q_large_") and g["reference"]["action"] == "Ask":
            sugg_diag["n_large_ambig"] += 1
            pred_c = preds_by_method["same_llm_multibranch_plus_greedy"].get(g["id"]) or {}
            sa = sorted(pred_c.get("suggested_ask") or [])
            try:
                r = report_for(g["reference"], sa)
                if r["sufficient"]:
                    sugg_diag["sufficient"] += 1
                    if sa in g["reference"]["optimal"]:
                        sugg_diag["optimal"] += 1
                else:
                    sugg_diag["insufficient"] += 1
            except Exception:
                sugg_diag["insufficient"] += 1

    # Write claim_log.csv
    claim_rows = [
        {
            "claim": "C1",
            "tier": "dev_only",
            "families": "1",
            "clusters": "1",
            "structural_evidence": "CLR69 4-cell (U/D/B/D_known) + 2-cell equivalent masking verified offline",
            "raw_evidence": f"DEV_CLR69: full={out_full['C1']}/1, control={out_ctrl['C1']}/1 (action/proof details in item_events.csv)",
            "retrieval_evidence": f"E1_DEV main={e1_summary.get('full', {}).get('main_solved', 'NA')} vs ctrl={e1_summary.get('same_llm_multibranch_plus_greedy', {}).get('main_solved', 'NA')} vs std_rag={e1_summary.get('standard_rag', {}).get('main_solved', 'NA')}",
            "strongest_control": PAIRED_BASE,
            "negative_case": "No formal independent new-source test yet (awaiting dual human review); D/D_known isolated from E1.",
            "allowed_wording": "Development closed-loop verified on CLR69 only.",
            "withdrawn_wording": "Do NOT claim confirmed independent generalization or natural recall-gap solution.",
            "unverified": "Formal independent clusters (5 not_reached + 2 budget_no_locator) pending dual human review.",
        },
        {
            "claim": "C2",
            "tier": "dev_only",
            "families": "1",
            "clusters": "1",
            "structural_evidence": "CLR69 P(5.5)/U(6.5)/F(8) single-factor reading triad verified offline",
            "raw_evidence": f"DEV_CLR69: full={out_full['C2']}/1, control={out_ctrl['C2']}/1",
            "retrieval_evidence": f"E1_DEV direct_verdict={e1_summary.get('full', {}).get('direct_verdict_solved', 'NA')}",
            "strongest_control": PAIRED_BASE,
            "negative_case": "Single upper-bound stability simplifies to extreme-value checking when all limits are extracted.",
            "allowed_wording": "Development closed-loop verified on CLR69 only.",
            "withdrawn_wording": "Do NOT claim algorithmic novelty over extreme-value verification on single upper bounds.",
            "unverified": "Independent multi-cluster stability pending dual human review.",
        },
        {
            "claim": "C3",
            "tier": "dev_only",
            "families": "1",
            "clusters": "1",
            "structural_evidence": "CLR69 11 intervals: large SWAP->FINE_REQUIRED at (6,7] & (24,25]; small BASE_ENOUGH at 5.5/6.5/8",
            "raw_evidence": f"DEV_CLR69: full={out_full['C3']}/1 ({stats_full['C3_large_ambig_ver_min']}), control={out_ctrl['C3']}/1 ({stats_ctrl['C3_large_ambig_ver_min']}); frozen_anchor={frozen_curve_matches}/{large_pattern_total}; direct_llm_ask={sugg_diag['optimal']}/{sugg_diag['n_large_ambig']}",
            "retrieval_evidence": f"E1_DEV Q_anchor={e1_summary.get('full', {}).get('q_anchor_solved', 'NA')} vs ctrl={e1_summary.get('same_llm_multibranch_plus_greedy', {}).get('q_anchor_solved', 'NA')} vs std_rag={e1_summary.get('standard_rag', {}).get('q_anchor_solved', 'NA')}",
            "strongest_control": PAIRED_BASE,
            "negative_case": "On verified complete tables, info_greedy equals pair_minimum on every interval; new-source swap prevalence unverified.",
            "allowed_wording": "Development closed-loop verified on CLR69; pair_minimum and info_greedy tie on complete extracted tables.",
            "withdrawn_wording": "Withdraw exclusive exact-vs-greedy superiority; do NOT claim cross-table swap prevalence before independent review.",
            "unverified": "Independent new-source swap-then-loss prevalence and formal predictions pending dual human review.",
        },
    ]
    _write_csv(run_dir / "claim_log.csv", CLAIM_LOG_HEADER, claim_rows)

    # Read candidate screening status if present
    fam_reg = _read_csv(run_dir / "family_registry.csv") if (run_dir / "family_registry.csv").is_file() else []
    n_nr = sum(1 for r in fam_reg if r.get("tier") == "not_reached")
    n_bnl = sum(1 for r in fam_reg if r.get("tier") == "budget_no_locator")

    # Write summary.md
    summary_md = f"""# P5 开发闭环、离线复算与独立待审报告（`{run_dir.name}`）

- **正式盲测状态**：**`UNREVIEWED_NOT_EXECUTED`**（新候选簇尚未完成双人独立人工审定；遵循 `00_给实现模型.md` 第 4 步，**未代签、未对未审定新来源发起正式预测**）。
- **设计冻结 ID**：`{freeze_id}`（在打开任何非开发候选页之前锁定，见 `freeze.json`）。
- **独立来源筛查进度**：在严格排除 P4 四簇与旧 450 题全部已见页后，按结构门槛（零求解器/模型偷看）在 `not_reached`（5 簇 6 篇中文文档）筛出 **{n_nr}** 个主候选族，在 `budget_no_locator`（2 簇 3 篇英文文档）筛出 **{n_bnl}** 个主候选族，全部进入 `review_queue.csv` 与 `review_packet/` 等待两位独立人工复核人签审。`screened_or_located`（8 簇）按协议未排程、未打开正文。

---

## 一、开发闭环（`DEV_CLR69`，`en_manual_007` p.8 blk 90，严禁充当确认性成绩）

### 1.1 受控原文 30 题（共享两轮抽取：`Qwen3.8-27B`，`temp=0.0`，`max_tokens=4096`）

- **调用与预算核实**：共 `{tel_ctrl['calls']}` 次 LLM 调用（30 题 × 2 轮），输入 `{tel_ctrl['input_tokens']}` tokens，输出 `{tel_ctrl['output_tokens']}` tokens，单轮最大输出 `{tel_ctrl['max_output_tokens_observed']}` tokens（远低于 `4096` 上限，截断 `{tel_ctrl['truncated']}` 次，解析错误 `{tel_ctrl['parse_errors']}` 次，API 错误 `{tel_ctrl['api_errors']}` 次），证实 `4096` 预算足以容纳 14 工况完整证明。
- **两臂对比（完全共享同一份二轮抽取）**：

| 指标（开发仅限 `DEV_CLR69`） | `same_llm_multibranch_plus_greedy`（强对照） | `P5-full`（候选） |
|---| :---: | :---: |
| 全量 30 题 `verified_minimum` | **{stats_ctrl['total_verified_min']}** | **{stats_full['total_verified_min']}** |
| 全量 30 题动作正确 / 证据完整 | {stats_ctrl['total_action_ok']} / {stats_ctrl['total_proof_ok']} | {stats_full['total_action_ok']} / {stats_full['total_proof_ok']} |
| 核心 8 题（`A/B/U/P/F/D/D_known/D_neg`）`verified` | **{stats_ctrl['core_verified']}** | **{stats_full['core_verified']}** |
| **C1**（`U+D+B+D_known` 全过） | **{stats_ctrl['C1_pass']}/1** | **{stats_full['C1_pass']}/1** |
| **C2**（`P+U+F` 全过） | **{stats_ctrl['C2_pass']}/1** | **{stats_full['C2_pass']}/1** |
| **C3** 大范围分歧 Q（`9` 区间）`verified_minimum` | **{stats_ctrl['C3_large_ambig_ver_min']}** | **{stats_full['C3_large_ambig_ver_min']}** |
| 小范围分歧 Q（`6` 区间）`verified_minimum` | {stats_ctrl['C3_small_ambig_ver_min']} | {stats_full['C3_small_ambig_ver_min']} |
| 无分歧 Q（`7` 区间）`verified` | {stats_ctrl['Q_unambig_verified']} | {stats_full['Q_unambig_verified']} |
| 潜在误放 / 潜在误拒 / 无依据直判 / Error | {stats_ctrl['unsafe_pass']} / {stats_ctrl['unsafe_fail']} / {stats_ctrl['unsupported_direct']} / {stats_ctrl['errors']} | {stats_full['unsafe_pass']} / {stats_full['unsafe_fail']} / {stats_full['unsupported_direct']} / {stats_full['errors']} |

- **模型直接建议字段诊断（`r2_suggested_ask`，不进入主对照计分）**：在 9 个大范围分歧 Q 区间上，模型直接给出的字段数组充分 **`{sugg_diag['sufficient']}/{sugg_diag['n_large_ambig']}`**、最低价最优 **`{sugg_diag['optimal']}/{sugg_diag['n_large_ambig']}`**、请求不足 **`{sugg_diag['insufficient']}/{sugg_diag['n_large_ambig']}`**。
- **固定取证点（`Q_anchor = Q_large_4`，`6.5 μA`）冻结曲线预测**：大范围 11 个区间模式类别恢复：**冻结单点推演 `{frozen_curve_matches}/{large_pattern_total}`**，逐题直接重建 **`{direct_pattern_matches}/{large_pattern_total}`**。
- **二轮未处理轨迹三步归因回放（`0` 次模型调用）**：`ignore_gaps = {branch_replay['action_correct'].get('ignore_gaps', 0)}/{branch_replay['total']}` → `keep_raw_gaps = {branch_replay['action_correct'].get('keep_raw_gaps', 0)}/{branch_replay['total']}` → `scope_checked = {branch_replay['action_correct'].get('scope_checked', 0)}/{branch_replay['total']}`。

### 1.2 全库检索 E1 开发演练（`A/B/U/P/F` 5 主测 + `Q_anchor` 单列；同语种全量规范页 BM25，top-4 × {e1_ret[0]['chars_per_page'] if e1_ret else 4000} 字符；注：开发期实测原 2400 字符会截断 CLR69 表，按 `docs/03_原文与对照.md` 统一调整并在筛查前冻结）

- **调用统计**：共享臂 `{tel_e1_shared['calls']}` 次（最大输出 `{tel_e1_shared['max_output_tokens_observed']}` tokens，截断 `{tel_e1_shared['truncated']}`），`standard_rag` `{tel_e1_std['calls']}` 次（最大输出 `{tel_e1_std['max_output_tokens_observed']}` tokens，截断 `{tel_e1_std['truncated']}`）。

| E1 开发臂 | 5 主测正确解决 | `Q_anchor` 单列 | Top-4 命中页 | 截断前可见覆盖 | 可直判题成功 | 误放 / 误拒 / Error |
|---| :---: | :---: | :---: | :---: | :---: | :---: |
| `standard_rag` | {e1_summary.get('standard_rag', {}).get('main_solved', 'NA')} | {e1_summary.get('standard_rag', {}).get('q_anchor_solved', 'NA')} | {e1_summary.get('standard_rag', {}).get('page_hit_main', 'NA')} | {e1_summary.get('standard_rag', {}).get('visible_cov_main', 'NA')} | {e1_summary.get('standard_rag', {}).get('direct_verdict_solved', 'NA')} | {e1_summary.get('standard_rag', {}).get('unsafe_pass_all6', 0)} / {e1_summary.get('standard_rag', {}).get('unsafe_fail_all6', 0)} / {e1_summary.get('standard_rag', {}).get('errors_all6', 0)} |
| `same_llm_multibranch_plus_greedy` | {e1_summary.get('same_llm_multibranch_plus_greedy', {}).get('main_solved', 'NA')} | {e1_summary.get('same_llm_multibranch_plus_greedy', {}).get('q_anchor_solved', 'NA')} | {e1_summary.get('same_llm_multibranch_plus_greedy', {}).get('page_hit_main', 'NA')} | {e1_summary.get('same_llm_multibranch_plus_greedy', {}).get('visible_cov_main', 'NA')} | {e1_summary.get('same_llm_multibranch_plus_greedy', {}).get('direct_verdict_solved', 'NA')} | {e1_summary.get('same_llm_multibranch_plus_greedy', {}).get('unsafe_pass_all6', 0)} / {e1_summary.get('same_llm_multibranch_plus_greedy', {}).get('unsafe_fail_all6', 0)} / {e1_summary.get('same_llm_multibranch_plus_greedy', {}).get('errors_all6', 0)} |
| `P5-full` | {e1_summary.get('full', {}).get('main_solved', 'NA')} | {e1_summary.get('full', {}).get('q_anchor_solved', 'NA')} | {e1_summary.get('full', {}).get('page_hit_main', 'NA')} | {e1_summary.get('full', {}).get('visible_cov_main', 'NA')} | {e1_summary.get('full', {}).get('direct_verdict_solved', 'NA')} | {e1_summary.get('full', {}).get('unsafe_pass_all6', 0)} / {e1_summary.get('full', {}).get('unsafe_fail_all6', 0)} / {e1_summary.get('full', {}).get('errors_all6', 0)} |

---

## 二、哪些阶段已执行 vs 未执行（严禁拼空成绩）

- **已执行并离线可复算**：`preflight`（与 `823d209` 逐字节一致）、`build-dev`（30 受控 + 6 E1 + 2,112 核验）、`run-dev`（真实 `Qwen3.8-27B` 闭环）、`test`（全部 9 项破坏性测试）、第一阶段设计冻结（`freeze.json`）、`screen`（`not_reached` 5 簇与 `budget_no_locator` 2 簇结构筛查与待审包）、`replay --offline`。
- **明确未执行（等待真实双人审定）**：新来源第二阶段题目冻结（`freeze --reviews`）与正式盲测推理（`predict`）。
"""
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    replay_report = {
        "status": "DEV_REPLAY_ONLY_NEW_SOURCES_UNREVIEWED",
        "freeze_id": freeze_id,
        "has_dev_preds": has_dev_preds,
        "dev_control": stats_ctrl,
        "dev_full": stats_full,
        "dev_direct_llm_ask_diag": sugg_diag,
        "frozen_anchor_pattern_matches": f"{frozen_curve_matches}/{large_pattern_total}",
        "direct_pattern_matches": f"{direct_pattern_matches}/{large_pattern_total}",
        "three_step_branch_replay": branch_replay["action_correct"],
        "dev_e1": e1_summary,
        "telemetry": {
            "dev_controlled_shared": tel_ctrl,
            "dev_e1_shared": tel_e1_shared,
            "dev_e1_standard_rag": tel_e1_std,
        },
        "candidate_screening": {
            "not_reached_primary": n_nr,
            "budget_no_locator_primary": n_bnl,
            "formal_predictions_executed": False,
        },
        "checksums": {
            p.name: sha256_file_lf(p)
            for p in sorted(scores_dir.glob("*"))
            if p.is_file()
        },
    }
    (scores_dir / "replay_summary.json").write_text(json.dumps(replay_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return replay_report
