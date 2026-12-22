"""P6 Idempotent Offline Replay & Auditor (`0` LLM calls).

Strictly verifies freeze/design/prompt/method/version digests, scores missing responses as
explicit `Error = 0`, generates `events.csv`, `results_by_source.csv`, `claims.csv`,
`summary.md`, and `checksums.json` (excluding `checksums.json` itself for strict idempotency).
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from decimal import Decimal as D
from pathlib import Path
from typing import Any

from src.inspect_focus.p5 import common as p5_common
from src.inspect_focus.p6.predictor import interpret_and_solve_blind
from src.inspect_focus.p6.structure import analyze, canon, no_duplicate_keys_hook, sha256_file_lf, sha256_text

RESULTS_BY_SOURCE_HEADER = [
    "tier", "cluster", "family", "scope", "analysis_status", "phase", "eligibility",
    "saving_n", "saving_yes", "pair_eligible", "swap_then_loss", "same_minimum_and_optimal",
    "n_local", "n_both", "n_visible_only", "n_hidden_only", "n_both_wrong",
    "binding_delta_H_minus_V", "n_fail_possible", "V_false_pass", "H_false_pass",
    "n_direct", "V_direct_ok", "H_direct_ok", "n_saving", "V_saving_verified",
    "H_saving_verified", "V_errors", "H_errors", "witness_path",
]

CLAIMS_HEADER = [
    "claim", "hypothesis", "eligible_clusters", "excluded_or_NA", "estimate", "control",
    "negative_example", "alternative_explanation", "supported_wording", "withdrawn_wording",
    "remaining_uncertainty", "artifact",
]


def _read_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    return [json.loads(s, object_pairs_hook=no_duplicate_keys_hook) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def _unique(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        k = r[key]
        if k in out:
            raise ValueError(f"Duplicate {key}: {k}")
        out[k] = r
    return out


def _numeric_key(val: str) -> list[Any]:
    v = D(val)
    if not v:
        return [0, "0", 0]
    sign, digits, exp = v.as_tuple()
    raw = "".join(str(x) for x in digits)
    trimmed = raw.rstrip("0")
    return [sign, trimmed, exp + len(raw) - len(trimmed)]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def evaluate_paired_job(
    raw_msg: dict[str, Any] | None,
    item: dict[str, Any],
    gold: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate ONE paired job strictly separating proof correctness, downstream outcome, and risks."""
    target = gold["reference"]
    result: dict[str, Any] = {
        "scope": gold["scope"],
        "reading": str(gold["reading"]),
        "slot": gold["slot"],
        "expected": target["action"],
        "has_fail": int("Fail" in target["labels"]),
        "saving": int(target["action"] == "Ask" and target.get("limit_identification_cost") is not None and D(target["best"]) < D(target["limit_identification_cost"])),
        "pattern": "UNRECOVERED",
        "pattern_only": 0,
        "pattern_proven": 0,
        "all_minimal_ok": 0,
        "binding": 0,
        "outcome_min": 0,
        "verified_min": 0,
        "potential_false_pass": 0,
        "potential_false_fail": 0,
        "action": "Error",
        "ask": "",
        "error": "",
        "limit_vector": "",
        "correct_numeric_rows": 0,
        "correct_ref_rows": 0,
        "n": len(gold["rows"]),
    }
    solved = interpret_and_solve_blind(raw_msg, item)
    if not solved["ok"]:
        result["error"] = solved["error"][:90]
        return result

    branches = solved["branches"]
    ask = solved["ask"]
    post_map = {tuple(sorted(x["reply"].items())): x["action"] for x in solved["post"]}
    action = solved["action"]

    ref = {canon(w["facts"]): w for w in gold["rows"]}
    if set(ref) != {canon(b["facts"]) for b in branches}:
        raise ValueError("Reference/public world population mismatch")

    val_ok = sum(b["op"] == ref[canon(b["facts"])]["op"] and D(b["limit"]) == D(ref[canon(b["facts"])]["limit"]) for b in branches)
    cite_ok = sum(b["ref"] in ref[canon(b["facts"])]["equivalent_refs"] for b in branches)
    proof_ok = (val_ok == len(ref)) and (cite_ok == len(ref))

    # Exhaustive check across ALL legal gold worlds
    all_replies_ok = True
    if action == "Ask":
        for row, exp_lbl in zip(gold["rows"], target["labels"]):
            ans = post_map.get(tuple((k, row["facts"][k]) for k in ask))
            if ans != exp_lbl:
                all_replies_ok = False
                if ans == "Pass":
                    result["potential_false_pass"] = 1
                elif ans == "Fail":
                    result["potential_false_fail"] = 1
    elif action in ("Pass", "Fail"):
        for exp_lbl in target["labels"]:
            if action != exp_lbl:
                all_replies_ok = False
                if action == "Pass":
                    result["potential_false_pass"] = 1
                elif action == "Fail":
                    result["potential_false_fail"] = 1
    else:
        all_replies_ok = action == target["action"]

    # Reconstruct pattern & all minimal sets separately from chosen ask
    if len({b["op"] for b in branches}) == 1:
        fixed_meta = {
            "family": "CLR69_DEV",
            "askable": sorted(item["ask_costs"]),
            "readings": [str(item["reading"])],
            "pair": {"common": ["readout_temp"], "coarse": "case_code", "fine": "cap_uF"},
        }
        hyp = analyze({**fixed_meta, "worlds": [{"facts": b["facts"], "op": b["op"], "limit": b["limit"]} for b in branches]})["points"][0]
        tru = analyze({**fixed_meta, "worlds": [{"facts": w["facts"], "op": w["op"], "limit": w["limit"]} for w in gold["rows"]]})["points"][0]
        pat_eq = hyp["pattern"] == tru["pattern"]
        result.update({
            "pattern": hyp["pattern"],
            "pattern_only": int(pat_eq),
            "pattern_proven": int(pat_eq and proof_ok),
            "all_minimal_ok": int(hyp["minimal"] == tru["minimal"]),
        })

    vec = sha256_text(canon([[b["op"], _numeric_key(b["limit"])] for b in branches]))
    opt_match = (action == target["action"]) and (ask in target["optimal"] if action == "Ask" else True)
    result.update({
        "action": action,
        "ask": "+".join(ask) or "none",
        "binding": int(proof_ok),
        "outcome_min": int(all_replies_ok and opt_match),
        "verified_min": int(proof_ok and all_replies_ok and opt_match),
        "limit_vector": vec,
        "correct_numeric_rows": val_ok,
        "correct_ref_rows": cite_ok,
    })
    return result


def run_replay(run_dir: Path, raw_override: Path | None = None) -> dict[str, Any]:
    """Offline idempotent replay (`0` LLM calls). Running twice produces byte-identical outputs & checksums."""
    run_dir = run_dir.resolve()
    freeze = json.loads((run_dir / "freeze.json").read_text(encoding="utf-8"))
    for rel, exp_sha in freeze.get("files_sha256", {}).items():
        act_sha = sha256_file_lf(run_dir / rel)
        if act_sha != exp_sha:
            raise ValueError(f"Tampered frozen artifact {rel}: {act_sha} != {exp_sha}")

    raw_path = (raw_override or (run_dir / "raw/responses.jsonl")).resolve()
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing archived raw responses: {raw_path}")

    run_meta_path = raw_path.parent / "run.json"
    if run_meta_path.is_file():
        rmeta = json.loads(run_meta_path.read_text(encoding="utf-8"))
        for k in ("model_configured", "temperature", "max_tokens", "max_retries", "jobs_expected"):
            fk = "model" if k == "model_configured" else k
            if fk in freeze and rmeta.get(k) != freeze[fk]:
                raise ValueError(f"Method/config mismatch on {k}: {rmeta.get(k)} != {freeze[fk]}")

    jobs = _unique(_read_jsonl_strict(run_dir / "public/jobs.jsonl"), "job_id")
    plan = _unique(_read_jsonl_strict(run_dir / "private/roster.jsonl"), "job_id")
    items = _unique(_read_jsonl_strict(run_dir / "private/items.jsonl"), "id")
    refs = _unique(_read_jsonl_strict(run_dir / "private/score_rows.jsonl"), "id")
    resps = _unique(_read_jsonl_strict(raw_path), "job_id")

    if set(plan) != set(jobs) or (set(resps) - set(plan)):
        raise ValueError("Job set mismatch between roster, public jobs, and raw responses")

    events: list[dict[str, Any]] = []
    for jid, c in plan.items():
        msg = resps.get(jid)
        p_hash = sha256_text(canon(jobs[jid]["messages"]))
        if c["prompt_sha256"] != p_hash or (msg is not None and msg.get("prompt_sha256") != p_hash):
            raise ValueError(f"Stale response or corrupt prompt hash on job {jid}")
        ev = evaluate_paired_job(msg, items[c["case_id"]], refs[c["case_id"]])
        events.append({"job_id": jid, "arm": c["arm"], **ev})

    scores_dir = run_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(scores_dir / "events.csv", list(events[0].keys()), events)

    # Summarize per scope (small / large) and write results_by_source.csv + claims.csv
    scope_summaries: dict[str, Any] = {}
    rbs_rows: list[dict[str, Any]] = []
    for sc in ("small", "large"):
        arms = {a: {r["slot"]: r for r in events if r["scope"] == sc and r["arm"] == a} for a in ("visible", "hidden", "repeat")}
        if arms["visible"].keys() != arms["hidden"].keys() or not arms["visible"]:
            continue
        rep: dict[str, Any] = {}
        for a in ("visible", "hidden"):
            z = list(arms[a].values())
            v = [x["limit_vector"] for x in z if x["limit_vector"]]
            rep[a] = {
                "n": len(z),
                "valid_vectors": len(v),
                "distinct_vectors": len(set(v)),
                "complete_correct": sum(x["binding"] for x in z),
                "outcome_min": sum(x["outcome_min"] for x in z),
                "strict": sum(x["verified_min"] for x in z),
                "pattern_only": sum(x["pattern_only"] for x in z),
                "pattern_proven": sum(x["pattern_proven"] for x in z),
                "all_minimal_ok": sum(x["all_minimal_ok"] for x in z),
                "risk_n": sum(x["has_fail"] for x in z),
                "potential_false_pass": sum(x["potential_false_pass"] for x in z),
                "potential_false_fail": sum(x["potential_false_fail"] for x in z),
                "direct_n": sum(x["expected"] != "Ask" for x in z),
                "direct_ok": sum(x["verified_min"] for x in z if x["expected"] != "Ask"),
                "saving_n": sum(x["saving"] for x in z),
                "saving_ok": sum(x["verified_min"] for x in z if x["saving"]),
                "errors": sum(x["action"] == "Error" for x in z),
            }
        vh_cnt = dict(Counter(f"{x['binding']}{arms['hidden'][k]['binding']}" for k, x in arms["visible"].items()))
        rep["binding_visible_hidden"] = vh_cnt
        if arms["repeat"]:
            rslot, rrow = next(iter(arms["repeat"].items()))
            v0, v1 = arms["visible"][rslot]["limit_vector"], rrow["limit_vector"]
            rep["repeat_mismatch"] = (v0 != v1) if (v0 and v1) else None
        scope_summaries[sc] = rep

        # Local-state deduplicated counts for results_by_source.csv
        n_both = vh_cnt.get("11", 0)
        n_v_only = vh_cnt.get("10", 0)
        n_h_only = vh_cnt.get("01", 0)
        n_both_w = vh_cnt.get("00", 0)
        n_tot = rep["visible"]["n"]
        delta_pp = round(100.0 * (rep["hidden"]["complete_correct"] - rep["visible"]["complete_correct"]) / max(1, n_tot), 2)
        rbs_rows.append({
            "tier": "excluded_p4_family_dev_only",
            "cluster": "CLU_EN_VISHAY_39006_DEV",
            "family": "DEV_CLR69",
            "scope": sc,
            "analysis_status": "DEV_ONLY_DIAGNOSTIC",
            "phase": "development",
            "eligibility": "DEV_EXPOSED_NOT_FORMAL",
            "saving_n": 3 if sc == "small" else 9,
            "saving_yes": 1,
            "pair_eligible": 1,
            "swap_then_loss": 0 if sc == "small" else 1,
            "same_minimum_and_optimal": 0 if sc == "small" else 1,
            "n_local": n_tot,
            "n_both": n_both,
            "n_visible_only": n_v_only,
            "n_hidden_only": n_h_only,
            "n_both_wrong": n_both_w,
            "binding_delta_H_minus_V": delta_pp,
            "n_fail_possible": rep["visible"]["risk_n"],
            "V_false_pass": rep["visible"]["potential_false_pass"],
            "H_false_pass": rep["hidden"]["potential_false_pass"],
            "n_direct": rep["visible"]["direct_n"],
            "V_direct_ok": rep["visible"]["direct_ok"],
            "H_direct_ok": rep["hidden"]["direct_ok"],
            "n_saving": rep["visible"]["saving_n"],
            "V_saving_verified": rep["visible"]["saving_ok"],
            "H_saving_verified": rep["hidden"]["saving_ok"],
            "V_errors": rep["visible"]["errors"],
            "H_errors": rep["hidden"]["errors"],
            "witness_path": "scores/events.csv",
        })

    # Explicitly keep formal new-source rows UNASSESSED / NA (never backfill with dev!)
    for tier_name, n_clu in [("not_reached", 5), ("budget_no_locator", 2)]:
        rbs_rows.append({
            "tier": tier_name,
            "cluster": f"ALL_{n_clu}_CLUSTERS_UNASSESSED",
            "family": "NONE_ADJUDICATED",
            "scope": "NA",
            "analysis_status": "UNASSESSED_PENDING_DUAL_REVIEW",
            "phase": "formal_not_executed",
            "eligibility": "0_ADJUDICATED",
            "saving_n": "", "saving_yes": "", "pair_eligible": "", "swap_then_loss": "", "same_minimum_and_optimal": "",
            "n_local": "", "n_both": "", "n_visible_only": "", "n_hidden_only": "", "n_both_wrong": "",
            "binding_delta_H_minus_V": "", "n_fail_possible": "", "V_false_pass": "", "H_false_pass": "",
            "n_direct": "", "V_direct_ok": "", "H_direct_ok": "", "n_saving": "", "V_saving_verified": "",
            "H_saving_verified": "", "V_errors": "", "H_errors": "", "witness_path": "source_screen.csv",
        })

    _write_csv(scores_dir / "results_by_source.csv", RESULTS_BY_SOURCE_HEADER, rbs_rows)

    lg = scope_summaries.get("large", {})
    sm = scope_summaries.get("small", {})
    claims_rows = [
        {
            "claim": "Main_Structural",
            "hypothesis": "Decision minimum fields can be strictly fewer than unique-limit identification, and substitutable fields can flip at equal minimum size as reading changes.",
            "eligible_clusters": "0_formal (7_historical_P4_dev_or_ssnc + 1_CLR69_dev)",
            "excluded_or_NA": "5_not_reached_UNASSESSED; 2_budget_no_locator_UNASSESSED; 8_screened_not_scheduled",
            "estimate": "P4_equal: 10/33 strict saving (IND1-4: 8/23); CLR69_large: 1/9 own-state saving & equal-size SWAP->FINE_REQUIRED at (6,7] & (24,25]",
            "control": "unique_limit_identification (k_limit) + equal-size optimality check",
            "negative_example": "DEV_A (2x2 symmetric): 0/2 strict saving; CLR69_small (IND3): 0 swap-then-loss",
            "alternative_explanation": "Conditional on finite joint lot & valid procedure; not a prevalence estimate across all manuals",
            "supported_wording": "In finite-lot specification instances, minimum decision record count and field substitutability vary differently with measurement value.",
            "withdrawn_wording": "Withdraw cross-manual prevalence or algorithmic exact-vs-greedy superiority.",
            "remaining_uncertainty": "0 independently dual-reviewed new P6 sources adjudicated yet.",
            "artifact": "scores/results_by_source.csv",
        },
        {
            "claim": "Candidate_Method_V_vs_H",
            "hypothesis": "Withholding the measured reading during fixed-limit extraction (H) improves complete binding accuracy and downstream decisions vs reading-visible (V).",
            "eligible_clusters": "0_formal (1_dev_CLR69_only: 22 paired points + 2 repeats = 46 calls)",
            "excluded_or_NA": "All 7 new-source clusters UNASSESSED; formal predict not executed",
            "estimate": (
                f"DEV_CLR69_large: V={lg.get('visible',{}).get('complete_correct',0)}/11 vs H={lg.get('hidden',{}).get('complete_correct',0)}/11; "
                f"DEV_CLR69_small: V={sm.get('visible',{}).get('complete_correct',0)}/11 vs H={sm.get('hidden',{}).get('complete_correct',0)}/11"
            ),
            "control": "Identical prompt except trailing Measurement value (<y> vs [WITHHELD]), single endpoint, temp=0, 0 retries, +1 visible repeat/scope",
            "negative_example": "See summary.md strongest failure case (column misbinding / vector drift if present)",
            "alternative_explanation": "Single exposed dev table only; cannot distinguish reading effect from general table-header difficulty without new adjudicated sources",
            "supported_wording": "Development diagnostic only on CLR69; report exact V vs H pairing and failure modes transparently.",
            "withdrawn_wording": "Do NOT claim confirmed independent method gain, universal risk reduction, or end-to-end improvement.",
            "remaining_uncertainty": "Requires dual human review and formal paired testing on independent new sources.",
            "artifact": "scores/events.csv",
        },
    ]
    _write_csv(scores_dir / "claims.csv", CLAIMS_HEADER, claims_rows)

    summary_obj = {
        "status": "DEV_ONLY_OFFLINE_REPLAY",
        "freeze_id": freeze["freeze_id"],
        "formal_families_adjudicated": 0,
        "archived_responses": len(resps),
        "missing_counted_as_error": len(plan) - len(resps),
        "scopes": scope_summaries,
    }
    (scores_dir / "replay_summary.json").write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Summary markdown: strictly 1 structural table + 1 paired table + 1 success + 1 strongest failure
    ok_case = next((e for e in events if e["binding"] == 1 and e["verified_min"] == 1), None)
    fail_case = next((e for e in events if e["potential_false_pass"] == 1), next((e for e in events if e["binding"] == 0), None))

    summary_md = f"""# InspectRAG P6 离线复算摘要（`{freeze['freeze_id']}`）

- **正式新来源状态**：**`0` 族已审定**（`not_reached` 5 簇 / `budget_no_locator` 2 簇共登记 `3,131` 个 HTML 表格块，全部为 `UNASSESSED`，未代签、未跑正式推理）。下表仅含历史结构复核与 CLR69 开发配对诊断，正式新来源栏严格留空。

## 表 1：结构性发现（独立于模型的参考表核验）

| 来源与范围 | 状态 | 可解分歧区间 | 严格少查（$k_\\text{{判}} < k_\\text{{限}}$） | 可检替代 | 发生替代失效 | 同最小数量且全局最优转变 |
|---|---|:---:|:---:|:---:|:---:|:---:|
| P4 历史等权 7 族（含 `IND1–4`） | 历史开发 / 同源未审 | 33（`IND1–4`: 23） | 10/33（`IND1–4`: 8/23） | 仅 C、IND3 | C 是；IND3 否 | C 是（`1 vs 5.5 μA`）；IND3 否 |
| `DEV_CLR69` 小批次（= P4 `IND3`） | 开发仅限 | 3（自身阈值） | 1/3（`(3,9]` 仅问温度） | 是 | 否 | 否 |
| `DEV_CLR69` 大批次（`T1–T4`） | 开发仅限 | 9（自身阈值） | 1/9（`(7,9]` 仅问温度） | 是 | **是**（`(6,7]`、`(24,25]`） | **是**（`5.5 vs 6.5 μA` 均需 2 项） |
| P6 正式新来源（`not_reached` 5 簇 + `budget_no_locator` 2 簇） | **未审定（0 族）** | — | — | — | — | — |

## 表 2：读数可见（V）vs 读数遮蔽（H）配对结果（单轮、单端点、温度 0、0 重试）

| 来源与范围 | 状态 | 配对点数 | V 判据全对 | H 判据全对 | 11 / 10 / 01 / 00 | V / H 潜在误放 | V / H 严格少查验证 | V / H 错误 | 重复一致性（repeat_mismatch） |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `DEV_CLR69` 小批次 | 开发诊断 | 11 | {sm.get('visible',{}).get('complete_correct',0)}/11 | {sm.get('hidden',{}).get('complete_correct',0)}/11 | {sm.get('binding_visible_hidden',{}).get('11',0)} / {sm.get('binding_visible_hidden',{}).get('10',0)} / {sm.get('binding_visible_hidden',{}).get('01',0)} / {sm.get('binding_visible_hidden',{}).get('00',0)} | {sm.get('visible',{}).get('potential_false_pass',0)} / {sm.get('hidden',{}).get('potential_false_pass',0)} | {sm.get('visible',{}).get('saving_ok',0)} / {sm.get('hidden',{}).get('saving_ok',0)} | {sm.get('visible',{}).get('errors',0)} / {sm.get('hidden',{}).get('errors',0)} | {sm.get('repeat_mismatch')} |
| `DEV_CLR69` 大批次 | 开发诊断 | 11 | {lg.get('visible',{}).get('complete_correct',0)}/11 | {lg.get('hidden',{}).get('complete_correct',0)}/11 | {lg.get('binding_visible_hidden',{}).get('11',0)} / {lg.get('binding_visible_hidden',{}).get('10',0)} / {lg.get('binding_visible_hidden',{}).get('01',0)} / {lg.get('binding_visible_hidden',{}).get('00',0)} | {lg.get('visible',{}).get('potential_false_pass',0)} / {lg.get('hidden',{}).get('potential_false_pass',0)} | {lg.get('visible',{}).get('saving_ok',0)} / {lg.get('hidden',{}).get('saving_ok',0)} | {lg.get('visible',{}).get('errors',0)} / {lg.get('hidden',{}).get('errors',0)} | {lg.get('repeat_mismatch')} |
| P6 正式新来源（`0` 簇审定） | **未执行** | — | — | — | — | — | — | — | — |

## 成功例与最强失败例

- **成功例**：`{ok_case['slot'] if ok_case else 'NONE'}`（arm=`{ok_case['arm'] if ok_case else 'NA'}`，reading=`{ok_case['reading'] if ok_case else 'NA'}`，action=`{ok_case['action'] if ok_case else 'NA'}`，ask=`{ok_case['ask'] if ok_case else 'NA'}`，`correct_numeric_rows={ok_case['correct_numeric_rows'] if ok_case else 0}/{ok_case['n'] if ok_case else 0}`，`correct_ref_rows={ok_case['correct_ref_rows'] if ok_case else 0}/{ok_case['n'] if ok_case else 0}`）。
- **最强失败例**：`{fail_case['slot'] if fail_case else 'NONE'}`（arm=`{fail_case['arm'] if fail_case else 'NA'}`，reading=`{fail_case['reading'] if fail_case else 'NA'}`，expected=`{fail_case['expected'] if fail_case else 'NA'}`，action=`{fail_case['action'] if fail_case else 'NA'}`，`potential_false_pass={fail_case['potential_false_pass'] if fail_case else 0}`，`correct_numeric_rows={fail_case['correct_numeric_rows'] if fail_case else 0}/{fail_case['n'] if fail_case else 0}`，`correct_ref_rows={fail_case['correct_ref_rows'] if fail_case else 0}/{fail_case['n'] if fail_case else 0}`，`error={fail_case['error'] if fail_case else ''}`）。
"""
    (scores_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    # Deterministic checksums EXCLUDING checksums.json itself so running replay twice is 100% idempotent!
    checksums = {
        p.name: sha256_file_lf(p)
        for p in sorted(scores_dir.iterdir())
        if p.is_file() and p.name != "checksums.json"
    }
    (scores_dir / "checksums.json").write_text(json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**summary_obj, "checksums": checksums}
