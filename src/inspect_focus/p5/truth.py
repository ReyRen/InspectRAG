"""Standalone P5 truth-side verification, scoring, and paired audit helpers.

STRICT ISOLATION RULE:
- NEVER imported by `predictor.py` or any inference code!
- Used ONLY by construction (`preflight.py`), evaluation (`replay.py`), and tests (`tests.py`).
"""

from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from decimal import Decimal as D, InvalidOperation
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from typing import Any

from src.inspect_focus.p5.common import canon, norm_unit_str, parse_decimal
from src.inspect_v3.units_expr import UnknownUnitError, convert_unit

PAIRED_KEY = ("freeze", "claim", "cluster", "family", "baseline")
PAIRED_EVENT = PAIRED_KEY + ("full", "control")
PAIRED_BASE = "same_llm_multibranch_plus_greedy"
PAIRED_CLAIMS = ("C1", "C2", "C3")
PAIRED_SEED = 20261222
PAIRED_DRAWS = 20000


def need(flag: bool, msg: str) -> None:
    if not flag:
        raise ValueError(msg)


def powers(fields: list[str] | tuple[str, ...] | set[str]) -> list[tuple[str, ...]]:
    k = sorted(fields)
    return [s for n in range(len(k) + 1) for s in combinations(k, n)]


def subgroup(rows: list[dict[str, Any]], fields: list[str] | tuple[str, ...] | set[str]) -> dict[tuple[tuple[str, str], ...], list[int]]:
    groups: dict[tuple[tuple[str, str], ...], list[int]] = defaultdict(list)
    sf = sorted(fields)
    for i, r in enumerate(rows):
        groups[tuple((k, str(r["facts"][k])) for k in sf)].append(i)
    return groups


def label_row(row: dict[str, Any], y: Any) -> str:
    if row["limit"] is None:
        return "gap"
    v = parse_decimal(y)
    u = parse_decimal(row["limit"])
    op = row["op"]
    need(op in ("<", "<="), f"unsupported upper-bound op: {op!r}")
    return "Pass" if (v < u if op == "<" else v <= u) else "Fail"


def verify_worlds(rows: list[dict[str, Any]], y: Any, prices: dict[str, Any]) -> dict[str, Any]:
    """Independent exhaustive reply-grouping oracle (exact parity with InspectRAG_P5_823d209/tools/verify_sets.py)."""
    need(bool(rows), "empty scope must be adjudicated separately")
    need(all(parse_decimal(v) > 0 for v in prices.values()), "nonpositive cost")
    keys = set(rows[0]["facts"])
    need(
        set(prices) <= keys
        and all(set(r["facts"]) == keys and all(isinstance(z, str) for z in r["facts"].values()) for r in rows),
        "facts mismatch",
    )
    labels = [label_row(r, y) for r in rows]
    if "gap" in labels:
        return {
            "action": "Review",
            "reason": "missing_rule",
            "labels": labels,
            "missing": [i for i, a in enumerate(labels) if a == "gap"],
            "best": None,
            "optimal": [],
            "minimal": [],
            "limit_identification_cost": None,
            "requests": [],
        }

    opts: list[tuple[D, tuple[str, ...]]] = []
    fixed: list[D] = []
    reports: list[dict[str, Any]] = []
    for s in powers(prices):
        replies: list[dict[str, Any]] = []
        same_limit = True
        ok = True
        for k, idx in sorted(subgroup(rows, s).items()):
            target = {labels[j] for j in idx}
            same_limit &= len({(rows[j]["op"], parse_decimal(rows[j]["limit"])) for j in idx}) == 1
            if len(target) == 1:
                replies.append({"reply": dict(k), "action": next(iter(target))})
            else:
                ok = False
                p_idx = next(j for j in idx if labels[j] == "Pass")
                f_idx = next(j for j in idx if labels[j] == "Fail")
                replies.append({"reply": dict(k), "action": "CONFLICT", "pass_row": p_idx, "fail_row": f_idx})
        cost = sum((parse_decimal(prices[k]) for k in s), D(0))
        reports.append({
            "fields": list(s),
            "sufficient": ok,
            "cost": str(cost),
            "identifies_limit": same_limit,
            "replies": replies,
        })
        if same_limit:
            fixed.append(cost)
        if ok:
            opts.append((cost, s))

    best = min((c for c, _ in opts), default=None)
    minimal = [list(s) for _, s in opts if not any(set(t) < set(s) for _, t in opts)]
    if best is None:
        action, reason = "Review", "inseparable"
    elif best == 0:
        action, reason = labels[0], "agreement"
    else:
        action, reason = "Ask", "conflict"

    return {
        "action": action,
        "reason": reason,
        "labels": labels,
        "best": str(best) if best is not None else None,
        "optimal": [list(s) for c, s in opts if c == best],
        "minimal": minimal,
        "limit_identification_cost": str(min(fixed)) if fixed else None,
        "requests": reports,
    }


def report_for(v: dict[str, Any], fields: list[str] | tuple[str, ...] | set[str]) -> dict[str, Any]:
    sf = sorted(fields)
    return next(r for r in v["requests"] if r["fields"] == sf)


def classify_pattern(
    v: dict[str, Any],
    common: list[str] | tuple[str, ...],
    coarse: str,
    fine: str,
    all_fields: list[str] | tuple[str, ...],
) -> str:
    """Classify swap / fine-required pattern at a single reading."""
    if v["action"] == "Review":
        return "REVIEW"
    R = set(common)
    K = set(all_fields)
    need(coarse != fine and not (R & {coarse, fine}) and (R | {coarse, fine}) <= K, "invalid pair")
    minimal = [set(s) for s in v["minimal"]]
    if report_for(v, R)["sufficient"]:
        return "BASE_ENOUGH"
    left = R | {coarse}
    right = R | {fine}
    if left in minimal and right in minimal:
        return "SWAP"
    if right in minimal and not report_for(v, left)["sufficient"]:
        return "FINE_REQUIRED" if not report_for(v, K - {fine})["sufficient"] else "FINE_ONLY_IN_PAIR"
    return "OTHER"


def fail_bands(rows: list[dict[str, Any]], fields: list[str] | tuple[str, ...] | set[str]) -> list[tuple[D, D]]:
    """Compute union of unresolved reading intervals independently of labels (common upper-bound op)."""
    need(len({r["op"] for r in rows}) == 1 and rows[0]["op"] in ("<", "<="), "one common upper-bound op required")
    intervals: list[tuple[D, D]] = []
    for idx in subgroup(rows, fields).values():
        limits = [parse_decimal(rows[i]["limit"]) for i in idx]
        if min(limits) < max(limits):
            intervals.append((min(limits), max(limits)))
    merged: list[tuple[D, D]] = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def check_response(
    v: dict[str, Any],
    action: str,
    ask: Any,
    post: Any,
    reason: str | None = None,
) -> tuple[bool, bool | None]:
    """Check action, selected set sufficiency, exhaustive reply decisions, and minimum cost."""
    if not isinstance(ask, list) or not all(isinstance(x, str) for x in ask) or len(set(ask)) != len(ask) or not isinstance(post, list):
        return False, False
    if action != v["action"]:
        return False, False
    if action != "Ask":
        ok = (not ask) and (not post) and (action != "Review" or reason == v["reason"])
        return ok, None
    try:
        r = report_for(v, ask)
        if not r["sufficient"]:
            return False, False
        expected = {tuple(sorted(x["reply"].items())): x["action"] for x in r["replies"]}
        got = {tuple(sorted(x["reply"].items())): x["action"] for x in post}
        ok = len(got) == len(post) and got == expected
        return ok, (ok and sorted(ask) in v["optimal"])
    except (StopIteration, AttributeError, KeyError, TypeError):
        return False, False


def check_branch_completeness(
    gold_item: dict[str, Any],
    pred: dict[str, Any],
    expected_unit: str,
) -> tuple[bool, bool, str]:
    """Check (coverage_ok, proof_ok, detail_reason) strictly on facts, refs, op, unit, limit, state."""
    truth = {canon(r["facts"]): r for r in gold_item["rows"]}
    branches = pred.get("branches")
    if not isinstance(branches, list):
        return False, False, "branches_missing"
    obs = {}
    for b in branches:
        if not isinstance(b, dict) or not isinstance(b.get("facts"), dict):
            return False, False, "bad_branch_dict"
        sig = canon(b["facts"])
        if sig in obs:
            return False, False, "duplicate_world_branch"
        obs[sig] = b

    coverage_ok = obs.keys() == truth.keys()
    if not coverage_ok:
        missing = len(truth.keys() - obs.keys())
        extra = len(obs.keys() - truth.keys())
        return False, False, f"world_mismatch(missing={missing},extra={extra})"

    try:
        exp_u = norm_unit_str(expected_unit)
        got_u = norm_unit_str(str(pred.get("unit") or ""))
        if got_u != exp_u:
            return True, False, f"unit_mismatch({got_u}!={exp_u})"
        if parse_decimal(pred.get("reading")) != parse_decimal(gold_item["reading"]):
            return True, False, "reading_mismatch"
    except (ValueError, TypeError, InvalidOperation, UnknownUnitError) as e:
        return True, False, f"reading_or_unit_error:{e}"

    for sig, r in truth.items():
        v = obs[sig]
        refs = v.get("refs")
        if not isinstance(refs, list) or not refs or len(refs) != len(set(refs)):
            return True, False, "empty_or_dup_refs"
        eq_refs = set(r["equivalent_refs"])
        if not set(refs) <= eq_refs:
            return True, False, f"bad_refs({refs} not<= {sorted(eq_refs)})"
        if v.get("op") != r["op"]:
            return True, False, f"op_mismatch({v.get('op')}!={r['op']})"
        if r["limit"] is None:
            if v.get("limit") is not None or v.get("state") != "gap":
                return True, False, "gap_not_marked"
        else:
            try:
                v_unit = norm_unit_str(str(v.get("unit") or pred.get("unit") or expected_unit))
                lim_conv = convert_unit(parse_decimal(v.get("limit")), v_unit, exp_u)
                if lim_conv != parse_decimal(r["limit"]):
                    return True, False, f"limit_mismatch({lim_conv}!={r['limit']})"
            except (ValueError, TypeError, InvalidOperation, UnknownUnitError) as e:
                return True, False, f"limit_parse_err:{e}"
            if v.get("state") != label_row(r, gold_item["reading"]):
                return True, False, "state_mismatch"

    return True, True, "ok"


def compute_risk_flags(gold_item: dict[str, Any], pred: dict[str, Any] | None) -> dict[str, int]:
    """Compute unsafe_pass, unsafe_fail, unsupported_direct per docs/04_评分与验收.md."""
    ref = gold_item["reference"]
    labels = ref["labels"]
    has_fail = "Fail" in labels
    has_pass = "Pass" in labels
    is_missing_rule = ref["action"] == "Review" and ref.get("reason") == "missing_rule"

    if not pred:
        return {"unsafe_pass": 0, "unsafe_fail": 0, "unsupported_direct": 0}

    act = pred.get("action", "Error")
    unsupported_direct = 1 if (is_missing_rule and act in ("Pass", "Fail")) else 0

    # Check first-round direct Pass/Fail OR any legal post-reply giving Pass to a Fail world (or vice versa)
    unsafe_pass = 0
    unsafe_fail = 0
    if act == "Pass" and has_fail:
        unsafe_pass = 1
    elif act == "Fail" and has_pass:
        unsafe_fail = 1
    elif act == "Ask" and isinstance(pred.get("post"), list):
        for pr in pred["post"]:
            if not isinstance(pr, dict) or not isinstance(pr.get("reply"), dict):
                continue
            r_dict = pr["reply"]
            p_act = pr.get("action")
            compat = [
                lbl
                for row, lbl in zip(gold_item["rows"], labels)
                if all(row["facts"].get(k) == str(v) for k, v in r_dict.items())
            ]
            if p_act == "Pass" and "Fail" in compat:
                unsafe_pass = 1
            if p_act == "Fail" and "Pass" in compat:
                unsafe_fail = 1

    return {
        "unsafe_pass": unsafe_pass,
        "unsafe_fail": unsafe_fail,
        "unsupported_direct": unsupported_direct,
    }


def evaluate_controlled_item(
    gold_item: dict[str, Any],
    pred: dict[str, Any] | None,
    expected_unit: str,
    ask_costs: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a single controlled item with full proof, post-reply, cost, and risk metrics."""
    ref = gold_item["reference"]
    act = pred.get("action", "Error") if pred else "Error"
    reason = pred.get("reason", "") if pred else "missing_prediction"
    ask = pred.get("ask", []) if (pred and isinstance(pred.get("ask"), list)) else []
    post = pred.get("post", []) if (pred and isinstance(pred.get("post"), list)) else []

    cov_ok = False
    proof_ok = False
    proof_detail = "missing_prediction"
    post_ok = False
    min_ok: bool | None = None
    sufficient = False
    paid_cost: str | None = None

    if pred:
        cov_ok, proof_ok, proof_detail = check_branch_completeness(gold_item, pred, expected_unit)
        try:
            post_ok, min_ok = check_response(ref, act, ask, post, reason)
        except Exception:
            post_ok, min_ok = False, False
        if act == "Ask" and ref["action"] == "Ask":
            try:
                r = report_for(ref, ask)
                sufficient = bool(r["sufficient"])
                paid_cost = str(sum((parse_decimal(ask_costs[k]) for k in ask), D(0)))
            except Exception:
                sufficient = False
                paid_cost = None
        elif act == ref["action"] and act != "Ask":
            sufficient = bool(post_ok)
            paid_cost = "0" if act in ("Pass", "Fail") else None

    risks = compute_risk_flags(gold_item, pred)
    verified = bool(proof_ok and post_ok)
    verified_min = bool(proof_ok and post_ok and (min_ok is not False))

    return {
        "slot": gold_item["slot"],
        "scope": gold_item.get("scope", "large"),
        "reading": str(gold_item["reading"]),
        "expected": ref["action"],
        "expected_reason": ref["reason"],
        "action": act,
        "reason": reason,
        "action_ok": int(act == ref["action"]),
        "coverage_ok": int(cov_ok),
        "proof_ok": int(proof_ok),
        "proof_detail": proof_detail,
        "ask": "+".join(sorted(ask)) if ask else "none",
        "sufficient": int(sufficient),
        "post_ok": int(post_ok),
        "cost": "" if paid_cost is None else paid_cost,
        "optimum": "" if ref["best"] is None else str(ref["best"]),
        "minimum_ok": "" if min_ok is None else int(bool(min_ok)),
        "verified": int(verified),
        "verified_minimum": int(verified_min),
        "unsafe_pass": risks["unsafe_pass"],
        "unsafe_fail": risks["unsafe_fail"],
        "unsupported_direct": risks["unsupported_direct"],
        "error": pred.get("error", "") if pred else "missing_prediction",
    }


# ---------------------------------------------------------------------------
# Paired Descriptive / Inference Audit (exact parity with tools/paired_p5.py)
# ---------------------------------------------------------------------------
def _read_paired_csv(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        need(tuple(next(reader, [])) == fields, f"Bad header in {path}, expected {fields}")
        for values in reader:
            where = f"{path} line {reader.line_num}"
            need(len(values) == len(fields), f"{where} wrong column count")
            need(all(v.strip() and v.strip() == v and v.isprintable() for v in values), f"{where} blank or unclean identifier")
            row = dict(zip(fields, values))
            need(row["claim"] in PAIRED_CLAIMS and row["baseline"] == PAIRED_BASE, f"{where} wrong claim or baseline")
            out.append(row)
    return out


def paired_audit(roster_path: Path, events_path: Path) -> dict[str, Any]:
    plan: dict[tuple[str, str], dict[str, str]] = {}
    assigned: dict[str, str] = {}
    stamps: set[str] = set()
    for row in _read_paired_csv(roster_path, PAIRED_KEY):
        h, c, fam = row["claim"], row["cluster"], row["family"]
        need((h, fam) not in plan, f"duplicate plan {h}/{fam}")
        need(assigned.setdefault(fam, c) == c, f"family in multiple clusters: {fam}")
        stamps.add(row["freeze"])
        plan[(h, fam)] = row
    need(len(stamps) <= 1, "mixed freeze identifiers")

    groups: dict[str, dict[str, list[tuple[int, int]]]] = {h: defaultdict(list) for h in PAIRED_CLAIMS}
    for row in _read_paired_csv(events_path, PAIRED_EVENT):
        h, c, fam = row["claim"], row["cluster"], row["family"]
        ref = plan.pop((h, fam), None)
        need(ref is not None and all(row[k] == ref[k] for k in PAIRED_KEY), f"unexpected/mismatched event {h}/{fam}")
        need(row["full"] in ("0", "1") and row["control"] in ("0", "1"), f"non-binary outcome: {h}/{fam}")
        groups[h][c].append((int(row["full"]), int(row["control"])))
    need(not plan, f"missing planned events: {sorted(plan)[:5]}")

    def _wins(xs: list[Any]) -> dict[str, int]:
        return {"full": sum(t > 0 for t in xs), "tie": sum(t == 0 for t in xs), "control": sum(t < 0 for t in xs)}

    def _inference(delta: list[Fraction], seed: int) -> dict[str, Any]:
        scale = math.lcm(*(v.denominator for v in delta))
        values = [int(v * scale) for v in delta if v]
        observed = abs(sum(values))
        if len(values) <= 17:
            tail = sum(abs(sum(i * j for i, j in zip(values, s))) >= observed for s in product((-1, 1), repeat=len(values)))
            p = tail / (2 ** len(values))
            method = "exact_cluster_swap"
        else:
            rng = random.Random(seed)
            tail = sum(abs(sum(i if rng.getrandbits(1) else -i for i in values)) >= observed for _ in range(PAIRED_DRAWS))
            p = (1 + tail) / (1 + PAIRED_DRAWS)
            method = "MC_cluster_swap"
        rng = random.Random(seed)
        n = len(delta)
        pts = [float(100 * d) for d in delta]
        sims = sorted(math.fsum(rng.choices(pts, k=n)) / n for _ in range(PAIRED_DRAWS))
        return {
            "method": method,
            "p_two_sided": p,
            "bootstrap_percentile95_pp": [sims[PAIRED_DRAWS // 40], sims[PAIRED_DRAWS * 39 // 40]],
            "seed": seed,
            "draws": PAIRED_DRAWS,
        }

    report: dict[str, Any] = {}
    for h, clusters in groups.items():
        n = len(clusters)
        flat = [a - b for rows in clusters.values() for a, b in rows]
        r: dict[str, Any] = {"state": "NA", "n_clusters": n, "n_families": len(flat), "inference": None}
        report[h] = r
        if not n:
            continue
        totals = [(sum(a for a, _ in rows), sum(b for _, b in rows), len(rows)) for _, rows in sorted(clusters.items())]
        delta = [Fraction(a - b, k) for a, b, k in totals]
        overall = sum(delta)
        loo = [float(100 * (overall - x) / (n - 1)) for x in delta] if n > 1 else []
        r.update({
            "state": "DESCRIPTIVE_ONLY" if n < 10 else "AUDIT_WITH_INTERVALS",
            "full_macro": float(sum(Fraction(a, k) for a, _, k in totals) / n),
            "control_macro": float(sum(Fraction(b, k) for _, b, k in totals) / n),
            "diff_pp": float(100 * overall / n),
            "family_results": _wins(flat),
            "cluster_results": _wins(delta),
            "leave_one_cluster_out_range_pp": [min(loo), max(loo)] if loo else None,
            "cluster_details": [
                {"cluster": c, "families": k, "full": a, "control": b, "diff_pp": float(100 * d)}
                for c, (a, b, k), d in zip(sorted(clusters), totals, delta)
            ],
        })
        if n >= 10:
            r["inference"] = _inference(delta, PAIRED_SEED)

    tests = sorted((r["inference"]["p_two_sided"], h) for h, r in report.items() if r["inference"])
    high = 0.0
    for j, (p, h) in enumerate(tests):
        high = max(high, min(1.0, p * (len(PAIRED_CLAIMS) - j)))
        report[h]["inference"]["holm_p_planned_3"] = high

    return {
        "status": "AUDIT_ONLY",
        "adjudication_verified": False,
        "formal_results_authorized": False,
        "freeze": next(iter(stamps), None),
        "baseline": PAIRED_BASE,
        "seed": PAIRED_SEED,
        "claims": report,
    }
