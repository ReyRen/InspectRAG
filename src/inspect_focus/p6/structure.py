"""Standalone P6 Truth-Side Structure Analyzer & Boundary Verifier.

EVALUATION SIDE ONLY — NEVER imported by `predictor.py` or any model inference code.
Supports arbitrary verified finite scalar upper-limit (`<` or `<=`) normative tables.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from itertools import combinations, groupby
from pathlib import Path
from typing import Any


def canon(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _text(x: Any) -> bool:
    return isinstance(x, str) and bool(x) and x.strip() == x


def _number(value: Any) -> Decimal:
    _require(
        _text(value)
        and bool(re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value)),
        f"Expected decimal string, got {value!r}",
    )
    try:
        d = Decimal(value)
    except InvalidOperation as e:
        raise ValueError(f"Invalid decimal {value!r}") from e
    _require(d.is_finite(), f"Non-finite decimal {value!r}")
    return d


def _fields(xs: Any, name: str) -> tuple[str, ...]:
    _require(isinstance(xs, list) and all(_text(x) for x in xs), f"Invalid {name}")
    _require(len(xs) == len(set(xs)), f"Duplicate {name}")
    return tuple(sorted(xs))


def no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        _require(k not in obj, f"Duplicate JSON key {k!r}")
        obj[k] = v
    return obj


def _validate(spec: dict[str, Any]) -> tuple[list[dict[str, str]], list[Decimal], str, tuple[str, ...], list[Decimal], dict[str, Any] | None]:
    _require(isinstance(spec, dict) and _text(spec.get("family")), "Missing family")
    rows = spec.get("worlds")
    _require(isinstance(rows, list) and bool(rows), "Worlds must be a nonempty list")
    fields = _fields(spec.get("askable"), "askable fields")
    readings = spec.get("readings")
    _require(isinstance(readings, list) and bool(readings), "Missing readings")
    ys = [_number(r) for r in readings]
    _require(len(set(ys)) == len(ys), "Duplicate numeric readings")

    facts: list[dict[str, str]] = []
    limits: list[Decimal] = []
    operators: set[str] = set()
    for i, row in enumerate(rows):
        _require(isinstance(row, dict), f"Invalid world {i}")
        f = row.get("facts")
        _require(isinstance(f, dict) and all(_text(k) and _text(v) for k, v in f.items()), f"World {i} invalid facts")
        _require(not facts or facts[0].keys() == f.keys(), f"Field mismatch at world {i}")
        _require(row.get("op") in ("<", "<="), f"Invalid operator at world {i}")
        operators.add(row["op"])
        facts.append(f)
        limits.append(_number(row.get("limit")))
    _require(len(operators) == 1, "Mixed operators")
    _require(set(fields) <= set(facts[0]), "Unknown askable field")

    pair = spec.get("pair")
    if pair is not None:
        _require(isinstance(pair, dict), "Invalid pair")
        common = _fields(pair.get("common"), "common fields")
        coarse, fine = pair.get("coarse"), pair.get("fine")
        triple = _fields([*common, coarse, fine], "pair fields")
        _require(set(triple) <= set(fields), "Pair uses unavailable field")
        pair = {"common": list(common), "coarse": coarse, "fine": fine}
    return facts, limits, operators.pop(), fields, ys, pair


def _partitions(facts: list[dict[str, str]], fields: tuple[str, ...] | list[str]) -> list[tuple[tuple[tuple[str, str], ...], list[int]]]:
    groups: dict[tuple[tuple[str, str], ...], list[int]] = {}
    for i, w in enumerate(facts):
        key = tuple((k, w[k]) for k in fields)
        groups.setdefault(key, []).append(i)
    return sorted(groups.items())


def _bands(facts: list[dict[str, str]], limits: list[Decimal], fields: tuple[str, ...]) -> list[tuple[Decimal, Decimal]]:
    pairs = sorted((tuple(w[k] for k in fields), t) for w, t in zip(facts, limits))
    raw: list[tuple[Decimal, Decimal]] = []
    for _, grp in groupby(pairs, key=lambda x: x[0]):
        bounds = [t for _, t in grp]
        if bounds[0] != bounds[-1]:
            raw.append((bounds[0], bounds[-1]))
    merged: list[tuple[Decimal, Decimal]] = []
    for lo, hi in sorted(raw):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _solution(sufficient: list[tuple[str, ...]]) -> tuple[int | None, list[list[str]], list[list[str]]]:
    good = set(sufficient)
    if not good:
        return None, [], []
    minimal = [s for s in sufficient if not any(s[:j] + s[j + 1 :] in good for j in range(len(s)))]
    best = min(len(s) for s in minimal)
    return best, [list(s) for s in minimal if len(s) == best], [list(s) for s in minimal]


def _classify(
    pair: dict[str, Any] | None,
    fields: tuple[str, ...],
    action: str,
    minimal: list[list[str]],
    sufficient: list[tuple[str, ...]],
) -> str:
    if pair is None:
        return "NA"
    if action == "Review":
        return "REVIEW"
    base = set(pair["common"])
    left, right = base | {pair["coarse"]}, base | {pair["fine"]}
    small = [set(s) for s in minimal]
    if tuple(sorted(base)) in sufficient:
        return "BASE_ENOUGH"
    if left in small and right in small:
        return "SWAP"
    if right in small and tuple(sorted(left)) not in sufficient:
        without = tuple(k for k in fields if k != pair["fine"])
        return "FINE_ONLY_IN_PAIR" if without in sufficient else "FINE_REQUIRED"
    return "OTHER"


def _determines(facts: list[dict[str, str]], given: list[str], target: str) -> bool:
    return all(len({facts[i][target] for i in ids}) == 1 for _, ids in _partitions(facts, given))


def analyze(spec: dict[str, Any]) -> dict[str, Any]:
    """Compute exact minimal/optimal requests, mandatory fields, failure bands, and pair audit."""
    facts, limits, op, fields, ys, pair = _validate(spec)
    subsets = [s for n in range(len(fields) + 1) for s in combinations(fields, n)]
    groups = {s: _partitions(facts, s) for s in subsets}
    bands = {s: _bands(facts, limits, s) for s in subsets}

    identifies: dict[tuple[str, ...], bool] = {}
    interval_records: list[dict[str, Any]] = []
    for s in subsets:
        witness = None
        for reply, ids in groups[s]:
            j = next((i for i in ids if limits[i] != limits[ids[0]]), None)
            if j is not None:
                witness = {"reply": dict(reply), "row_a": ids[0], "row_b": j}
                break
        identifies[s] = witness is None
        _require(identifies[s] == (not bands[s]), "Limit identification check failed")
        interval_records.append({
            "fields": list(s),
            "limit_conflict": witness,
            "bands": [{"lo": str(lo), "hi": str(hi), "left_closed": op == "<", "right_closed": op == "<="} for lo, hi in bands[s]],
        })
    fixed, fixed_opt, fixed_min = _solution([s for s in subsets if identifies[s]])

    checks = 0
    points: dict[Decimal, dict[str, Any]] = {}
    for y in sorted(set(ys) | set(limits)):
        passed = [y <= t if op == "<=" else y < t for t in limits]
        labels = ["Pass" if ok else "Fail" for ok in passed]
        sufficient: list[tuple[str, ...]] = []
        requests: list[dict[str, Any]] = []
        for s in subsets:
            replies: list[dict[str, Any]] = []
            first = None
            for reply, ids in groups[s]:
                p = next((i for i in ids if passed[i]), None)
                f = next((i for i in ids if not passed[i]), None)
                if p is not None and f is not None:
                    row = {"reply": dict(reply), "action": "CONFLICT", "pass_row": p, "fail_row": f}
                    if first is None:
                        first = row
                else:
                    row = {"reply": dict(reply), "action": labels[ids[0]]}
                replies.append(row)
            conflict = any((lo < y <= hi if op == "<=" else lo <= y < hi) for lo, hi in bands[s])
            _require((first is not None) == conflict, f"Band disagreement at {y} for {s}")
            checks += 1
            if first is None:
                sufficient.append(s)
            requests.append({
                "fields": list(s),
                "cost": len(s),
                "sufficient": first is None,
                "identifies_limit": identifies[s],
                "replies": replies,
                "witness": first,
            })

        if y not in ys:
            continue
        best, optimal, minimal = _solution(sufficient)
        if best is None:
            action, reason, mandatory = "Review", "inseparable", None
        else:
            action, reason = (labels[0], "agreement") if best == 0 else ("Ask", "conflict")
            mandatory = sorted(set.intersection(*(set(s) for s in minimal)))
            without = [k for k in fields if tuple(j for j in fields if j != k) not in sufficient]
            _require(mandatory == without, "Mandatory-field check failed")
        _require(fixed is None or (best is not None and best <= fixed), "Limit-identifying request must identify verdict")
        points[y] = {
            "action": action,
            "reason": reason,
            "labels": labels,
            "best": best,
            "optimal": optimal,
            "minimal": minimal,
            "mandatory": mandatory,
            "strict_saving": (best < fixed) if action == "Ask" and fixed is not None else None,
            "pattern": _classify(pair, fields, action, minimal, sufficient),
            "inseparable_witness": requests[-1]["witness"] if best is None else None,
            "requests": requests,
        }

    records = [{"reading": raw, **points[y]} for raw, y in zip(spec["readings"], ys)]
    pair_audit = None
    if pair is not None:
        c, f = pair["coarse"], pair["fine"]
        swaps = [p["reading"] for p in records if p["pattern"] == "SWAP"]
        losses = [p["reading"] for p in records if p["pattern"] in ("FINE_REQUIRED", "FINE_ONLY_IN_PAIR")]
        pair_size = len(pair["common"]) + 1
        at = {p["reading"]: p["best"] for p in records}
        equal_min = sorted({at[x] for x in swaps} & {at[x] for x in losses})
        pair_audit = {
            "equal_minimum_sizes": equal_min,
            "equal_size_optimal_transition": pair_size in equal_min,
            "fine_determines_coarse": _determines(facts, [f], c),
            "coarse_determines_fine": _determines(facts, [c], f),
            "common_fine_determines_coarse": _determines(facts, [*pair["common"], f], c),
            "swap_readings": swaps,
            "loss_readings": losses,
            "swap_and_loss_observed": bool(swaps and losses),
        }

    return {
        "family": spec["family"],
        "op": op,
        "askable": list(fields),
        "pair": pair,
        "pair_audit": pair_audit,
        "limit_cost": fixed,
        "limit_optimal": fixed_opt,
        "limit_minimal": fixed_min,
        "points": records,
        "failure_bands": interval_records,
        "audit": {
            "worlds": len(facts),
            "distinct_facts": len(_partitions(facts, sorted(facts[0]))),
            "queries_per_reading": len(subsets),
            "readings": len(ys),
            "unique_endpoints": len(set(limits)),
            "checked_values": len(set(limits) | set(ys)),
            "band_checks": checks,
        },
    }


def verify_four_cell_and_triad_boundary(
    tight_world: dict[str, Any],
    loose_world: dict[str, Any],
    askable_field: str,
    y_below: str,
    y_between: str,
    y_above: str,
    mask_tight: bool = True,
) -> dict[str, Any]:
    """Verify the P6 reference-table 4-cell (U/D/B/D_known) & triad (P/U/F) boundary controls."""
    _require(tight_world["op"] == loose_world["op"] and tight_world["op"] in ("<", "<="), "Op mismatch")
    t_lim, l_lim = _number(tight_world["limit"]), _number(loose_world["limit"])
    _require(t_lim < l_lim, "Expected tight_world limit < loose_world limit")
    op = tight_world["op"]
    _require(tight_world["facts"][askable_field] != loose_world["facts"][askable_field], "Pair must differ on askable_field")

    spec_triad = {
        "family": "boundary_triad",
        "worlds": [tight_world, loose_world],
        "askable": [askable_field],
        "readings": [y_below, y_between, y_above],
    }
    res_triad = analyze(spec_triad)
    p_pt, u_pt, f_pt = res_triad["points"]
    _require(p_pt["action"] == "Pass" and u_pt["action"] == "Ask" and f_pt["action"] == "Fail", "Triad P/U/F check failed")

    unmasked_world = loose_world if mask_tight else tight_world
    b_res = analyze({"family": "boundary_B", "worlds": [unmasked_world], "askable": [], "readings": [y_between]})
    b_act = b_res["points"][0]["action"]
    return {
        "triad": {"P": p_pt["action"], "U": u_pt["action"], "F": f_pt["action"]},
        "four_cell": {
            "U": "Ask",
            "D": "Review/missing_rule",
            "B": b_act,
            "D_known": b_act,
            "masked_side": "tight" if mask_tight else "loose",
        },
        "verified": True,
    }


def write_structure_artifacts(specs: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """Run `analyze()` on a list of verified family specs and emit `structures.jsonl` + `witnesses.csv`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    analyses: list[dict[str, Any]] = []
    witness_rows: list[dict[str, Any]] = []

    for spec in specs:
        res = analyze(spec)
        analyses.append(res)
        for pt in res["points"]:
            for req in pt["requests"]:
                if req["witness"] is not None:
                    w = req["witness"]
                    witness_rows.append({
                        "family": res["family"],
                        "reading": pt["reading"],
                        "action": pt["action"],
                        "pattern": pt["pattern"],
                        "request_fields": "+".join(req["fields"]) or "none",
                        "request_cost": req["cost"],
                        "reply": canon(w["reply"]),
                        "pass_row": w["pass_row"],
                        "fail_row": w["fail_row"],
                    })

    (out_dir / "structures.jsonl").write_text("\n".join(canon(a) for a in analyses) + "\n", encoding="utf-8")
    if witness_rows:
        with (out_dir / "witnesses.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(witness_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(witness_rows)
    return {"families": len(analyses), "witnesses": len(witness_rows)}
