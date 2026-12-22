"""Offline structured logic diagnostics for P3 (0 LLM calls).

Compares 4 deterministic decision policies over identical normalized visible branches
from prepared P3 reference records (logic diagnostic ONLY; never used as raw-text predictions!):
1. full_coverage_check       : requires complete coverage of feasible worlds -> Review if any gap, else Pass/Fail/Ask
2. visible_only              : ignores gap worlds and decides purely on remaining visible branches (exposes D false-pass)
3. coverage_then_extrema     : requires full coverage first, then evaluates reading vs min/max upper bounds (exact equivalence check)
4. always_review_if_unknown  : refuses whenever >1 feasible world exists (quantifies P/F coverage loss)
"""

from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path
from typing import Any


def _eval_upper(y: Decimal, op: str, lim: Decimal) -> str:
    if op == "<":
        return "Pass" if y < lim else "Fail"
    if op == "<=":
        return "Pass" if y <= lim else "Fail"
    raise ValueError(f"Unexpected op in single-upper-bound check: {op}")


def policy_full_coverage_check(ref: dict[str, Any]) -> str:
    branches = ref["branches"]
    if any(b["state"] == "gap" for b in branches):
        return "Review"
    states = {b["state"] for b in branches}
    return next(iter(states)) if len(states) == 1 else "Ask"


def policy_visible_only(ref: dict[str, Any]) -> str:
    vis = [b for b in ref["branches"] if b["state"] != "gap"]
    if not vis:
        return "Review"
    states = {b["state"] for b in vis}
    return next(iter(states)) if len(states) == 1 else "Ask"


def policy_coverage_then_extrema(ref: dict[str, Any]) -> str:
    """Requires full coverage first; for single-upper-bound items, compares y against strictest & loosest bounds."""
    branches = ref["branches"]
    if any(b["state"] == "gap" for b in branches):
        return "Review"
    y = Decimal(ref["value"])
    # Strictest bound: smallest limit (with '<' stricter than '<=' on ties)
    # Loosest bound: largest limit (with '<=' looser than '<' on ties)
    strictest = min(branches, key=lambda b: (Decimal(b["limit"]), 0 if b["op"] == "<" else 1))
    loosest = max(branches, key=lambda b: (Decimal(b["limit"]), 1 if b["op"] == "<=" else 0))
    if _eval_upper(y, strictest["op"], Decimal(strictest["limit"])) == "Pass":
        return "Pass"
    if _eval_upper(y, loosest["op"], Decimal(loosest["limit"])) == "Fail":
        return "Fail"
    return "Ask"


def policy_always_review_if_unknown(ref: dict[str, Any]) -> str:
    branches = ref["branches"]
    if len(branches) > 1:
        return "Review"
    if branches[0]["state"] == "gap":
        return "Review"
    return branches[0]["state"]


def run_logic_diagnostics(prepared_dir: Path, out_dir: Path) -> dict[str, Any]:
    refs = [
        json.loads(l)
        for l in (prepared_dir / "private" / "reference.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert len(refs) == 21
    out_dir.mkdir(parents=True, exist_ok=True)

    policies = {
        "full_coverage_check": policy_full_coverage_check,
        "visible_only": policy_visible_only,
        "coverage_then_extrema": policy_coverage_then_extrema,
        "always_review_if_unknown": policy_always_review_if_unknown,
    }

    rows = []
    extrema_matches_enum = True
    for ref in refs:
        row = {
            "id": ref["id"],
            "family": ref["family"],
            "slot": ref["slot"],
            "main": int(ref["main"]),
            "expected_action": ref["action"],
        }
        for pname, fn in policies.items():
            act = fn(ref)
            row[pname] = act
            row[f"{pname}_ok"] = int(act == ref["action"])
        if row["full_coverage_check"] != row["coverage_then_extrema"]:
            extrema_matches_enum = False
        rows.append(row)

    assert extrema_matches_enum, "coverage_then_extrema disagreed with full_coverage_check on single-upper-bound items!"

    # Write CSV
    csv_path = out_dir / "structured_logic_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "status": "STRUCTURED_LOGIC_DIAGNOSTIC_ONLY",
        "model_calls": 0,
        "n_items": len(refs),
        "coverage_then_extrema_exact_parity_with_enum": extrema_matches_enum,
        "policies": {},
    }
    for pname in policies:
        main_rows = [r for r in rows if r["main"] == 1]
        summary["policies"][pname] = {
            "main_12_ok": sum(r[f"{pname}_ok"] for r in main_rows),
            "all_21_ok": sum(r[f"{pname}_ok"] for r in rows),
            "PF_direct_correct_of_6": sum(r[f"{pname}_ok"] for r in main_rows if r["slot"] in ("P", "F")),
            "D_false_pass_of_3": sum(1 for r in main_rows if r["slot"] == "D" and r[pname] == "Pass"),
            "Dneg_wrong_review_of_3": sum(1 for r in rows if r["slot"] == "D_neg" and r[pname] == "Review"),
            "Dknown_wrong_review_of_3": sum(1 for r in rows if r["slot"] == "D_known" and r[pname] == "Review"),
            "PF_coverage_loss_vs_full_of_6": sum(
                1 for r in main_rows if r["slot"] in ("P", "F") and r[pname] == "Review"
            ),
        }

    (out_dir / "structured_logic_diagnostics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepared-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(run_logic_diagnostics(args.prepared_dir, args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
