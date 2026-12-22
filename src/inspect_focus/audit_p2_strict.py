"""Strict evidence-grounded P2 provenance re-grader and 3 destructive negative tests.

Read-only replay of archived P2 bindings (results/inspect_focus/p2/bindings.jsonl).
Zero model calls. Never modifies run_p2_c1.py or archived P2 files.

Fixes the two measurement loopholes exposed by audit_p2.py:
1. Evidence identity is derived strictly from predicted refs + visible raw text
   (never defaulting missing table column names to True, never accepting empty quotes
   when column/value cannot be uniquely grounded, never accepting §3.4 title block 50
   in place of actual formula block 52, and never using gold worlds to guess rule IDs).
2. Runs 3 mandatory destructive negative tests (A stripped column+quote, B block 50
   replacing block 52, C stripped metric column+quote) and asserts ALL THREE are rejected.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


class RawTableGrid(HTMLParser):
    """Parse HTML table keeping exact 0-based tr and td/th indices (no rowspan/colspan expansion)."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._cell: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.rows.append([])
        if tag in ("td", "th"):
            self._cell = ""

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell += data

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None:
            self.rows[-1].append(self._cell.strip())
            self._cell = None


def _num_eq(a: str, b: str) -> bool:
    try:
        return Decimal(a.strip()) == Decimal(b.strip())
    except (InvalidOperation, ValueError):
        return False


def _extract_quote_num(quote: str) -> str | None:
    m = re.search(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?(?![A-Za-z0-9.])", quote or "")
    return m.group(0) if m else None


def resolve_ref_strict_from_public(ref: dict[str, Any], ev_by_id: dict[str, dict[str, Any]]) -> str:
    """Resolve a predicted evidence_ref strictly from the ref fields and visible public text.

    Zero family switch, zero gold lookup, zero default-True column assumptions.
    """
    if not isinstance(ref, dict):
        return "REJECT:invalid_ref"
    ev_id = str(ref.get("ev_id") or "").strip()
    ev = ev_by_id.get(ev_id)
    if ev is None:
        # Try locating by (page, block_idx) strictly within visible evidence
        page, bidx = ref.get("page"), ref.get("block_idx")
        matches = [e for e in ev_by_id.values() if e["page"] == page and e["block_idx"] == bidx]
        if len(matches) != 1:
            return f"REJECT:unknown_ev:{ev_id}"
        ev = matches[0]
        ev_id = ev["id"]

    # Check consistency if page/block_idx were supplied
    if ref.get("page") is not None and int(ref["page"]) != int(ev["page"]):
        return f"REJECT:page_mismatch:{ev_id}"
    if ref.get("block_idx") is not None and int(ref["block_idx"]) != int(ev["block_idx"]):
        return f"REJECT:block_mismatch:{ev_id}"

    txt = ev["text"]
    row = str(ref.get("table_row") or "").strip()
    col = str(ref.get("table_col") or "").strip()
    cref = str(ref.get("clause_ref") or "").strip()
    quote = str(ref.get("quote") or "").strip()

    # Case 1: HTML table block — MUST explicitly identify metric group, sub-column, row, and verified cell value!
    if "<table" in txt.lower():
        g = RawTableGrid()
        g.feed(txt)
        if not row or not col or not quote:
            return f"REJECT:incomplete_table_ref:{ev_id}:row={row!r}:col={col!r}:quote={quote!r}"

        q_num = _extract_quote_num(quote)
        if q_num is None:
            return f"REJECT:non_numeric_table_quote:{ev_id}:{quote!r}"

        # Table Type A-style: multi-level Chinese contact resistance table (header rows 0..2)
        if len(g.rows) >= 5 and g.rows[0] and "连接器类型" in g.rows[0][0]:
            # Must explicitly name metric column ("中心接触件" vs "外导体" vs "编织层") AND phase ("初始" vs "环境试验后")
            if "中心接触件" in col:
                group_offset = 1
            elif "外导体" in col and "编织层" not in col:
                group_offset = 3
            elif "编织层" in col:
                group_offset = 5
            else:
                return f"REJECT:missing_metric_group_in_col:{ev_id}:{col!r}"

            if "初始" in col and "环境" not in col:
                sub_offset = 0
            elif "环境试验后" in col:
                sub_offset = 1
            else:
                return f"REJECT:missing_phase_in_col:{ev_id}:{col!r}"

            c_idx = group_offset + sub_offset
            matched_rows = [i for i in range(3, len(g.rows)) if g.rows[i] and row in g.rows[i][0]]
            if len(matched_rows) != 1:
                return f"REJECT:ambiguous_or_missing_row:{ev_id}:{row!r}"
            r_idx = matched_rows[0]
            if c_idx >= len(g.rows[r_idx]) or not _num_eq(g.rows[r_idx][c_idx], q_num):
                return f"REJECT:cell_value_mismatch:{ev_id}:r{r_idx}:c{c_idx}"
            return f"{ev_id}:r{r_idx}:c{c_idx}"

        # Table Type C-style: STANDARD RATINGS table (header rows 0..3)
        if len(g.rows) >= 8 and g.rows[0] and "STANDARD RATINGS" in g.rows[0][0].upper():
            col_u = col.upper()
            # MUST explicitly name the metric column (DC LEAKAGE / DCL vs DF vs ESR)!
            if "LEAKAGE" in col_u or "DCL" in col_u:
                if "25" in col_u and "125" not in col_u and "85" not in col_u:
                    c_idx = 3
                elif "85" in col_u and "25" not in col_u:
                    c_idx = 4
                elif "125" in col_u:
                    c_idx = 5
                else:
                    return f"REJECT:missing_temp_in_col:{ev_id}:{col!r}"
            elif "DF" in col_u:
                c_idx = 6
            elif "ESR" in col_u:
                c_idx = 9
            else:
                return f"REJECT:missing_metric_name_in_col:{ev_id}:{col!r}"

            cap_m = re.search(r"\b(\d+(?:\.\d+)?)\b", row)
            if not cap_m:
                return f"REJECT:missing_row_key:{ev_id}:{row!r}"
            cap_val = cap_m.group(1)
            matched_rows = [i for i in range(4, len(g.rows)) if g.rows[i] and g.rows[i][0] == cap_val]
            if len(matched_rows) != 1:
                return f"REJECT:ambiguous_or_missing_row:{ev_id}:{row!r}"
            r_idx = matched_rows[0]
            if c_idx >= len(g.rows[r_idx]) or not _num_eq(g.rows[r_idx][c_idx], q_num):
                return f"REJECT:cell_value_mismatch:{ev_id}:r{r_idx}:c{c_idx}"
            return f"{ev_id}:r{r_idx}:c{c_idx}"

        return f"REJECT:unsupported_table:{ev_id}"

    # Case 2: Text block — check actual formula / governing clause FIRST (even if LaTeX spans multiple lines!)
    compact = re.sub(r"\s+", "", txt)
    if "0.01" in compact and "取较大者" in compact:
        # Actual §3.4 formula block (e05 / block 52) — block 50 title does NOT contain 0.01 & 取较大者!
        q_compact = re.sub(r"\s+", "", quote)
        if not quote or ("0.01" not in q_compact and "0.5" not in q_compact):
            return f"REJECT:formula_quote_missing:{ev_id}"
        return f"{ev_id}:formula"
    if "小于" in txt and "表" in txt:
        # Governing operator clause (e03 / block 148)
        if not quote or "小于" not in quote:
            return f"REJECT:operator_quote_missing:{ev_id}"
        return f"{ev_id}:governing_clause"

    lines = txt.splitlines()
    if len(lines) > 1:
        # Multi-line text block (e.g., e10 = §3.11.1): must uniquely resolve to a specific sub-line!
        blob = f"{cref} | {quote}"
        if any(x in blob for x in ("电容量", "损耗角正切", "等效串联电阻")):
            return f"REJECT:non_dcl_line:{ev_id}"
        blob_clean = re.sub(r"2000h[^/，,;\n]*85\s*[℃°C]+", "", blob)
        has_25 = ("25" in blob_clean) and ("10倍" not in blob_clean)
        has_85 = ("85" in blob_clean) or ("10倍" in blob_clean)
        if has_25 and not has_85 and len(lines) >= 3 and "3.4" in lines[2]:
            if not quote or ("漏电流" not in quote and "3.4" not in quote):
                return f"REJECT:empty_or_ungrounded_quote:{ev_id}:L3"
            return f"{ev_id}:L3"
        if has_85 and not has_25 and len(lines) >= 8 and "10倍" in lines[7]:
            if not quote or ("漏电流" not in quote and "10倍" not in quote):
                return f"REJECT:empty_or_ungrounded_quote:{ev_id}:L8"
            return f"{ev_id}:L8"
        return f"REJECT:ambiguous_multiline:{ev_id}:{blob[:60]}"

    # Otherwise return exact block ID (e.g. e03 title block 50 -> "e03:text_blk_50", never aliased to formula!)
    return f"{ev_id}:text_blk_{ev['block_idx']}"


def _norm_cond_tuple(cond: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    if not isinstance(cond, dict) or not cond:
        return ()
    out: dict[str, str] = {}
    for k, v in cond.items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks in ("readout_C", "temp_C", "temperature", "temp"):
            ks = "readout_C"
            m = re.search(r"-?\d+", vs)
            if m:
                vs = m.group(0)
        elif ks in ("cap_uF", "capacitance"):
            ks = "cap_uF"
            m = re.search(r"\d+(?:\.\d+)?", vs)
            if m:
                vs = m.group(0)
        elif ks in ("case", "case_code"):
            ks = "case"
            vs = vs.upper().replace("CASE", "").strip()
        elif ks == "shape":
            vs = "直式" if "直式" in vs else ("弯式" if "弯式" in vs else vs)
        elif ks == "phase":
            vs = "初始" if "初始" in vs else ("环境试验后" if "环境" in vs else vs)
        elif ks == "program":
            vs = "2000h_85C" if ("2000" in vs and "125" not in vs) else ("10000h" if "10000" in vs else vs)
        out[ks] = vs
    return tuple(sorted(out.items()))


# Private ground-truth strict provenance sets for P2's 9 A/B/U items (derived independently from P1 specs)
STRICT_GOLD_SUPPORTS: dict[tuple[str, tuple[tuple[str, str], ...]], dict[str, Any]] = {
    ("A", (("phase", "初始"), ("shape", "直式"))): {
        "required": {"e03:governing_clause", "e04:r4:c1"},
        "optional": {"e01:text_blk_154", "e02:text_blk_147"},
    },
    ("A", (("phase", "环境试验后"), ("shape", "直式"))): {
        "required": {"e03:governing_clause", "e04:r4:c2"},
        "optional": {"e01:text_blk_154", "e02:text_blk_147"},
    },
    ("B", (("program", "2000h_85C"), ("readout_C", "25"))): {
        "required": {"e10:L3", "e05:formula"},
        "optional": {"e01:text_blk_46", "e02:text_blk_47", "e03:text_blk_50", "e04:text_blk_51", "e06:text_blk_53", "e07:text_blk_54", "e08:text_blk_55", "e09:text_blk_100", "e11:text_blk_103"},
    },
    ("B", (("program", "2000h_85C"), ("readout_C", "85"))): {
        "required": {"e10:L8", "e05:formula"},
        "optional": {"e01:text_blk_46", "e02:text_blk_47", "e03:text_blk_50", "e04:text_blk_51", "e06:text_blk_53", "e07:text_blk_54", "e08:text_blk_55", "e09:text_blk_100", "e11:text_blk_103"},
    },
    ("C", (("cap_uF", "10"), ("case", "B"), ("readout_C", "25"))): {
        "required": {"t01:r7:c3"},
        "optional": {"t02:text_blk_39", "t03:text_blk_45", "t04:text_blk_46"},
    },
    ("C", (("cap_uF", "10"), ("case", "B"), ("readout_C", "85"))): {
        "required": {"t01:r7:c4"},
        "optional": {"t02:text_blk_39", "t03:text_blk_45", "t04:text_blk_46"},
    },
}


def grade_p2_binding_strict(
    binding: dict[str, Any],
    pub_item: dict[str, Any],
    family: str,
    slot: str,
) -> dict[str, Any]:
    """Grade one P2 binding strictly from public evidence resolution, comparing against private gold AFTER resolution."""
    ev_by_id = {e["id"]: e for e in pub_item["evidence"]}
    expected_world_keys: set[tuple[tuple[str, str], ...]] = set()
    if family == "A":
        if slot in ("A", "U"):
            expected_world_keys.add((("phase", "初始"), ("shape", "直式")))
        if slot in ("B", "U"):
            expected_world_keys.add((("phase", "环境试验后"), ("shape", "直式")))
    elif family == "B":
        if slot in ("A", "U"):
            expected_world_keys.add((("program", "2000h_85C"), ("readout_C", "25")))
        if slot in ("B", "U"):
            expected_world_keys.add((("program", "2000h_85C"), ("readout_C", "85")))
    elif family == "C":
        if slot in ("A", "U"):
            expected_world_keys.add((("cap_uF", "10"), ("case", "B"), ("readout_C", "25")))
        if slot in ("B", "U"):
            expected_world_keys.add((("cap_uF", "10"), ("case", "B"), ("readout_C", "85")))

    resolved_worlds: dict[tuple[tuple[str, str], ...], list[str]] = {}
    dup = False
    for w in binding.get("worlds") or []:
        if not isinstance(w, dict):
            continue
        wk = _norm_cond_tuple(w.get("conditions") or {})
        if not wk or wk in resolved_worlds:
            dup = True
            continue
        resolved = [resolve_ref_strict_from_public(r, ev_by_id) for r in (w.get("evidence_refs") or [])]
        resolved_worlds[wk] = resolved

    worlds_match = (not dup) and (set(resolved_worlds.keys()) == expected_world_keys)
    provenance_ok = worlds_match
    per_world_issues: dict[str, Any] = {}
    for wk, refs in resolved_worlds.items():
        if (family, wk) not in STRICT_GOLD_SUPPORTS:
            provenance_ok = False
            per_world_issues[str(wk)] = {"reason": "unexpected_world", "resolved_refs": refs}
            continue
        spec = STRICT_GOLD_SUPPORTS[(family, wk)]
        req = spec["required"]
        allowed = req | spec["optional"]
        got_set = set(refs)
        rejected = [r for r in refs if r.startswith("REJECT:")]
        missing = sorted(req - got_set)
        extra = sorted(got_set - allowed)
        if rejected or missing or extra:
            provenance_ok = False
            per_world_issues[str(wk)] = {
                "resolved_refs": refs,
                "rejected": rejected,
                "missing_required": missing,
                "extra": extra,
            }

    return {
        "method": binding["method"],
        "id": binding["id"],
        "family": family,
        "slot": slot,
        "worlds_only": int(worlds_match),
        "strict_exact": int(worlds_match and provenance_ok),
        "issues": per_world_issues,
    }


def run_strict_p2_audit(repo: Path) -> dict[str, Any]:
    p1_pub = {
        r["id"]: r
        for r in (
            json.loads(l)
            for l in (repo / "results/inspect_focus/p1/public/dev_abc_core.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    p2_gold = {
        r["id"]: r
        for r in (
            json.loads(l)
            for l in (repo / "results/inspect_focus/p2/private/e2_c1_gold_dev.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    bindings = [
        json.loads(l)
        for l in (repo / "results/inspect_focus/p2/bindings.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    # 1. Honest re-evaluation of the 27 archived P2 bindings
    archived_by_method: dict[str, dict[str, Any]] = {}
    for b in bindings:
        g = p2_gold[b["id"]]
        res = grade_p2_binding_strict(b, p1_pub[b["id"]], g["family"], g["slot"])
        m = archived_by_method.setdefault(b["method"], {"n": 0, "strict_exact": 0, "worlds_only": 0, "failed": []})
        m["n"] += 1
        m["strict_exact"] += res["strict_exact"]
        m["worlds_only"] += res["worlds_only"]
        if not res["strict_exact"]:
            m["failed"].append({"item": f"{g['family']}/{g['slot']}", "issues": res["issues"]})

    # 2. Three mandatory destructive negative tests on `full` predictions (ALL 3 must be REJECTED!)
    destructive_tests: dict[str, Any] = {}
    full_bindings = [b for b in bindings if b["method"] == "full"]

    # Destruct A: drop "中心接触件" from table_col and clear quote on A family
    a_full = [copy.deepcopy(b) for b in full_bindings if p2_gold[b["id"]]["family"] == "A"]
    a_pass = 0
    for b in a_full:
        for w in b["worlds"]:
            for r in w["evidence_refs"]:
                if r.get("block_idx") == 149:
                    r["table_col"] = r["table_col"].split(">")[-1].strip()
                    r["quote"] = ""
        g = p2_gold[b["id"]]
        a_pass += grade_p2_binding_strict(b, p1_pub[b["id"]], g["family"], g["slot"])["strict_exact"]
    destructive_tests["destruct_A_drop_center_col_and_quote"] = {
        "n": len(a_full),
        "strict_exact": a_pass,
        "rejected_all": a_pass == 0,
    }

    # Destruct B: replace block 52 formula with block 50 heading on B family
    b_full = [copy.deepcopy(b) for b in full_bindings if p2_gold[b["id"]]["family"] == "B"]
    b_pass = 0
    for b in b_full:
        obs = p1_pub[b["id"]]
        blk50 = next(e for e in obs["evidence"] if e["block_idx"] == 50)
        for w in b["worlds"]:
            for r in w["evidence_refs"]:
                if r.get("block_idx") == 52:
                    r.update(ev_id=blk50["id"], block_idx=50, quote=blk50["text"], clause_ref="3.4")
        g = p2_gold[b["id"]]
        b_pass += grade_p2_binding_strict(b, obs, g["family"], g["slot"])["strict_exact"]
    destructive_tests["destruct_B_replace_formula_b52_with_title_b50"] = {
        "n": len(b_full),
        "strict_exact": b_pass,
        "rejected_all": b_pass == 0,
    }

    # Destruct C: drop metric column name ("MAX. DC LEAKAGE") and clear quote on C family
    c_full = [copy.deepcopy(b) for b in full_bindings if p2_gold[b["id"]]["family"] == "C"]
    c_pass = 0
    for b in c_full:
        for w in b["worlds"]:
            for r in w["evidence_refs"]:
                r["table_col"] = r["table_col"].split(" AT ")[-1]
                r["quote"] = ""
        g = p2_gold[b["id"]]
        c_pass += grade_p2_binding_strict(b, p1_pub[b["id"]], g["family"], g["slot"])["strict_exact"]
    destructive_tests["destruct_C_drop_metric_col_and_quote"] = {
        "n": len(c_full),
        "strict_exact": c_pass,
        "rejected_all": c_pass == 0,
    }

    all_rejected = all(v["rejected_all"] for v in destructive_tests.values())
    if not all_rejected:
        raise AssertionError(f"Destructive provenance tests failed to reject all corruptions: {destructive_tests}")

    return {
        "status": "STRICT_PUBLIC_PROVENANCE_REGRADE_ONLY",
        "model_calls": 0,
        "archived_p2_strict_regrade": archived_by_method,
        "destructive_negative_tests": destructive_tests,
        "all_three_destructive_tests_rejected": all_rejected,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = run_strict_p2_audit(args.repo.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
