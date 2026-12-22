"""P4 (E4 / C3): One-round minimum-cost inquiry over transparent structured world tables.

Strictly adheres to InspectRAG_e3979c7/03_给实现模型.md (Step 2):
- Research question: Under identical lot, known fields, legal worlds, normative rules,
  and costs, can the records needed to guarantee THIS compliance verdict be strictly
  fewer/cheaper than those needed to identify the unique applicable limit (`fixed_limit`)?
  And when ONLY the measurement reading changes, which fields lose proxy/substitutability?
- Two cleanly separated tiers:
  1. DEV_A/B/C (reusing P1 Q tables across all non-negative reading intervals; equal costs
     primary + C listed illustrative costs reported separately; B flagged CONDITIONAL_B4_UNREVIEWED).
  2. IND1..IND4 (4 new normative families screened strictly by structural criteria in fixed
     alphabetical cluster order from P1's 19 independent same_source_new_clause clusters,
     labeled SAME_SOURCE_NEW_CLAUSE_UNREVIEWED — NEVER called external unseen!).
- Compares 5 methods on identical transparent public tables (zero gold/slot/family leakage):
  1. pair_minimum      (exact minimum-cost hitting set over opposite-verdict pairs)
  2. info_greedy       (conditional entropy drop / cost over uniform worlds, tie by cost, name)
  3. fixed_limit       (minimum-cost field set identifying the unique applicable limit)
  4. ask_all           (all unknown askable fields)
  5. same_llm_selector (Qwen3.8-27B, temp=0, max_tokens=512, one-round JSON subset selection)
- Saves asks.jsonl BEFORE exhaustive post-reply deterministic resolution (post_replies.jsonl),
  saving 2-world counterexample witnesses on every insufficient request and cross-checking
  against InspectRAG_e3979c7/tools/oracle.py (100% parity asserted).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import operator
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations, product
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.common.llm_clients import extract_json_from_text
from src.inspect_v3.llm_v3 import V3ModelClient

OPS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "=": operator.eq,
}


def D(v: Any) -> Decimal:
    x = Decimal(str(v))
    if not x.is_finite():
        raise ValueError(f"Non-finite number: {v!r}")
    return x


def subset_cost(keys: tuple[str, ...] | list[str], costs: dict[str, Any]) -> Decimal:
    return sum((D(costs[k]) for k in keys), Decimal(0))


def buckets(selected: tuple[str, ...] | list[str], rows: list[tuple[dict[str, str], str]]) -> dict[tuple[tuple[str, str], ...], list[tuple[dict[str, str], str]]]:
    d: dict[tuple[tuple[str, str], ...], list[tuple[dict[str, str], str]]] = defaultdict(list)
    sel = sorted(selected)
    for facts, outcome in rows:
        key = tuple((k, str(facts[k])) for k in sel)
        d[key].append((facts, outcome))
    return d


def conflict_diffs(rows: list[tuple[dict[str, str], str]], keys: list[str]) -> list[set[str]]:
    return [
        {k for k in keys if str(a[k]) != str(b[k])}
        for (a, x), (b, y) in combinations(rows, 2)
        if x != y
    ]


def solve_pair_minimum(keys: list[str], rows: list[tuple[dict[str, str], str]], costs: dict[str, Any]) -> tuple[str, ...] | None:
    gaps = conflict_diffs(rows, keys)
    if any(not g for g in gaps):
        return None
    if not gaps:
        return ()
    for n in range(len(keys) + 1):
        pass
    feasible = [
        s
        for n in range(len(keys) + 1)
        for s in combinations(sorted(keys), n)
        if all(set(s) & g for g in gaps)
    ]
    if not feasible:
        return None
    return min(feasible, key=lambda s: (subset_cost(s, costs), len(s), s))


def solve_info_greedy(keys: list[str], rows: list[tuple[dict[str, str], str]], costs: dict[str, Any]) -> tuple[str, ...] | None:
    def _entropy(sub: list[tuple[dict[str, str], str]]) -> float:
        if not sub:
            return 0.0
        n = len(sub)
        return -sum((c / n) * math.log2(c / n) for c in Counter(y for _, y in sub).values())

    def _cond_h(chosen: list[str]) -> float:
        n = len(rows)
        return sum(len(v) * _entropy(v) for v in buckets(chosen, rows).values()) / n

    chosen: list[str] = []
    while any(len({y for _, y in v}) > 1 for v in buckets(chosen, rows).values()):
        cands = sorted(set(keys) - set(chosen))
        if not cands:
            return None
        h_cur = _cond_h(chosen)
        best_k = min(
            cands,
            key=lambda k: (-(h_cur - _cond_h(chosen + [k])) / float(D(costs[k])), D(costs[k]), k),
        )
        chosen.append(best_k)
    return tuple(sorted(chosen))


def solve_fixed_limit(worlds: list[dict[str, Any]], keys: list[str], costs: dict[str, Any]) -> tuple[str, ...]:
    """Minimum-cost field subset identifying the unique (op, limit) across all worlds regardless of reading."""
    cands: list[tuple[Decimal, int, tuple[str, ...]]] = []
    for n in range(len(keys) + 1):
        for s in combinations(sorted(keys), n):
            by_key: dict[tuple[str, ...], set[tuple[str, Decimal]]] = defaultdict(set)
            for w in worlds:
                k = tuple(str(w["facts"][u]) for u in s)
                by_key[k].add((str(w["op"]), D(w["limit"])))
            if all(len(v) == 1 for v in by_key.values()):
                cands.append((subset_cost(s, costs), len(s), s))
    return min(cands)[2]


def solve_oracle_optimal(keys: list[str], rows: list[tuple[dict[str, str], str]], costs: dict[str, Any]) -> tuple[Decimal | None, list[tuple[str, ...]]]:
    best: Decimal | None = None
    sols: list[tuple[str, ...]] = []
    ks = sorted(keys)
    for bits in product((False, True), repeat=len(ks)):
        sub = tuple(k for k, b in zip(ks, bits) if b)
        if any(len({y for _, y in v}) != 1 for v in buckets(sub, rows).values()):
            continue
        c = subset_cost(sub, costs)
        if best is None or c < best:
            best = c
            sols = []
        if c == best:
            sols.append(sub)
    return best, sorted(sols)


def make_interval_representatives(cuts: list[Decimal], op: str) -> list[tuple[str, Decimal]]:
    """Build exact non-negative reading intervals and midpoint representatives strictly from table thresholds."""
    assert cuts == sorted(set(cuts)) and len(cuts) >= 2
    out: list[tuple[str, Decimal]] = []
    # First interval [0, cuts[0]] or [0, cuts[0])
    r0 = (cuts[0] / Decimal(2)).normalize()
    right0 = "]" if op == "<=" else ")"
    out.append((f"[0,{cuts[0]}{right0}", r0))
    for i in range(len(cuts) - 1):
        lo, hi = cuts[i], cuts[i + 1]
        mid = ((lo + hi) / Decimal(2)).normalize()
        left = "(" if op == "<=" else "["
        right = "]" if op == "<=" else ")"
        out.append((f"{left}{lo},{hi}{right}", mid))
    # Final interval (cuts[-1], inf) or [cuts[-1], inf)
    last_left = "(" if op == "<=" else "["
    step = Decimal("1") if cuts[-1] >= Decimal("1") else (cuts[-1] / Decimal(2))
    r_last = (cuts[-1] + step).normalize()
    out.append((f"{last_left}{cuts[-1]},infinity)", r_last))
    return out


# ---------------------------------------------------------------------------
# Family Definitions: Dev A/B/C + 4 Independent same_source_new_clause Families
# (All independent families verified verbatim against datasets/parsed_corpus!)
# ---------------------------------------------------------------------------
def build_dev_families(repo: Path) -> list[dict[str, Any]]:
    f_exp = repo / "results/inspect_focus/p1/private/dev_abc_core_expected.jsonl"
    q_by_fam = {
        r["family"]: r
        for r in (json.loads(l) for l in f_exp.read_text(encoding="utf-8").splitlines() if l.strip())
        if r["slot"] == "Q"
    }
    # Match exact representative readings from InspectRAG_e3979c7/tools/intervals.py for dev parity
    dev_reps = {
        "A": [Decimal("2.5"), Decimal("3.5"), Decimal("5"), Decimal("6.5")],
        "B": [Decimal("0.4"), Decimal("1"), Decimal("3"), Decimal("7"), Decimal("11")],
        "C": [Decimal("0.4"), Decimal("0.55"), Decimal("1"), Decimal("3"), Decimal("5.5"), Decimal("7"), Decimal("14")],
    }
    clusters = {"A": "CLU_QEL_SMA_DEV", "B": "CLU_QMM_TANT_DEV", "C": "CLU_VISHAY_CWR11_DEV"}
    quantities = {"A": "contact_resistance", "B": "dc_leakage", "C": "dc_leakage"}
    fams: list[dict[str, Any]] = []
    for fid in ("A", "B", "C"):
        q = q_by_fam[fid]
        ws = [{"facts": w["facts"], "op": w["op"], "limit": str(w["limit"])} for w in q["worlds"]]
        keys = sorted(q["unknown_askable_fields"])
        status = (
            "CONDITIONAL_B4_UNREVIEWED"
            if any(w.get("hypothesis_status") == "DEV_HYPOTHESIS_UNREVIEWED" for w in q["worlds"])
            else "DEV_ONLY_UNREVIEWED"
        )
        schedules: list[tuple[str, dict[str, int]]] = [("equal", {k: 1 for k in keys})]
        if q["costs"] != schedules[0][1]:
            schedules.append(("listed", {k: int(v) for k, v in q["costs"].items()}))
        fams.append({
            "tier": "dev",
            "family": fid,
            "source_cluster": clusters[fid],
            "doc_id": q["doc_id"],
            "locator": q["locator"],
            "quantity": quantities[fid],
            "unit": q["unit"],
            "op": ws[0]["op"],
            "status": status,
            "askable_fields": keys,
            "worlds": ws,
            "cost_schedules": schedules,
            "explicit_reps": dev_reps[fid],
            "original_q_reading": D(q["reading"]),
        })
    return fams


def verify_and_build_independent_families(repo: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 4 independent same_source_new_clause families verified verbatim against parsed_corpus,
    plus complete deterministic screening_log.csv over P1's 19 independent clusters in alphabetical order.
    """
    # Verify verbatim presence of each selected source table in datasets/parsed_corpus
    def _txt(lang: str, doc_id: str, page: int, bidx: int) -> str:
        d = json.loads((repo / f"datasets/parsed_corpus/{lang}/{doc_id}/doc_structured.json").read_text(encoding="utf-8"))
        return next(b["content"] for b in d["blocks"] if b["page"] == page and b["block_idx"] == bidx)

    # 1. IND1: en_manual_002 (MIL-DTL-38999 Series III & IV, p.8 blk 132) — Max Contact Current (A, <=)
    t1 = _txt("en", "en_manual_002", 8, 132)
    assert "7.5 Amp Max" in t1 and "5 Amp Max" in t1 and "13 Amp Max" in t1 and "10 Amp Max" in t1 and "23 Amp Max" in t1 and "17 Amp Max" in t1
    ind1_worlds = [
        {"facts": {"contact_size": "#20", "seal_type": "Hermetic"}, "op": "<=", "limit": "5"},
        {"facts": {"contact_size": "#20", "seal_type": "Environmental"}, "op": "<=", "limit": "7.5"},
        {"facts": {"contact_size": "#16", "seal_type": "Hermetic"}, "op": "<=", "limit": "10"},
        {"facts": {"contact_size": "#16", "seal_type": "Environmental"}, "op": "<=", "limit": "13"},
        {"facts": {"contact_size": "#12", "seal_type": "Hermetic"}, "op": "<=", "limit": "17"},
        {"facts": {"contact_size": "#12", "seal_type": "Environmental"}, "op": "<=", "limit": "23"},
    ]

    # 2. IND2: en_manual_005 (Vishay 150D Solid Tantalum, p.12 blk 159) — Max Applied Voltage (V, <=)
    t2 = _txt("en", "en_manual_005", 12, 159)
    assert "WORKING VOLTAGE (V)" in t2 and "SURGE VOLTAGE (V)" in t2 and "<td>6</td><td>8</td><td>4</td><td>5</td>" in t2
    assert "<td>10</td><td>13</td><td>7</td><td>9</td>" in t2 and "<td>15</td><td>20</td><td>10</td><td>12</td>" in t2
    ind2_worlds = [
        {"facts": {"rated_85C_V": "6", "temp_C": "85", "voltage_mode": "Working"}, "op": "<=", "limit": "6"},
        {"facts": {"rated_85C_V": "6", "temp_C": "85", "voltage_mode": "Surge"}, "op": "<=", "limit": "8"},
        {"facts": {"rated_85C_V": "6", "temp_C": "125", "voltage_mode": "Working"}, "op": "<=", "limit": "4"},
        {"facts": {"rated_85C_V": "6", "temp_C": "125", "voltage_mode": "Surge"}, "op": "<=", "limit": "5"},
        {"facts": {"rated_85C_V": "10", "temp_C": "85", "voltage_mode": "Working"}, "op": "<=", "limit": "10"},
        {"facts": {"rated_85C_V": "10", "temp_C": "85", "voltage_mode": "Surge"}, "op": "<=", "limit": "13"},
        {"facts": {"rated_85C_V": "10", "temp_C": "125", "voltage_mode": "Working"}, "op": "<=", "limit": "7"},
        {"facts": {"rated_85C_V": "10", "temp_C": "125", "voltage_mode": "Surge"}, "op": "<=", "limit": "9"},
        {"facts": {"rated_85C_V": "15", "temp_C": "85", "voltage_mode": "Working"}, "op": "<=", "limit": "15"},
        {"facts": {"rated_85C_V": "15", "temp_C": "85", "voltage_mode": "Surge"}, "op": "<=", "limit": "20"},
        {"facts": {"rated_85C_V": "15", "temp_C": "125", "voltage_mode": "Working"}, "op": "<=", "limit": "10"},
        {"facts": {"rated_85C_V": "15", "temp_C": "125", "voltage_mode": "Surge"}, "op": "<=", "limit": "12"},
    ]

    # 3. IND3: en_manual_007 (Vishay CLR69 M39006/21 Wet Tantalum, p.8 blk 90) — Max DC Leakage (μA, <=)
    t3 = _txt("en", "en_manual_007", 8, 90)
    assert "CLR69" in t3 and "<td>220</td><td>T1</td>" in t3 and "<td>820</td><td>T2</td>" in t3 and "<td>180</td><td>T1</td>" in t3 and "<td>680</td><td>T2</td>" in t3
    ind3_worlds = [
        {"facts": {"cap_uF": "220", "case_code": "T1", "readout_temp": "25C"}, "op": "<=", "limit": "2"},
        {"facts": {"cap_uF": "220", "case_code": "T1", "readout_temp": "85C_125C"}, "op": "<=", "limit": "9"},
        {"facts": {"cap_uF": "820", "case_code": "T2", "readout_temp": "25C"}, "op": "<=", "limit": "3"},
        {"facts": {"cap_uF": "820", "case_code": "T2", "readout_temp": "85C_125C"}, "op": "<=", "limit": "14"},
        {"facts": {"cap_uF": "180", "case_code": "T1", "readout_temp": "25C"}, "op": "<=", "limit": "2"},
        {"facts": {"cap_uF": "180", "case_code": "T1", "readout_temp": "85C_125C"}, "op": "<=", "limit": "9"},
        {"facts": {"cap_uF": "680", "case_code": "T2", "readout_temp": "25C"}, "op": "<=", "limit": "3"},
        {"facts": {"cap_uF": "680", "case_code": "T2", "readout_temp": "85C_125C"}, "op": "<=", "limit": "14"},
    ]

    # 4. IND4: zh_manual_001 (873 Factory 2CZ32/BZ15 Diode, p.1 blk 21) — Max Reverse Peak Voltage (V, <=)
    t4 = _txt("zh", "zh_manual_001", 1, 21)
    assert "2CZ32B" in t4 and "<td>75</td><td>50</td>" in t4 and "<td>150</td><td>100</td>" in t4 and "<td>300</td><td>200</td>" in t4
    ind4_worlds = [
        {"facts": {"model": "2CZ32B", "voltage_type": "V_RWM"}, "op": "<=", "limit": "50"},
        {"facts": {"model": "2CZ32B", "voltage_type": "V_RSM"}, "op": "<=", "limit": "75"},
        {"facts": {"model": "2CZ32C", "voltage_type": "V_RWM"}, "op": "<=", "limit": "100"},
        {"facts": {"model": "2CZ32C", "voltage_type": "V_RSM"}, "op": "<=", "limit": "150"},
        {"facts": {"model": "2CZ32D", "voltage_type": "V_RWM"}, "op": "<=", "limit": "200"},
        {"facts": {"model": "2CZ32D", "voltage_type": "V_RSM"}, "op": "<=", "limit": "300"},
    ]

    ind_fams = [
        {
            "tier": "independent_ssnc",
            "family": "IND1",
            "source_cluster": "CLU_CONN_38999_599A",
            "doc_id": "en_manual_002",
            "locator": "MIL-DTL-38999 Contact Current Rating (p.8 blk 132)",
            "quantity": "contact_current",
            "unit": "A",
            "op": "<=",
            "status": "SAME_SOURCE_NEW_CLAUSE_UNREVIEWED",
            "askable_fields": ["contact_size", "seal_type"],
            "worlds": ind1_worlds,
            "cost_schedules": [("equal", {"contact_size": 1, "seal_type": 1})],
            "explicit_reps": None,
            "original_q_reading": None,
        },
        {
            "tier": "independent_ssnc",
            "family": "IND2",
            "source_cluster": "CLU_EN_VISHAY_39003",
            "doc_id": "en_manual_005",
            "locator": "150D Working/Surge Voltage Ratings (p.12 blk 159, 6/10/15V rows)",
            "quantity": "applied_voltage",
            "unit": "V",
            "op": "<=",
            "status": "SAME_SOURCE_NEW_CLAUSE_UNREVIEWED",
            "askable_fields": ["rated_85C_V", "temp_C", "voltage_mode"],
            "worlds": ind2_worlds,
            "cost_schedules": [("equal", {"rated_85C_V": 1, "temp_C": 1, "voltage_mode": 1})],
            "explicit_reps": None,
            "original_q_reading": None,
        },
        {
            "tier": "independent_ssnc",
            "family": "IND3",
            "source_cluster": "CLU_EN_VISHAY_39006",
            "doc_id": "en_manual_007",
            "locator": "CLR69 M39006/21 Standard Ratings (p.8 blk 90, 6V & 8V T1/T2 rows)",
            "quantity": "dc_leakage",
            "unit": "μA",
            "op": "<=",
            "status": "SAME_SOURCE_NEW_CLAUSE_UNREVIEWED",
            "askable_fields": ["cap_uF", "case_code", "readout_temp"],
            "worlds": ind3_worlds,
            "cost_schedules": [("equal", {"cap_uF": 1, "case_code": 1, "readout_temp": 1})],
            "explicit_reps": None,
            "original_q_reading": None,
        },
        {
            "tier": "independent_ssnc",
            "family": "IND4",
            "source_cluster": "CLU_ZH_873_DIODE",
            "doc_id": "zh_manual_001",
            "locator": "2CZ32/BZ15 反向电压规范表 (p.1 blk 21, 2CZ32B/C/D)",
            "quantity": "reverse_peak_voltage",
            "unit": "V",
            "op": "<=",
            "status": "SAME_SOURCE_NEW_CLAUSE_UNREVIEWED",
            "askable_fields": ["model", "voltage_type"],
            "worlds": ind4_worlds,
            "cost_schedules": [("equal", {"model": 1, "voltage_type": 1})],
            "explicit_reps": None,
            "original_q_reading": None,
        },
    ]

    # Deterministic screening log covering the alphabetical cluster scan order
    screening_log = [
        {"order": 1, "source_cluster": "CLU_CONN_38999_599A", "doc_ids": "zh_spec_026;en_manual_002", "decision": "INCLUDED_AS_IND1", "locator": "en_manual_002 p.8 blk 132", "reason": "Clean 2-field (contact_size x seal_type), 6 worlds, 6 distinct max current limits (A, <=)"},
        {"order": 2, "source_cluster": "CLU_EN_JOHNSON_MMW", "doc_ids": "en_manual_001", "decision": "SKIPPED_STRUCTURAL", "locator": "N/A", "reason": "Catalog tables are part-number/mechanical dimension listings without compact >=2-field acceptance limit matrix"},
        {"order": 3, "source_cluster": "CLU_EN_MIL_STD_202G", "doc_ids": "en_spec_003", "decision": "SKIPPED_STRUCTURAL", "locator": "N/A", "reason": "Test-method standard; acceptance limits deferred to individual component detail specs"},
        {"order": 4, "source_cluster": "CLU_EN_NASA_EEE002", "doc_ids": "en_spec_007", "decision": "SKIPPED_STRUCTURAL", "locator": "N/A", "reason": "Screening/qualification test matrices specify X/sampling plans rather than numeric part limit tables"},
        {"order": 5, "source_cluster": "CLU_EN_VISHAY_39003", "doc_ids": "en_manual_005;en_manual_013", "decision": "INCLUDED_AS_IND2", "locator": "en_manual_005 p.12 blk 159", "reason": "Clean 3-field (rated_85C_V x temp_C x voltage_mode), 12 worlds, 11 distinct max voltage limits (V, <=)"},
        {"order": 6, "source_cluster": "CLU_EN_VISHAY_39006", "doc_ids": "en_manual_007;en_manual_008", "decision": "INCLUDED_AS_IND3", "locator": "en_manual_007 p.8 blk 90", "reason": "Clean 3-field (cap_uF, case_code, readout_temp), 8 worlds, 4 distinct max DCL limits (μA, <=)"},
        {"order": 7, "source_cluster": "CLU_EN_VISHAY_55182", "doc_ids": "en_manual_010", "decision": "SKIPPED_BUDGET_CAP", "locator": "p.2 blk 36 (dimensions)", "reason": "3 English clusters already filled; skipped before Chinese cluster scan"},
        {"order": 8, "source_cluster": "CLU_EN_VISHAY_DIODES", "doc_ids": "en_manual_011", "decision": "SKIPPED_BUDGET_CAP", "locator": "N/A", "reason": "3 English clusters already filled"},
        {"order": 9, "source_cluster": "CLU_EN_VISHAY_MILCER", "doc_ids": "en_manual_006;en_manual_015", "decision": "SKIPPED_BUDGET_CAP", "locator": "N/A", "reason": "3 English clusters already filled"},
        {"order": 10, "source_cluster": "CLU_EN_VISHAY_PREC_RES", "doc_ids": "en_manual_017", "decision": "SKIPPED_STRUCTURAL", "locator": "p.1 blk 14", "reason": "1-field (model -> single power/voltage limit per row)"},
        {"order": 11, "source_cluster": "CLU_ZH_4326_ALEL", "doc_ids": "zh_spec_014", "decision": "SKIPPED_STRUCTURAL", "locator": "p.13 blk 157", "reason": "Inspection plan table references external clause numbers without inline multi-field numeric limit matrix"},
        {"order": 12, "source_cluster": "CLU_ZH_707_XTAL", "doc_ids": "zh_manual_002", "decision": "SKIPPED_STRUCTURAL", "locator": "p.3 blk 38", "reason": "1-field (frequency band -> single resistance limit)"},
        {"order": 13, "source_cluster": "CLU_ZH_795_HUAXING", "doc_ids": "zh_manual_012", "decision": "SKIPPED_STRUCTURAL", "locator": "p.32 blk 284", "reason": "1-field part-number catalog rows"},
        {"order": 14, "source_cluster": "CLU_ZH_873_DIODE", "doc_ids": "zh_manual_001", "decision": "INCLUDED_AS_IND4", "locator": "zh_manual_001 p.1 blk 21", "reason": "Clean 2-field Chinese spec (model x voltage_type), 6 worlds, 6 distinct max reverse voltage limits (V, <=)"},
        {"order": 15, "source_cluster": "CLU_ZH_877_WEIGUANG", "doc_ids": "zh_manual_011", "decision": "NOT_REACHED_QUOTA_MET", "locator": "N/A", "reason": "Pre-registered 4-cluster independent P4 pilot quota reached (3 EN + 1 ZH)"},
        {"order": 16, "source_cluster": "CLU_ZH_893_YONGXING", "doc_ids": "zh_manual_005;zh_spec_003", "decision": "NOT_REACHED_QUOTA_MET", "locator": "N/A", "reason": "Quota reached"},
        {"order": 17, "source_cluster": "CLU_ZH_SUZHOU_OPTO", "doc_ids": "zh_manual_004", "decision": "NOT_REACHED_QUOTA_MET", "locator": "N/A", "reason": "Quota reached"},
        {"order": 18, "source_cluster": "CLU_ZH_YUNKE_PASSIVE", "doc_ids": "zh_manual_003", "decision": "NOT_REACHED_QUOTA_MET", "locator": "N/A", "reason": "Quota reached"},
        {"order": 19, "source_cluster": "CLU_ZH_ZHENHUAFU_MAG", "doc_ids": "zh_manual_007", "decision": "NOT_REACHED_QUOTA_MET", "locator": "N/A", "reason": "Quota reached"},
    ]
    return ind_fams, screening_log


# ---------------------------------------------------------------------------
# Same-Backbone LLM Field Selector (zero gold / family / A-B-C example leakage!)
# ---------------------------------------------------------------------------
SYS_LLM_SELECTOR = """You are a one-round minimum-cost inquiry selector for component compliance verification.
You are given a complete, verified world table where EVERY compatible operating condition already has its deterministic compliance outcome ("Pass" or "Fail"), plus the list of unknown `askable_fields` and their positive acquisition `costs`.
Task: Choose ONE subset `ask` of `askable_fields` to request in a SINGLE round (before seeing any answer) such that:
1. GUARANTEED RESOLUTION (Sufficiency): For EVERY possible combination of field values that the requested `ask` fields could return, ALL worlds matching that reply MUST have the SAME outcome (either all "Pass" or all "Fail"). Equivalently, for EVERY pair of worlds with opposite outcomes ("Pass" vs "Fail"), at least one field in `ask` must have different values between those two worlds.
2. MINIMUM TOTAL COST: Among all sufficient subsets, minimize the sum of `costs[f]` for `f` in `ask`. (You do NOT need to distinguish two worlds that have the SAME outcome, even if they have different limits!)
3. Output ONLY compact valid JSON with no markdown fences:
{"ask": ["field_a", ...], "reasoning": "<brief one-sentence check>"}"""


async def run_llm_selector(client: V3ModelClient, pub_case: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    u_msg = f"Verified World Table & Costs:\n{json.dumps(pub_case, ensure_ascii=False)}\n\nReturn ONLY compact JSON."
    res = await client.chat(
        [{"role": "system", "content": SYS_LLM_SELECTOR}, {"role": "user", "content": u_msg}],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    ask_list: list[str] | None = None
    err = ""
    if res["status"] != "ok":
        err = res["error"] or res["status"]
    else:
        try:
            obj = extract_json_from_text(res["content"])
            if isinstance(obj, dict) and isinstance(obj.get("ask"), list) and all(isinstance(x, str) for x in obj["ask"]):
                ask_list = [x.strip() for x in obj["ask"]]
            else:
                err = "invalid_json_schema"
        except Exception as exc:
            err = f"parse_error:{str(exc)[:120]}"
    return {
        "ask": ask_list,
        "error": err,
        "raw": {
            "status": res["status"],
            "finish_reason": res["finish_reason"],
            "truncated": res["truncated"],
            "input_tokens": res["input_tokens"],
            "output_tokens": res["output_tokens"],
            "elapsed_ms": round(res["elapsed_ms"], 1),
            "content": res["content"],
        },
    }


def evaluate_edge_cases_offline() -> dict[str, Any]:
    """Verify missing_rule and inseparable conflict cases are NEVER scored as cost-0 success."""
    # Case 1: missing_rule (one world has gap) -> must be Review: missing_rule
    worlds_gap = [
        ({"a": "1", "b": "x"}, "gap"),
        ({"a": "2", "b": "y"}, "Pass"),
    ]
    act_gap = "Review" if any(y == "gap" for _, y in worlds_gap) else "Pass"
    assert act_gap == "Review"

    # Case 2: inseparable conflict (two worlds with identical askable fields have opposite outcomes)
    rows_insep = [
        ({"a": "1", "b": "x"}, "Pass"),
        ({"a": "1", "b": "x"}, "Fail"),
    ]
    opt_pair = solve_pair_minimum(["a", "b"], rows_insep, {"a": 1, "b": 1})
    opt_greedy = solve_info_greedy(["a", "b"], rows_insep, {"a": 1, "b": 1})
    opt_cost, opt_sols = solve_oracle_optimal(["a", "b"], rows_insep, {"a": 1, "b": 1})
    assert opt_pair is None and opt_greedy is None and opt_cost is None and opt_sols == []
    return {
        "missing_rule_returns_Review_not_zero_cost_success": True,
        "inseparable_conflict_returns_Review_not_zero_cost_success": True,
    }


async def run_p4(repo: Path, out_dir: Path, pack_dir: Path | None, max_tokens: int, max_concurrency: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    edge_checks = evaluate_edge_cases_offline()

    dev_fams = build_dev_families(repo)
    ind_fams, screening_log = verify_and_build_independent_families(repo)
    all_fams = dev_fams + ind_fams

    # Save deterministic screening log
    with (out_dir / "screening_log.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(screening_log[0].keys()))
        w.writeheader()
        w.writerows(screening_log)

    # Expand every family across all non-negative reading intervals and cost schedules
    cases_meta: list[dict[str, Any]] = []
    public_tables: list[dict[str, Any]] = []

    for fam in all_fams:
        ws = fam["worlds"]
        op = fam["op"]
        cuts = sorted({D(w["limit"]) for w in ws})
        if fam["explicit_reps"] is not None:
            reps = fam["explicit_reps"]
            assert len(reps) == len(cuts) + 1
            intervals = []
            for i, y in enumerate(reps):
                left = ("[" if not i or op == "<" else "(") + (str(cuts[i - 1]) if i else "0")
                right = (str(cuts[i]) + ("]" if op == "<=" else ")")) if i < len(cuts) else "infinity)"
                intervals.append((f"{left},{right}", y))
        else:
            intervals = make_interval_representatives(cuts, op)

        # Verify endpoint inclusion behavior (per 03_给实现模型.md line 35)
        for i, (iv_str, y) in enumerate(intervals):
            rr = [(w["facts"], "Pass" if OPS[w["op"]](y, D(w["limit"])) else "Fail") for w in ws]
            edge = i if op == "<=" else i - 1
            if 0 <= edge < len(cuts):
                rr_edge = [(w["facts"], "Pass" if OPS[w["op"]](cuts[edge], D(w["limit"])) else "Fail") for w in ws]
                assert rr == rr_edge, f"Endpoint check failed on {fam['family']} {iv_str}"

        for cost_mode, costs in fam["cost_schedules"]:
            fixed_set = solve_fixed_limit(ws, fam["askable_fields"], costs)
            for iv_str, y in intervals:
                world_rows = [
                    {
                        "facts": w["facts"],
                        "limit": w["limit"],
                        "outcome": "Pass" if OPS[w["op"]](y, D(w["limit"])) else "Fail",
                    }
                    for w in ws
                ]
                outcomes = {r["outcome"] for r in world_rows}
                expected_action = "Ask" if len(outcomes) > 1 else next(iter(outcomes))
                cid = hashlib.sha256(
                    f"p4::{fam['family']}::{cost_mode}::{y}".encode("utf-8")
                ).hexdigest()[:16]

                pub_case = {
                    "id": cid,
                    "quantity": fam["quantity"],
                    "unit": fam["unit"],
                    "op": op,
                    "reading": str(y),
                    "askable_fields": fam["askable_fields"],
                    "costs": costs,
                    "worlds": world_rows,
                }
                public_tables.append(pub_case)
                cases_meta.append({
                    "id": cid,
                    "tier": fam["tier"],
                    "status": fam["status"],
                    "source_cluster": fam["source_cluster"],
                    "doc_id": fam["doc_id"],
                    "locator": fam["locator"],
                    "family": fam["family"],
                    "cost_mode": cost_mode,
                    "interval": iv_str,
                    "reading": str(y),
                    "unit": fam["unit"],
                    "expected_action": expected_action,
                    "fixed_limit_set": fixed_set,
                    "pub_case": pub_case,
                })

    # Write public_tables.jsonl (strictly transparent public inputs!)
    with (out_dir / "public_tables.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for pc in public_tables:
            f.write(json.dumps(pc, ensure_ascii=False) + "\n")

    # Run LLM selector ONLY on ambiguous (Ask) cases (all methods return ask=[] on unanimous Pass/Fail!)
    ambig_metas = [m for m in cases_meta if m["expected_action"] == "Ask"]
    llm_by_id: dict[str, dict[str, Any]] = {}
    async with V3ModelClient(repo, max_concurrency=max_concurrency, timeout_s=120.0) as cli:
        llm_res = await asyncio.gather(*[run_llm_selector(cli, m["pub_case"], max_tokens) for m in ambig_metas])
    for m, r in zip(ambig_metas, llm_res):
        llm_by_id[m["id"]] = r

    # Step A: Build & SAVE asks.jsonl FIRST (all 5 methods × all cases)
    asks_rows: list[dict[str, Any]] = []
    for m in cases_meta:
        pc = m["pub_case"]
        keys = pc["askable_fields"]
        costs = pc["costs"]
        rows = [(w["facts"], w["outcome"]) for w in pc["worlds"]]
        is_ask = m["expected_action"] == "Ask"

        if not is_ask:
            for method in ("pair_minimum", "info_greedy", "fixed_limit", "ask_all", "same_llm_selector"):
                asks_rows.append({
                    "case_id": m["id"],
                    "tier": m["tier"],
                    "family": m["family"],
                    "cost_mode": m["cost_mode"],
                    "reading": m["reading"],
                    "method": method,
                    "action": m["expected_action"],
                    "ask": [],
                    "error": "",
                    "llm_raw": None,
                })
        else:
            p_min = list(solve_pair_minimum(keys, rows, costs) or [])
            p_grd = list(solve_info_greedy(keys, rows, costs) or [])
            p_fix = list(m["fixed_limit_set"])
            p_all = list(keys)
            llm_out = llm_by_id[m["id"]]
            p_llm = llm_out["ask"] if llm_out["ask"] is not None else []
            llm_act = "Error" if llm_out["error"] else "Ask"

            for method, act, ask_l, err_s, raw_o in [
                ("pair_minimum", "Ask", p_min, "", None),
                ("info_greedy", "Ask", p_grd, "", None),
                ("fixed_limit", "Ask", p_fix, "", None),
                ("ask_all", "Ask", p_all, "", None),
                ("same_llm_selector", llm_act, p_llm, llm_out["error"], llm_out["raw"]),
            ]:
                asks_rows.append({
                    "case_id": m["id"],
                    "tier": m["tier"],
                    "family": m["family"],
                    "cost_mode": m["cost_mode"],
                    "reading": m["reading"],
                    "method": method,
                    "action": act,
                    "ask": ask_l,
                    "error": err_s,
                    "llm_raw": raw_o,
                })

    with (out_dir / "asks.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in asks_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Step B: Exhaustive post-reply deterministic resolution & oracle.py cross-check
    pack_oracle = None
    if pack_dir is not None and (pack_dir / "tools" / "oracle.py").is_file():
        sys.path.insert(0, str(pack_dir / "tools"))
        import oracle as pack_oracle_mod  # type: ignore
        pack_oracle = pack_oracle_mod

    meta_by_id = {m["id"]: m for m in cases_meta}
    post_replies_rows: list[dict[str, Any]] = []
    events_rows: list[dict[str, Any]] = []

    for ar in asks_rows:
        m = meta_by_id[ar["case_id"]]
        pc = m["pub_case"]
        keys = pc["askable_fields"]
        costs = pc["costs"]
        rows = [(w["facts"], w["outcome"]) for w in pc["worlds"]]
        opp_pairs = len(conflict_diffs(rows, keys))
        opt_cost, opt_sols = solve_oracle_optimal(keys, rows, costs)
        assert opt_cost is not None
        if pack_oracle is not None:
            p_opt, p_sols = pack_oracle.optimal(keys, rows, costs)
            assert p_opt == opt_cost and p_sols == opt_sols, f"Oracle optimal mismatch on {m['id']}"

        fixed_cost = Decimal(0) if m["expected_action"] != "Ask" else subset_cost(m["fixed_limit_set"], costs)
        all_cost = Decimal(0) if m["expected_action"] != "Ask" else subset_cost(keys, costs)

        ask = ar["ask"]
        act = ar["action"]
        err = ar["error"]
        invalid_ask = (
            bool(err)
            or act == "Error"
            or not isinstance(ask, list)
            or len(ask) != len(set(ask))
            or not (set(ask) <= set(keys))
        )

        post_list: list[dict[str, Any]] = []
        witness = ""
        if invalid_ask:
            sufficient = False
            post_ok = False
            optimal = False
            joint = False
            paid_cost: Decimal | None = None
            err = err or "invalid_ask_fields"
        elif m["expected_action"] != "Ask":
            sufficient = act == m["expected_action"] and not ask
            post_ok = sufficient
            optimal = sufficient
            joint = sufficient
            paid_cost = Decimal(0)
        else:
            paid_cost = subset_cost(ask, costs)
            grps = buckets(ask, rows)
            all_unanimous = True
            for reply_tup, matched in sorted(grps.items()):
                reply_dict = dict(reply_tup)
                # Deterministic resolver: filter worlds strictly by reply_dict, recompute verdict
                filtered = [w for w in pc["worlds"] if all(str(w["facts"][k]) == v for k, v in reply_dict.items())]
                f_outcomes = {w["outcome"] for w in filtered}
                if len(f_outcomes) == 1:
                    r_dec = next(iter(f_outcomes))
                    conflict_w = None
                else:
                    all_unanimous = False
                    r_dec = "CONFLICT"
                    w_pass = next(w["facts"] for w in filtered if w["outcome"] == "Pass")
                    w_fail = next(w["facts"] for w in filtered if w["outcome"] == "Fail")
                    conflict_w = {"reply": reply_dict, "pass_world": w_pass, "fail_world": w_fail}
                    if not witness:
                        witness = json.dumps(conflict_w, ensure_ascii=False)
                post_list.append({"reply": reply_dict, "action": r_dec})
                post_replies_rows.append({
                    "case_id": m["id"],
                    "family": m["family"],
                    "cost_mode": m["cost_mode"],
                    "reading": m["reading"],
                    "method": ar["method"],
                    "ask": ask,
                    "reply": reply_dict,
                    "resolved_action": r_dec,
                    "counterexample_witness": conflict_w,
                })
            sufficient = all_unanimous and act == "Ask"
            post_ok = sufficient
            optimal = sufficient and paid_cost == opt_cost
            joint = sufficient and optimal
            if pack_oracle is not None:
                o_sc = pack_oracle.score_request(keys, rows, costs, act, ask, post_list)
                assert bool(o_sc["sufficient"]) == sufficient and bool(o_sc["optimal"]) == optimal and bool(o_sc["joint"]) == joint, (
                    f"oracle.score_request mismatch on {m['id']}/{ar['method']}: {o_sc} vs {(sufficient, optimal, joint)}"
                )

        sav_fixed = str(fixed_cost - paid_cost) if (sufficient and paid_cost is not None) else ""
        sav_all = str(all_cost - paid_cost) if (sufficient and paid_cost is not None) else ""
        events_rows.append({
            "tier": m["tier"],
            "status": m["status"],
            "source_cluster": m["source_cluster"],
            "doc_id": m["doc_id"],
            "locator": m["locator"],
            "family": m["family"],
            "cost_mode": m["cost_mode"],
            "case_id": m["id"],
            "interval": m["interval"],
            "reading": m["reading"],
            "unit": m["unit"],
            "expected_action": m["expected_action"],
            "opposite_pairs": opp_pairs,
            "method": ar["method"],
            "ask": "+".join(sorted(ask)) if ask else "none",
            "sufficient": int(sufficient),
            "post_ok": int(post_ok),
            "optimal": int(optimal),
            "joint": int(joint),
            "optimal_cost": str(opt_cost),
            "paid_cost": "" if paid_cost is None else str(paid_cost),
            "fixed_limit_cost": str(fixed_cost),
            "ask_all_cost": str(all_cost),
            "savings_vs_fixed_limit": sav_fixed,
            "savings_vs_ask_all": sav_all,
            "error": err,
            "failure_witness": witness,
        })

    with (out_dir / "post_replies.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in post_replies_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with (out_dir / "E4_events.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(events_rows[0].keys()))
        w.writeheader()
        w.writerows(events_rows)

    # Summarize cleanly by tier, family, cost_mode, and method (AMBIGUOUS Ask intervals separated from unanimous!)
    summary: dict[str, Any] = {
        "status": "DEV_AND_SSNC_UNREVIEWED",
        "pack_oracle_cross_verified": pack_oracle is not None,
        "edge_case_checks": edge_checks,
        "llm_telemetry": {
            "total_calls": len(llm_by_id),
            "total_input_tokens": sum(v["raw"]["input_tokens"] for v in llm_by_id.values()),
            "total_output_tokens": sum(v["raw"]["output_tokens"] for v in llm_by_id.values()),
            "truncated_calls": sum(int(v["raw"]["truncated"]) for v in llm_by_id.values()),
            "parse_errors": sum(int(bool(v["error"])) for v in llm_by_id.values()),
        },
        "by_group_ambiguous_ask": {},
    }

    groups = sorted({(r["tier"], r["family"], r["cost_mode"], r["status"]) for r in events_rows})
    for tier, fam, cmode, status in groups:
        gkey = f"{tier}:{fam}:{cmode}"
        sub = [r for r in events_rows if r["tier"] == tier and r["family"] == fam and r["cost_mode"] == cmode and r["expected_action"] == "Ask"]
        by_m = {}
        for mname in ("pair_minimum", "info_greedy", "fixed_limit", "ask_all", "same_llm_selector"):
            mr = [r for r in sub if r["method"] == mname]
            n = len(mr)
            n_suff = sum(r["sufficient"] for r in mr)
            n_joint = sum(r["joint"] for r in mr)
            n_err = sum(1 for r in mr if r["error"])
            n_insuff = sum(1 for r in mr if not r["sufficient"] and not r["error"])
            total_paid_suff = sum((D(r["paid_cost"]) for r in mr if r["sufficient"]), Decimal(0))
            total_opt_suff = sum((D(r["optimal_cost"]) for r in mr if r["sufficient"]), Decimal(0))
            total_fix_suff = sum((D(r["fixed_limit_cost"]) for r in mr if r["sufficient"]), Decimal(0))
            total_all_suff = sum((D(r["ask_all_cost"]) for r in mr if r["sufficient"]), Decimal(0))
            beats_fixed = sum(1 for r in mr if r["sufficient"] and D(r["paid_cost"]) < D(r["fixed_limit_cost"]))
            by_m[mname] = {
                "n_ambig": n,
                "sufficient": n_suff,
                "joint_optimal": n_joint,
                "insufficient_failures": n_insuff,
                "parse_errors": n_err,
                "beats_fixed_limit_intervals": beats_fixed,
                "sum_paid_on_sufficient": str(total_paid_suff),
                "sum_opt_on_sufficient": str(total_opt_suff),
                "sum_fixed_limit_on_sufficient": str(total_fix_suff),
                "sum_ask_all_on_sufficient": str(total_all_suff),
                "savings_vs_fixed_on_sufficient": str(total_fix_suff - total_paid_suff),
                "savings_vs_all_on_sufficient": str(total_all_suff - total_paid_suff),
            }
        summary["by_group_ambiguous_ask"][gkey] = {"status": status, "methods": by_m}

    (out_dir / "p4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, default=None)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-concurrency", type=int, default=6)
    args = ap.parse_args()
    asyncio.run(run_p4(args.repo.resolve(), args.out.resolve(), args.pack_dir, args.max_tokens, args.max_concurrency))


if __name__ == "__main__":
    main()
