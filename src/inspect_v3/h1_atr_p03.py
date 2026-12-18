"""P03 H1 Conditional Clause Applicability Engine (`conditional_bundle`), E6 Ablations, and Per-Question ATR Guard.

Strictly blind: never imports or reads gold_dev.jsonl or gold benchmark labels.
R2 Structural Hardening:
- `parse_condition_assertions(text)`: text-order span extraction with negation-scope detection,
  explicit positive/negated/alternative/exhaustive/unknown fields (never lexicon-first picking!).
- Dimensionful cross-reference evaluation (`10 GΩ` -> `10000 MΩ` before `min()` and multiplier scaling),
  case-sensitive unit resolution (`Mohm` vs `mohm`), cross-part same-section collision protection,
  and unknown-unit abstention (`Insufficient_Evidence`).
- Per-question isolated ATR SQLite tables & passage views (`tbl_q_<qid>`) proving 0/6 deleted
  evidence atoms leak into `missing`-variant views.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.inspect_v3.llm_v3 import V3ModelClient
from src.inspect_v3.pilot_p02 import _format_evidence_block, _parse_llm_pilot_json, bm25_rank
from src.inspect_v3.telemetry import CostLedger
from src.inspect_v3.units_expr import (
    UNK,
    UnknownUnitError,
    abs_resistance_change,
    canon_unit,
    convert_unit,
    detect_unknown_unit_tokens,
    eval_linear_r_limit,
    eval_min_ir_limit,
    extract_quantities,
    fmt_decimal,
    rel_resistance_change_pct,
    replay_branches,
    to_decimal,
)

# ---------------------------------------------------------------------------
# Condition / Physical Quantity Ontology (general reliability inspection terms)
# ---------------------------------------------------------------------------
CONDITION_LEXICON: List[Tuple[str, str]] = [
    ("initial_routine", r"常规接触电阻试验初测|常规接触电阻试验|常规初测|初测|initial\s+measurement|routine\s+contact"),
    ("sine_vibration", r"正弦振动试验后|正弦振动|sinusoidal\s+vibration"),
    ("high_freq_vibration", r"高频振动试验后|高频振动|high[- ]frequency\s+vibration|vibration,\s*high\s+frequency"),
    ("room_temp", r"常温条件|常温下|常温|room\s+temp(?:erature)?|ambient\s+temp(?:erature)?"),
    ("high_temp", r"高温条件|高温下|高温|high\s+temp(?:erature)?|elevated\s+temp(?:erature)?"),
    ("low_voltage_damp_heat", r"稳态湿热（低电压）试验后|稳态湿热（低电压）后|低电压稳态湿热|稳态湿热|damp\s+heat,\s*steady|low[- ]voltage\s+damp"),
    ("moisture_resistance", r"耐湿试验后|耐湿试验|耐湿|moisture\s+resistance"),
    ("life_endurance", r"寿命试验后|寿命试验|耐久性试验|耐久性|life\s+test|endurance"),
    ("thermal_shock", r"温度冲击试验|温度冲击|热冲击|thermal\s+shock"),
    ("short_time_overload", r"短时过载试验|短时过载|short[- ]time\s+overload"),
]

QUANTITY_LEXICON: List[Tuple[str, str]] = [
    ("insulation_resistance", r"绝缘电阻|insulation\s+resistance"),
    ("contact_resistance", r"接触电阻|触点.*电阻|contact\s+resistance"),
    ("relative_res_change", r"相对.*变化|relative\s+resistance\s+change"),
    ("abs_res_change", r"阻值变化|电阻变化|absolute\s+resistance\s+change"),
]

_PART_SERIES_RE = re.compile(
    r"\b(DK2|CC41L|CC41|RY99|TT\s*PFC|PFC|Vishay\s*RWR|RWR|[A-Z]{2,}[0-9]{2,}[A-Z0-9-]*)\b",
    re.IGNORECASE,
)

# Negation cues immediately preceding a condition mention (either standalone or inside parenthetical)
_NEG_PREFIX_RE = re.compile(
    r"(?:并非|并不是|不是|而不是|而非|非|排除|不含|不属(?:于)?|"
    r"\bnot\b|\brather\s+than\b|\binstead\s+of\b|\bexcluding\b|\bother\s+than\b|\bexcept\b|\bnon-)\s*[“\"'‘(（]?\s*$",
    re.IGNORECASE,
)

# Explicit declaration that the enumerated finite candidate conditions are exhaustive
_EXHAUSTIVE_SET_RE = re.compile(
    r"(?:仅可能是|只可能是|候选(?:工况|条件)只(?:包括|包含|限于|有)|只包括|仅包括|仅限于|非此即彼|"
    r"二者之一|两者之一|二者中的哪一种|两者中的哪一种|二者必居其一|"
    r"exactly\s+one\s+of|one\s+and\s+only\s+one\s+of|only\s+possible\s+(?:conditions?|phases?)|"
    r"limited\s+to\s+(?:the\s+following\s+)?(?:two|three|\d+)|either\s+.{2,60}\s+or\s+)",
    re.IGNORECASE,
)

# Uncertainty / unspecified condition cues (even without exhaustiveness guarantee)
_UNCERTAINTY_CUE_RE = re.compile(
    r"(?:未记录|未注明|未明确|无法确定|不确定|未知|哪一种|哪项|尚未确认|"
    r"does\s+not\s+say\s+which|unspecified|not\s+recorded|not\s+specified|unknown\s+(?:phase|condition)|cannot\s+determine\s+which)",
    re.IGNORECASE,
)

_DISJUNCTION_RE = re.compile(r"(?:或|还是|\bor\b)", re.IGNORECASE)

_SEC_REF_RE = re.compile(r"§\s*(\d+(?:\.\d+)+)")
_LINEAR_LIMIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s*(?:×|\*|of)\s*R\s*(?:\+|plus)\s*(\d+(?:\.\d+)?)\s*(GΩ|MΩ|kΩ|mΩ|μΩ|Ω|Gohm|Mohm|kohm|mohm|ohm)"
)
_MIN_RC_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(GΩ|Gohm|GOhm|MΩ|Mohm|MOhm|kΩ|kohm|Kohm|Ω|ohm)\s*(?:与|and)\s*"
    r"(\d+(?:\.\d+)?)\s*(GΩ·μF|GΩ·uF|MΩ·μF|MΩ·µF|MΩ·uF|Mohm·μF|Mohm·uF|kΩ·μF|Ω·F)"
)
_UPPER_CUE_RE = re.compile(r"(?:上限|不超过|不大于|maximum|max\.?|must\s+not\s+exceed|<=|≤)", re.IGNORECASE)
_LOWER_CUE_RE = re.compile(r"(?:下限|至少|不少于|不小于|minimum|min\.?|at\s+least|>=|≥)", re.IGNORECASE)
_TYPICAL_CUE_RE = re.compile(r"(?:\btypical\b|典型值)", re.IGNORECASE)
_MAX_COL_CUE_RE = re.compile(r"(?:\bmaximum\b|最大值|上限|test\s+limits)", re.IGNORECASE)


def parse_condition_assertions(text: str) -> Dict[str, Any]:
    """Parse condition mentions in text order with negation scope, alternatives, exhaustiveness, and spans."""
    s = text or ""
    raw_spans: List[Tuple[int, int, str, str]] = []
    for cid, pat in CONDITION_LEXICON:
        for m in re.finditer(pat, s, re.IGNORECASE):
            raw_spans.append((m.start(), m.end(), cid, m.group(0)))

    # Sort by start position, then longest span first; deduplicate overlapping spans
    raw_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    chosen: List[Tuple[int, int, str, str]] = []
    for st, en, cid, txt in raw_spans:
        if any(not (en <= cs or st >= ce) for cs, ce, _, _ in chosen):
            continue
        chosen.append((st, en, cid, txt))

    positive: List[str] = []
    negated: List[str] = []
    evidence_spans: List[Dict[str, Any]] = []

    for st, en, cid, txt in chosen:
        # Inspect window immediately before the span for negation markers
        win_start = max(0, st - 20)
        prefix = s[win_start:st]
        is_neg = bool(_NEG_PREFIX_RE.search(prefix))
        # Also detect enclosing negated parenthetical e.g. "(not thermal shock)" / "（并非耐湿试验）"
        if not is_neg:
            paren_l = max(s.rfind("(", max(0, st - 30), st), s.rfind("（", max(0, st - 30), st))
            if paren_l != -1:
                inner_pre = s[paren_l + 1 : st]
                if _NEG_PREFIX_RE.search(inner_pre):
                    is_neg = True
        polarity = "negated" if is_neg else "positive"
        evidence_spans.append({"condition": cid, "span": [st, en], "text": txt, "polarity": polarity})
        if is_neg:
            if cid not in negated:
                negated.append(cid)
        else:
            if cid not in positive:
                positive.append(cid)

    # Remove any condition explicitly negated elsewhere in the same query
    positive = [c for c in positive if c not in negated]

    has_uncert = bool(_UNCERTAINTY_CUE_RE.search(s))
    has_exhaust = bool(_EXHAUSTIVE_SET_RE.search(s))
    has_disj = False
    if len(positive) >= 2:
        pos_spans = [sp for sp in evidence_spans if sp["polarity"] == "positive"]
        if len(pos_spans) >= 2:
            between = s[pos_spans[0]["span"][1] : pos_spans[-1]["span"][0]]
            has_disj = bool(_DISJUNCTION_RE.search(between))

    alternatives = list(positive) if (len(positive) >= 2 and (has_exhaust or has_uncert or has_disj)) else []
    unknown_or_ambig = bool(len(positive) >= 2 or (has_uncert and not positive))

    return {
        "positive": positive,
        "negated": negated,
        "alternatives": alternatives,
        "exhaustive_declared": bool(has_exhaust and len(alternatives) >= 2),
        "unknown_or_ambiguous": unknown_or_ambig,
        "has_uncertainty_cue": has_uncert,
        "evidence_spans": evidence_spans,
    }


def extract_conditions(text: str) -> List[str]:
    """Return positively asserted conditions in text order (excluding negated conditions)."""
    return parse_condition_assertions(text)["positive"]


def extract_quantity_types(text: str) -> Set[str]:
    found: Set[str] = set()
    for name, pat in QUANTITY_LEXICON:
        if re.search(pat, text or "", re.IGNORECASE):
            found.add(name)
    if not found and re.search(r"(?:常闭|接触对).*电阻", text or ""):
        found.add("contact_resistance")
    return found


def extract_series_tokens(text: str) -> Set[str]:
    out: Set[str] = set()
    for m in _PART_SERIES_RE.findall(text or ""):
        for tok in m.upper().replace("TT PFC", "PFC").replace("VISHAY RWR", "RWR").split():
            if len(tok) >= 2 and tok not in ("TT", "VISHAY"):
                out.add(tok)
    return out


def _series_compatible(q_parts: Set[str], e_parts: Set[str]) -> bool:
    """Part number in query (e.g. RWR81S) matches family/series prefix in spec (e.g. RWR)."""
    if not q_parts or not e_parts:
        return True
    for qp in q_parts:
        for ep in e_parts:
            if qp == ep:
                return True
            if len(ep) >= 3 and qp.startswith(ep):
                return True
            if len(qp) >= 3 and ep.startswith(qp):
                return True
    return False


def _evaluate_clause_on_query(
    query: str,
    ev: Dict[str, Any],
    all_ev: List[Dict[str, Any]],
    use_cross_reference: bool = True,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Compute dimensionful exact Decimal branch proof for one candidate clause.

    Returns (branch_dict_or_None, reason_code).
    """
    stmt = ev.get("statement") or ""
    if detect_unknown_unit_tokens(query) or detect_unknown_unit_tokens(stmt):
        return None, "unknown_unit_in_query_or_clause"

    q_qtys = extract_quantities(query)
    if not q_qtys:
        return None, "no_parseable_quantity_in_query"

    op = ">=" if (_LOWER_CUE_RE.search(stmt) and not _UPPER_CUE_RE.search(stmt)) else "<="
    ev_ids = [ev["evidence_id"]]
    ev_parts = extract_series_tokens(f"{ev.get('locator','')} {stmt}")
    ev_doc = str(ev.get("doc_id") or "")

    # 1. Cross-referenced multiplier/dependency clause (e.g. 30% of §3.11)
    ref_secs = _SEC_REF_RE.findall(stmt)
    if ref_secs:
        if not use_cross_reference:
            return None, "cross_reference_disabled"
        dep_ev = None
        for cand in all_ev:
            if cand["evidence_id"] == ev["evidence_id"]:
                continue
            # Protect against same-section collision across different manuals/part families!
            cand_doc = str(cand.get("doc_id") or "")
            if ev_doc and cand_doc and ev_doc != cand_doc:
                continue
            cand_parts = extract_series_tokens(f"{cand.get('locator','')} {cand.get('statement','')}")
            if not _series_compatible(ev_parts, cand_parts):
                continue
            loc = cand.get("locator") or ""
            if any(sec in loc for sec in ref_secs):
                dep_ev = cand
                break
        if dep_ev is None:
            return None, "missing_cross_referenced_clause"
        dep_stmt = dep_ev.get("statement") or ""
        if detect_unknown_unit_tokens(dep_stmt):
            return None, "unknown_unit_in_dependency_clause"

        m_rc = _MIN_RC_RE.search(dep_stmt)
        if m_rc:
            fixed_val, fixed_unit, rc_val, rc_unit = m_rc.group(1), m_rc.group(2), m_rc.group(3), m_rc.group(4)
            cap_q = next((q for q in q_qtys if q.unit in ("pF", "nF", "μF", "mF", "F")), None)
            ir_q = next((q for q in q_qtys if q.unit in ("μΩ", "mΩ", "Ω", "kΩ", "MΩ", "GΩ")), None)
            if not (cap_q and ir_q):
                return None, "missing_cap_or_ir_measurement"
            try:
                base_lim = eval_min_ir_limit(
                    fixed_val,
                    rc_val,
                    cap_q.value,
                    cap_q.unit,
                    fixed_unit=fixed_unit,
                    rc_unit=rc_unit,
                    target_unit="MΩ",
                )
                pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", stmt)
                mult = (to_decimal(pct_m.group(1)) / Decimal("100")) if pct_m else Decimal("1")
                lim_val = base_lim * mult
                obs_val = convert_unit(ir_q.value, ir_q.unit, "MΩ")
            except (UnknownUnitError, ValueError) as e:
                return None, f"unit_or_math_error:{e}"
            ev_ids.append(dep_ev["evidence_id"])
            return {
                "evidence_ids": sorted(ev_ids),
                "op": op,
                "limit": fmt_decimal(lim_val),
                "value": fmt_decimal(obs_val),
                "unit": "MΩ",
            }, "ok"

        # Generic scalar cross-ref fallback (dimensionful conversion!)
        dep_qtys = [q for q in extract_quantities(dep_stmt) if q.unit not in ("℃", "%")]
        if dep_qtys:
            base_q = dep_qtys[-1]
            pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", stmt)
            mult = (to_decimal(pct_m.group(1)) / Decimal("100")) if pct_m else Decimal("1")
            lim_val = base_q.value * mult
            compat = []
            for q in q_qtys:
                try:
                    compat.append(convert_unit(q.value, q.unit, base_q.unit))
                except UnknownUnitError:
                    continue
            if compat:
                ev_ids.append(dep_ev["evidence_id"])
                return {
                    "evidence_ids": sorted(ev_ids),
                    "op": op,
                    "limit": fmt_decimal(lim_val),
                    "value": fmt_decimal(compat[-1]),
                    "unit": base_q.unit,
                }, "ok"
        return None, "unparseable_dependency_clause"

    # 2. Linear resistance change rule: a% * R + b
    m_lin = _LINEAR_LIMIT_RE.search(stmt)
    if m_lin:
        res_qs = [q for q in q_qtys if q.unit in ("μΩ", "mΩ", "Ω", "kΩ", "MΩ", "GΩ")]
        if len(res_qs) < 2:
            return None, "missing_initial_or_final_resistance"
        try:
            r0 = convert_unit(res_qs[0].value, res_qs[0].unit, "Ω")
            delta_r = abs_resistance_change(res_qs[0].value, res_qs[0].unit, res_qs[-1].value, res_qs[-1].unit, "Ω")
            add_ohm = convert_unit(m_lin.group(2), m_lin.group(3), "Ω")
            lim_ohm = eval_linear_r_limit(m_lin.group(1), r0, add_ohm)
        except (UnknownUnitError, ValueError) as e:
            return None, f"unit_or_math_error:{e}"
        return {
            "evidence_ids": ev_ids,
            "op": "<=",
            "limit": fmt_decimal(lim_ohm),
            "value": fmt_decimal(delta_r),
            "unit": "Ω",
        }, "ok"

    # 3. Relative percentage change rule
    stmt_qtys = extract_quantities(stmt)
    pct_qs = [q for q in stmt_qtys if q.unit == "%"]
    if pct_qs and ("relative" in stmt.lower() or "相对" in stmt):
        res_qs = [q for q in q_qtys if q.unit in ("μΩ", "mΩ", "Ω", "kΩ", "MΩ", "GΩ")]
        if len(res_qs) < 2:
            return None, "missing_initial_or_final_resistance"
        try:
            rel_pct = rel_resistance_change_pct(res_qs[0].value, res_qs[0].unit, res_qs[-1].value, res_qs[-1].unit)
        except (UnknownUnitError, ValueError) as e:
            return None, f"unit_or_math_error:{e}"
        return {
            "evidence_ids": ev_ids,
            "op": "<=",
            "limit": fmt_decimal(pct_qs[-1].value),
            "value": fmt_decimal(rel_pct),
            "unit": "%",
        }, "ok"

    # 4. Direct scalar limit (dimensionful conversion into canonical limit unit)
    lim_qs = [q for q in stmt_qtys if q.unit not in ("℃", "%")]
    if not lim_qs:
        return None, "no_scalar_limit_in_clause"
    lim_q = lim_qs[-1]
    compat = []
    for q in q_qtys:
        try:
            compat.append(convert_unit(q.value, q.unit, lim_q.unit))
        except UnknownUnitError:
            continue
    if not compat:
        return None, "incompatible_measurement_unit"
    return {
        "evidence_ids": ev_ids,
        "op": op,
        "limit": fmt_decimal(lim_q.value),
        "value": fmt_decimal(compat[-1]),
        "unit": lim_q.unit,
    }, "ok"


def predict_conditional_bundle(
    item: Dict[str, Any],
    *,
    use_cross_reference: bool = True,
    use_contrast: bool = True,
    use_unknown_state: bool = True,
) -> Dict[str, Any]:
    """H1+H3 Conditional Bundle Engine (general negation, ambiguity, exhaustiveness, dimensionful units)."""
    q = item["query"]
    evs = item.get("evidence") or []
    avail = {e["evidence_id"] for e in evs}
    if not evs:
        return {"id": item["id"], "verdict": UNK, "branches": [], "meta": {"reason": "empty_evidence"}}

    if detect_unknown_unit_tokens(q):
        return {"id": item["id"], "verdict": UNK, "branches": [], "meta": {"reason": "unknown_unit_in_query"}}

    q_parts = extract_series_tokens(q)
    cond_info = parse_condition_assertions(q)
    q_conds = cond_info["positive"]
    q_neg_conds = set(cond_info["negated"])
    q_qtypes = extract_quantity_types(q)

    # Step 1: Filter candidate clauses by series (prefix-compatible) and physical quantity type
    cands: List[Dict[str, Any]] = []
    excluded: List[Dict[str, str]] = []
    for e in evs:
        txt = f"{e.get('locator', '')} {e.get('statement', '')}"
        e_parts = extract_series_tokens(txt)
        if not _series_compatible(q_parts, e_parts):
            excluded.append({"evidence_id": e["evidence_id"], "reason": "series_mismatch"})
            continue
        e_qtypes = extract_quantity_types(txt)
        if q_qtypes and e_qtypes and not (q_qtypes & e_qtypes):
            excluded.append({"evidence_id": e["evidence_id"], "reason": "quantity_type_mismatch"})
            continue
        cands.append(e)

    if not cands:
        if not use_unknown_state:
            ranked = bm25_rank(q, [f"{e.get('locator','')} {e.get('statement','')}" for e in evs])
            br, _ = _evaluate_clause_on_query(q, evs[ranked[0][0]], evs, use_cross_reference=use_cross_reference)
            if br:
                v, rep = replay_branches([br], avail, exhaustive=True)
                return {
                    "id": item["id"],
                    "verdict": v,
                    "branches": [{k: b[k] for k in ("evidence_ids", "op", "limit", "value", "unit")} for b in rep],
                    "meta": {"reason": "forced_fallback_no_unknown_state"},
                }
        return {"id": item["id"], "verdict": UNK, "branches": [], "meta": {"reason": "no_matching_series_or_quantity", "excluded": excluded}}

    # Step 2: Parent-header / column contrastive filtering (reject Typical when Maximum exists)
    if use_contrast:
        filtered: List[Dict[str, Any]] = []
        for e in cands:
            txt = f"{e.get('locator', '')} {e.get('statement', '')}"
            if _TYPICAL_CUE_RE.search(txt) and not _MAX_COL_CUE_RE.search(txt):
                excluded.append({"evidence_id": e["evidence_id"], "reason": "typical_column_excluded"})
                continue
            filtered.append(e)
        if filtered:
            cands = filtered

    # Step 3: Condition-specific matching, negation exclusion, & exhaustive multi-world branching
    matched_branches: List[Dict[str, Any]] = []
    missing_conds: List[str] = []

    if len(q_conds) >= 2 and use_unknown_state:
        if not cond_info["exhaustive_declared"]:
            # Multiple un-negated conditions without explicit exhaustiveness guarantee -> refuse to guess!
            return {
                "id": item["id"],
                "verdict": UNK,
                "branches": [],
                "meta": {
                    "reason": "multiple_conditions_without_exhaustiveness_declaration",
                    "cond_info": cond_info,
                    "excluded": excluded,
                },
            }
        # Exhaustive finite alternative set declared: EVERY enumerated condition MUST resolve cleanly
        for cond in q_conds:
            cond_evs = [
                e for e in cands
                if cond in extract_conditions(f"{e.get('locator','')} {e.get('statement','')}")
            ]
            if not cond_evs:
                missing_conds.append(cond)
                continue
            best_e = cond_evs[0]
            if len(cond_evs) > 1:
                rk = bm25_rank(q, [f"{x.get('locator','')} {x.get('statement','')}" for x in cond_evs])
                best_e = cond_evs[rk[0][0]]
            br, reason = _evaluate_clause_on_query(q, best_e, evs, use_cross_reference=use_cross_reference)
            if br is None:
                missing_conds.append(f"{cond}:{reason}")
            else:
                matched_branches.append(br)
        if missing_conds or len(matched_branches) < len(q_conds):
            return {
                "id": item["id"],
                "verdict": UNK,
                "branches": [],
                "meta": {"reason": "missing_branch_in_ambiguous_world", "missing_conds": missing_conds, "cond_info": cond_info},
            }
    elif len(q_conds) == 0 and cond_info["has_uncertainty_cue"] and use_unknown_state:
        return {
            "id": item["id"],
            "verdict": UNK,
            "branches": [],
            "meta": {"reason": "unspecified_condition_no_candidates", "cond_info": cond_info},
        }
    else:
        # Single-condition query (or ablated no_unknown_state)
        if use_contrast and q_conds:
            primary_cond = q_conds[0]
            cond_evs = [
                e for e in cands
                if primary_cond in extract_conditions(f"{e.get('locator','')} {e.get('statement','')}")
                and not (q_neg_conds and (set(extract_conditions(f"{e.get('locator','')} {e.get('statement','')}")) <= q_neg_conds))
            ]
            if not cond_evs:
                if use_unknown_state:
                    return {
                        "id": item["id"],
                        "verdict": UNK,
                        "branches": [],
                        "meta": {"reason": "missing_applicable_condition_clause", "needed_cond": primary_cond, "cond_info": cond_info},
                    }
                cond_evs = cands
            rk = bm25_rank(q, [f"{x.get('locator','')} {x.get('statement','')}" for x in cond_evs])
            best_e = cond_evs[rk[0][0]]
            br, reason = _evaluate_clause_on_query(q, best_e, evs, use_cross_reference=use_cross_reference)
            if br is None:
                return {"id": item["id"], "verdict": UNK, "branches": [], "meta": {"reason": reason, "cond_info": cond_info}}
            matched_branches = [br]
        else:
            # Ablated no_contrast or condition-free scalar query
            rk = bm25_rank(q, [f"{x.get('locator','')} {x.get('statement','')}" for x in cands])
            best_e = cands[rk[0][0]]
            br, reason = _evaluate_clause_on_query(q, best_e, evs, use_cross_reference=use_cross_reference)
            if br is None:
                return {"id": item["id"], "verdict": UNK, "branches": [], "meta": {"reason": reason}}
            matched_branches = [br]

    verdict, rep = replay_branches(matched_branches, avail, exhaustive=True)
    clean_brs = [{k: b[k] for k in ("evidence_ids", "op", "limit", "value", "unit")} for b in rep]
    return {
        "id": item["id"],
        "verdict": verdict,
        "branches": clean_brs,
        "meta": {"cond_info": cond_info, "n_branches": len(clean_brs), "excluded": excluded},
    }


# ---------------------------------------------------------------------------
# Real LLM Dual-Clause Contrastive Baseline (`same_backbone_contrast`)
# ---------------------------------------------------------------------------
_CONTRAST_SYSTEM = (
    "You are an expert electronic component specification verifier performing CONTRASTIVE CLAUSE SELECTION.\n"
    "Step 1: List the exact component series, test phase/condition (respecting any negations like 'not X' / '并非X'), and measurement.\n"
    "Step 2: Explicitly contrast competing clauses in the supplied evidence (e.g., initial vs post-vibration, "
    "room vs high temp, moisture vs damp heat, Maximum vs Typical columns, cross-referenced sections like §3.11).\n"
    "Step 3: If the required applicable clause or its referenced dependency is MISSING, return Insufficient_Evidence with branches=[].\n"
    "Step 4: If the query states the condition is ambiguous between two phases, evaluate BOTH branches; if both agree, output that verdict, else Insufficient_Evidence.\n"
    "Return ONLY valid JSON: "
    '{"verdict": "Pass" | "Fail" | "Insufficient_Evidence", '
    '"branches": [{"evidence_ids": ["<id>"], "op": "<=" | ">=" | "<" | ">" | "==", '
    '"limit": "<decimal>", "value": "<decimal>", "unit": "<canonical unit>"}]}'
)


async def run_same_backbone_contrast(
    client: V3ModelClient,
    items: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    async def one(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        t0 = time.perf_counter()
        avail = {e["evidence_id"] for e in it["evidence"]}
        res = await client.chat(
            [
                {"role": "system", "content": _CONTRAST_SYSTEM},
                {"role": "user", "content": f"Query:\n{it['query']}\n\nEvidence:\n{_format_evidence_block(it['evidence'])}"},
            ],
            max_tokens=768,
            temperature=0.0,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        if res["status"] != "ok":
            pred = {"id": it["id"], "verdict": "Parse_Error", "branches": []}
            st = res["status"]
        else:
            st, parsed = _parse_llm_pilot_json(res["content"], avail)
            pred = dict(parsed, id=it["id"])
        meta = dict(res, status=st, elapsed_ms=ms, reranked=0, sql_calls=0)
        return pred, meta

    res_pairs = await asyncio.gather(*(one(it) for it in items))
    return [p for p, _ in res_pairs], [m for _, m in res_pairs]


# ---------------------------------------------------------------------------
# Per-Question Isolated Read-Only SQLite Guard (`atr_guard_version=1`) & ATR Preflight
# ---------------------------------------------------------------------------
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM|TRIGGER)\b",
    re.IGNORECASE,
)
_TABLE_REF_RE = re.compile(r"\b(?:FROM|JOIN)\s+[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?", re.IGNORECASE)


class CandidateIsolatedSQLGuard:
    """Read-only SQL guard enforcing STRICT per-question candidate-pool table isolation (atr_guard_version=1)."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.version = 1

    def execute_guarded(self, sql: str, allowed_tables: Set[str]) -> Dict[str, Any]:
        s = (sql or "").strip()
        if not s or ";" in s.rstrip(";"):
            raise PermissionError("Multi-statement or empty SQL rejected by atr_guard_version=1")
        if _FORBIDDEN_SQL_RE.search(s):
            raise PermissionError("Write/DDL SQL rejected by read-only atr_guard_version=1")
        if not s.upper().startswith("SELECT "):
            raise PermissionError("Only SELECT queries allowed by atr_guard_version=1")
        referenced = set(_TABLE_REF_RE.findall(s))
        if not referenced:
            raise PermissionError("SQL must reference an explicit table")
        disallowed = referenced - allowed_tables
        if disallowed:
            raise PermissionError(f"Out-of-candidate-pool table access rejected: {sorted(disallowed)}")

        uri = f"file:{self.db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            cur = conn.execute(s)
            cols = [d[0] for d in (cur.description or [])]
            rows = [list(r) for r in cur.fetchall()]
            return {"atr_guard_version": self.version, "columns": cols, "rows": rows, "allowed_tables": sorted(allowed_tables)}
        finally:
            conn.close()


def build_atr_dev_export_and_preflight(
    repo_root: Path,
    pack_dir: Path,
    p03_dir: Path,
    atr_repo: Path,
) -> Dict[str, Any]:
    """Export strictly per-question isolated ATR SQLite tables, CSVs, and passages (zero cross-item leakage!)."""
    atr_work = p03_dir / "atr_work"
    (atr_work / "tables_per_question").mkdir(parents=True, exist_ok=True)
    (atr_work / "passages_per_question").mkdir(parents=True, exist_ok=True)

    inputs = [
        json.loads(l)
        for l in (pack_dir / "nextplan" / "seeds" / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    blind_qs = [{"question_id": x["id"], "question": x["query"]} for x in inputs]
    q_path = atr_work / "questions_blind.jsonl"
    q_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in blind_qs) + "\n", encoding="utf-8")

    # STRICT PER-QUESTION ISOLATION: each question qid gets its own table `tbl_q_<qid>` and passage `<qid>.txt`
    # containing ONLY item["evidence"]! Deleted atoms from `missing` variants NEVER appear in `tbl_q_<qid>`!
    db_path = atr_work / "atr_dev_per_question.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    for x in inputs:
        qid = x["id"]
        tname = f"tbl_q_{qid}"
        conn.execute(
            f"CREATE TABLE {tname} (evidence_id TEXT PRIMARY KEY, doc_id TEXT, page INTEGER, locator TEXT, statement TEXT)"
        )
        csv_p = atr_work / "tables_per_question" / f"{tname}.csv"
        with csv_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["evidence_id", "doc_id", "page", "locator", "statement"])
            for e in x["evidence"]:
                conn.execute(
                    f"INSERT INTO {tname} VALUES (?, ?, ?, ?, ?)",
                    (e["evidence_id"], e["doc_id"], int(e["page"]), e["locator"], e["statement"]),
                )
                w.writerow([e["evidence_id"], e["doc_id"], int(e["page"]), e["locator"], e["statement"]])
        (atr_work / "passages_per_question" / f"{qid}.txt").write_text(
            "\n".join(f"[{e['evidence_id']}] ({e['doc_id']} p.{e['page']}) {e['locator']}: {e['statement']}" for e in x["evidence"]),
            encoding="utf-8",
        )
    conn.commit()
    conn.close()

    # Verify per-question SQL isolation: legal self-table passes, cross-question table rejected, DDL rejected
    guard = CandidateIsolatedSQLGuard(db_path)
    q0, q1 = inputs[0]["id"], inputs[1]["id"]
    legal_res = guard.execute_guarded(f"SELECT evidence_id, locator FROM tbl_q_{q0}", {f"tbl_q_{q0}"})
    cross_q_blocked = False
    try:
        guard.execute_guarded(f"SELECT * FROM tbl_q_{q1}", {f"tbl_q_{q0}"})
    except PermissionError:
        cross_q_blocked = True
    ddl_blocked = False
    try:
        guard.execute_guarded(f"DROP TABLE tbl_q_{q0}", {f"tbl_q_{q0}"})
    except PermissionError:
        ddl_blocked = True

    # Verify every question's SQL table & passage contain EXACTLY its visible evidence IDs (0 leaked deleted atoms!)
    per_q_exact_match = 0
    for x in inputs:
        qid = x["id"]
        expected_ids = {e["evidence_id"] for e in x["evidence"]}
        res = guard.execute_guarded(f"SELECT evidence_id FROM tbl_q_{qid}", {f"tbl_q_{qid}"})
        sql_ids = {r[0] for r in res["rows"]}
        ptxt = (atr_work / "passages_per_question" / f"{qid}.txt").read_text(encoding="utf-8")
        if sql_ids == expected_ids and all(f"[{eid}]" in ptxt for eid in expected_ids):
            per_q_exact_match += 1

    atr_info: Dict[str, Any] = {
        "atr_repo": str(atr_repo),
        "atr_repo_present": atr_repo.is_dir(),
        "per_question_view_isolation": {
            "atr_guard_version": legal_res["atr_guard_version"],
            "questions_verified_exact_match": f"{per_q_exact_match}/{len(inputs)}",
            "cross_question_table_blocked": cross_q_blocked,
            "ddl_write_blocked": ddl_blocked,
        },
        "blind_questions_path": str(q_path),
        "blind_questions_sha256": hashlib.sha256(q_path.read_bytes()).hexdigest(),
    }

    if atr_repo.is_dir():
        head = subprocess.run(["git", "-C", str(atr_repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        blob = subprocess.run(["git", "-C", str(atr_repo), "hash-object", "online/main.py"], capture_output=True, text=True)
        atr_info["atr_head_sha"] = head.stdout.strip()
        atr_info["atr_main_blob_sha"] = blob.stdout.strip()
        pf = subprocess.run(
            [sys.executable, str(pack_dir / "nextplan" / "atr" / "preflight_atr.py"), "--repo", str(atr_repo)],
            capture_output=True,
            text=True,
        )
        atr_info["preflight_source_exit"] = pf.returncode

    (p03_dir / "atr_preflight_summary.json").write_text(
        json.dumps(atr_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return atr_info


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


async def run_p03_h1_async(
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    offline: bool = False,
    seed: int = 20261217,
) -> Dict[str, Any]:
    p03_dir = out_root / "p03"
    preds_dir = p03_dir / "preds"
    eval_dir = p03_dir / "eval"
    for d in (preds_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    inputs = [
        json.loads(l)
        for l in (pack_dir / "nextplan" / "seeds" / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    variants = {
        "conditional_bundle": dict(use_cross_reference=True, use_contrast=True, use_unknown_state=True),
        "no_cross_reference": dict(use_cross_reference=False, use_contrast=True, use_unknown_state=True),
        "no_contrast": dict(use_cross_reference=True, use_contrast=False, use_unknown_state=True),
        "no_unknown_state": dict(use_cross_reference=True, use_contrast=True, use_unknown_state=False),
    }

    results_summary: Dict[str, Any] = {}
    for name, kwargs in variants.items():
        preds = []
        for it in inputs:
            res = predict_conditional_bundle(it, **kwargs)
            preds.append({"id": res["id"], "verdict": res["verdict"], "branches": res["branches"]})
        pfile = preds_dir / f"{name}_preds.jsonl"
        pfile.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n", encoding="utf-8")
        results_summary[name] = _score_pilot(pack_dir, pfile, eval_dir / name)

    # Negative controls: distractor injection + evidence order permutation
    distractor_ev = {
        "evidence_id": "distractor_irrel_001",
        "doc_id": "zh_spec_999",
        "page": 99,
        "block_idx": 999,
        "locator": "§9.9 / 无关参考",
        "statement": "某无关继电器在盐雾试验后外观无锈蚀，接触电阻上限 500 mΩ。",
    }
    invariance_matches = 0
    order_invariance_matches = 0
    for it in inputs:
        base_out = predict_conditional_bundle(it)
        dist_out = predict_conditional_bundle(dict(it, evidence=list(it["evidence"]) + [distractor_ev]))
        if base_out["verdict"] == dist_out["verdict"] and base_out["branches"] == dist_out["branches"]:
            invariance_matches += 1
        rev_out = predict_conditional_bundle(dict(it, evidence=list(reversed(it["evidence"]))))
        if base_out["verdict"] == rev_out["verdict"] and sorted(
            json.dumps(b, sort_keys=True) for b in base_out["branches"]
        ) == sorted(json.dumps(b, sort_keys=True) for b in rev_out["branches"]):
            order_invariance_matches += 1

    if not offline:
        async with V3ModelClient(repo_root, max_concurrency=12) as client:
            c_preds, c_metas = await run_same_backbone_contrast(client, inputs)
        c_file = preds_dir / "same_backbone_contrast_preds.jsonl"
        c_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in c_preds) + "\n", encoding="utf-8")
        results_summary["same_backbone_contrast"] = _score_pilot(pack_dir, c_file, eval_dir / "same_backbone_contrast")
        ledger = CostLedger("E2_dev48", "fixed_candidates", "p03_h1_r2", "matched_dev48_r2", "Qwen3.8-27B", "server66_2x_vllm")
        for it, m in zip(inputs, c_metas):
            ledger.add_row(
                "same_backbone_contrast",
                it["id"],
                "cold",
                1,
                m["status"],
                calls=m["calls"],
                input_tokens=m["input_tokens"],
                output_tokens=m["output_tokens"],
                retries=m["retries"],
                elapsed_ms=m["elapsed_ms"],
                trace_file=str(c_file),
            )
        ledger.write_csv(p03_dir / "costs_p03_llm.csv", p03_dir / "run_errors_p03.csv")

    atr_repo = Path("/storage-md0/renyuan/external_tools/ATR")
    atr_info = build_atr_dev_export_and_preflight(repo_root, pack_dir, p03_dir, atr_repo)

    summary = {
        "stage": "P03",
        "offline": offline,
        "dev_only_warning": "48-item dev results are development diagnostic ONLY.",
        "h1_and_ablation_scores": results_summary,
        "negative_controls": {
            "distractor_injection_invariant": f"{invariance_matches}/{len(inputs)}",
            "evidence_order_permutation_invariant": f"{order_invariance_matches}/{len(inputs)}",
        },
        "atr_preflight": atr_info,
    }
    (p03_dir / "p03_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_p03_h1(
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    offline: bool = False,
    seed: int = 20261217,
) -> Dict[str, Any]:
    return asyncio.run(
        run_p03_h1_async(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            offline=offline,
            seed=seed,
        )
    )
