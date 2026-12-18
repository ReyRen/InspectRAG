"""Exact Decimal unit normalization, dimensionful conversion, expression replay, and branch combiner.

Strictly blind: never imports or reads any gold benchmark files.
R2 Hardening:
- Case-sensitive M (Mega = 10^6) vs m (milli = 10^-3) parsing: NEVER lowercases before distinguishing Mohm vs mohm.
- Full SI resistance aliases: uΩ/μΩ, mΩ/mohm, Ω/ohm, kΩ/kohm, MΩ/Mohm, GΩ/Gohm.
- Dimensionful cross-reference evaluation (`eval_min_ir_limit` converts every constant & RC product before min()).
- Explicit `UnknownUnitError` so unrecognized units trigger `Insufficient_Evidence` instead of silent mis-scaling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Sequence, Tuple

UNK = "Insufficient_Evidence"


class UnknownUnitError(ValueError):
    """Raised when a physical unit is unknown or dimensionally incompatible."""


# Canonical resistance scales (base: Ohm) — strictly case-sensitive keys!
RES_UNIT_TO_OHM: Dict[str, Decimal] = {
    "μΩ": Decimal("1e-6"),
    "mΩ": Decimal("1e-3"),
    "Ω": Decimal("1"),
    "kΩ": Decimal("1e3"),
    "MΩ": Decimal("1e6"),
    "GΩ": Decimal("1e9"),
}

# Canonical capacitance scales (base: uF)
CAP_UNIT_TO_UF: Dict[str, Decimal] = {
    "pF": Decimal("1e-6"),
    "nF": Decimal("1e-3"),
    "μF": Decimal("1"),
    "mF": Decimal("1e3"),
    "F": Decimal("1e6"),
}

# Canonical current scales (base: mA)
CURR_UNIT_TO_MA: Dict[str, Decimal] = {
    "nA": Decimal("1e-6"),
    "μA": Decimal("1e-3"),
    "mA": Decimal("1"),
    "A": Decimal("1e3"),
}

# Canonical voltage scales (base: V)
VOLT_UNIT_TO_V: Dict[str, Decimal] = {
    "mV": Decimal("1e-3"),
    "V": Decimal("1"),
    "Vdc": Decimal("1"),
    "Vac": Decimal("1"),
    "Vrms": Decimal("1"),
    "kV": Decimal("1e3"),
}

# Canonical RC product scales (base: MΩ·μF = Ω·F = seconds)
RC_UNIT_TO_MOHM_UF: Dict[str, Decimal] = {
    "MΩ·μF": Decimal("1"),
    "GΩ·μF": Decimal("1e3"),
    "kΩ·μF": Decimal("1e-3"),
    "Ω·F": Decimal("1"),
    "MΩ·nF": Decimal("1e-3"),
    "MΩ·pF": Decimal("1e-6"),
    "s": Decimal("1"),
}

# Strictly case-sensitive alias map (NEVER .lower() before matching M vs m!)
_UNIT_ALIAS: Dict[str, str] = {
    # Resistance — Mega (10^6)
    "MΩ": "MΩ",
    "MΩ": "MΩ",
    "Mω": "MΩ",
    "Mohm": "MΩ",
    "MOhm": "MΩ",
    "MOHM": "MΩ",
    "Mohms": "MΩ",
    "MOhms": "MΩ",
    "megohm": "MΩ",
    "Megohm": "MΩ",
    # Resistance — Giga (10^9)
    "GΩ": "GΩ",
    "GΩ": "GΩ",
    "Gω": "GΩ",
    "Gohm": "GΩ",
    "GOhm": "GΩ",
    "GOHM": "GΩ",
    "Gohms": "GΩ",
    # Resistance — kilo (10^3)
    "kΩ": "kΩ",
    "KΩ": "kΩ",
    "kΩ": "kΩ",
    "KΩ": "kΩ",
    "kω": "kΩ",
    "kohm": "kΩ",
    "kOhm": "kΩ",
    "Kohm": "kΩ",
    "KOhm": "kΩ",
    "KOHM": "kΩ",
    "kohms": "kΩ",
    # Resistance — milli (10^-3)
    "mΩ": "mΩ",
    "mΩ": "mΩ",
    "mω": "mΩ",
    "mohm": "mΩ",
    "mOhm": "mΩ",
    "mohms": "mΩ",
    "mOhms": "mΩ",
    # Resistance — micro (10^-6)
    "μΩ": "μΩ",
    "µΩ": "μΩ",
    "uΩ": "μΩ",
    "μΩ": "μΩ",
    "µΩ": "μΩ",
    "uohm": "μΩ",
    "μohm": "μΩ",
    "µohm": "μΩ",
    # Resistance — base Ohm (1)
    "Ω": "Ω",
    "Ω": "Ω",
    "ω": "Ω",
    "ohm": "Ω",
    "Ohm": "Ω",
    "OHM": "Ω",
    "ohms": "Ω",
    "Ohms": "Ω",
    # Capacitance
    "pF": "pF",
    "pf": "pF",
    "nF": "nF",
    "nf": "nF",
    "μF": "μF",
    "µF": "μF",
    "uF": "μF",
    "uf": "μF",
    "mF": "mF",
    "F": "F",
    # Current
    "nA": "nA",
    "μA": "μA",
    "µA": "μA",
    "uA": "μA",
    "mA": "mA",
    "A": "A",
    # Voltage
    "mV": "mV",
    "V": "V",
    "Vdc": "Vdc",
    "VDC": "Vdc",
    "Vac": "Vac",
    "VAC": "Vac",
    "Vrms": "Vrms",
    "VRMS": "Vrms",
    "kV": "kV",
    "KV": "kV",
    # RC products
    "MΩ·μF": "MΩ·μF",
    "MΩ·µF": "MΩ·μF",
    "MΩ·uF": "MΩ·μF",
    "MΩ*μF": "MΩ·μF",
    "Mohm·uF": "MΩ·μF",
    "Mohm·μF": "MΩ·μF",
    "MOhm·uF": "MΩ·μF",
    "GΩ·μF": "GΩ·μF",
    "GΩ·uF": "GΩ·μF",
    "Gohm·uF": "GΩ·μF",
    "kΩ·μF": "kΩ·μF",
    "kΩ·uF": "kΩ·μF",
    "Ω·F": "Ω·F",
    "MΩ·nF": "MΩ·nF",
    "MΩ·pF": "MΩ·pF",
    # Temperature & percent
    "℃": "℃",
    "°C": "℃",
    "°c": "℃",
    "%": "%",
    "pct": "%",
    "percent": "%",
    "μs": "μs",
    "µs": "μs",
    "us": "μs",
    "ms": "ms",
}

ALL_KNOWN_UNITS = (
    set(RES_UNIT_TO_OHM)
    | set(CAP_UNIT_TO_UF)
    | set(CURR_UNIT_TO_MA)
    | set(VOLT_UNIT_TO_V)
    | set(RC_UNIT_TO_MOHM_UF)
    | {"%", "℃", "μs", "ms"}
)


def canon_unit(unit: str, strict: bool = False) -> str:
    """Normalize electrical unit symbol WITHOUT losing Mega (M) vs milli (m) case distinction."""
    raw = (unit or "").strip().replace("Ω", "Ω").replace("µ", "μ").replace("−", "-")
    if raw in _UNIT_ALIAS:
        return _UNIT_ALIAS[raw]
    # Normalize dot/spacing inside RC product like "MΩ · μF"
    compact = re.sub(r"\s+", "", raw)
    if compact in _UNIT_ALIAS:
        return _UNIT_ALIAS[compact]
    if strict:
        raise UnknownUnitError(f"Unknown electrical unit: {unit!r}")
    return raw


def is_known_unit(unit: str) -> bool:
    return canon_unit(unit, strict=False) in ALL_KNOWN_UNITS


def to_decimal(val: Any) -> Decimal:
    s = str(val).strip().replace(",", "").replace("−", "-")
    try:
        d = Decimal(s)
    except InvalidOperation as e:
        raise ValueError(f"Non-decimal number: {val!r}") from e
    if not d.is_finite():
        raise ValueError(f"Non-finite number: {val!r}")
    return d


def fmt_decimal(d: Decimal) -> str:
    """Format Decimal cleanly without scientific notation or trailing zeros."""
    d_norm = d.normalize()
    s = format(d_norm, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def convert_unit(value: Any, from_unit: str, to_unit: str) -> Decimal:
    """Exact Decimal unit conversion across electrical scales. Raises UnknownUnitError if unknown/incompatible."""
    v = to_decimal(value)
    fu = canon_unit(from_unit, strict=True)
    tu = canon_unit(to_unit, strict=True)
    if fu == tu:
        return v
    for table in (RES_UNIT_TO_OHM, CAP_UNIT_TO_UF, CURR_UNIT_TO_MA, VOLT_UNIT_TO_V, RC_UNIT_TO_MOHM_UF):
        if fu in table and tu in table:
            return (v * table[fu]) / table[tu]
    raise UnknownUnitError(f"Incompatible units: {from_unit!r} ({fu}) -> {to_unit!r} ({tu})")


def compare_op(value: Any, op: str, limit: Any) -> str:
    """Exact Decimal comparison returning 'Pass' or 'Fail'."""
    v = to_decimal(value)
    t = to_decimal(limit)
    op_clean = (op or "").strip()
    if op_clean == "=":
        op_clean = "=="
    ops = {
        "<=": v <= t,
        ">=": v >= t,
        "<": v < t,
        ">": v > t,
        "==": v == t,
    }
    if op_clean not in ops:
        raise ValueError(f"Unsupported comparison operator: {op!r}")
    return "Pass" if ops[op_clean] else "Fail"


def combine_branch_verdicts(branch_verdicts: Sequence[str], exhaustive: bool = True) -> str:
    """Multi-world exact combiner: unanimous across exhaustive branches -> verdict, else Insufficient_Evidence."""
    if not exhaustive or not branch_verdicts:
        return UNK
    if any(v not in ("Pass", "Fail") for v in branch_verdicts):
        return UNK
    uniq = set(branch_verdicts)
    return next(iter(uniq)) if len(uniq) == 1 else UNK


def replay_branches(
    branches: Sequence[Dict[str, Any]],
    available_evidence_ids: set[str],
    exhaustive: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Deterministically verify and replay structured branches against available evidence."""
    if not exhaustive or not branches:
        return UNK, []
    replayed: List[Dict[str, Any]] = []
    verdicts: List[str] = []
    for b in branches:
        eids = b.get("evidence_ids") or []
        if not isinstance(eids, list) or not eids or len(set(eids)) != len(eids):
            return UNK, []
        if not set(eids) <= available_evidence_ids:
            return UNK, []
        op = str(b.get("op") or "").strip()
        if op == "=":
            op = "=="
        val_d = to_decimal(b["value"])
        lim_d = to_decimal(b["limit"])
        unit = canon_unit(str(b.get("unit") or ""), strict=True)
        dec = compare_op(val_d, op, lim_d)
        verdicts.append(dec)
        replayed.append(
            {
                "evidence_ids": sorted(eids),
                "op": op,
                "limit": fmt_decimal(lim_d),
                "value": fmt_decimal(val_d),
                "unit": unit,
                "decision": dec,
            }
        )
    return combine_branch_verdicts(verdicts, exhaustive=exhaustive), replayed


def abs_resistance_change(r_init: Any, u_init: str, r_final: Any, u_final: str, out_unit: str = "Ω") -> Decimal:
    v0 = convert_unit(r_init, u_init, out_unit)
    v1 = convert_unit(r_final, u_final, out_unit)
    return abs(v1 - v0)


def rel_resistance_change_pct(r_init: Any, u_init: str, r_final: Any, u_final: str) -> Decimal:
    v0 = convert_unit(r_init, u_init, "Ω")
    v1 = convert_unit(r_final, u_final, "Ω")
    if v0 == 0:
        raise ValueError("Initial resistance cannot be zero for relative change")
    return (abs(v1 - v0) / abs(v0)) * Decimal("100")


def eval_linear_r_limit(pct: Any, r_nominal_ohm: Any, additive_ohm: Any) -> Decimal:
    """Evaluate |ΔR| <= (pct% * R + additive) in Ω."""
    p = to_decimal(pct) / Decimal("100")
    r = to_decimal(r_nominal_ohm)
    b = to_decimal(additive_ohm)
    return (p * r) + b


def eval_min_ir_limit(
    fixed_val: Any,
    rc_product_val: Any,
    cap_val: Any,
    cap_unit: str,
    fixed_unit: str = "MΩ",
    rc_unit: str = "MΩ·μF",
    target_unit: str = "MΩ",
) -> Decimal:
    """Dimensionful evaluation of min(fixed_limit, rc_product / C) in target_unit (default MΩ).

    Converts BOTH `fixed_val` (e.g., `10 GΩ` -> `10000 MΩ`) and `rc_product_val` before min().
    """
    f_mohm = convert_unit(fixed_val, fixed_unit, "MΩ")
    rc_mohm_uf = convert_unit(rc_product_val, rc_unit, "MΩ·μF")
    c_uf = convert_unit(cap_val, cap_unit, "μF")
    if c_uf <= 0:
        raise ValueError("Capacitance must be positive")
    prod_mohm = rc_mohm_uf / c_uf
    ans_mohm = min(f_mohm, prod_mohm)
    return convert_unit(ans_mohm, "MΩ", target_unit)


@dataclass
class Quantity:
    value: Decimal
    unit: str
    raw: str
    span: Tuple[int, int] = (0, 0)


# Strictly CASE-SENSITIVE unit pattern (no re.IGNORECASE!) so Mohm (10^6) and mohm (10^-3) never collide!
_UNIT_ALT = (
    r"MΩ·μF|MΩ·µF|MΩ·uF|Mohm·μF|Mohm·uF|GΩ·μF|GΩ·uF|kΩ·μF|kΩ·uF|Ω·F|"
    r"GΩ|GΩ|Gω|Gohm|GOhm|GOHM|Gohms|"
    r"MΩ|MΩ|Mω|Mohm|MOhm|MOHM|Mohms|MOhms|megohm|Megohm|"
    r"kΩ|KΩ|kΩ|KΩ|kω|kohm|kOhm|Kohm|KOhm|KOHM|kohms|"
    r"mΩ|mΩ|mω|mohm|mOhm|mohms|mOhms|"
    r"μΩ|µΩ|uΩ|μΩ|µΩ|uohm|μohm|µohm|"
    r"Ω|Ω|ω|ohms|Ohms|ohm|Ohm|OHM|"
    r"pF|pf|nF|nf|μF|µF|uF|uf|mF|F|"
    r"nA|μA|µA|uA|mA|A|"
    r"kV|KV|mV|Vrms|VRMS|Vdc|VDC|Vac|VAC|V|"
    r"%|℃|°C|°c"
)

_QTY_RE = re.compile(
    rf"(?:(?<=^)|(?<=[\s,，;；:：=（(为达至到约]))([+-]?\d+(?:\.\d+)?)\s*({_UNIT_ALT})(?![A-Za-z])"
)

# Detects a numeric measurement followed by an alphabetic unit token that failed known-unit recognition
_UNKNOWN_UNIT_PROBE_RE = re.compile(
    r"(?:实测|reading|measured|limit|上限|下限|exceed|least)\s*(?:为|is|of)?\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-zΩΩμµ]{2,10})\b"
)


def detect_unknown_unit_tokens(text: str) -> List[str]:
    """Identify numeric measurements carrying unrecognized units (e.g. 'foobarOhm', 'XΩ')."""
    unknowns: List[str] = []
    for m in _UNKNOWN_UNIT_PROBE_RE.finditer(text or ""):
        cand_u = m.group(2)
        if not is_known_unit(cand_u) and cand_u.lower() not in ("at", "in", "of", "to", "or", "is", "by", "as"):
            unknowns.append(cand_u)
    return unknowns


def extract_quantities(text: str) -> List[Quantity]:
    """Extract case-accurate physical quantities while ignoring hyphen-delimited ratings inside part numbers."""
    out: List[Quantity] = []
    # Mask hyphen-embedded part code ratings (e.g. RY99-A-3W-0.8Ω-G or CC41-0402-CG-50V-1000pF)
    cleaned = re.sub(
        r"(?<=[A-Za-z0-9])-\d+(?:\.\d+)?(?:mΩ|kΩ|MΩ|GΩ|Ω|pF|nF|μF|uF|V|W|A)(?=-[A-Za-z0-9]|\b)",
        " ",
        text or "",
    )
    for m in _QTY_RE.finditer(cleaned):
        raw_u = m.group(2)
        u = canon_unit(raw_u, strict=False)
        out.append(Quantity(value=to_decimal(m.group(1)), unit=u, raw=m.group(0), span=(m.start(), m.end())))
    return out
