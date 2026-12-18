"""Exact Decimal unit normalization, expression replay, and multi-world branch combiner.

Strictly blind: never imports or reads any gold benchmark files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Sequence, Tuple

UNK = "Insufficient_Evidence"

# Canonical resistance scales (base: Ohm)
RES_UNIT_TO_OHM: Dict[str, Decimal] = {
    "mΩ": Decimal("1e-3"),
    "mohm": Decimal("1e-3"),
    "mω": Decimal("1e-3"),
    "Ω": Decimal("1"),
    "ohm": Decimal("1"),
    "ω": Decimal("1"),
    "kΩ": Decimal("1e3"),
    "kohm": Decimal("1e3"),
    "kω": Decimal("1e3"),
    "MΩ": Decimal("1e6"),
    "Mohm": Decimal("1e6"),
    "Mω": Decimal("1e6"),
    "GΩ": Decimal("1e9"),
    "Gohm": Decimal("1e9"),
    "Gω": Decimal("1e9"),
}

# Canonical capacitance scales (base: uF)
CAP_UNIT_TO_UF: Dict[str, Decimal] = {
    "pF": Decimal("1e-6"),
    "pf": Decimal("1e-6"),
    "nF": Decimal("1e-3"),
    "nf": Decimal("1e-3"),
    "μF": Decimal("1"),
    "µF": Decimal("1"),
    "uF": Decimal("1"),
    "uf": Decimal("1"),
    "mF": Decimal("1e3"),
    "F": Decimal("1e6"),
}

# Canonical current scales (base: mA)
CURR_UNIT_TO_MA: Dict[str, Decimal] = {
    "nA": Decimal("1e-6"),
    "μA": Decimal("1e-3"),
    "µA": Decimal("1e-3"),
    "uA": Decimal("1e-3"),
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

_UNIT_ALIAS: Dict[str, str] = {
    "mohm": "mΩ",
    "mω": "mΩ",
    "mΩ": "mΩ",
    "ohm": "Ω",
    "ω": "Ω",
    "Ω": "Ω",
    "kohm": "kΩ",
    "kω": "kΩ",
    "kΩ": "kΩ",
    "Mohm": "MΩ",
    "Mω": "MΩ",
    "MΩ": "MΩ",
    "Gohm": "GΩ",
    "Gω": "GΩ",
    "GΩ": "GΩ",
    "µF": "μF",
    "uF": "μF",
    "µA": "μA",
    "uA": "μA",
    "µs": "μs",
    "us": "μs",
    "pct": "%",
    "percent": "%",
}


def canon_unit(unit: str) -> str:
    u = (unit or "").strip()
    if u in _UNIT_ALIAS:
        return _UNIT_ALIAS[u]
    u = u.replace("Ω", "Ω").replace("µ", "μ").replace("−", "-")
    return _UNIT_ALIAS.get(u, u)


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
    """Exact Decimal unit conversion across electrical scales."""
    v = to_decimal(value)
    fu = canon_unit(from_unit)
    tu = canon_unit(to_unit)
    if fu == tu:
        return v
    for table in (RES_UNIT_TO_OHM, CAP_UNIT_TO_UF, CURR_UNIT_TO_MA, VOLT_UNIT_TO_V):
        if fu in table and tu in table:
            return (v * table[fu]) / table[tu]
    raise ValueError(f"Incompatible units: {from_unit!r} -> {to_unit!r}")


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


def replay_branches(branches: Sequence[Dict[str, Any]], available_evidence_ids: set[str], exhaustive: bool = True) -> Tuple[str, List[Dict[str, Any]]]:
    """Deterministically verify and replay a list of structured branches against available evidence."""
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
        unit = canon_unit(str(b.get("unit") or ""))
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


def eval_min_ir_limit(fixed_mohm: Any, rc_product_mohm_uf: Any, cap_val: Any, cap_unit: str) -> Decimal:
    """Evaluate min(fixed_mohm, rc_product_mohm_uf / C_uF) in MΩ."""
    f_val = to_decimal(fixed_mohm)
    rc_val = to_decimal(rc_product_mohm_uf)
    c_uf = convert_unit(cap_val, cap_unit, "μF")
    if c_uf <= 0:
        raise ValueError("Capacitance must be positive")
    prod_lim = rc_val / c_uf
    return min(f_val, prod_lim)


@dataclass
class Quantity:
    value: Decimal
    unit: str
    raw: str


_QTY_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s,，;；:：=（(]))([+-]?\d+(?:\.\d+)?)\s*(mΩ|kΩ|MΩ|GΩ|Ω|mohm|kohm|Mohm|Gohm|ohm|pF|nF|μF|µF|uF|mF|nA|μA|µA|uA|mA|A|kV|mV|Vrms|Vdc|Vac|V|%|℃|°C)",
    re.IGNORECASE,
)


def extract_quantities(text: str) -> List[Quantity]:
    """Extract physical quantities while ignoring hyphen-delimited ratings inside part numbers (e.g. RY99-A-3W-0.8Ω-G)."""
    out: List[Quantity] = []
    # Strip hyphen-embedded part code tokens like `-0.8Ω-` or `-50V-` only when immediately adjacent to hyphens on both sides or preceded by alnum+hyphen
    cleaned = re.sub(r"(?<=[A-Za-z0-9])-\d+(?:\.\d+)?(?:mΩ|kΩ|MΩ|GΩ|Ω|pF|nF|μF|uF|V|W|A)(?=-[A-Za-z0-9]|\b)", " ", text or "")
    for m in _QTY_RE.finditer(cleaned):
        raw_u = m.group(2)
        # Preserve case sensitivity for mΩ vs MΩ, mF vs μF, mA vs A
        u = canon_unit(raw_u)
        if raw_u == "mΩ" or raw_u.lower() == "mohm":
            u = "mΩ"
        elif raw_u == "MΩ" or raw_u == "Mohm":
            u = "MΩ"
        elif raw_u == "kΩ" or raw_u.lower() == "kohm":
            u = "kΩ"
        elif raw_u == "GΩ" or raw_u.lower() == "gohm":
            u = "GΩ"
        elif raw_u in ("Ω", "ohm", "OHM", "ω", "Ω"):
            u = "Ω"
        elif raw_u in ("pF", "pf"):
            u = "pF"
        elif raw_u in ("nF", "nf"):
            u = "nF"
        elif raw_u in ("μF", "µF", "uF", "uf"):
            u = "μF"
        elif raw_u in ("℃", "°C", "°c"):
            u = "℃"
        out.append(Quantity(value=to_decimal(m.group(1)), unit=u, raw=m.group(0)))
    return out
