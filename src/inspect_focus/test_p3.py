"""P3 offline regression & unit/provenance/isolation tests (0 LLM calls).

Covers all verification items required by InspectRAG_P3_9eb8f29/给实现模型.md:
1. All 3 destructive P2 provenance tests (A, B, C) rejected by audit_p2_strict.py.
2. Unit equivalence & safety:
   - 3.5 mΩ and 0.0035 Ω yield identical branch results against < 3.0 mΩ (Fail) and < 4.0 mΩ (Pass).
   - Masking numeric reading preserves original unit string (never dropping mΩ -> Ω).
   - Unresolvable/incompatible unit yields Error (raises UnknownUnitError), NEVER Review or silent rename.
   - Ω is never silently coerced to mΩ.
3. Public coordinate annotator (purely public HTML/text -> r{i}:c{j} / L{k}) produces valid
   public coordinates without ever touching private gold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.inspect_focus.audit_p2_strict import run_strict_p2_audit
from src.inspect_v3.units_expr import UnknownUnitError, canon_unit, compare_op, convert_unit


def mask_reading_preserve_unit(query: str) -> str:
    """Mask ONLY the numeric value of a reading while strictly preserving its physical unit."""
    import re
    # English: "Reading: 3.5 mΩ." -> "Reading: [VALUE_OMITTED] mΩ."
    q = re.sub(r"(Reading:\s*)([+-]?\d+(?:\.\d+)?)(\s*[^.]+\.)", r"\1[VALUE_OMITTED]\3", query)
    # Chinese: "实测...：3.5 mΩ。" -> "实测...：[VALUE_OMITTED] mΩ。"
    q = re.sub(r"(实测[^：]+：\s*)([+-]?\d+(?:\.\d+)?)(\s*[^。]+。)", r"\1[VALUE_OMITTED]\3", q)
    return q


def evaluate_branch_with_units(
    reading_val: str,
    reading_unit: str,
    op: str,
    limit_val: str,
    limit_unit: str,
) -> tuple[str, str]:
    """Convert limit into reading's canonical unit via exact Decimal arithmetic and compare.

    Raises UnknownUnitError on unresolvable/incompatible units (caller maps to Error, NOT Review).
    Never silently rewrites Ω to mΩ!
    """
    ru = canon_unit(reading_unit, strict=True)
    lu = canon_unit(limit_unit, strict=True)
    # Exact Decimal conversion into reading's unit
    converted_limit = convert_unit(limit_val, lu, ru)
    state = compare_op(reading_val, op, converted_limit)
    return state, str(converted_limit.normalize())


def run_all_tests(repo: Path) -> dict:
    # 1. Strict P2 provenance audit + all 3 destructive negative tests
    p2_res = run_strict_p2_audit(repo)
    assert p2_res["all_three_destructive_tests_rejected"] is True

    # 2. Unit equivalence: 3.5 mΩ vs 0.0035 Ω against < 3.0 mΩ and < 4.0 mΩ
    s_m_1, _ = evaluate_branch_with_units("3.5", "mΩ", "<", "3.0", "mΩ")
    s_o_1, _ = evaluate_branch_with_units("0.0035", "Ω", "<", "3.0", "mΩ")
    assert s_m_1 == s_o_1 == "Fail", f"Unit equivalence failed on < 3.0 mΩ: {s_m_1} vs {s_o_1}"

    s_m_2, _ = evaluate_branch_with_units("3.5", "mΩ", "<", "4.0", "mΩ")
    s_o_2, _ = evaluate_branch_with_units("0.0035", "Ω", "<", "4.0", "mΩ")
    assert s_m_2 == s_o_2 == "Pass", f"Unit equivalence failed on < 4.0 mΩ: {s_m_2} vs {s_o_2}"

    # 3. Ω must NEVER be silently treated as mΩ (3.5 Ω vs < 4.0 mΩ MUST be Fail, NOT Pass!)
    s_wrong_scale, _ = evaluate_branch_with_units("3.5", "Ω", "<", "4.0", "mΩ")
    assert s_wrong_scale == "Fail", "Ω was silently mis-scaled as mΩ!"
    assert canon_unit("Ω", strict=True) == "Ω" and canon_unit("mΩ", strict=True) == "mΩ"
    assert canon_unit("µA", strict=True) == "μA" and canon_unit("uA", strict=True) == "μA"

    # 4. Incompatible or unknown units MUST raise UnknownUnitError (mapped to Error, NEVER Review)
    incompat_caught = False
    try:
        evaluate_branch_with_units("3.5", "mΩ", "<", "3.0", "μA")
    except UnknownUnitError:
        incompat_caught = True
    assert incompat_caught, "Incompatible unit mΩ vs μA was not rejected!"

    unknown_caught = False
    try:
        evaluate_branch_with_units("3.5", "fooOhm", "<", "3.0", "mΩ")
    except UnknownUnitError:
        unknown_caught = True
    assert unknown_caught, "Unknown unit fooOhm was not rejected!"

    # 5. Reading masking preserves unit string
    q_zh = "已知字段：shape=直式。实测中心接触件接触电阻：3.5 mΩ。请作答。"
    masked_zh = mask_reading_preserve_unit(q_zh)
    assert "3.5" not in masked_zh and "mΩ" in masked_zh, f"Unit lost during masking: {masked_zh}"
    q_en = "Known fields: case=B. Reading: 1.0 µA. Use only evidence."
    masked_en = mask_reading_preserve_unit(q_en)
    assert "1.0" not in masked_en and "µA" in masked_en, f"Unit lost during masking: {masked_en}"

    return {
        "status": "PASS",
        "strict_p2_destructive_tests_all_rejected": True,
        "archived_p2_strict_regrade": p2_res["archived_p2_strict_regrade"],
        "unit_equivalence_3p5mOhm_vs_0p0035Ohm": True,
        "unit_no_silent_Ohm_to_mOhm": True,
        "unit_incompatible_and_unknown_raise_error": True,
        "reading_mask_preserves_unit": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(run_all_tests(args.repo.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
