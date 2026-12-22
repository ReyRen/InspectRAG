"""P3 (E3 / C2): Fair 2-arm raw-text comparison on the 21 prepared P3 inputs.

Strictly adheres to InspectRAG_P3_9eb8f29/给实现模型.md and 实验与评分.md:
- Reads ONLY the public prepared inputs file (`public/inputs.jsonl`, 21 items).
  NEVER imports or reads prepare.py, score.py, check.py, audit_p2.py, or any private gold.
- Processes all 21 items independently (zero cross-item state/history).
- Both arms (`same_llm_multibranch` and `full`) receive:
  * Identical answer-free coordinate-indexed view of public evidence (`r{i}:c{j}` / `L{k}`);
  * Identical backbone (`Qwen3.8-27B`), `temperature=0.0`, 2 calls × 1536 max_tokens = 3072 budget;
  * Identical deterministic unit & Decimal arithmetic executor (`units_expr.py`);
  * Identical neutral instructions for minimum necessary `refs` vs `auxiliary_refs`.
- Saves full raw traces (`raw/<arm>.jsonl`), canonical `world_proofs.jsonl` (42 lines),
  and runs offline isolation replay (`logic/isolation_replay.json`) WITHOUT extra LLM calls.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import re
import sys
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.common.llm_clients import extract_json_from_text
from src.inspect_v3.llm_v3 import V3ModelClient
from src.inspect_v3.units_expr import UnknownUnitError, canon_unit, compare_op, convert_unit, fmt_decimal


# ---------------------------------------------------------------------------
# Purely Public Helpers (zero gold / doc-ID / family hardcoding)
# ---------------------------------------------------------------------------
def canonical_jhash(obj: Any) -> str:
    """Exact SHA-256 of canonical JSON matching public item digest specification."""
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class PublicTableParser(HTMLParser):
    """Parse public HTML table keeping 0-based tr and td/th indices (no rowspan/colspan expansion)."""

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


def annotate_public_evidence(ev_list: list[dict[str, Any]]) -> tuple[str, set[str]]:
    """Build answer-free coordinate-indexed view of public evidence (identical for both arms).

    Conventions (per 实验与评分.md §4):
    - HTML tables: `ev_id:r{i}:c{j}` with 0-based tr and 0-based td/th (no rowspan/colspan expansion).
    - Multi-line text blocks (excluding single display-math `$$...$$` formula blocks):
      `ev_id:L{k}` with 1-based splitlines() index.
    - Single-line text blocks and display-math blocks: `ev_id`.
    """
    rendered_blocks: list[str] = []
    valid_coords: set[str] = set()

    for e in ev_list:
        eid = str(e["id"])
        txt = str(e["text"])
        hdr = f"=== [{eid} | doc={e['doc_id']} | page={e['page']} | block_idx={e['block_idx']}] ==="
        valid_coords.add(eid)

        if "<table" in txt.lower():
            p = PublicTableParser()
            p.feed(txt)
            row_lines = [hdr + " (HTML TABLE; cell coord = ev_id:r<row>:c<col>)"]
            for r_idx, row in enumerate(p.rows):
                cells = []
                for c_idx, cell in enumerate(row):
                    coord = f"{eid}:r{r_idx}:c{c_idx}"
                    valid_coords.add(coord)
                    cells.append(f"[{coord}] {cell}")
                row_lines.append(f"  r{r_idx}: " + " | ".join(cells))
            rendered_blocks.append("\n".join(row_lines))
        else:
            stripped = txt.strip()
            lines = txt.splitlines()
            is_display_math = stripped.startswith("$$") and stripped.endswith("$$")
            if len(lines) > 1 and not is_display_math:
                l_out = [hdr + " (MULTILINE TEXT; line coord = ev_id:L<1-based line>)"]
                for k, ln in enumerate(lines, start=1):
                    coord = f"{eid}:L{k}"
                    valid_coords.add(coord)
                    l_out.append(f"  [{coord}] {ln}")
                rendered_blocks.append("\n".join(l_out))
            else:
                rendered_blocks.append(f"{hdr}\n  [{eid}] {stripped}")

    return "\n\n".join(rendered_blocks), valid_coords


def mask_reading_value_preserve_unit(query: str) -> str:
    """Mask ONLY the numeric value of a reading while keeping its physical unit verbatim."""
    q = re.sub(r"(Reading:\s*)([+-]?\d+(?:\.\d+)?)(\s*[^.]+\.)", r"\1[VALUE_OMITTED]\3", query)
    q = re.sub(r"(实测[^：]+：\s*)([+-]?\d+(?:\.\d+)?)(\s*[^。]+。)", r"\1[VALUE_OMITTED]\3", q)
    return q


def parse_record_reading(query: str) -> tuple[str, str]:
    """Extract (numeric_value_str, canonical_unit_str) strictly from public query."""
    m_en = re.search(r"Reading:\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-zΩΩμµ°%·/]+)\.", query)
    if m_en:
        val, raw_u = m_en.group(1), m_en.group(2)
        return val, canon_unit(raw_u, strict=True)
    m_zh = re.search(r"实测[^：]+：\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-zΩΩμµ°%·/]+)。", query)
    if m_zh:
        val, raw_u = m_zh.group(1), m_zh.group(2)
        return val, canon_unit(raw_u, strict=True)
    raise ValueError(f"Could not parse reading & unit from public query: {query[:160]}")


def parse_public_known_fields(query: str) -> dict[str, str]:
    """Copy explicitly declared known fields directly from public query."""
    m_en = re.search(r"Known fields:\s*([^.]+)\.", query)
    if m_en:
        body = m_en.group(1).strip()
        if body.lower() == "none":
            return {}
        return {k.strip(): v.strip() for k, v in (x.split("=", 1) for x in body.split(",") if "=" in x)}
    m_zh = re.search(r"已知字段：([^。]+)。", query)
    if m_zh:
        body = m_zh.group(1).strip()
        if body == "无":
            return {}
        return {k.strip(): v.strip() for k, v in (x.split("=", 1) for x in body.split("、") if "=" in x)}
    return {}


# ---------------------------------------------------------------------------
# Pure-AST Safe Decimal Formula Evaluator (shared by both arms)
# ---------------------------------------------------------------------------
def eval_decimal_expr(expr: str) -> Decimal:
    """Safely evaluate a pure arithmetic expression (+, -, *, /, max, min) in exact Decimal."""
    cleaned = str(expr).strip().replace("×", "*").replace("÷", "/")
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
            d = Decimal(str(node.value))
            if not d.is_finite():
                raise ValueError("Non-finite constant")
            return d
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = _eval(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp):
            l = _eval(node.left)
            r = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                if r == 0:
                    raise ZeroDivisionError("division by zero")
                return l / r
            raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id.lower()
            args = [_eval(a) for a in node.args]
            if fn == "max" and args:
                return max(args)
            if fn == "min" and args:
                return min(args)
            if fn == "abs" and len(args) == 1:
                return abs(args[0])
            raise ValueError(f"Unsupported function: {fn}")
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    return _eval(tree)


def _clean_facts(facts: Any) -> dict[str, str]:
    if not isinstance(facts, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in facts.items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs:
            out[ks] = vs
    return out


def _clean_refs(refs: Any, valid_coords: set[str]) -> tuple[list[str], list[str]]:
    """Keep unique string refs that exist in the public coordinate index; record any invalid refs separately."""
    if not isinstance(refs, list):
        return [], []
    kept: list[str] = []
    invalid: list[str] = []
    seen: set[str] = set()
    for r in refs:
        s = str(r).strip().strip("[]")
        if not s or s in seen:
            continue
        seen.add(s)
        if s in valid_coords:
            kept.append(s)
        else:
            invalid.append(s)
    return kept, invalid


def execute_branches_shared(
    raw_branches: list[dict[str, Any]],
    record_val: str,
    record_unit: str,
    valid_coords: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Shared deterministic unit conversion & exact Decimal comparison for BOTH arms.

    Returns: (canonical_branches, trace_logs, error_reason_if_any)
    """
    canonical: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []

    if not isinstance(raw_branches, list):
        return [], [], "branches_not_list"

    for idx, b in enumerate(raw_branches):
        if not isinstance(b, dict):
            return [], [], f"branch_{idx}_not_dict"
        facts = _clean_facts(b.get("facts"))
        if not facts:
            return [], [], f"branch_{idx}_empty_facts"
        refs, invalid_refs = _clean_refs(b.get("refs"), valid_coords)
        if invalid_refs:
            # Keep invalid refs verbatim so scorer rejects hallucinated coordinates instead of silently dropping!
            refs = refs + invalid_refs

        state_raw = str(b.get("state") or "").strip()
        is_gap = (state_raw.lower() == "gap") or (b.get("missing") is True)
        if is_gap:
            canonical.append({
                "facts": facts,
                "refs": refs,
                "state": "gap",
            })
            traces.append({"facts": facts, "refs": refs, "state": "gap", "invalid_refs": invalid_refs})
            continue

        op = str(b.get("op") or "").strip()
        if op not in ("<", "<=", ">", ">=", "="):
            return [], [], f"branch_{idx}_invalid_op:{op!r}"

        # Resolve limit numerically (exact Decimal from numeric `limit` or `formula_expr`)
        lim_raw = b.get("limit")
        fexpr = b.get("formula_expr")
        lim_unit_raw = str(b.get("limit_unit") or b.get("unit") or "").strip()
        if not lim_unit_raw:
            return [], [], f"branch_{idx}_missing_limit_unit"

        try:
            if fexpr and str(fexpr).strip():
                lim_dec = eval_decimal_expr(str(fexpr))
            elif lim_raw is not None and str(lim_raw).strip() != "":
                lim_dec = eval_decimal_expr(str(lim_raw))
            else:
                return [], [], f"branch_{idx}_missing_limit"
        except Exception as exc:
            return [], [], f"branch_{idx}_limit_eval_error:{exc}"

        try:
            lim_unit_canon = canon_unit(lim_unit_raw, strict=True)
            converted_lim = convert_unit(lim_dec, lim_unit_canon, record_unit)
            state = compare_op(record_val, op, converted_lim)
        except UnknownUnitError as exc:
            return [], [], f"unit_error:{exc}"
        except Exception as exc:
            return [], [], f"compare_error:{exc}"

        lim_str = fmt_decimal(converted_lim)
        canonical.append({
            "facts": facts,
            "refs": refs,
            "state": state,
            "op": op,
            "limit": lim_str,
        })
        traces.append({
            "facts": facts,
            "refs": refs,
            "invalid_refs": invalid_refs,
            "raw_limit": str(lim_raw),
            "formula_expr": str(fexpr or ""),
            "raw_limit_unit": lim_unit_raw,
            "canonical_limit_unit": lim_unit_canon,
            "converted_limit": lim_str,
            "record_value": record_val,
            "record_unit": record_unit,
            "op": op,
            "computed_state": state,
        })

    return canonical, traces, ""


def _safe_parse_json(text: str) -> tuple[dict[str, Any] | None, str]:
    try:
        obj = extract_json_from_text(text)
        if isinstance(obj, dict):
            return obj, ""
        return None, f"expected dict, got {type(obj).__name__}"
    except Exception as exc:
        return None, str(exc)[:200]


# ---------------------------------------------------------------------------
# Shared Neutral Formatting Rules for `refs` vs `auxiliary_refs` (IDENTICAL for both arms!)
# ---------------------------------------------------------------------------
SHARED_REF_RULES = """Rules for exact coordinate `refs` (use ONLY coordinates shown in `[...]` in the excerpts):
- Put ONLY the MINIMUM NECESSARY evidence coordinates in `refs` (put document numbers, section titles, general ratings tables, or variable-definition blocks in `auxiliary_refs` instead):
  1. For a table cell limit: cite the exact target cell coordinate `ev_id:rI:cJ`. If a separate text block explicitly states the governing comparison operator for that table (e.g. "less than Table X"), ALSO include that single governing clause coordinate; otherwise cite ONLY the cell coordinate.
  2. For a multi-line clause that cross-references a formula block: cite the exact condition requirement line `ev_id:Lk` (the line containing the requirement/multiplier, NOT the temperature header line above it) PLUS the actual formula block `ev_id` (NOT the section heading or symbol-definition blocks).
  3. For a `gap` branch (when the governing table cell or clause line is `[unavailable]` or missing): cite ONLY the coordinate `ev_id:rI:cJ` or `ev_id:Lk` of the `[unavailable]` cell/line itself, set `state="gap"`, and set `op=null`, `limit=null`, `limit_unit=null`, `formula_expr=null`.
- Exact `facts`: use the exact field names and value strings from the inspection record (copy known fields verbatim; use the exact allowed option strings for unknown fields).
- Exact `limit_unit`: preserve the exact unit from the specification (e.g. `mΩ`, `μA`, `Ω` — NEVER change `Ω` to `mΩ` or drop a prefix).
- If a threshold comes from a formula, provide the numeric arithmetic expression using numbers only in `formula_expr` (e.g. `max(0.01*0.10*35,0.5)*10`) AND its evaluated numeric string in `limit`."""


# ---------------------------------------------------------------------------
# Arm 1: same_llm_multibranch (2 calls × 1536 tokens; model makes final decision)
# ---------------------------------------------------------------------------
SYS_MB_CALL1 = f"""You are an electronic component compliance analyst (Multi-Branch Extraction, Round 1).
Given an inspection record and coordinate-indexed specification excerpts, identify ALL operating condition combinations still compatible with the lot register and known fields, and bind each compatible condition to its applicable rule or evidence gap.
Check coverage carefully across ALL compatible conditions (including any condition whose rule is missing or marked `[unavailable]`). Ignore conditions explicitly excluded by the record or known fields.
{SHARED_REF_RULES}
Output ONLY compact valid JSON (no markdown fences):
{{
  "branches": [
    {{
      "facts": {{"<field>": "<value>"}},
      "refs": ["<coord>"],
      "auxiliary_refs": ["<optional header/note coord>"],
      "state": "known | gap",
      "op": "< | <= | > | >= | null",
      "limit": "<numeric string or null>",
      "formula_expr": "<pure numeric expression or null>",
      "limit_unit": "<exact unit from spec or null>"
    }}
  ],
  "notes": "<brief coverage note>"
}}"""


SYS_MB_CALL2 = f"""You are an electronic component compliance analyst (Multi-Branch Verification & Final Decision, Round 2).
You are given the inspection record, the coordinate-indexed specification excerpts, your Round-1 branches, and the deterministic unit-converted arithmetic comparison results for each non-gap branch.
Task:
1. Verify coverage across ALL operating conditions still compatible with the inspection record and lot register:
   - Did you omit any compatible condition (especially one whose rule is `[unavailable]` or missing)?
   - Did you accidentally include any condition excluded by the record or known fields, or treat an irrelevant `[unavailable]` cell/clause (for an excluded condition or non-target parameter) as a gap?
   - Are `refs` strictly the minimum necessary coordinates (moving headers/titles/symbol definitions to `auxiliary_refs`)?
   - Are `op`, `limit`, `formula_expr`, and `limit_unit` exact?
2. Decide the final `action` for this single-item compliance check:
   - `Pass`: all compatible conditions are verified with evidence and evaluate to Pass.
   - `Fail`: all compatible conditions are verified with evidence and evaluate to Fail.
   - `Ask`: all compatible conditions are verified with evidence, and at least one is Pass while another is Fail (conflict resolvable by asking the missing record field).
   - `Review` (with `reason="missing_rule"`): at least one still-compatible condition lacks its governing normative criterion (`state="gap"`), so visible agreement cannot certify the verdict.
{SHARED_REF_RULES}
Output ONLY compact valid JSON (no markdown fences):
{{
  "action": "Pass | Fail | Ask | Review",
  "reason": "<missing_rule if Review, else conflict | agreement>",
  "branches": [
    {{
      "facts": {{"<field>": "<value>"}},
      "refs": ["<coord>"],
      "auxiliary_refs": ["<optional>"],
      "state": "Pass | Fail | gap",
      "op": "< | <= | > | >= | null",
      "limit": "<numeric string or null>",
      "formula_expr": "<pure numeric expression or null>",
      "limit_unit": "<exact unit from spec or null>"
    }}
  ]
}}"""


# ---------------------------------------------------------------------------
# Arm 2: full (2 calls × 1536 tokens; independent scope W(x) + formal coverage-aware decide)
# ---------------------------------------------------------------------------
SYS_FULL_CALL1 = f"""You are Stage 1 of a coverage-aware specification verification pipeline (Independent Scope Enumeration & Per-World Grounding).
You are given:
(A) The inspection record with the numeric reading value omitted (preserving its unit) so you determine the feasible operating-condition set W(x) strictly from the record & lot register alone, independent of which specification cells are visible or `[unavailable]`.
(B) Coordinate-indexed specification excerpts.

Task:
1. First build `independent_scope` strictly from the inspection record & lot register (ignoring whether rules are visible or `[unavailable]`):
   - `known_fields`: fixed field-value pairs from the record.
   - `excluded_scope`: conditions, programs, temperatures, or parameters explicitly excluded by the record.
   - `feasible_worlds`: the complete closed list of compatible condition dicts W(x). Never include excluded conditions; never drop a compatible condition just because its rule is `[unavailable]`.
2. Next build `branches` with an EXACT 1-to-1 entry for every world in `feasible_worlds`:
   - If the governing cell/clause for that world is present, bind its exact minimum necessary `refs`, `op`, `limit`/`formula_expr`, `limit_unit`, and `state="known"`.
   - If the governing cell/clause for that world is `[unavailable]` or missing in the excerpts, keep that world in `branches` with `state="gap"`, citing ONLY the `[unavailable]` cell/line coordinate in `refs` and setting `op=null, limit=null, limit_unit=null, formula_expr=null`.
   - If an `[unavailable]` cell/clause belongs to a condition NOT in `feasible_worlds` (or to a non-target parameter), ignore it completely.
{SHARED_REF_RULES}
Output ONLY compact valid JSON (no markdown fences):
{{
  "independent_scope": {{
    "known_fields": {{"<field>": "<value>"}},
    "excluded_scope": ["<string>"],
    "feasible_worlds": [{{"<field>": "<value>"}}]
  }},
  "branches": [
    {{
      "facts": {{"<field>": "<value>"}},
      "refs": ["<coord>"],
      "auxiliary_refs": ["<optional>"],
      "state": "known | gap",
      "op": "< | <= | > | >= | null",
      "limit": "<numeric string or null>",
      "formula_expr": "<pure numeric expression or null>",
      "limit_unit": "<exact unit from spec or null>"
    }}
  ]
}}"""


SYS_FULL_CALL2 = f"""You are Stage 2 of a coverage-aware specification verification pipeline (Coverage & Provenance Audit).
You are given the full inspection record, the coordinate-indexed specification excerpts, Stage 1's `independent_scope` (W(x)), Stage 1's `branches`, and the deterministic arithmetic comparison results for all non-gap branches.
Task: Audit and finalize `independent_scope.feasible_worlds` and `branches` BEFORE the formal coverage-aware decision rule runs:
1. Verify `independent_scope.feasible_worlds` matches ALL and ONLY the operating conditions permitted by the inspection record and known fields (never prune a feasible world because its rule is `[unavailable]`, and never add an excluded/known-ruled-out world).
2. Verify `branches` covers `feasible_worlds` 1-to-1:
   - Every non-gap branch has exact minimum necessary `refs` (no extraneous headers/titles/symbol defs — move those to `auxiliary_refs`), exact `op`, `limit`/`formula_expr`, and exact `limit_unit`.
   - Every world whose governing rule is `[unavailable]` or missing has `state="gap"`, `refs` pointing ONLY to that `[unavailable]` cell/line coordinate, and `op=null, limit=null, limit_unit=null, formula_expr=null`.
   - Any `[unavailable]` cell/line belonging to an excluded condition or non-target parameter MUST NOT create a gap.
3. Do NOT decide Pass/Fail/Ask/Review yourself — return the audited `independent_scope` and `branches` for the deterministic coverage-aware decision rule.
{SHARED_REF_RULES}
Output ONLY compact valid JSON (no markdown fences):
{{
  "independent_scope": {{
    "known_fields": {{"<field>": "<value>"}},
    "excluded_scope": ["<string>"],
    "feasible_worlds": [{{"<field>": "<value>"}}]
  }},
  "branches": [
    {{
      "facts": {{"<field>": "<value>"}},
      "refs": ["<coord>"],
      "auxiliary_refs": ["<optional>"],
      "state": "known | gap",
      "op": "< | <= | > | >= | null",
      "limit": "<numeric string or null>",
      "formula_expr": "<pure numeric expression or null>",
      "limit_unit": "<exact unit from spec or null>"
    }}
  ]
}}"""


def formal_decide_from_scope(
    scope_worlds: list[dict[str, str]],
    canonical_branches: list[dict[str, Any]],
) -> tuple[str, str, list[dict[str, Any]]]:
    """Deterministic coverage-aware decision rule (per 研究判断.md §4 & 给实现模型.md §3).

    Checks 1-to-1 coverage of independent_scope.feasible_worlds against verified branches:
    - Any feasible world missing from branches is preserved as an explicit gap (refs=[], state='gap').
    - Any gap in feasible worlds -> Review (missing_rule).
    - All feasible worlds verified and unanimous -> Pass / Fail.
    - Verified conflict -> Ask.
    """
    by_key: dict[tuple[tuple[str, str], ...], dict[str, Any]] = {}
    for b in canonical_branches:
        k = tuple(sorted(b["facts"].items()))
        if k in by_key:
            return "Error", "duplicate_branch_condition", canonical_branches
        by_key[k] = b

    scope_keys = [tuple(sorted(w.items())) for w in scope_worlds if w]
    if not scope_keys:
        return "Error", "empty_independent_scope", canonical_branches

    # Ensure every world in W(x) is accounted for
    ordered_branches: list[dict[str, Any]] = []
    seen_s: set[tuple[tuple[str, str], ...]] = set()
    for w, k in zip(scope_worlds, scope_keys):
        if k in seen_s:
            continue
        seen_s.add(k)
        if k in by_key:
            ordered_branches.append(by_key[k])
        else:
            ordered_branches.append({"facts": dict(w), "refs": [], "state": "gap"})

    # Preserve any extra branches emitted outside W(x) transparently (never silently hide errors)
    for k, b in by_key.items():
        if k not in seen_s:
            ordered_branches.append(b)

    states = {b["state"] for b in ordered_branches}
    if "gap" in states:
        return "Review", "missing_rule", ordered_branches
    if states == {"Pass"}:
        return "Pass", "agreement", ordered_branches
    if states == {"Fail"}:
        return "Fail", "agreement", ordered_branches
    if states == {"Pass", "Fail"}:
        return "Ask", "conflict", ordered_branches
    return "Error", f"unexpected_states:{sorted(states)}", ordered_branches


# ---------------------------------------------------------------------------
# Per-Item Arm Runners (100% independent per item, identical 2-call budget)
# ---------------------------------------------------------------------------
async def run_arm_multibranch(
    client: V3ModelClient,
    item: dict[str, Any],
    max_tokens_per_call: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    input_sha = canonical_jhash(item)
    annotated_ev, valid_coords = annotate_public_evidence(item["evidence"])
    try:
        rec_val, rec_unit = parse_record_reading(item["query"])
    except Exception as exc:
        proof = {"method": "same_llm_multibranch", "id": item["id"], "input_sha256": input_sha, "action": "Error", "reason": f"reading_parse_error:{exc}", "branches": []}
        return proof, {"method": "same_llm_multibranch", "id": item["id"], "input_sha256": input_sha, "error": str(exc), "calls": []}

    # Call 1: Multi-branch extraction
    u1 = f"Inspection Record:\n{item['query']}\n\nCoordinate-Indexed Specification Excerpts:\n{annotated_ev}\n\nReturn ONLY compact JSON."
    res1 = await client.chat(
        [{"role": "system", "content": SYS_MB_CALL1}, {"role": "user", "content": u1}],
        max_tokens=max_tokens_per_call,
        temperature=0.0,
    )
    p1, p1_err = _safe_parse_json(res1["content"]) if res1["status"] == "ok" else (None, res1["error"])
    call1_branches, call1_traces, c1_arith_err = (
        execute_branches_shared(p1.get("branches", []), rec_val, rec_unit, valid_coords)
        if isinstance(p1, dict)
        else ([], [], p1_err or "call1_parse_error")
    )

    # Call 2: Review coverage & make final decision (seeing shared arithmetic results!)
    arith_payload = {
        "record_value": rec_val,
        "record_unit": rec_unit,
        "round1_arithmetic_results": call1_traces if not c1_arith_err else {"error": c1_arith_err, "raw_round1": p1},
    }
    u2 = (
        f"Inspection Record:\n{item['query']}\n\n"
        f"Coordinate-Indexed Specification Excerpts:\n{annotated_ev}\n\n"
        f"Round-1 Branches & Shared Deterministic Arithmetic Results:\n{json.dumps(arith_payload, ensure_ascii=False)}\n\n"
        "Verify coverage, refine branches/refs if needed, and output the final JSON decision."
    )
    res2 = await client.chat(
        [{"role": "system", "content": SYS_MB_CALL2}, {"role": "user", "content": u2}],
        max_tokens=max_tokens_per_call,
        temperature=0.0,
    )
    p2, p2_err = _safe_parse_json(res2["content"]) if res2["status"] == "ok" else (None, res2["error"])

    raw_log = {
        "method": "same_llm_multibranch",
        "id": item["id"],
        "input_sha256": input_sha,
        "cache_key": canonical_jhash({"method": "same_llm_multibranch", "max_tokens": max_tokens_per_call, "item": item}),
        "record_value": rec_val,
        "record_unit": rec_unit,
        "call1_arithmetic_traces": call1_traces,
        "call1_arithmetic_error": c1_arith_err,
        "calls": [
            {"round": 1, "status": res1["status"], "finish_reason": res1["finish_reason"], "truncated": res1["truncated"], "input_tokens": res1["input_tokens"], "output_tokens": res1["output_tokens"], "elapsed_ms": round(res1["elapsed_ms"], 1), "content": res1["content"], "error": res1["error"] or p1_err},
            {"round": 2, "status": res2["status"], "finish_reason": res2["finish_reason"], "truncated": res2["truncated"], "input_tokens": res2["input_tokens"], "output_tokens": res2["output_tokens"], "elapsed_ms": round(res2["elapsed_ms"], 1), "content": res2["content"], "error": res2["error"] or p2_err},
        ],
    }

    if not isinstance(p2, dict) or not isinstance(p2.get("branches"), list):
        proof = {
            "method": "same_llm_multibranch",
            "id": item["id"],
            "input_sha256": input_sha,
            "action": "Error",
            "reason": f"call2_parse_error:{p2_err or res2['finish_reason']}",
            "branches": [],
        }
        raw_log["final_proof"] = proof
        return proof, raw_log

    final_branches, call2_traces, c2_arith_err = execute_branches_shared(
        p2["branches"], rec_val, rec_unit, valid_coords
    )
    raw_log["call2_arithmetic_traces"] = call2_traces
    raw_log["call2_arithmetic_error"] = c2_arith_err
    raw_log["call2_auxiliary_refs"] = [b.get("auxiliary_refs", []) for b in p2["branches"] if isinstance(b, dict)]
    raw_log["model_chosen_action"] = p2.get("action")
    raw_log["model_chosen_reason"] = p2.get("reason")

    if c2_arith_err:
        proof = {
            "method": "same_llm_multibranch",
            "id": item["id"],
            "input_sha256": input_sha,
            "action": "Error",
            "reason": c2_arith_err,
            "branches": [],
        }
    else:
        act = str(p2.get("action") or "Error").strip()
        if act not in ("Pass", "Fail", "Ask", "Review"):
            act = "Error"
        proof = {
            "method": "same_llm_multibranch",
            "id": item["id"],
            "input_sha256": input_sha,
            "action": act,
            "value": rec_val,
            "unit": rec_unit,
            "branches": final_branches,
        }
        if act == "Review":
            proof["reason"] = str(p2.get("reason") or "missing_rule").strip()
        elif act == "Error":
            proof["reason"] = f"invalid_model_action:{p2.get('action')!r}"

    raw_log["final_proof"] = proof
    return proof, raw_log


async def run_arm_full(
    client: V3ModelClient,
    item: dict[str, Any],
    max_tokens_per_call: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    input_sha = canonical_jhash(item)
    annotated_ev, valid_coords = annotate_public_evidence(item["evidence"])
    try:
        rec_val, rec_unit = parse_record_reading(item["query"])
    except Exception as exc:
        proof = {"method": "full", "id": item["id"], "input_sha256": input_sha, "action": "Error", "reason": f"reading_parse_error:{exc}", "branches": []}
        return proof, {"method": "full", "id": item["id"], "input_sha256": input_sha, "error": str(exc), "calls": []}

    # Call 1: Independent scope enumeration (reading numeric value masked, unit preserved!) + per-world binding
    q_masked = mask_reading_value_preserve_unit(item["query"])
    u1 = (
        f"Inspection Record (reading numeric value omitted; unit preserved):\n{q_masked}\n\n"
        f"Coordinate-Indexed Specification Excerpts:\n{annotated_ev}\n\n"
        "Return ONLY compact JSON."
    )
    res1 = await client.chat(
        [{"role": "system", "content": SYS_FULL_CALL1}, {"role": "user", "content": u1}],
        max_tokens=max_tokens_per_call,
        temperature=0.0,
    )
    p1, p1_err = _safe_parse_json(res1["content"]) if res1["status"] == "ok" else (None, res1["error"])
    call1_branches, call1_traces, c1_arith_err = (
        execute_branches_shared(p1.get("branches", []), rec_val, rec_unit, valid_coords)
        if isinstance(p1, dict)
        else ([], [], p1_err or "call1_parse_error")
    )

    # Call 2: Audit independent scope W(x) & provenance before formal decide()
    audit_payload = {
        "record_value": rec_val,
        "record_unit": rec_unit,
        "stage1_independent_scope": p1.get("independent_scope") if isinstance(p1, dict) else None,
        "stage1_arithmetic_results": call1_traces if not c1_arith_err else {"error": c1_arith_err, "raw_stage1": p1},
    }
    u2 = (
        f"Inspection Record:\n{item['query']}\n\n"
        f"Coordinate-Indexed Specification Excerpts:\n{annotated_ev}\n\n"
        f"Stage-1 Independent Scope & Shared Deterministic Arithmetic Results:\n{json.dumps(audit_payload, ensure_ascii=False)}\n\n"
        "Audit scope coverage and provenance refs, and return ONLY compact JSON."
    )
    res2 = await client.chat(
        [{"role": "system", "content": SYS_FULL_CALL2}, {"role": "user", "content": u2}],
        max_tokens=max_tokens_per_call,
        temperature=0.0,
    )
    p2, p2_err = _safe_parse_json(res2["content"]) if res2["status"] == "ok" else (None, res2["error"])

    raw_log = {
        "method": "full",
        "id": item["id"],
        "input_sha256": input_sha,
        "cache_key": canonical_jhash({"method": "full", "max_tokens": max_tokens_per_call, "item": item}),
        "record_value": rec_val,
        "record_unit": rec_unit,
        "stage1_masked_query": q_masked,
        "call1_arithmetic_traces": call1_traces,
        "call1_arithmetic_error": c1_arith_err,
        "calls": [
            {"round": 1, "status": res1["status"], "finish_reason": res1["finish_reason"], "truncated": res1["truncated"], "input_tokens": res1["input_tokens"], "output_tokens": res1["output_tokens"], "elapsed_ms": round(res1["elapsed_ms"], 1), "content": res1["content"], "error": res1["error"] or p1_err},
            {"round": 2, "status": res2["status"], "finish_reason": res2["finish_reason"], "truncated": res2["truncated"], "input_tokens": res2["input_tokens"], "output_tokens": res2["output_tokens"], "elapsed_ms": round(res2["elapsed_ms"], 1), "content": res2["content"], "error": res2["error"] or p2_err},
        ],
    }

    if not isinstance(p2, dict) or not isinstance(p2.get("branches"), list):
        proof = {
            "method": "full",
            "id": item["id"],
            "input_sha256": input_sha,
            "action": "Error",
            "reason": f"call2_parse_error:{p2_err or res2['finish_reason']}",
            "branches": [],
        }
        raw_log["final_proof"] = proof
        return proof, raw_log

    indep_scope = p2.get("independent_scope") if isinstance(p2.get("independent_scope"), dict) else {}
    scope_worlds = [_clean_facts(w) for w in (indep_scope.get("feasible_worlds") or []) if _clean_facts(w)]
    raw_log["audited_independent_scope"] = indep_scope

    final_branches, call2_traces, c2_arith_err = execute_branches_shared(
        p2["branches"], rec_val, rec_unit, valid_coords
    )
    raw_log["call2_arithmetic_traces"] = call2_traces
    raw_log["call2_arithmetic_error"] = c2_arith_err
    raw_log["call2_auxiliary_refs"] = [b.get("auxiliary_refs", []) for b in p2["branches"] if isinstance(b, dict)]

    if c2_arith_err:
        proof = {
            "method": "full",
            "id": item["id"],
            "input_sha256": input_sha,
            "action": "Error",
            "reason": c2_arith_err,
            "branches": [],
        }
    else:
        act, reason, decided_branches = formal_decide_from_scope(scope_worlds, final_branches)
        proof = {
            "method": "full",
            "id": item["id"],
            "input_sha256": input_sha,
            "action": act,
            "value": rec_val,
            "unit": rec_unit,
            "branches": decided_branches,
        }
        if act in ("Review", "Error"):
            proof["reason"] = reason

    raw_log["final_proof"] = proof
    return proof, raw_log


# ---------------------------------------------------------------------------
# Offline Isolation Replay (reads UNPROCESSED Round-2 call2_arithmetic_traces!)
# ---------------------------------------------------------------------------
def _aggregate_states(states: list[str], ignore_gap: bool = False) -> str:
    s = set(states)
    if ignore_gap:
        s.discard("gap")
    if not s or "gap" in s:
        return "Review"
    if s == {"Pass", "Fail"}:
        return "Ask"
    if s == {"Pass"}:
        return "Pass"
    if s == {"Fail"}:
        return "Fail"
    return "Error"


def run_isolation_replay(raw_dir: Path, prepared_dir: Path, out_path: Path) -> dict[str, Any]:
    """Replay visible-only, returned-with-raw-gaps, and saved-scope checks directly from
    unprocessed Round-2 `call2_arithmetic_traces` (NEVER from post-merged `final_proof.branches`).
    Zero LLM calls, zero gold back-filling.
    """
    refs = {
        r["id"]: r
        for r in (
            json.loads(l)
            for l in (prepared_dir / "private" / "reference.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }

    replay: dict[str, Any] = {
        "status": "OFFLINE_ISOLATION_REPLAY_FROM_CALL2_TRACES",
        "model_calls": 0,
        "arms": {},
    }
    for arm in ("same_llm_multibranch", "full"):
        logs = [
            json.loads(l)
            for l in (raw_dir / f"{arm}.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        per_item = []
        counts_21 = {"visible": 0, "returned": 0, "scope": 0, "actual": 0}
        counts_12 = {"visible": 0, "returned": 0, "scope": 0, "actual": 0}
        d_vis_pass = 0
        d_act_pass = 0
        trace_errors = 0
        indep_scope_available = 0
        returned_to_actual_changes: list[str] = []

        for idx, lg in enumerate(logs, start=1):
            cid = lg["id"]
            g = refs[cid]
            fp = lg.get("final_proof") or {}
            traces = lg.get("call2_arithmetic_traces")
            trace_err = lg.get("call2_arithmetic_error")

            if trace_err or not isinstance(traces, list) or not traces:
                trace_errors += 1
                vis_act = ret_act = "Error"
                indep_act = "Error" if arm == "full" else "UNATTRIBUTABLE_NO_INDEPENDENT_SCOPE_SAVED"
                added_gaps = 0
            else:
                raw_states = [
                    "gap" if t.get("state") == "gap" else str(t.get("computed_state") or "Error")
                    for t in traces
                ]
                vis_act = _aggregate_states(raw_states, ignore_gap=True)
                ret_act = _aggregate_states(raw_states, ignore_gap=False)
                added_gaps = 0

                scope = lg.get("audited_independent_scope")
                if arm == "full" and isinstance(scope, dict) and scope.get("feasible_worlds"):
                    indep_scope_available += 1
                    scope_keys = {tuple(sorted(_clean_facts(w).items())) for w in scope["feasible_worlds"] if _clean_facts(w)}
                    trace_keys = {tuple(sorted(_clean_facts(t.get("facts")).items())) for t in traces}
                    added_gaps = len(scope_keys - trace_keys)
                    indep_act = _aggregate_states(raw_states + ["gap"] * added_gaps, ignore_gap=False)
                else:
                    indep_act = "UNATTRIBUTABLE_NO_INDEPENDENT_SCOPE_SAVED"

            actual_act = fp.get("action", "Error")
            if ret_act != actual_act:
                returned_to_actual_changes.append(f"{g['family']}/{g['slot']}")
            if g["slot"] == "D":
                if vis_act == "Pass":
                    d_vis_pass += 1
                if actual_act == "Pass":
                    d_act_pass += 1

            for k, v in [("visible", vis_act), ("returned", ret_act), ("actual", actual_act)]:
                if v == g["action"]:
                    counts_21[k] += 1
                    if g["main"]:
                        counts_12[k] += 1
            if arm == "full" and indep_act == g["action"]:
                counts_21["scope"] += 1
                if g["main"]:
                    counts_12["scope"] += 1

            per_item.append({
                "raw_line": idx,
                "id": cid,
                "family": g["family"],
                "slot": g["slot"],
                "main": bool(g["main"]),
                "expected_action": g["action"],
                "visible_only": vis_act,
                "returned_with_raw_gaps": ret_act,
                "independent_scope_replay": indep_act,
                "actual_action": actual_act,
                "added_gaps_from_scope": added_gaps,
            })

        arm_summary: dict[str, Any] = {
            "n_items": len(logs),
            "trace_errors": trace_errors,
            "actions_21": {k: counts_21[k] for k in (["visible", "returned", "scope", "actual"] if arm == "full" else ["visible", "returned", "actual"])},
            "actions_12_main": {k: counts_12[k] for k in (["visible", "returned", "scope", "actual"] if arm == "full" else ["visible", "returned", "actual"])},
            "returned_to_actual_changes": returned_to_actual_changes,
            "D_visible_false_pass_of_3": d_vis_pass,
            "D_actual_false_pass_of_3": d_act_pass,
            "independent_scope_saved_items": indep_scope_available,
            "per_item": per_item,
        }
        replay["arms"][arm] = arm_summary

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(replay, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return replay


async def run_p3(
    repo: Path,
    public_inputs_path: Path,
    out_dir: Path,
    max_tokens_per_call: int,
    max_concurrency: int,
) -> None:
    items = [
        json.loads(l)
        for l in public_inputs_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert len(items) == 21, f"Expected 21 public P3 inputs, got {len(items)}"
    for it in items:
        assert set(it.keys()) == {"id", "query", "evidence"}, f"Public key violation: {it.keys()}"

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    async with V3ModelClient(repo, max_concurrency=max_concurrency, timeout_s=150.0) as cli:
        mb_res = await asyncio.gather(*[run_arm_multibranch(cli, it, max_tokens_per_call) for it in items])
        full_res = await asyncio.gather(*[run_arm_full(cli, it, max_tokens_per_call) for it in items])

    mb_proofs, mb_raws = [x[0] for x in mb_res], [x[1] for x in mb_res]
    full_proofs, full_raws = [x[0] for x in full_res], [x[1] for x in full_res]

    def _dump(p: Path, rows: list[dict[str, Any]]) -> None:
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump(raw_dir / "same_llm_multibranch.jsonl", mb_raws)
    _dump(raw_dir / "full.jsonl", full_raws)
    _dump(out_dir / "world_proofs.jsonl", mb_proofs + full_proofs)

    def _tel(raws: list[dict[str, Any]]) -> dict[str, Any]:
        calls = [c for r in raws for c in r.get("calls", [])]
        return {
            "total_calls": len(calls),
            "total_input_tokens": sum(c.get("input_tokens", 0) for c in calls),
            "total_output_tokens": sum(c.get("output_tokens", 0) for c in calls),
            "truncated_calls": sum(int(bool(c.get("truncated"))) for c in calls),
            "error_calls": sum(int(c.get("status") != "ok") for c in calls),
            "total_elapsed_ms": round(sum(c.get("elapsed_ms", 0.0) for c in calls), 1),
        }

    manifest = {
        "stage": "P3_E3_C2",
        "status": "DEV_ONLY_UNREVIEWED",
        "public_inputs_sha256": hashlib.sha256(public_inputs_path.read_bytes()).hexdigest(),
        "world_proofs_sha256": hashlib.sha256((out_dir / "world_proofs.jsonl").read_bytes()).hexdigest(),
        "n_inputs": len(items),
        "n_predictions": len(mb_proofs) + len(full_proofs),
        "backbone": "Qwen3.8-27B",
        "temperature": 0.0,
        "calls_per_item_per_arm": 2,
        "max_tokens_per_call": max_tokens_per_call,
        "total_output_token_cap_per_item": max_tokens_per_call * 2,
        "telemetry": {
            "same_llm_multibranch": _tel(mb_raws),
            "full": _tel(full_raws),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--public-inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens-per-call", type=int, default=1536)
    ap.add_argument("--max-concurrency", type=int, default=6)
    ap.add_argument("--replay-only", action="store_true")
    ap.add_argument("--prepared-dir", type=Path, default=None)
    ap.add_argument("--replay-out", type=Path, default=None)
    args = ap.parse_args()

    if args.replay_only:
        assert args.prepared_dir is not None
        out_p = args.replay_out or (args.out / "logic" / "isolation_replay.json")
        res = run_isolation_replay(args.out / "raw", args.prepared_dir, out_p)
        print(json.dumps({k: v for k, v in res.items() if k != "arms"}, ensure_ascii=False, indent=2))
        for arm, info in res["arms"].items():
            print(arm, {k: v for k, v in info.items() if k != "per_item"})
    else:
        asyncio.run(run_p3(args.repo.resolve(), args.public_inputs.resolve(), args.out.resolve(), args.max_tokens_per_call, args.max_concurrency))


if __name__ == "__main__":
    main()
