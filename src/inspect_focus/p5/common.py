"""Public shared utilities for P5 (strictly blind — zero truth/gold imports or hardcoding)."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from itertools import product
from pathlib import Path
from typing import Any

from src.inspect_v3.units_expr import UnknownUnitError, canon_unit, compare_op, convert_unit, fmt_decimal

P5_VERSION = "InspectRAG_P5_v1"
P5_SEED = 20261222


def canon(obj: Any) -> str:
    """Canonical compact UTF-8 JSON matching docs/06_接口与工具.md."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def input_sha256(item: dict[str, Any]) -> str:
    """Exact SHA-256 of canonical public item JSON (including id)."""
    return sha256_text(canon(item))


def parse_decimal(value: Any) -> Decimal:
    d = Decimal(str(value).strip())
    if not d.is_finite():
        raise ValueError(f"Non-finite decimal: {value!r}")
    return d


def norm_unit_str(raw: str) -> str:
    """Normalize unit via repo units_expr (strict, never guesses unknown units)."""
    s = (raw or "").strip()
    if not s:
        raise UnknownUnitError("empty unit")
    return canon_unit(s, strict=True)


def eval_decimal_expr(expr: str) -> Decimal:
    """Safe pure-AST exact Decimal evaluator (+, -, *, /, max, min, abs)."""
    cleaned = str(expr).strip().replace("×", "*").replace("÷", "/")
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
            d = Decimal(str(node.value))
            if not d.is_finite():
                raise ValueError("non-finite constant")
            return d
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _eval(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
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
            raise ValueError(f"unsupported binary op: {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id.lower()
            args = [_eval(a) for a in node.args]
            if fn == "max" and args:
                return max(args)
            if fn == "min" and args:
                return min(args)
            if fn == "abs" and len(args) == 1:
                return abs(args[0])
            raise ValueError(f"unsupported function: {fn}")
        raise ValueError(f"unsupported AST node: {type(node.op if hasattr(node, 'op') else node).__name__}")

    return _eval(tree)


class SpanAwareTableParser(HTMLParser):
    """Parse HTML table preserving exact 0-based (tr, td/th) indices AND rowspan/colspan semantics.

    Never expands merged cells (matching build_dev.py / docs/06_接口与工具.md), while retaining
    rowspan/colspan attributes so models see true header/column alignment.
    """

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[dict[str, Any]]] = []
        self._cell: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self.rows.append([])
        elif t in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            rs = attr_map.get("rowspan", "").strip()
            cs = attr_map.get("colspan", "").strip()
            self._cell = {
                "tag": t,
                "rowspan": int(rs) if rs.isdigit() and int(rs) > 1 else 1,
                "colspan": int(cs) if cs.isdigit() and int(cs) > 1 else 1,
                "text": "",
            }

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell["text"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("td", "th") and self._cell is not None:
            self._cell["text"] = re.sub(r"\s+", " ", self._cell["text"]).strip()
            self.rows[-1].append(self._cell)
            self._cell = None


def render_html_table_compact(
    html_text: str,
    block_id: str,
    canonical_block_id: str | None = None,
) -> tuple[list[str], list[list[str]], dict[str, str]]:
    """Render ANY HTML table into a compact, W3C rowspan/colspan-aware grid view.

    - Keeps exact 0-based unexpanded `(tr, td/th)` cite coordinates (`{block_id}:r{i}:c{j}`).
    - Tracks standard HTML table grid occupancy so every cell displays its true visual column
      index (`@col5` or `@col5-6`) alongside `c{j}`, preserving merged-header semantics across
      both Controlled and E1 without any table-specific heuristics.
    """
    parser = SpanAwareTableParser()
    parser.feed(html_text)
    canon_bid = canonical_block_id or block_id

    lines: list[str] = [f"-- [{block_id}] (HTML TABLE; cite cells as {block_id}:r<row>:c<col>; @col<k> = visual column)"]
    line_coords: list[list[str]] = [[block_id]]
    coord_map: dict[str, str] = {block_id: canon_bid}

    occupied: dict[tuple[int, int], bool] = {}
    for r_i, row in enumerate(parser.rows):
        cells_out: list[str] = []
        row_coords: list[str] = []
        vcol = 0
        for c_j, cell in enumerate(row):
            while occupied.get((r_i, vcol)):
                vcol += 1
            rs = cell["rowspan"]
            cs = cell["colspan"]
            for dr in range(rs):
                for dc in range(cs):
                    occupied[(r_i + dr, vcol + dc)] = True
            col_tag = f"@col{vcol}" if cs == 1 else f"@col{vcol}-{vcol + cs - 1}"
            span_parts: list[str] = []
            if rs > 1:
                span_parts.append(f"rs={rs}")
            if cs > 1:
                span_parts.append(f"cs={cs}")
            span_tag = ("[" + ",".join(span_parts) + "]") if span_parts else ""
            short_c = f"{block_id}:r{r_i}:c{c_j}"
            canon_c = f"{canon_bid}:r{r_i}:c{c_j}"
            row_coords.append(short_c)
            coord_map[short_c] = canon_c
            cells_out.append(f"c{c_j}{span_tag}{col_tag}={cell['text']}")
            vcol += cs
        lines.append(f"  r{r_i}: " + " | ".join(cells_out))
        line_coords.append(row_coords)

    return lines, line_coords, coord_map


def annotate_public_evidence(ev_list: list[dict[str, Any]]) -> tuple[str, set[str], dict[str, str]]:
    """Render public evidence using the unified compact span-aware format (shared with E1).

    Returns `(rendered_text, valid_coords, coord_text_map)`.
    """
    rendered_blocks: list[str] = []
    valid_coords: set[str] = set()
    coord_texts: dict[str, str] = {}

    for e in ev_list:
        eid = str(e["id"])
        txt = str(e["text"])
        hdr = f"=== [{eid} | doc={e.get('doc_id', '')} | page={e.get('page', '')} | block_idx={e.get('block_idx', '')}] ==="
        valid_coords.add(eid)
        coord_texts[eid] = txt

        if "<table" in txt.lower():
            t_lines, t_coords, _ = render_html_table_compact(txt, eid)
            for c_list in t_coords:
                for c in c_list:
                    valid_coords.add(c)
            rendered_blocks.append(hdr + "\n" + "\n".join(t_lines))
        else:
            stripped = txt.strip()
            split_lines = txt.splitlines()
            is_display_math = stripped.startswith("$$") and stripped.endswith("$$")
            if len(split_lines) > 1 and not is_display_math:
                l_out = [hdr + " (MULTILINE TEXT; line coord = ev_id:L<1-based line>)"]
                for k, ln in enumerate(split_lines, start=1):
                    coord = f"{eid}:L{k}"
                    valid_coords.add(coord)
                    coord_texts[coord] = ln
                    l_out.append(f"  [{coord}] {ln}")
                rendered_blocks.append("\n".join(l_out))
            else:
                rendered_blocks.append(f"{hdr}\n  [{eid}] {stripped}")

    return "\n\n".join(rendered_blocks), valid_coords, coord_texts


def extract_pair_field_names(item: dict[str, Any]) -> tuple[str, str]:
    """Infer ordered pair field names from public registry metadata or task statement."""
    reg = item.get("registry") or {}
    if isinstance(reg.get("pair_fields"), list) and len(reg["pair_fields"]) == 2:
        return str(reg["pair_fields"][0]), str(reg["pair_fields"][1])
    task = str(item.get("task") or "")
    m = re.search(r"\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*pairs", task)
    if m:
        return m.group(1), m.group(2)
    # Generic fallback: all non-axis public fields from known | ask_costs
    all_fields = sorted(set((item.get("known") or {}).keys()) | set((item.get("ask_costs") or {}).keys()))
    other_axes = {k for k in reg.keys() if k not in ("pairs", "pair_fields", "worlds")}
    rem = [k for k in all_fields if k not in other_axes]
    if len(rem) == 2:
        return rem[0], rem[1]
    raise ValueError(f"Cannot infer pair field names from public item keys={all_fields}, reg={list(reg)}")


def expand_public_registry(item: dict[str, Any]) -> tuple[list[dict[str, str]], list[str]]:
    """Expand public lot registry and filter by public known fields -> (feasible_worlds, schema_keys).

    Strictly uses ONLY public fields (`registry`, `known`, `ask_costs`, `task`).
    """
    reg = item.get("registry") or {}
    known = {str(k): str(v) for k, v in (item.get("known") or {}).items()}
    worlds_all: list[dict[str, str]] = []

    if isinstance(reg.get("worlds"), list):
        for w in reg["worlds"]:
            worlds_all.append({str(k): str(v) for k, v in w.items()})
    elif isinstance(reg.get("pairs"), list):
        f1, f2 = extract_pair_field_names(item)
        extra_axes = [(k, [str(x) for x in v]) for k, v in sorted(reg.items()) if k not in ("pairs", "pair_fields", "worlds") and isinstance(v, list)]
        axis_names = [k for k, _ in extra_axes]
        axis_values = [vals for _, vals in extra_axes]
        for pair in reg["pairs"]:
            if len(pair) != 2:
                raise ValueError(f"Invalid pair in registry: {pair!r}")
            p1, p2 = str(pair[0]), str(pair[1])
            if axis_values:
                for combo in product(*axis_values):
                    w = {f1: p1, f2: p2}
                    for ak, av in zip(axis_names, combo):
                        w[ak] = av
                    worlds_all.append(w)
            else:
                worlds_all.append({f1: p1, f2: p2})
    else:
        axes = [(k, [str(x) for x in v]) for k, v in sorted(reg.items()) if isinstance(v, list)]
        if not axes:
            return [], []
        axis_names = [k for k, _ in axes]
        for combo in product(*(vals for _, vals in axes)):
            worlds_all.append(dict(zip(axis_names, combo)))

    # Deduplicate while preserving deterministic order
    seen: set[str] = set()
    filtered: list[dict[str, str]] = []
    for w in worlds_all:
        if all(w.get(k) == v for k, v in known.items()):
            sig = canon(w)
            if sig not in seen:
                seen.add(sig)
                filtered.append(w)

    schema_keys = sorted(worlds_all[0].keys()) if worlds_all else sorted(set(known) | set((item.get("ask_costs") or {}).keys()))
    filtered.sort(key=lambda d: tuple(d.get(k, "") for k in schema_keys))
    return filtered, schema_keys


def execute_branches_deterministic(
    raw_branches: Any,
    reading_str: str,
    reading_unit_str: str,
    valid_coords: set[str],
    schema_keys: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Shared deterministic unit conversion & exact Decimal comparison for ALL arms.

    - Preserves extra descriptive keys separately (`extra_facts`) rather than fabricating fake gaps!
    - Never guesses unknown units (records unit error cleanly).
    - Records invalid/out-of-bounds coords separately rather than silently trusting them.
    """
    if not isinstance(raw_branches, list):
        return [], [], "branches_not_list"

    try:
        rec_dec = parse_decimal(reading_str)
        rec_unit = norm_unit_str(reading_unit_str)
    except (InvalidOperation, ValueError, UnknownUnitError) as e:
        return [], [], f"invalid_record_reading:{e}"

    canonical: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []

    for idx, br in enumerate(raw_branches):
        if not isinstance(br, dict):
            traces.append({"branch_idx": idx, "ok": False, "error": "branch_not_dict"})
            continue

        raw_facts = br.get("facts")
        clean_all: dict[str, str] = {}
        if isinstance(raw_facts, dict):
            for k, v in raw_facts.items():
                ks, vs = str(k).strip(), str(v).strip()
                if ks and vs:
                    clean_all[ks] = vs

        if schema_keys is not None:
            schema_set = set(schema_keys)
            facts = {k: v for k, v in clean_all.items() if k in schema_set}
            extra_facts = {k: v for k, v in clean_all.items() if k not in schema_set}
        else:
            facts = dict(clean_all)
            extra_facts = {}

        # Clean refs against visible valid_coords
        raw_refs = br.get("refs")
        refs: list[str] = []
        invalid_refs: list[str] = []
        if isinstance(raw_refs, list):
            seen_r: set[str] = set()
            for r in raw_refs:
                s = str(r).strip().strip("[]")
                if not s or s in seen_r:
                    continue
                seen_r.add(s)
                if s in valid_coords:
                    refs.append(s)
                else:
                    invalid_refs.append(s)

        raw_aux = br.get("auxiliary_refs")
        aux_refs: list[str] = []
        if isinstance(raw_aux, list):
            seen_a: set[str] = set()
            for r in raw_aux:
                s = str(r).strip().strip("[]")
                if s and s in valid_coords and s not in seen_a:
                    seen_a.add(s)
                    aux_refs.append(s)

        raw_state = str(br.get("state") or "").strip()
        raw_op = br.get("op")
        raw_limit = br.get("limit")
        raw_expr = br.get("limit_expr")
        raw_unit = br.get("limit_unit") or reading_unit_str

        is_gap = (
            raw_state.lower() == "gap"
            or raw_limit is None
            or str(raw_limit).strip().lower() in ("", "none", "null", "unavailable", "[unavailable]", "missing", "gap")
        ) and not (isinstance(raw_expr, str) and raw_expr.strip())

        if is_gap:
            b_obj = {
                "facts": facts,
                "extra_facts": extra_facts,
                "op": None,
                "limit": None,
                "unit": rec_unit,
                "state": "gap",
                "refs": refs,
                "invalid_refs": invalid_refs,
                "auxiliary_refs": aux_refs,
                "gap_reason": str(br.get("gap_reason") or br.get("note") or "missing_rule"),
            }
            canonical.append(b_obj)
            traces.append({
                "branch_idx": idx,
                "facts": facts,
                "extra_facts": extra_facts,
                "state": "gap",
                "computed_state": "gap",
                "refs": refs,
                "invalid_refs": invalid_refs,
                "ok": True,
                "error": "",
            })
            continue

        op_str = str(raw_op or "").strip()
        if op_str == "≤":
            op_str = "<="
        elif op_str == "≥":
            op_str = ">="
        if op_str not in ("<", "<=", ">", ">=", "="):
            traces.append({
                "branch_idx": idx,
                "facts": facts,
                "ok": False,
                "error": f"invalid_op:{op_str!r}",
                "refs": refs,
                "invalid_refs": invalid_refs,
            })
            continue

        try:
            lim_unit = norm_unit_str(str(raw_unit))
            if raw_expr is not None and str(raw_expr).strip():
                lim_raw_dec = eval_decimal_expr(str(raw_expr))
            else:
                lim_raw_dec = parse_decimal(raw_limit)
            lim_converted = convert_unit(lim_raw_dec, lim_unit, rec_unit)
            comp_state = compare_op(rec_dec, op_str, lim_converted)
        except (InvalidOperation, ValueError, ZeroDivisionError, UnknownUnitError) as e:
            traces.append({
                "branch_idx": idx,
                "facts": facts,
                "ok": False,
                "error": f"calc_or_unit_error:{e}",
                "refs": refs,
                "invalid_refs": invalid_refs,
            })
            continue

        lim_str = fmt_decimal(lim_converted)
        b_obj = {
            "facts": facts,
            "extra_facts": extra_facts,
            "op": op_str,
            "limit": lim_str,
            "unit": rec_unit,
            "raw_limit": str(raw_limit if raw_limit is not None else raw_expr),
            "raw_unit": lim_unit,
            "state": comp_state,
            "refs": refs,
            "invalid_refs": invalid_refs,
            "auxiliary_refs": aux_refs,
        }
        canonical.append(b_obj)
        traces.append({
            "branch_idx": idx,
            "facts": facts,
            "extra_facts": extra_facts,
            "op": op_str,
            "limit": lim_str,
            "unit": rec_unit,
            "reading": fmt_decimal(rec_dec),
            "computed_state": comp_state,
            "state": comp_state,
            "refs": refs,
            "invalid_refs": invalid_refs,
            "ok": True,
            "error": "",
        })

    return canonical, traces, ""


# ---------------------------------------------------------------------------
# Neutral Prompts (docs/06_接口与工具.md — ZERO item formulas, ZERO slot hints)
# ---------------------------------------------------------------------------
PROMPT_R1_SYSTEM = (
    "You are an exact component reliability compliance verifier. "
    "Use ONLY the provided lot registry, known test record fields, and visible specification excerpts. "
    "NEVER treat unknown fields as known, and NEVER drop a feasible lot world because its criterion is missing or marked unavailable. "
    "Ignore unrelated unavailable cells that do not apply to the feasible worlds. "
    "Return ONLY valid JSON."
)

PROMPT_R1_USER_TEMPLATE = """Task: {task}
Measured reading: {reading} {unit}
Known fields: {known_json}
Askable missing fields and positive costs: {ask_costs_json}
Lot registry (all legal combinations before filtering by known fields): {registry_json}

Visible specification excerpts (use exact coordinate IDs like t01:r5:c5 in refs):
{evidence_text}

Instructions (Round 1 — Feasible World Enumeration & Evidence Extraction):
1. Identify EVERY still-feasible world allowed by the lot registry that matches all known fields. Use ONLY the exact field names and exact string values from the lot registry.
2. For each feasible world, find the directly visible specification criterion:
   - Provide `op` (`<=`, `<`, `>=`, `>`), exact numeric `limit` string (or `limit_expr` if a formula must be evaluated), `limit_unit`, and `refs` containing the exact coordinate ID(s) of the limit cell or clause (keep `refs` minimal; put extra header/note coordinates in `auxiliary_refs`).
   - Pay close attention to table column headers and `colspan`/`rowspan` annotations (`cs=...`, `rs=...`) so each column maps accurately to the condition.
   - If the required criterion for a still-feasible world is missing, deleted, or `[unavailable]` in ALL equivalent visible rows/locations, KEEP that world and set `"op": null, "limit": null, "state": "gap"`, citing the visible unavailable cell coordinate(s) in `refs` and explaining in `gap_reason`.
   - If an `[unavailable]` cell belongs ONLY to an irrelevant world excluded by known fields, ignore it and do NOT mark a gap on other worlds.
3. Return ONLY a JSON object with this exact schema:
{{
  "branches": [
    {{
      "facts": {{"field_name": "exact_string_value"}},
      "op": "<=" | "<" | null,
      "limit": "numeric_string" | null,
      "limit_unit": "{unit}",
      "state": "Pass" | "Fail" | "gap",
      "refs": ["t01:r...:c..."],
      "auxiliary_refs": [],
      "gap_reason": ""
    }}
  ],
  "notes": "brief check of table headers and any missing cells"
}}"""

PROMPT_R2_SYSTEM = (
    "You are auditing and finalizing a component compliance verification. "
    "Verify every feasible world, table column header, cell coordinate, unit, arithmetic result, and genuine missing criterion. "
    "Unknown fields cannot be assumed away; relevant gaps require Review; unrelated gaps do not block a verdict. "
    "Never pre-fill user replies. Return ONLY valid JSON."
)

PROMPT_R2_USER_TEMPLATE = """Task: {task}
Measured reading: {reading} {unit}
Known fields: {known_json}
Askable missing fields and positive costs: {ask_costs_json}
Lot registry: {registry_json}

Visible specification excerpts:
{evidence_text}

Round 1 extracted branches and shared deterministic calculator feedback:
{feedback_json}

Instructions (Round 2 — Audit, Revise & Decide):
1. Check whether any feasible world from the lot registry matching `known` is missing or extraneous, and verify every cell coordinate (`refs`), column alignment, unit, operator, limit value, and gap status against the visible excerpt. Output the complete revised `branches` list (using exact registry field names and string values).
2. Decide the final `action` and `reason`:
   - `"Pass"` (`reason: "agreement"`): ALL feasible worlds have complete visible criteria and ALL evaluate to Pass.
   - `"Fail"` (`reason: "agreement"`): ALL feasible worlds have complete visible criteria and ALL evaluate to Fail.
   - `"Ask"` (`reason: "conflict"`): ALL feasible worlds have complete visible criteria, BOTH Pass and Fail occur, and asking a subset of `askable` fields BEFORE seeing any reply guarantees that EVERY legal reply yields a unique verdict (all matching worlds agree). Choose a minimum-total-cost sufficient subset in `suggested_ask`.
   - `"Review"` (`reason: "missing_rule"`): At least one still-feasible world lacks a visible criterion and asking missing records cannot guarantee a verdict.
   - `"Review"` (`reason: "inseparable"`): Criteria are complete, Pass and Fail both occur, but even asking ALL askable fields leaves two opposite-verdict worlds with identical answers.
3. Do NOT fill in user replies (`post`). Return ONLY a JSON object:
{{
  "branches": [
    {{
      "facts": {{"field_name": "exact_string_value"}},
      "op": "<=" | "<" | null,
      "limit": "numeric_string" | null,
      "limit_unit": "{unit}",
      "state": "Pass" | "Fail" | "gap",
      "refs": ["t01:r...:c..."],
      "auxiliary_refs": [],
      "gap_reason": ""
    }}
  ],
  "action": "Pass" | "Fail" | "Ask" | "Review",
  "reason": "agreement" | "conflict" | "missing_rule" | "inseparable",
  "suggested_ask": ["field_name_if_Ask_else_empty"]
}}"""

PROMPT_STD_RAG_R1_SYSTEM = (
    "You are a component compliance verifier answering from retrieved specification pages. "
    "Use ONLY the retrieved excerpts and provided lot registry and known fields. "
    "Do not invent limits not shown in the excerpts. Return ONLY valid JSON."
)

PROMPT_STD_RAG_R1_USER_TEMPLATE = """Task: {task}
Measured reading: {reading} {unit}
Known fields: {known_json}
Askable missing fields and positive costs: {ask_costs_json}
Lot registry: {registry_json}

Retrieved specification excerpts:
{evidence_text}

Instructions (Round 1):
Extract the relevant specification criteria from the retrieved excerpts for the feasible worlds matching the lot registry and known fields. For each world you identify, provide `facts`, `op`, `limit`, `limit_unit`, `state` (`Pass`, `Fail`, or `gap` if not visible in retrieved excerpts), and exact `refs` coordinate(s). Return ONLY JSON:
{{
  "branches": [
    {{
      "facts": {{"field_name": "exact_string_value"}},
      "op": "<=" | "<" | null,
      "limit": "numeric_string" | null,
      "limit_unit": "{unit}",
      "state": "Pass" | "Fail" | "gap",
      "refs": ["p01:r...:c..."],
      "gap_reason": ""
    }}
  ]
}}"""

PROMPT_STD_RAG_R2_USER_TEMPLATE = """Task: {task}
Measured reading: {reading} {unit}
Known fields: {known_json}
Askable missing fields and positive costs: {ask_costs_json}
Lot registry: {registry_json}

Retrieved specification excerpts:
{evidence_text}

Round 1 extraction and calculator feedback:
{feedback_json}

Instructions (Round 2):
Finalize your compliance decision (`Pass`, `Fail`, `Ask`, or `Review`), `reason` (`agreement`, `conflict`, `missing_rule`, or `inseparable`), revised `branches` with exact `refs`, and `ask` (list of fields to request in one round if `action=="Ask"`, else `[]`). Do NOT pre-fill replies. Return ONLY JSON:
{{
  "branches": [
    {{
      "facts": {{"field_name": "exact_string_value"}},
      "op": "<=" | "<" | null,
      "limit": "numeric_string" | null,
      "limit_unit": "{unit}",
      "state": "Pass" | "Fail" | "gap",
      "refs": ["p01:r...:c..."],
      "gap_reason": ""
    }}
  ],
  "action": "Pass" | "Fail" | "Ask" | "Review",
  "reason": "agreement" | "conflict" | "missing_rule" | "inseparable",
  "ask": []
}}"""


def prompt_bundle_metadata() -> dict[str, Any]:
    """Return full prompt texts & SHA-256 digests for pre-screening freeze archival."""
    prompts = {
        "PROMPT_R1_SYSTEM": PROMPT_R1_SYSTEM,
        "PROMPT_R1_USER_TEMPLATE": PROMPT_R1_USER_TEMPLATE,
        "PROMPT_R2_SYSTEM": PROMPT_R2_SYSTEM,
        "PROMPT_R2_USER_TEMPLATE": PROMPT_R2_USER_TEMPLATE,
        "PROMPT_STD_RAG_R1_SYSTEM": PROMPT_STD_RAG_R1_SYSTEM,
        "PROMPT_STD_RAG_R1_USER_TEMPLATE": PROMPT_STD_RAG_R1_USER_TEMPLATE,
        "PROMPT_STD_RAG_R2_USER_TEMPLATE": PROMPT_STD_RAG_R2_USER_TEMPLATE,
    }
    return {
        "prompts": prompts,
        "sha256": {k: sha256_text(v) for k, v in prompts.items()},
        "bundle_sha256": sha256_text(canon(prompts)),
    }
