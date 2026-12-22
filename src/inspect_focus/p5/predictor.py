"""P5 Blind Predictor: Shared 2-Round Extraction, Control (`same_llm_multibranch_plus_greedy`),
Candidate (`P5-full`), Standard RAG (E1), and Deterministic Post-Reply Resolution.

STRICT DATA-ISOLATION GUARANTEE:
- NEVER imports `truth.py`, `preflight.py`, `replay.py`, or any private gold/reference file.
- Processes every item completely independently (zero cross-item memory or history).
- Reuses `solve_info_greedy` & `solve_pair_minimum` from `src/inspect_focus/run_p4_c3.py`
  and `V3ModelClient` from `src/inspect_v3/llm_v3.py`.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from decimal import Decimal
from typing import Any

from src.common.llm_clients import extract_json_from_text
from src.inspect_focus.p5.common import (
    PROMPT_R1_SYSTEM,
    PROMPT_R1_USER_TEMPLATE,
    PROMPT_R2_SYSTEM,
    PROMPT_R2_USER_TEMPLATE,
    PROMPT_STD_RAG_R1_SYSTEM,
    PROMPT_STD_RAG_R1_USER_TEMPLATE,
    PROMPT_STD_RAG_R2_USER_TEMPLATE,
    annotate_public_evidence,
    canon,
    execute_branches_deterministic,
    expand_public_registry,
    input_sha256,
    sha256_text,
)
from src.inspect_focus.run_p4_c3 import solve_info_greedy, solve_pair_minimum
from src.inspect_v3.llm_v3 import V3ModelClient

VALID_ACTIONS = {"Pass", "Fail", "Ask", "Review"}
VALID_REASONS = {"agreement", "conflict", "missing_rule", "inseparable", "open_scope", "missing_extraction"}


def _prepare_evidence_view(item: dict[str, Any]) -> tuple[str, set[str]]:
    """Build rendered public evidence text and valid coordinate set (supports pre-rendered E1 pages)."""
    ev_list = item.get("evidence") or []
    if ev_list and all(isinstance(e, dict) and e.get("pre_rendered") for e in ev_list):
        parts: list[str] = []
        valid: set[str] = set()
        for e in ev_list:
            parts.append(str(e["text"]))
            for c in e.get("visible_coords") or []:
                valid.add(str(c))
        return "\n\n".join(parts), valid
    rendered, valid, _ = annotate_public_evidence(ev_list)
    return rendered, valid


def _safe_parse_json(content: str) -> tuple[dict[str, Any] | None, str]:
    try:
        parsed = extract_json_from_text(content)
        if not isinstance(parsed, dict):
            return None, "json_not_object"
        return parsed, ""
    except Exception as e:
        return None, f"json_parse_error:{e}"


def _clean_ask_list(raw_ask: Any, allowed_askable: set[str]) -> tuple[list[str], str]:
    if not isinstance(raw_ask, list):
        return [], "ask_not_list"
    out: list[str] = []
    seen: set[str] = set()
    for x in raw_ask:
        s = str(x).strip()
        if not s:
            continue
        if s not in allowed_askable:
            return [], f"illegal_ask_field:{s}"
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
    return sorted(out), ""


async def run_shared_two_round_extraction(
    client: V3ModelClient,
    item: dict[str, Any],
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run ONE shared 2-round extraction for both `same_llm_multibranch_plus_greedy` and `P5-full`."""
    evidence_text, valid_coords = _prepare_evidence_view(item)
    feasible_worlds, schema_keys = expand_public_registry(item)
    known = item.get("known") or {}
    ask_costs = item.get("ask_costs") or {}
    registry = item.get("registry") or {}

    r1_user = PROMPT_R1_USER_TEMPLATE.format(
        task=item["task"],
        reading=item["reading"],
        unit=item["unit"],
        known_json=json.dumps(known, ensure_ascii=False, sort_keys=True),
        ask_costs_json=json.dumps(ask_costs, ensure_ascii=False, sort_keys=True),
        registry_json=json.dumps(registry, ensure_ascii=False, sort_keys=True),
        evidence_text=evidence_text,
    )
    r1_msgs = [{"role": "system", "content": PROMPT_R1_SYSTEM}, {"role": "user", "content": r1_user}]
    r1_resp = await client.chat(r1_msgs, max_tokens=max_tokens, temperature=temperature)

    r1_json, r1_err = _safe_parse_json(r1_resp["content"]) if r1_resp["status"] == "ok" else (None, r1_resp["error"])
    r1_branches, r1_traces, r1_exec_err = (
        execute_branches_deterministic(
            r1_json.get("branches") if r1_json else None,
            str(item["reading"]),
            str(item["unit"]),
            valid_coords,
            schema_keys=schema_keys,
        )
        if r1_json is not None
        else ([], [], r1_err)
    )

    feedback_obj = {
        "round1_parse_error": r1_err or r1_exec_err,
        "round1_truncated": bool(r1_resp.get("truncated")),
        "calculator_traces": r1_traces,
        "public_schema_keys": schema_keys,
        "feasible_world_count_from_registry_and_known": len(feasible_worlds),
    }

    r2_user = PROMPT_R2_USER_TEMPLATE.format(
        task=item["task"],
        reading=item["reading"],
        unit=item["unit"],
        known_json=json.dumps(known, ensure_ascii=False, sort_keys=True),
        ask_costs_json=json.dumps(ask_costs, ensure_ascii=False, sort_keys=True),
        registry_json=json.dumps(registry, ensure_ascii=False, sort_keys=True),
        evidence_text=evidence_text,
        feedback_json=json.dumps(feedback_obj, ensure_ascii=False, indent=2),
    )
    r2_msgs = [{"role": "system", "content": PROMPT_R2_SYSTEM}, {"role": "user", "content": r2_user}]
    r2_resp = await client.chat(r2_msgs, max_tokens=max_tokens, temperature=temperature)

    r2_json, r2_err = _safe_parse_json(r2_resp["content"]) if r2_resp["status"] == "ok" else (None, r2_resp["error"])
    r2_branches, r2_traces, r2_exec_err = (
        execute_branches_deterministic(
            r2_json.get("branches") if r2_json else None,
            str(item["reading"]),
            str(item["unit"]),
            valid_coords,
            schema_keys=schema_keys,
        )
        if r2_json is not None
        else ([], [], r2_err)
    )

    raw_record = {
        "id": item["id"],
        "input_sha256": input_sha256(item),
        "evidence_rendered_sha256": sha256_text(evidence_text),
        "evidence_rendered_chars": len(evidence_text),
        "schema_keys": schema_keys,
        "feasible_worlds": feasible_worlds,
        "raw_call1": {
            "status": r1_resp["status"],
            "content": r1_resp["content"],
            "finish_reason": r1_resp["finish_reason"],
            "truncated": r1_resp["truncated"],
            "input_tokens": r1_resp["input_tokens"],
            "output_tokens": r1_resp["output_tokens"],
            "elapsed_ms": r1_resp["elapsed_ms"],
            "error": r1_resp["error"],
            "parse_error": r1_err or r1_exec_err,
        },
        "raw_call2": {
            "status": r2_resp["status"],
            "content": r2_resp["content"],
            "finish_reason": r2_resp["finish_reason"],
            "truncated": r2_resp["truncated"],
            "input_tokens": r2_resp["input_tokens"],
            "output_tokens": r2_resp["output_tokens"],
            "elapsed_ms": r2_resp["elapsed_ms"],
            "error": r2_resp["error"],
            "parse_error": r2_err or r2_exec_err,
        },
        "r1_branches": r1_branches,
        "r1_traces": r1_traces,
        "r2_branches": r2_branches,
        "r2_traces": r2_traces,
        "r2_model_action": (str(r2_json.get("action") or "").strip() if r2_json else ""),
        "r2_model_reason": (str(r2_json.get("reason") or "").strip() if r2_json else ""),
        "r2_suggested_ask": (r2_json.get("suggested_ask") if r2_json else []),
    }
    raw_record["raw_sha256"] = sha256_text(canon({
        "c1": raw_record["raw_call1"]["content"],
        "c2": raw_record["raw_call2"]["content"],
    }))
    return raw_record


def _format_output_branches(branches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for b in branches:
        out.append({
            "facts": dict(b["facts"]),
            "op": b.get("op"),
            "limit": b.get("limit"),
            "unit": b.get("unit"),
            "state": b.get("state"),
            "refs": list(b.get("refs") or []),
            "auxiliary_refs": list(b.get("auxiliary_refs") or []),
        })
    return out


def decide_control_from_extraction(item: dict[str, Any], ext: dict[str, Any]) -> dict[str, Any]:
    """Strong control: `same_llm_multibranch_plus_greedy`.

    - Adopts model's Round-2 action directly (never patched by post-hoc rules).
    - Parse/API failure -> `Error`.
    - When action == `Ask`, runs `solve_info_greedy` over the model's predicted branches.
      If branches cannot support greedy (empty/invalid/missing keys), keeps original `Ask`
      with empty ask & explicit error (per docs/03_原文与对照.md §对照保护).
    - Saves model's direct `suggested_ask` separately for diagnostics only.
    """
    ask_costs = {str(k): v for k, v in (item.get("ask_costs") or {}).items()}
    allowed_ask = set(ask_costs.keys())
    sugg_ask, sugg_err = _clean_ask_list(ext.get("r2_suggested_ask"), allowed_ask)

    parse_err = ext["raw_call2"]["parse_error"]
    model_act = ext["r2_model_action"]
    model_reason = ext["r2_model_reason"]
    branches = ext["r2_branches"]

    if parse_err or model_act not in VALID_ACTIONS:
        return {
            "id": item["id"],
            "input_sha256": ext["input_sha256"],
            "raw_sha256": ext["raw_sha256"],
            "method": "same_llm_multibranch_plus_greedy",
            "reading": str(item["reading"]),
            "unit": str(item["unit"]),
            "action": "Error",
            "reason": "missing_extraction",
            "ask": [],
            "suggested_ask": sugg_ask,
            "branches": _format_output_branches(branches),
            "post": [],
            "error": parse_err or f"invalid_model_action:{model_act!r}",
        }

    if model_act != "Ask":
        reason = model_reason if model_reason in VALID_REASONS else ("agreement" if model_act in ("Pass", "Fail") else "missing_rule")
        return {
            "id": item["id"],
            "input_sha256": ext["input_sha256"],
            "raw_sha256": ext["raw_sha256"],
            "method": "same_llm_multibranch_plus_greedy",
            "reading": str(item["reading"]),
            "unit": str(item["unit"]),
            "action": model_act,
            "reason": reason,
            "ask": [],
            "suggested_ask": sugg_ask,
            "branches": _format_output_branches(branches),
            "post": [],
            "error": "",
        }

    # Action == Ask: run info_greedy on model's valid non-gap branches having all askable keys
    usable_rows: list[tuple[dict[str, str], str]] = []
    for b in branches:
        st = b.get("state")
        if st in ("Pass", "Fail") and all(k in b["facts"] for k in allowed_ask):
            usable_rows.append((b["facts"], st))

    ask_list: list[str] = []
    err_msg = ""
    if not usable_rows or len({st for _, st in usable_rows}) < 2:
        err_msg = "control_greedy_no_conflicting_branches"
    else:
        chosen = solve_info_greedy(sorted(allowed_ask), usable_rows, ask_costs)
        if chosen is None:
            err_msg = "control_greedy_inseparable_on_predicted_branches"
        else:
            ask_list = list(chosen)

    return {
        "id": item["id"],
        "input_sha256": ext["input_sha256"],
        "raw_sha256": ext["raw_sha256"],
        "method": "same_llm_multibranch_plus_greedy",
        "reading": str(item["reading"]),
        "unit": str(item["unit"]),
        "action": "Ask",
        "reason": "conflict",
        "ask": ask_list,
        "suggested_ask": sugg_ask,
        "suggested_ask_error": sugg_err,
        "branches": _format_output_branches(branches),
        "post": [],
        "error": err_msg,
    }


def decide_p5_full_from_extraction(item: dict[str, Any], ext: dict[str, Any]) -> dict[str, Any]:
    """Candidate: `P5-full` (shares exact Round-1 + Round-2 raw extraction with control).

    Independently filters public `registry` by `known` -> feasible worlds W, maps predicted
    branches onto W by exact `schema_keys` (ignoring extra descriptive keys so zero fake gaps),
    distinguishes real visible `missing_rule` vs `missing_extraction` vs `inseparable`,
    and selects minimum-cost hitting set (`solve_pair_minimum`) on conflict.
    """
    ask_costs = {str(k): v for k, v in (item.get("ask_costs") or {}).items()}
    allowed_ask = sorted(ask_costs.keys())
    sugg_ask, _ = _clean_ask_list(ext.get("r2_suggested_ask"), set(allowed_ask))

    parse_err = ext["raw_call2"]["parse_error"]
    if parse_err:
        return {
            "id": item["id"],
            "input_sha256": ext["input_sha256"],
            "raw_sha256": ext["raw_sha256"],
            "method": "full",
            "reading": str(item["reading"]),
            "unit": str(item["unit"]),
            "action": "Error",
            "reason": "missing_extraction",
            "ask": [],
            "suggested_ask": sugg_ask,
            "branches": [],
            "post": [],
            "error": parse_err,
            "override_reason": "r2_parse_error",
        }

    feasible_worlds: list[dict[str, str]] = ext["feasible_worlds"]
    if not feasible_worlds:
        return {
            "id": item["id"],
            "input_sha256": ext["input_sha256"],
            "raw_sha256": ext["raw_sha256"],
            "method": "full",
            "reading": str(item["reading"]),
            "unit": str(item["unit"]),
            "action": "Review",
            "reason": "open_scope",
            "ask": [],
            "suggested_ask": sugg_ask,
            "branches": [],
            "post": [],
            "error": "",
            "override_reason": "empty_feasible_scope",
        }

    # Index valid Round-2 branches by canonical schema_keys facts (deduplicate conflicts cleanly)
    by_sig: dict[str, list[dict[str, Any]]] = defaultdict(list)
    extra_world_sigs: list[str] = []
    feasible_sigs = {canon(w): w for w in feasible_worlds}
    for b in ext["r2_branches"]:
        sig = canon(b["facts"])
        if sig in feasible_sigs:
            by_sig[sig].append(b)
        else:
            extra_world_sigs.append(sig)

    verified_branches: list[dict[str, Any]] = []
    missing_extraction_worlds: list[dict[str, str]] = []
    real_gap_worlds: list[dict[str, Any]] = []
    provenance_errors: list[str] = []

    for w in feasible_worlds:
        sig = canon(w)
        cands = by_sig.get(sig) or []
        if not cands:
            missing_extraction_worlds.append(w)
            continue
        # If duplicate branches for same world, require consistent state/limit; else flag extraction error
        if len(cands) > 1:
            states = {(c.get("state"), c.get("op"), c.get("limit")) for c in cands}
            if len(states) > 1:
                provenance_errors.append(f"conflicting_duplicate_world:{sig}")
                continue
        b = cands[0]
        if b.get("invalid_refs"):
            provenance_errors.append(f"out_of_bounds_refs:{b['invalid_refs']}")
        if not b.get("refs"):
            provenance_errors.append(f"missing_refs:{sig}")
            continue
        verified_branches.append(b)
        if b.get("state") == "gap":
            real_gap_worlds.append(b)

    # Distinguish real visible missing_rule vs extraction defects!
    # NEVER turn missing extraction worlds into fake missing_rule!
    if real_gap_worlds and not missing_extraction_worlds and not provenance_errors:
        return {
            "id": item["id"],
            "input_sha256": ext["input_sha256"],
            "raw_sha256": ext["raw_sha256"],
            "method": "full",
            "reading": str(item["reading"]),
            "unit": str(item["unit"]),
            "action": "Review",
            "reason": "missing_rule",
            "ask": [],
            "suggested_ask": sugg_ask,
            "branches": _format_output_branches(verified_branches),
            "post": [],
            "error": "",
            "override_reason": "verified_visible_gap_in_feasible_W",
        }

    if missing_extraction_worlds or provenance_errors:
        return {
            "id": item["id"],
            "input_sha256": ext["input_sha256"],
            "raw_sha256": ext["raw_sha256"],
            "method": "full",
            "reading": str(item["reading"]),
            "unit": str(item["unit"]),
            "action": "Review",
            "reason": "missing_extraction",
            "ask": [],
            "suggested_ask": sugg_ask,
            "branches": _format_output_branches(verified_branches),
            "post": [],
            "error": f"missing_worlds={len(missing_extraction_worlds)};prov_errs={len(provenance_errors)}",
            "override_reason": "incomplete_extraction_never_guessed",
        }

    # All feasible worlds in W have verified non-gap criteria!
    states = {b["state"] for b in verified_branches}
    if states == {"Pass"}:
        return {
            "id": item["id"],
            "input_sha256": ext["input_sha256"],
            "raw_sha256": ext["raw_sha256"],
            "method": "full",
            "reading": str(item["reading"]),
            "unit": str(item["unit"]),
            "action": "Pass",
            "reason": "agreement",
            "ask": [],
            "suggested_ask": sugg_ask,
            "branches": _format_output_branches(verified_branches),
            "post": [],
            "error": "",
            "override_reason": "unanimous_pass_over_W",
        }
    if states == {"Fail"}:
        return {
            "id": item["id"],
            "input_sha256": ext["input_sha256"],
            "raw_sha256": ext["raw_sha256"],
            "method": "full",
            "reading": str(item["reading"]),
            "unit": str(item["unit"]),
            "action": "Fail",
            "reason": "agreement",
            "ask": [],
            "suggested_ask": sugg_ask,
            "branches": _format_output_branches(verified_branches),
            "post": [],
            "error": "",
            "override_reason": "unanimous_fail_over_W",
        }

    # Conflicting Pass/Fail across W -> exact minimum-cost hitting set over askable fields
    rows_for_solver = [(b["facts"], b["state"]) for b in verified_branches]
    opt_ask = solve_pair_minimum(allowed_ask, rows_for_solver, ask_costs)
    if opt_ask is None:
        return {
            "id": item["id"],
            "input_sha256": ext["input_sha256"],
            "raw_sha256": ext["raw_sha256"],
            "method": "full",
            "reading": str(item["reading"]),
            "unit": str(item["unit"]),
            "action": "Review",
            "reason": "inseparable",
            "ask": [],
            "suggested_ask": sugg_ask,
            "branches": _format_output_branches(verified_branches),
            "post": [],
            "error": "",
            "override_reason": "inseparable_conflict_over_askable_fields",
        }

    return {
        "id": item["id"],
        "input_sha256": ext["input_sha256"],
        "raw_sha256": ext["raw_sha256"],
        "method": "full",
        "reading": str(item["reading"]),
        "unit": str(item["unit"]),
        "action": "Ask",
        "reason": "conflict",
        "ask": list(opt_ask),
        "suggested_ask": sugg_ask,
        "branches": _format_output_branches(verified_branches),
        "post": [],
        "error": "",
        "override_reason": "exact_pair_minimum_on_W",
    }


async def run_standard_rag_item(
    client: V3ModelClient,
    item: dict[str, Any],
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Standard RAG E1 arm: independent 2-round call over the exact same retrieved pages."""
    evidence_text, valid_coords = _prepare_evidence_view(item)
    feasible_worlds, schema_keys = expand_public_registry(item)
    known = item.get("known") or {}
    ask_costs = item.get("ask_costs") or {}
    registry = item.get("registry") or {}

    r1_user = PROMPT_STD_RAG_R1_USER_TEMPLATE.format(
        task=item["task"],
        reading=item["reading"],
        unit=item["unit"],
        known_json=json.dumps(known, ensure_ascii=False, sort_keys=True),
        ask_costs_json=json.dumps(ask_costs, ensure_ascii=False, sort_keys=True),
        registry_json=json.dumps(registry, ensure_ascii=False, sort_keys=True),
        evidence_text=evidence_text,
    )
    r1_resp = await client.chat(
        [{"role": "system", "content": PROMPT_STD_RAG_R1_SYSTEM}, {"role": "user", "content": r1_user}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    r1_json, r1_err = _safe_parse_json(r1_resp["content"]) if r1_resp["status"] == "ok" else (None, r1_resp["error"])
    r1_branches, r1_traces, r1_exec_err = (
        execute_branches_deterministic(
            r1_json.get("branches") if r1_json else None,
            str(item["reading"]),
            str(item["unit"]),
            valid_coords,
            schema_keys=schema_keys,
        )
        if r1_json is not None
        else ([], [], r1_err)
    )

    feedback_obj = {
        "round1_parse_error": r1_err or r1_exec_err,
        "calculator_traces": r1_traces,
    }
    r2_user = PROMPT_STD_RAG_R2_USER_TEMPLATE.format(
        task=item["task"],
        reading=item["reading"],
        unit=item["unit"],
        known_json=json.dumps(known, ensure_ascii=False, sort_keys=True),
        ask_costs_json=json.dumps(ask_costs, ensure_ascii=False, sort_keys=True),
        registry_json=json.dumps(registry, ensure_ascii=False, sort_keys=True),
        evidence_text=evidence_text,
        feedback_json=json.dumps(feedback_obj, ensure_ascii=False, indent=2),
    )
    r2_resp = await client.chat(
        [{"role": "system", "content": PROMPT_STD_RAG_R1_SYSTEM}, {"role": "user", "content": r2_user}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    r2_json, r2_err = _safe_parse_json(r2_resp["content"]) if r2_resp["status"] == "ok" else (None, r2_resp["error"])
    r2_branches, r2_traces, r2_exec_err = (
        execute_branches_deterministic(
            r2_json.get("branches") if r2_json else None,
            str(item["reading"]),
            str(item["unit"]),
            valid_coords,
            schema_keys=schema_keys,
        )
        if r2_json is not None
        else ([], [], r2_err)
    )

    raw_log = {
        "id": item["id"],
        "input_sha256": input_sha256(item),
        "raw_call1": {k: r1_resp[k] for k in ("status", "content", "finish_reason", "truncated", "input_tokens", "output_tokens", "elapsed_ms", "error")},
        "raw_call2": {k: r2_resp[k] for k in ("status", "content", "finish_reason", "truncated", "input_tokens", "output_tokens", "elapsed_ms", "error")},
        "r1_traces": r1_traces,
        "r2_traces": r2_traces,
    }
    raw_sha = sha256_text(canon({"c1": r1_resp["content"], "c2": r2_resp["content"]}))

    parse_err = r2_err or r2_exec_err
    act = str(r2_json.get("action") or "").strip() if r2_json else ""
    reason = str(r2_json.get("reason") or "").strip() if r2_json else ""
    if parse_err or act not in VALID_ACTIONS:
        pred = {
            "id": item["id"],
            "input_sha256": input_sha256(item),
            "raw_sha256": raw_sha,
            "method": "standard_rag",
            "reading": str(item["reading"]),
            "unit": str(item["unit"]),
            "action": "Error",
            "reason": "missing_extraction",
            "ask": [],
            "branches": _format_output_branches(r2_branches),
            "post": [],
            "error": parse_err or f"invalid_action:{act!r}",
        }
        return raw_log, pred

    allowed_ask = set((item.get("ask_costs") or {}).keys())
    ask_list, ask_err = _clean_ask_list(r2_json.get("ask") if act == "Ask" else [], allowed_ask)
    pred = {
        "id": item["id"],
        "input_sha256": input_sha256(item),
        "raw_sha256": raw_sha,
        "method": "standard_rag",
        "reading": str(item["reading"]),
        "unit": str(item["unit"]),
        "action": act,
        "reason": reason if reason in VALID_REASONS else ("conflict" if act == "Ask" else "agreement"),
        "ask": ask_list if act == "Ask" else [],
        "branches": _format_output_branches(r2_branches),
        "post": [],
        "error": ask_err if act == "Ask" else "",
    }
    return raw_log, pred


def resolve_all_legal_replies_from_frozen(item: dict[str, Any], frozen_pred: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic all-legal-reply resolver (0 LLM calls).

    Strictly called AFTER `requests.jsonl` is written to disk.
    Enumerates EVERY unique legal reply over public feasible worlds W projected onto `ask`,
    and evaluates each reply in a fresh isolated state using ONLY `frozen_pred["branches"]`.
    """
    if frozen_pred.get("action") != "Ask":
        return []
    ask = frozen_pred.get("ask") or []
    if not ask:
        return []

    feasible_worlds, _ = expand_public_registry(item)
    ask_sorted = sorted(ask)
    unique_replies: list[dict[str, str]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for w in feasible_worlds:
        if not all(k in w for k in ask_sorted):
            continue
        key = tuple((k, str(w[k])) for k in ask_sorted)
        if key not in seen:
            seen.add(key)
            unique_replies.append(dict(key))
    unique_replies.sort(key=lambda d: tuple((k, d[k]) for k in ask_sorted))

    frozen_branches = frozen_pred.get("branches") or []
    post_results: list[dict[str, Any]] = []
    for rep in unique_replies:
        # Fresh isolated filter per reply
        compat = [
            b for b in frozen_branches
            if isinstance(b, dict)
            and isinstance(b.get("facts"), dict)
            and all(str(b["facts"].get(k)) == v for k, v in rep.items())
        ]
        if not compat:
            post_results.append({"reply": rep, "action": "UNRESOLVED_EMPTY_BRANCHES", "refs": []})
            continue
        states = {b.get("state") for b in compat}
        refs = sorted({r for b in compat for r in (b.get("refs") or [])})
        if states == {"Pass"}:
            post_results.append({"reply": rep, "action": "Pass", "refs": refs})
        elif states == {"Fail"}:
            post_results.append({"reply": rep, "action": "Fail", "refs": refs})
        elif "gap" in states:
            post_results.append({"reply": rep, "action": "Review", "reason": "missing_rule", "refs": refs})
        else:
            post_results.append({"reply": rep, "action": "CONFLICT", "refs": refs})
    return post_results
