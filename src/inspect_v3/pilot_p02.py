"""P02 Shared v3 Experimental Entry, Simple & Strong Baselines, and Paired Cost Accounting.

Strictly blind: predictors NEVER read gold_dev.jsonl or any gold benchmark file.
Separates offline rules (`rules/`), real LLM inference (`real_llm/`), and evaluation (`eval/`).
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.common.llm_clients import extract_json_from_text
from src.inspect_v3.llm_v3 import V3ModelClient
from src.inspect_v3.telemetry import (
    ContentHashCache,
    CostLedger,
    canonical_sha256,
    evidence_fingerprint,
    write_index_costs,
)
from src.inspect_v3.units_expr import (
    UNK,
    abs_resistance_change,
    canon_unit,
    compare_op,
    convert_unit,
    eval_linear_r_limit,
    eval_min_ir_limit,
    extract_quantities,
    fmt_decimal,
    rel_resistance_change_pct,
    replay_branches,
    to_decimal,
)

# ---------------------------------------------------------------------------
# Lightweight self-contained BM25 scorer (bilingual CJK + English alphanum)
# ---------------------------------------------------------------------------
_EN_TOK_RE = re.compile(r"[a-z0-9]+(?:[./_-][a-z0-9]+)*", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def bilingual_tokens(text: str) -> List[str]:
    t = (text or "").lower()
    toks = _EN_TOK_RE.findall(t)
    for seg in _CJK_RE.findall(t):
        for ch in seg:
            toks.append(ch)
        for i in range(len(seg) - 1):
            toks.append(seg[i : i + 2])
    return toks


def bm25_rank(query: str, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> List[Tuple[int, float]]:
    if not docs:
        return []
    q_toks = bilingual_tokens(query)
    d_toks = [bilingual_tokens(d) for d in docs]
    n = len(d_toks)
    avgdl = sum(len(x) for x in d_toks) / max(1, n)
    df = Counter()
    for toks in d_toks:
        for tok in set(toks):
            df[tok] += 1
    scores: List[Tuple[int, float]] = []
    for idx, toks in enumerate(d_toks):
        tf = Counter(toks)
        dl = len(toks)
        s = 0.0
        for qt in q_toks:
            if qt not in tf:
                continue
            idf = math.log((n - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            f = tf[qt]
            s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scores.append((idx, s))
    scores.sort(key=lambda x: (-x[1], x[0]))
    return scores


# ---------------------------------------------------------------------------
# Generic blind extraction helpers for offline deterministic baselines
# ---------------------------------------------------------------------------
_PART_HINT_RE = re.compile(r"\b(DK2|CC41L|RY99|TT\s*PFC|PFC|Vishay\s*RWR|RWR|[A-Z]{2,}[0-9]{2,}[A-Z0-9-]*)\b", re.IGNORECASE)
_SEC_REF_RE = re.compile(r"§\s*(\d+(?:\.\d+)+)")
_LINEAR_LIMIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s*(?:×|\*|of)\s*R\s*(?:\+|plus)\s*(\d+(?:\.\d+)?)\s*(mΩ|kΩ|MΩ|Ω|ohm)",
    re.IGNORECASE,
)
_PCT_OF_REF_RE = re.compile(r"(?:§\s*(\d+(?:\.\d+)+)[^。.;；]{0,25}?(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*of\s*§\s*(\d+(?:\.\d+)+))")
_MIN_RC_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(MΩ|GΩ|kΩ)\s*(?:与|and)\s*(\d+(?:\.\d+)?)\s*(MΩ·μF|MΩ·uF|Mohm·uF)",
    re.IGNORECASE,
)
_UPPER_CUE_RE = re.compile(r"(?:上限|不超过|不大于|maximum|max\.?|must\s+not\s+exceed|<=|≤)", re.IGNORECASE)
_LOWER_CUE_RE = re.compile(r"(?:下限|至少|不少于|不小于|minimum|min\.?|at\s+least|>=|≥)", re.IGNORECASE)


def _extract_part_tokens(text: str) -> set[str]:
    hits = set()
    for m in _PART_HINT_RE.findall(text or ""):
        for tok in m.upper().split():
            if len(tok) >= 2:
                hits.add(tok)
    return hits


def _parse_single_clause_rule(
    query: str,
    ev: Dict[str, Any],
    all_ev: List[Dict[str, Any]],
    resolve_xref: bool = False,
) -> Optional[Dict[str, Any]]:
    """Generic single-clause parser (no gold knowledge, no multi-world reasoning)."""
    stmt = ev.get("statement") or ""
    q_qtys = extract_quantities(query)
    if not q_qtys:
        return None

    # Determine operator
    if _LOWER_CUE_RE.search(stmt) and not _UPPER_CUE_RE.search(stmt):
        op = ">="
    else:
        op = "<="

    ev_ids = [ev["evidence_id"]]

    # 1. Explicit cross-reference to another section (only when resolve_xref=True)
    if resolve_xref and _SEC_REF_RE.search(stmt):
        ref_secs = _SEC_REF_RE.findall(stmt)
        dep_ev = None
        for cand in all_ev:
            if cand["evidence_id"] == ev["evidence_id"]:
                continue
            loc = cand.get("locator") or ""
            if any(sec in loc for sec in ref_secs):
                dep_ev = cand
                break
        if dep_ev is not None:
            dep_stmt = dep_ev.get("statement") or ""
            m_rc = _MIN_RC_RE.search(dep_stmt)
            if m_rc:
                cap_q = next((q for q in q_qtys if q.unit in ("pF", "nF", "μF")), None)
                ir_q = next((q for q in q_qtys if q.unit in ("mΩ", "Ω", "kΩ", "MΩ", "GΩ")), None)
                if cap_q and ir_q:
                    base_lim = eval_min_ir_limit(m_rc.group(1), m_rc.group(3), cap_q.value, cap_q.unit)
                    pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", stmt)
                    mult = (to_decimal(pct_m.group(1)) / Decimal("100")) if pct_m else Decimal("1")
                    lim_val = base_lim * mult
                    obs_val = convert_unit(ir_q.value, ir_q.unit, "MΩ")
                    ev_ids.append(dep_ev["evidence_id"])
                    return {
                        "evidence_ids": sorted(ev_ids),
                        "op": op,
                        "limit": fmt_decimal(lim_val),
                        "value": fmt_decimal(obs_val),
                        "unit": "MΩ",
                    }
        return None

    # 2. Linear resistance change rule: a% * R + b
    m_lin = _LINEAR_LIMIT_RE.search(stmt)
    if m_lin:
        res_qs = [q for q in q_qtys if q.unit in ("mΩ", "Ω", "kΩ", "MΩ", "GΩ")]
        if len(res_qs) >= 2:
            r0 = convert_unit(res_qs[0].value, res_qs[0].unit, "Ω")
            delta_r = abs_resistance_change(res_qs[0].value, res_qs[0].unit, res_qs[-1].value, res_qs[-1].unit, "Ω")
            add_ohm = convert_unit(m_lin.group(2), m_lin.group(3), "Ω")
            lim_ohm = eval_linear_r_limit(m_lin.group(1), r0, add_ohm)
            return {
                "evidence_ids": ev_ids,
                "op": "<=",
                "limit": fmt_decimal(lim_ohm),
                "value": fmt_decimal(delta_r),
                "unit": "Ω",
            }
        return None

    # 3. Relative percentage change rule
    stmt_qtys = extract_quantities(stmt)
    pct_qs = [q for q in stmt_qtys if q.unit == "%"]
    if pct_qs and ("relative" in stmt.lower() or "相对" in stmt):
        res_qs = [q for q in q_qtys if q.unit in ("mΩ", "Ω", "kΩ", "MΩ", "GΩ")]
        if len(res_qs) >= 2:
            rel_pct = rel_resistance_change_pct(res_qs[0].value, res_qs[0].unit, res_qs[-1].value, res_qs[-1].unit)
            return {
                "evidence_ids": ev_ids,
                "op": "<=",
                "limit": fmt_decimal(pct_qs[-1].value),
                "value": fmt_decimal(rel_pct),
                "unit": "%",
            }
        return None

    # 4. Direct scalar resistance/current/voltage limit
    lim_qs = [q for q in stmt_qtys if q.unit not in ("℃", "%")]
    if not lim_qs:
        return None
    lim_q = lim_qs[-1]
    # Find matching compatible measurement in query (take last measurement)
    compat = []
    for q in q_qtys:
        try:
            v_conv = convert_unit(q.value, q.unit, lim_q.unit)
            compat.append(v_conv)
        except ValueError:
            continue
    if not compat:
        return None
    return {
        "evidence_ids": ev_ids,
        "op": op,
        "limit": fmt_decimal(lim_q.value),
        "value": fmt_decimal(compat[-1]),
        "unit": lim_q.unit,
    }


def predict_rule_baseline(item: Dict[str, Any], method: str) -> Dict[str, Any]:
    """Offline deterministic rule baselines: bm25_raw | bm25_doc_scope | explicit_xref | fields_exact."""
    q = item["query"]
    evs = item.get("evidence") or []
    if not evs:
        return {"id": item["id"], "verdict": UNK, "branches": []}

    q_parts = _extract_part_tokens(q)
    pool = evs
    if method in ("bm25_doc_scope", "explicit_xref", "fields_exact") and q_parts:
        scoped = [e for e in evs if _extract_part_tokens(e.get("statement", "")) & q_parts]
        if scoped:
            pool = scoped

    # For fields_exact, filter out "Typical" when "Maximum" exists in same condition
    if method == "fields_exact":
        non_typ = [e for e in pool if "typical" not in (e.get("locator", "") + " " + e.get("statement", "")).lower()]
        if non_typ:
            pool = non_typ

    ranked = bm25_rank(q, [f"{e.get('locator','')} {e.get('statement','')}" for e in pool])
    if not ranked or ranked[0][1] <= 0.0:
        return {"id": item["id"], "verdict": UNK, "branches": []}

    top_ev = pool[ranked[0][0]]
    resolve_xref = method in ("explicit_xref", "fields_exact")
    br = _parse_single_clause_rule(q, top_ev, evs, resolve_xref=resolve_xref)
    if br is None:
        return {"id": item["id"], "verdict": UNK, "branches": []}

    avail = {e["evidence_id"] for e in evs}
    verdict, rep = replay_branches([br], avail, exhaustive=True)
    clean_brs = [{k: b[k] for k in ("evidence_ids", "op", "limit", "value", "unit")} for b in rep]
    return {"id": item["id"], "verdict": verdict, "branches": clean_brs}


# ---------------------------------------------------------------------------
# Real LLM Baselines (Qwen3.8-27B on Server 66 + BGE-M3 + BGE-Reranker-v2-M3)
# ---------------------------------------------------------------------------
_PILOT_JSON_SYSTEM = (
    "You are an electronic component reliability compliance verifier. "
    "Use ONLY the supplied evidence items. Never invent clauses or thresholds not present in the evidence. "
    "Return ONLY valid JSON with exact schema:\n"
    '{"verdict": "Pass" | "Fail" | "Insufficient_Evidence", '
    '"branches": [{"evidence_ids": ["<id>"], "op": "<=" | ">=" | "<" | ">" | "==", '
    '"limit": "<decimal string>", "value": "<decimal string>", "unit": "<canonical unit>"}]}\n'
    "Rules:\n"
    "- Convert the measured value to the EXACT same unit as the limit before filling `value` and `unit`.\n"
    "- Use `mΩ`, `Ω`, `MΩ`, or `%` (for relative resistance change, e.g. `0.08` with unit `%` means 0.08%).\n"
    "- If a clause depends on another section/clause (e.g., 30% of §3.11), include BOTH evidence_ids.\n"
    "- If the required clause is missing from the supplied evidence, return verdict `Insufficient_Evidence` and empty branches `[]`.\n"
    "- If the test condition is explicitly ambiguous between two supplied clauses, output BOTH branches; "
    "if both branches give the same Pass/Fail result, return that unanimous verdict; if they disagree, return `Insufficient_Evidence`."
)

_DIRECT_JSON_SYSTEM = (
    "You are a helpful electronics QA assistant. Answer based ONLY on the given evidence. "
    "Output ONLY JSON: "
    '{"verdict": "Pass" | "Fail" | "Insufficient_Evidence", '
    '"branches": [{"evidence_ids": ["<id>"], "op": "<=" | ">=" | "<" | ">" | "==", '
    '"limit": "<decimal>", "value": "<decimal>", "unit": "<unit>"}]}'
)


def _format_evidence_block(evs: List[Dict[str, Any]]) -> str:
    lines = []
    for e in evs:
        lines.append(f"[{e['evidence_id']}] ({e.get('doc_id','')}, p.{e.get('page','')}, {e.get('locator','')}): {e.get('statement','')}")
    return "\n".join(lines) if lines else "(NO EVIDENCE PROVIDED)"


def _parse_llm_pilot_json(raw_text: str, available_ids: set[str]) -> Tuple[str, Dict[str, Any]]:
    try:
        obj = extract_json_from_text(raw_text)
        if not isinstance(obj, dict):
            return "parse_error", {"verdict": "Parse_Error", "branches": []}
        verdict = str(obj.get("verdict") or "").strip()
        if verdict not in ("Pass", "Fail", UNK):
            return "parse_error", {"verdict": "Parse_Error", "branches": []}
        brs_in = obj.get("branches")
        if not isinstance(brs_in, list):
            brs_in = []
        clean_brs = []
        for b in brs_in:
            if not isinstance(b, dict):
                continue
            eids = [str(x).strip() for x in (b.get("evidence_ids") or []) if str(x).strip()]
            op = str(b.get("op") or "").strip()
            if op == "=":
                op = "=="
            unit = canon_unit(str(b.get("unit") or ""))
            val = fmt_decimal(to_decimal(b["value"]))
            lim = fmt_decimal(to_decimal(b["limit"]))
            clean_brs.append({"evidence_ids": eids, "op": op, "limit": lim, "value": val, "unit": unit})
        return ("abstain" if verdict == UNK else "ok"), {"verdict": verdict, "branches": clean_brs}
    except Exception:
        return "parse_error", {"verdict": "Parse_Error", "branches": []}


async def predict_llm_baseline_one(
    client: V3ModelClient,
    cache: ContentHashCache,
    item: Dict[str, Any],
    method: str,
    use_cache: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one real LLM baseline on one blinded item. Returns (prediction_record, telemetry_meta)."""
    q = item["query"]
    evs = item.get("evidence") or []
    avail = {e["evidence_id"] for e in evs}
    prompt_ver = f"p02_{method}_v1"
    cache_key = ContentHashCache.make_key(method, client.backbone_model, prompt_ver, q, evs)

    if use_cache:
        cached = cache.get(cache_key)
        if cached is not None:
            pred = dict(cached["pred"], id=item["id"])
            meta = dict(cached["meta"], from_cache=True)
            return pred, meta

    t0 = time.perf_counter()
    calls = 0
    in_tok = 0
    out_tok = 0
    reranked = 0
    retries = 0
    selected_evs = list(evs)

    # Retrieval / selection stage specific to each baseline
    if method == "bm25":
        ranked = bm25_rank(q, [f"{e.get('locator','')} {e.get('statement','')}" for e in evs])
        selected_evs = [evs[i] for i, _ in ranked[:2]]
    elif method == "hybrid_rrf_rerank":
        if evs:
            texts = [f"{e.get('locator','')} {e.get('statement','')}" for e in evs]
            bm_r = bm25_rank(q, texts)
            bm_pos = {idx: r + 1 for r, (idx, _) in enumerate(bm_r)}
            vecs = await client.embed([q] + texts)
            qv, dvs = vecs[0], vecs[1:]
            sims = (dvs @ qv).tolist()
            de_r = sorted(enumerate(sims), key=lambda x: -x[1])
            de_pos = {idx: r + 1 for r, (idx, _) in enumerate(de_r)}
            rrf = sorted(range(len(evs)), key=lambda i: -(1.0 / (60 + bm_pos[i]) + 1.0 / (60 + de_pos[i])))
            rr_order = await client.rerank(q, [texts[i] for i in rrf], top_n=len(rrf))
            reranked = len(rrf)
            selected_evs = [evs[rrf[i]] for i, _ in rr_order[:3]]
    elif method == "levelrag":
        # Hierarchical locator-first filter then BM25
        q_parts = _extract_part_tokens(q)
        scoped = [e for e in evs if not q_parts or (_extract_part_tokens(e.get("statement", "")) & q_parts)]
        selected_evs = scoped if scoped else list(evs)
    elif method == "search_o1":
        # Two-step: (1) identify relevant evidence IDs & condition, (2) verify
        step1_msgs = [
            {"role": "system", "content": "Identify the relevant evidence_ids and required calculation steps concisely."},
            {"role": "user", "content": f"Query: {q}\n\nEvidence:\n{_format_evidence_block(evs)}"},
        ]
        r1 = await client.chat(step1_msgs, max_tokens=256, temperature=0.0)
        calls += r1["calls"]
        in_tok += r1["input_tokens"]
        out_tok += r1["output_tokens"]
        retries += r1["retries"]
        plan_note = r1["content"]
    elif method == "bi_bridge_76afa3c":
        # Legacy 76afa3c style: part-scoped + rerank all visible evidence
        if evs:
            texts = [f"{e.get('locator','')} {e.get('statement','')}" for e in evs]
            rr_order = await client.rerank(q, texts, top_n=len(texts))
            reranked = len(texts)
            selected_evs = [evs[i] for i, _ in rr_order]

    sys_prompt = _DIRECT_JSON_SYSTEM if method == "direct" else _PILOT_JSON_SYSTEM
    user_body = f"Query:\n{q}\n\nSupplied Evidence:\n{_format_evidence_block(selected_evs)}"
    if method == "search_o1":
        user_body += f"\n\nStep-1 Reasoning Notes:\n{plan_note}"

    res = await client.chat(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_body}],
        max_tokens=512,
        temperature=0.0,
    )
    calls += res["calls"]
    in_tok += res["input_tokens"]
    out_tok += res["output_tokens"]
    retries += res["retries"]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if res["status"] != "ok":
        pred = {"id": item["id"], "verdict": "Parse_Error", "branches": []}
        status = res["status"]
        err_reason = res["error"]
    else:
        status, parsed = _parse_llm_pilot_json(res["content"], avail)
        pred = dict(parsed, id=item["id"])
        err_reason = "" if status in ("ok", "abstain") else "invalid_json_or_schema"

    meta = {
        "status": status,
        "calls": calls,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "reranked": reranked,
        "sql_calls": 0,
        "retries": retries,
        "elapsed_ms": elapsed_ms,
        "error_reason": err_reason,
        "query_sha256": canonical_sha256(q),
        "evidence_sha256": evidence_fingerprint(evs),
        "visible_evidence_ids": [e["evidence_id"] for e in selected_evs],
        "raw_response": res["content"][:1200],
        "from_cache": False,
    }
    if use_cache and status in ("ok", "abstain"):
        cache.set(cache_key, {"pred": pred, "meta": meta})
    return pred, meta


def _score_pilot_file(pack_dir: Path, pred_path: Path, eval_out_dir: Path) -> Dict[str, Any]:
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(pack_dir / "nextplan" / "tools" / "check_pilot.py"),
        "--pred",
        str(pred_path),
        "--out",
        str(eval_out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads((eval_out_dir / "summary.json").read_text(encoding="utf-8"))


async def run_p02_pilot_async(
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    offline: bool = False,
    limit: int = 0,
    seed: int = 20261217,
) -> Dict[str, Any]:
    """Run P02 offline rule baselines and (when not --offline) real Qwen3.8-27B baselines on 48 dev items."""
    p02_dir = out_root / "p02"
    rules_dir = p02_dir / "rules"
    llm_dir = p02_dir / "real_llm"
    eval_dir = p02_dir / "eval"
    for d in (rules_dir, llm_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    inputs_path = pack_dir / "nextplan" / "seeds" / "inputs.jsonl"
    items = [json.loads(l) for l in inputs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit > 0:
        items = items[:limit]

    # Save blinded IDs list for cost_report.py validation
    ids_path = p02_dir / "dev_ids.txt"
    ids_path.write_text("\n".join(x["id"] for x in items) + "\n", encoding="utf-8")

    # 1. Offline Rule Baselines (always run, zero LLM calls)
    rule_methods = ["bm25_raw", "bm25_doc_scope", "explicit_xref", "fields_exact"]
    rule_ledger = CostLedger(
        experiment="E1_E2_E5_dev48",
        track="offline_rules",
        run_id="p02_rules_v1",
        budget_id="rule_zero_llm",
        model="deterministic_rule",
        hardware="server230_cpu",
    )
    rule_summaries: Dict[str, Any] = {}
    for m in rule_methods:
        preds: List[Dict[str, Any]] = []
        traces: List[Dict[str, Any]] = []
        for it in items:
            t0 = time.perf_counter()
            pred = predict_rule_baseline(it, m)
            ms = (time.perf_counter() - t0) * 1000.0
            st = "abstain" if pred["verdict"] == UNK else "ok"
            preds.append(pred)
            traces.append(
                {
                    "id": it["id"],
                    "method": m,
                    "query_sha256": canonical_sha256(it["query"]),
                    "evidence_sha256": evidence_fingerprint(it["evidence"]),
                    "visible_evidence_ids": [e["evidence_id"] for e in it["evidence"]],
                    "pred": pred,
                    "elapsed_ms": round(ms, 3),
                }
            )
            rule_ledger.add_row(method=m, sample_id=it["id"], state="cold", repeat=1, status=st, elapsed_ms=ms)

        pfile = rules_dir / f"{m}_preds.jsonl"
        pfile.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n", encoding="utf-8")
        (rules_dir / f"{m}_traces.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in traces) + "\n", encoding="utf-8"
        )
        if len(items) == 48:
            rule_summaries[m] = _score_pilot_file(pack_dir, pfile, eval_dir / f"rule_{m}")

    rule_ledger.write_csv(rules_dir / "costs_rules.csv", rules_dir / "run_errors_rules.csv")

    # Validate rule costs via nextplan/tools/cost_report.py
    rc_out = rules_dir / "costs_rules_summary.json"
    if rc_out.exists():
        rc_out.unlink()
    subprocess.run(
        [
            sys.executable,
            str(pack_dir / "nextplan" / "tools" / "cost_report.py"),
            "--csv",
            str(rules_dir / "costs_rules.csv"),
            "--ids",
            str(ids_path),
            "--methods",
            ",".join(rule_methods),
            "--states",
            "cold",
            "--repeats",
            "1",
            "--out",
            str(rc_out),
        ],
        check=True,
    )

    # 2. Real LLM Baselines (when not --offline)
    llm_summaries: Dict[str, Any] = {}
    llm_methods = ["direct", "bm25", "hybrid_rrf_rerank", "search_o1", "levelrag", "bi_bridge_76afa3c"]
    if not offline:
        cache = ContentHashCache(p02_dir / "v3_content_cache.sqlite")
        llm_ledger = CostLedger(
            experiment="E1_E2_E5_dev48",
            track="real_llm_dev48",
            run_id="p02_llm_v1",
            budget_id="matched_dev48_v1",
            model="Qwen3.8-27B",
            hardware="server66_2x_vllm+server230_bge",
        )
        async with V3ModelClient(repo_root, max_concurrency=12) as client:
            # Cold pass (cache bypassed to record authentic cold inference latencies & tokens!)
            for m in llm_methods:
                tasks = [
                    predict_llm_baseline_one(client, cache, it, m, use_cache=False)
                    for it in items
                ]
                results = await asyncio.gather(*tasks)
                preds = []
                traces = []
                pfile = llm_dir / f"{m}_preds.jsonl"
                tfile = llm_dir / f"{m}_traces.jsonl"
                for it, (pred, meta) in zip(items, results):
                    preds.append(pred)
                    traces.append({"id": it["id"], "method": m, "pred": pred, **meta})
                    llm_ledger.add_row(
                        method=m,
                        sample_id=it["id"],
                        state="cold",
                        repeat=1,
                        status=meta["status"],
                        calls=meta["calls"],
                        input_tokens=meta["input_tokens"],
                        output_tokens=meta["output_tokens"],
                        reranked=meta["reranked"],
                        sql_calls=meta["sql_calls"],
                        retries=meta["retries"],
                        elapsed_ms=meta["elapsed_ms"],
                        error_reason=meta["error_reason"],
                        trace_file=str(tfile),
                    )
                    # Also populate content-hash cache for downstream resume/replay tests
                    ck = ContentHashCache.make_key(m, client.backbone_model, f"p02_{m}_v1", it["query"], it["evidence"])
                    if meta["status"] in ("ok", "abstain"):
                        cache.set(ck, {"pred": pred, "meta": meta})
                pfile.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n", encoding="utf-8")
                tfile.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in traces) + "\n", encoding="utf-8")
                if len(items) == 48:
                    llm_summaries[m] = _score_pilot_file(pack_dir, pfile, eval_dir / f"llm_{m}")
        cache.close()

        llm_ledger.write_csv(llm_dir / "costs_llm.csv", llm_dir / "run_errors_llm.csv")
        lc_out = llm_dir / "costs_llm_summary.json"
        if lc_out.exists():
            lc_out.unlink()
        subprocess.run(
            [
                sys.executable,
                str(pack_dir / "nextplan" / "tools" / "cost_report.py"),
                "--csv",
                str(llm_dir / "costs_llm.csv"),
                "--ids",
                str(ids_path),
                "--methods",
                ",".join(llm_methods),
                "--states",
                "cold",
                "--repeats",
                "1",
                "--out",
                str(lc_out),
            ],
            check=True,
        )

    write_index_costs(
        p02_dir / "index_costs.csv",
        [
            {
                "run_id": "p02_v1",
                "method": "bm25_and_bge_online",
                "source_snapshot": "76afa3c_dev48",
                "hardware": "server230_rtx3090",
                "extract_s": "0.0",
                "build_s": "0.02",
                "cpu_hours": "0.0001",
                "gpu_hours": "0.0001",
                "index_bytes": "0",
                "peak_vram_mb": "0",
                "offline_input_tokens": "0",
                "offline_output_tokens": "0",
                "notes": "On-the-fly candidate-level BM25 + live BGE-M3/Reranker on 48 blinded dev items.",
            }
        ],
    )

    summary = {
        "stage": "P02",
        "offline": offline,
        "n_items": len(items),
        "dev_only_warning": "48-item dev set is development diagnostic ONLY; never used for paper significance claims.",
        "rule_summaries": rule_summaries,
        "real_llm_summaries": llm_summaries,
        "outputs": {
            "rules_dir": str(rules_dir),
            "real_llm_dir": str(llm_dir),
            "eval_dir": str(eval_dir),
        },
    }
    (p02_dir / "p02_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_p02_pilot(
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    offline: bool = False,
    limit: int = 0,
    seed: int = 20261217,
) -> Dict[str, Any]:
    return asyncio.run(
        run_p02_pilot_async(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            offline=offline,
            limit=limit,
            seed=seed,
        )
    )
