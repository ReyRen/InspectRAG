"""P5 Step 3 & Step 4: Pre-Screening Design Freeze + Strict Structural Candidate Screening.

CRITICAL ORDER ENFORCED IN CODE:
1. `write_design_freeze()` MUST run BEFORE `screen_candidates()` opens ANY non-dev page.
2. `screen_candidates()` inspects ONLY `not_reached` (5 clusters, 6 ZH docs) and
   `budget_no_locator` (2 clusters, 3 EN docs) in strict ascending `(tier, cluster, doc_id, page, block_idx)`
   order using pure structural table criteria — NEVER running any solver or LLM to select tables!
3. `review_queue.csv` is generated with BLANK human reviewer/signature columns. NEVER fabricates
   human reviewer identities or signs off independent reviews.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.inspect_focus.p5.common import (
    P5_SEED,
    P5_VERSION,
    SpanAwareTableParser,
    canon,
    prompt_bundle_metadata,
    sha256_file_lf,
    sha256_text,
)
from src.inspect_focus.p5.preflight import BASELINE_SNAPSHOT, _git_head, _read_csv, _write_csv
from src.inspect_focus.p5.truth import need

SOURCE_SCREEN_HEADER = [
    "order", "tier", "cluster", "doc_id", "version_sha256", "pages", "blocks",
    "scope_basis", "table_dependencies", "legacy_check", "p4_check", "near_duplicate_check",
    "independent_review_status", "C1_eligible", "C2_eligible", "C3_eligible",
    "swap_eligible", "nested_eligible", "E1_eligible", "decision", "reason", "locked_at",
]

REVIEW_QUEUE_HEADER = [
    "record_id", "freeze", "family", "case_id", "reviewer_id", "role", "doc_version",
    "locator", "scope_basis", "worlds_hash", "op_unit_limit", "dependencies",
    "equivalent_sources", "mask_recoverability", "field_set", "cost_basis",
    "independent_action", "missing_proof", "disagreement", "adjudication_id",
    "record_sha256", "signed_at",
]

_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_LIMIT_HEADER_CUE_RE = re.compile(
    r"(max|maximum|limit|漏电|泄漏|电流|电压|电阻|电感|电容|阻抗|损耗|正切|击穿|耐压|接触|绝缘|功耗|温升|dcl|esr|df|ir|v_r|vrrm|vf|if|irrm|≤|<=|不大于|不超过|最大)",
    re.IGNORECASE,
)
_DIM_ONLY_CUE_RE = re.compile(
    r"^(dimensions?|outline|mechanical|外形|安装尺寸|封装尺寸|引脚尺寸|重量|mass|weight|marking|印字|订货|ordering|part\s*numbering)$",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(r"(μA|µA|uA|mA|nA|A|mV|kV|V|mΩ|kΩ|MΩ|GΩ|Ω|pF|nF|μF|µF|uF|mH|μH|uH|nH|Hz|kHz|MHz|GHz|W|mW|°C|℃|%|dB|ns|μs|ms|s)", re.IGNORECASE)


def write_design_freeze(repo: Path, run_dir: Path, protocol_path: Path | None = None) -> dict[str, Any]:
    """First freeze (docs/02_选材与冻结.md §2): lock protocol, prompts, rules, and frame BEFORE screening."""
    repo = repo.resolve()
    run_dir = run_dir.resolve()
    frame_json = run_dir / "preflight" / "frame" / "selection_frame.json"
    need(frame_json.is_file(), "Run `preflight` before freezing design")

    prompts_meta = prompt_bundle_metadata()
    protocol_obj: dict[str, Any] = {}
    protocol_sha = ""
    if protocol_path and protocol_path.is_file():
        protocol_obj = json.loads(protocol_path.read_text(encoding="utf-8"))
        protocol_sha = sha256_file_lf(protocol_path)

    ts = datetime.now(timezone.utc).isoformat()
    freeze_core = {
        "freeze_stage": "STAGE1_DESIGN_AND_PRE_SCREENING_FREEZE",
        "formal_test_frozen": False,
        "independent_dual_review_completed": False,
        "version": P5_VERSION,
        "seed": P5_SEED,
        "baseline_snapshot": BASELINE_SNAPSHOT,
        "actual_git_head": _git_head(repo),
        "protocol_sha256": protocol_sha,
        "selection_frame_sha256": sha256_file_lf(frame_json),
        "prompts_bundle_sha256": prompts_meta["bundle_sha256"],
        "prompts_sha256": prompts_meta["sha256"],
        "generation_budget": {
            "backbone": "Qwen3.8-27B",
            "temperature": 0.0,
            "rounds_per_input": 2,
            "max_output_tokens_per_round": 4096,
            "reply_resolution_llm_calls": 0,
        },
        "retrieval_settings": {
            "same_language_all_normative_pages": True,
            "exclude_mechanism_books": True,
            "top_pages": 4,
            "characters_per_page": 8000,
            "characters_per_page_note": "Calibrated on DEV CLR69 with unified span-aware compact table renderer (en_manual_007 p.8 = 7186 chars; 2400 truncated 14/14 and 6000 truncated 2/14 rows) and frozen uniformly at 8000 prior to any non-dev screening per docs/03_原文与对照.md.",
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
        },
        "screening_order": ["not_reached", "budget_no_locator"],
        "unscheduled_tiers": ["screened_or_located"],
        "excluded_tiers": ["excluded_p4_family"],
        "primary_sort_keys": ["tier", "source_cluster", "doc_id", "page", "block_idx", "row", "column"],
        "primary_price": "unit",
        "primary_endpoints": {
            "C1": "U, D, B, D_known all verified (action + complete proof) + U all legal replies correct",
            "C2": "P, U, F all verified (action + complete proof) + P/F zero ask + U all legal replies correct",
            "C3": "all large-scope ambiguous Q representatives verified + minimum cost; swap/loss/nested separate",
            "E1": "A, B, U, P, F solve rate over same-language full normative BM25; Q_anchor separate",
        },
        "stop_rules": [
            "Do not fabricate human reviewer signatures or run formal blind-test predictions before dual independent review.",
            "Do not peek at solver outcomes, SWAP existence, or method winners to choose candidate tables.",
            "If exact and greedy tie, withdraw algorithmic superiority claim.",
            "If no new table exhibits dynamic swap-then-loss, retain fewer-fields evidence and withdraw cross-table swap claim.",
        ],
    }
    freeze_id = "P5-DESIGN-" + sha256_text(canon(freeze_core))[:12]
    freeze_doc = dict(
        freeze_id=freeze_id,
        locked_at_utc=ts,
        **freeze_core,
        prompts_verbatim=prompts_meta["prompts"],
        protocol_snapshot=protocol_obj,
    )
    (run_dir / "freeze.json").write_text(json.dumps(freeze_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return freeze_doc


def _extract_numeric_token(cell_text: str) -> str | None:
    s = (cell_text or "").strip()
    s = re.sub(r"^[≤<]\s*", "", s)
    s = re.sub(r"\s*(μA|µA|uA|mA|nA|A|mV|kV|V|mΩ|kΩ|MΩ|GΩ|Ω|pF|nF|μF|µF|uF|mH|μH|uH|nH|W|mW|%)\s*$", "", s).strip()
    if _NUM_RE.match(s):
        return s
    return None


def _analyze_html_table_structure(html: str, preceding_text: str) -> dict[str, Any]:
    """Pure structural analysis of one HTML table block (ZERO solver or method evaluation!)."""
    parser = SpanAwareTableParser()
    parser.feed(html)
    rows = parser.rows
    if len(rows) < 4:
        return {"candidate": False, "reason": "too_few_rows"}

    header_text = " ".join(c["text"] for r in rows[:2] for c in r)
    context_text = f"{preceding_text} {header_text}"
    if _DIM_ONLY_CUE_RE.search(header_text.strip()) and not _LIMIT_HEADER_CUE_RE.search(context_text):
        return {"candidate": False, "reason": "dimension_or_catalog_table"}

    # Inspect row lengths & find consistent data rows (>= 3 columns)
    data_rows: list[tuple[int, list[str]]] = []
    for r_i, row in enumerate(rows):
        if r_i == 0:
            continue
        texts = [c["text"] for c in row]
        if len(texts) >= 3:
            data_rows.append((r_i, texts))

    if len(data_rows) < 3:
        return {"candidate": False, "reason": "too_few_data_rows"}

    # Dominant column width among data rows
    width_counts: dict[int, int] = defaultdict(int)
    for _, texts in data_rows:
        width_counts[len(texts)] += 1
    dom_w, dom_cnt = max(width_counts.items(), key=lambda kv: (kv[1], kv[0]))
    if dom_w < 3 or dom_cnt < 3:
        return {"candidate": False, "reason": "inconsistent_or_narrow_columns"}

    aligned = [(ri, t) for ri, t in data_rows if len(t) == dom_w]

    # Identify numeric columns with >= 2 distinct positive numbers & non-numeric/key condition columns
    num_cols: list[tuple[int, list[str], int]] = []
    cond_cols: list[tuple[int, int]] = []
    for c_j in range(dom_w):
        col_vals = [t[c_j] for _, t in aligned]
        nums = [_extract_numeric_token(v) for v in col_vals]
        valid_nums = [x for x in nums if x is not None and float(x) > 0]
        distinct_vals = {v for v in col_vals if v and v not in ("-", "—", "–", "/")}
        if len(valid_nums) >= max(3, int(0.7 * len(aligned))):
            distinct_nums = sorted(set(valid_nums), key=lambda z: float(z))
            if len(distinct_nums) >= 2:
                num_cols.append((c_j, distinct_nums, len(valid_nums)))
        if 2 <= len(distinct_vals) <= max(2, len(aligned)):
            cond_cols.append((c_j, len(distinct_vals)))

    has_limit_cue = bool(_LIMIT_HEADER_CUE_RE.search(context_text))
    units_found = sorted(set(_UNIT_RE.findall(context_text)))

    if not num_cols or not has_limit_cue:
        return {"candidate": False, "reason": "no_clear_limit_columns_or_header_cue"}

    # Check structural multi-condition property:
    # Either (a) >=2 numeric limit columns across same row entities (row_key x col_condition -> limit),
    # OR (b) >=2 distinct non-trivial condition columns mapping to a limit column.
    row_key_distinct = len({t[0] for _, t in aligned if t[0]})
    multi_limit_cols = len(num_cols) >= 2 and row_key_distinct >= 2
    coarse_col_exists = any(2 <= d < len(aligned) for c_j, d in cond_cols if c_j > 0)

    if not (multi_limit_cols or (len(cond_cols) >= 2 and len(num_cols) >= 1)):
        return {"candidate": False, "reason": "single_condition_table_only"}

    # Check if any coarse column groups >=2 fine rows with different limits in any numeric column (pure structural check!)
    swap_structural = False
    coarse_col_idx: int | None = None
    if coarse_col_exists and num_cols:
        for c_j, d in cond_cols:
            if c_j == 0 or not (2 <= d < len(aligned)):
                continue
            by_coarse: dict[str, set[str]] = defaultdict(set)
            for _, t in aligned:
                val = _extract_numeric_token(t[num_cols[0][0]])
                if t[c_j] and val is not None:
                    by_coarse[t[c_j]].add(val)
            if any(len(lims) >= 2 for lims in by_coarse.values()):
                swap_structural = True
                coarse_col_idx = c_j
                break

    nested_structural = row_key_distinct >= 4 or (coarse_col_idx is not None and len({t[coarse_col_idx] for _, t in aligned}) >= 4)

    return {
        "candidate": True,
        "rows_total": len(rows),
        "aligned_rows": len(aligned),
        "dom_cols": dom_w,
        "header_preview": header_text[:180],
        "preceding_preview": preceding_text[:140],
        "units_found": units_found,
        "num_col_indices": [x[0] for x in num_cols],
        "distinct_limits_preview": num_cols[0][1][:8],
        "row_key_distinct": row_key_distinct,
        "multi_limit_cols": multi_limit_cols,
        "swap_structural": swap_structural,
        "coarse_col_idx": coarse_col_idx,
        "nested_structural": nested_structural,
    }


def _collect_legacy_doc_exposure(repo: Path) -> dict[str, dict[str, Any]]:
    """Collect legacy 450-sample page and numeric-limit fingerprints per doc_id for exposure.csv."""
    exp: dict[str, dict[str, Any]] = defaultdict(lambda: {"legacy_samples": 0, "legacy_pages": set(), "sample_ids": []})
    for lang in ("en", "zh"):
        p = repo / f"datasets/benchmark/inspect_rag_bench_{lang}.jsonl"
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            for doc_id in rec.get("gold_norm_docs") or []:
                exp[doc_id]["legacy_samples"] += 1
                if len(exp[doc_id]["sample_ids"]) < 10:
                    exp[doc_id]["sample_ids"].append(rec["sample_id"])
            for doc_id, pg in rec.get("gold_norm_pages") or []:
                exp[doc_id]["legacy_pages"].add(int(pg))
    return exp


def screen_candidates(repo: Path, run_dir: Path) -> dict[str, Any]:
    """Screen `not_reached` (5 clusters) and `budget_no_locator` (2 clusters) AFTER design freeze.

    Strictly obeys docs/02_选材与冻结.md:
    - Requires `freeze.json` to exist first.
    - Scans ONLY eligible (unblocked) pages in deterministic `(tier, cluster, doc_id, page, block_idx)` order.
    - Uses ONLY structural criteria (NEVER evaluates any solver, swap outcome, or model score).
    - Produces unreviewed review packet (`review_queue.csv` with blank human reviewer fields) + `DATA_STATUS.md`.
    """
    repo = repo.resolve()
    run_dir = run_dir.resolve()
    freeze_path = run_dir / "freeze.json"
    need(freeze_path.is_file(), "Design freeze (`freeze.json`) MUST be locked BEFORE screening candidate pages!")
    freeze_doc = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze_id = freeze_doc["freeze_id"]

    queue_rows = _read_csv(run_dir / "preflight/frame/document_queue.csv")
    elig_rows = _read_csv(run_dir / "preflight/frame/eligible_pages.csv")
    legacy_exp = _collect_legacy_doc_exposure(repo)

    # Group eligible pages by doc_id
    elig_by_doc: dict[str, list[int]] = defaultdict(list)
    for r in elig_rows:
        elig_by_doc[r["doc_id"]].append(int(r["page"]))
    for d in elig_by_doc:
        elig_by_doc[d].sort()

    # Write exposure.csv across all 24 pool documents
    exposure_rows: list[dict[str, Any]] = []
    for qr in queue_rows:
        d = qr["doc_id"]
        le = legacy_exp.get(d, {"legacy_samples": 0, "legacy_pages": set(), "sample_ids": []})
        exposure_rows.append({
            "tier": qr["tier"],
            "cluster": qr["source_cluster"],
            "doc_id": d,
            "version_sha256": qr["version_hash"],
            "p4_decision": qr["p4_decision"],
            "p1_total_pages": qr["p1_pages"],
            "legacy_sample_count": le["legacy_samples"],
            "legacy_gold_page_count": len(le["legacy_pages"]),
            "p4_locator_pages": qr["p4_locator_pages"] or "none",
            "exclude_entire_cluster": qr["exclude_entire_cluster"],
            "eligible_unblocked_pages": qr["remaining_pages"],
            "exposure_note": (
                "EXCLUDED_P4_CLUSTER"
                if qr["exclude_entire_cluster"] == "1"
                else ("NOT_SCHEDULED_EXPLORATORY_BACKUP" if qr["tier"] == "screened_or_located" else "LEGACY_450_TOUCHED_OTHER_PAGES_ONLY_SAME_SOURCE_NEW_CLAUSE")
            ),
        })
    _write_csv(run_dir / "exposure.csv", list(exposure_rows[0].keys()), exposure_rows)

    # Screen scheduled tiers ONLY (`not_reached` and `budget_no_locator`), strictly by cluster order
    scheduled_tiers = ("not_reached", "budget_no_locator")
    clusters_by_tier: dict[str, list[tuple[str, list[dict[str, str]]]]] = {t: [] for t in scheduled_tiers}
    by_tc: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for qr in queue_rows:
        if qr["tier"] in scheduled_tiers:
            by_tc[(qr["tier"], qr["source_cluster"])].append(qr)
    for t in scheduled_tiers:
        for (tier, cluster), docs in sorted(by_tc.items()):
            if tier == t:
                clusters_by_tier[t].append((cluster, sorted(docs, key=lambda x: x["doc_id"])))

    screen_rows: list[dict[str, Any]] = []
    family_registry: list[dict[str, Any]] = []
    review_queue_rows: list[dict[str, Any]] = []
    packet_dir = run_dir / "review_packet"
    packet_dir.mkdir(parents=True, exist_ok=True)
    locked_at = datetime.now(timezone.utc).isoformat()
    order_idx = 0
    fam_seq = 0

    for tier in scheduled_tiers:
        for cluster, docs in clusters_by_tier[tier]:
            cluster_candidates: list[dict[str, Any]] = []
            for drow in docs:
                doc_id = drow["doc_id"]
                elig_set = set(elig_by_doc.get(doc_id, []))
                doc_path = repo / "datasets" / "parsed_corpus" / doc_id[:2] / doc_id / "doc_structured.json"
                doc_data = json.loads(doc_path.read_text(encoding="utf-8-sig"))
                blocks = doc_data.get("blocks") or []

                # Group blocks by page for preceding-caption context
                by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for b in blocks:
                    if b.get("page") is not None:
                        by_page[int(b["page"])].append(b)

                for pg in sorted(elig_set):
                    pblocks = sorted(by_page.get(pg, []), key=lambda x: int(x.get("block_idx", 0)))
                    for bi, blk in enumerate(pblocks):
                        content = str(blk.get("content") or "")
                        if "<table" not in content.lower():
                            continue
                        prev_texts = [
                            re.sub(r"<[^>]+>", " ", str(pblocks[k].get("content") or "")).strip()
                            for k in range(max(0, bi - 2), bi)
                        ]
                        prev_ctx = " | ".join(t for t in prev_texts if t)[:240]
                        st = _analyze_html_table_structure(content, prev_ctx)
                        if not st.get("candidate"):
                            continue

                        # Structural tier priority per docs/02_选材与冻结.md §2:
                        # Priority 1: swap_structural + multi_limit_cols (all 3 structural capabilities)
                        # Priority 2: multi_limit_cols (C1/C2 + multi-field C3)
                        # Priority 3: general multi-condition table
                        prio = 1 if (st["swap_structural"] and st["multi_limit_cols"]) else (2 if st["multi_limit_cols"] else 3)
                        cluster_candidates.append({
                            "tier": tier,
                            "cluster": cluster,
                            "doc_id": doc_id,
                            "version_sha256": drow["version_hash"],
                            "page": pg,
                            "block_idx": int(blk.get("block_idx", 0)),
                            "priority": prio,
                            "analysis": st,
                            "html": content,
                            "prev_ctx": prev_ctx,
                        })

            # Sort strictly by priority first, then deterministic (doc_id, page, block_idx)
            cluster_candidates.sort(key=lambda x: (x["priority"], x["doc_id"], x["page"], x["block_idx"]))

            if not cluster_candidates:
                order_idx += 1
                screen_rows.append({
                    "order": order_idx,
                    "tier": tier,
                    "cluster": cluster,
                    "doc_id": ";".join(d["doc_id"] for d in docs),
                    "version_sha256": ";".join(d["version_hash"][:16] for d in docs),
                    "pages": "N/A",
                    "blocks": "N/A",
                    "scope_basis": "none_found",
                    "table_dependencies": "none",
                    "legacy_check": "eligible_pages_only",
                    "p4_check": "excluded_p4_clusters_removed",
                    "near_duplicate_check": "N/A",
                    "independent_review_status": "UNREVIEWED",
                    "C1_eligible": 0,
                    "C2_eligible": 0,
                    "C3_eligible": 0,
                    "swap_eligible": 0,
                    "nested_eligible": 0,
                    "E1_eligible": 0,
                    "decision": "EXCLUDED_NO_STRUCTURAL_TABLE",
                    "reason": "No eligible unblocked page contained a >=2-condition multi-limit upper-bound table with clear header cue",
                    "locked_at": locked_at,
                })
                continue

            # Pick 1 primary family per cluster (first by priority then ascending doc/page/block); log up to 3 alternates
            for rank_in_cluster, cand in enumerate(cluster_candidates[:4]):
                order_idx += 1
                is_primary = rank_in_cluster == 0
                st = cand["analysis"]
                c1_el = 1 if st["row_key_distinct"] >= 2 else 0
                c2_el = 1 if st["row_key_distinct"] >= 2 else 0
                c3_el = 1
                swap_el = 1 if st["swap_structural"] else 0
                nested_el = 1 if st["nested_structural"] else 0
                e1_el = 1 if (c1_el and c2_el) else 0

                if is_primary:
                    fam_seq += 1
                    fam_id = f"CAND_{tier.upper()[:4]}_{fam_seq:02d}_{cand['doc_id']}_p{cand['page']}_b{cand['block_idx']}"
                    decision = "CANDIDATE_PRIMARY_PENDING_DUAL_REVIEW"
                    reason = (
                        f"Structural priority {cand['priority']}: {st['aligned_rows']} rows x {st['dom_cols']} cols, "
                        f"units={','.join(st['units_found']) or 'inspect_raw'}, "
                        f"num_cols={st['num_col_indices']}, swap_struct={swap_el}, nested_struct={nested_el}. "
                        f"Awaiting 2 independent human reviewers before any formal freeze/prediction."
                    )
                    block_sha = sha256_text(cand["html"])
                    family_registry.append({
                        "family_id": fam_id,
                        "tier": tier,
                        "cluster": cluster,
                        "doc_id": cand["doc_id"],
                        "page": cand["page"],
                        "block_idx": cand["block_idx"],
                        "block_sha256": block_sha,
                        "aligned_rows": st["aligned_rows"],
                        "dom_cols": st["dom_cols"],
                        "units_found": ";".join(st["units_found"]),
                        "C1_eligible": c1_el,
                        "C2_eligible": c2_el,
                        "C3_eligible": c3_el,
                        "swap_eligible": swap_el,
                        "nested_eligible": nested_el,
                        "E1_eligible": e1_el,
                        "review_status": "PENDING_INDEPENDENT_DUAL_REVIEW",
                        "freeze_eligible": 0,
                    })

                    # Write human review packet markdown with verbatim table + blank review form
                    pkt_md = packet_dir / f"{fam_id}.md"
                    pkt_md.write_text(
                        f"# Independent Review Sheet — `{fam_id}`\n\n"
                        f"- **Status**: `PENDING_INDEPENDENT_DUAL_REVIEW` (NOT frozen, NOT run on models)\n"
                        f"- **Tier**: `{tier}` | **Cluster**: `{cluster}` | **Doc**: `{cand['doc_id']}`\n"
                        f"- **Locator**: `page={cand['page']}, block_idx={cand['block_idx']}` | **Block SHA-256**: `{block_sha}`\n"
                        f"- **Preceding context**: {cand['prev_ctx']}\n"
                        f"- **Header preview**: {st['header_preview']}\n"
                        f"- **Auto structural flags**: `rows={st['aligned_rows']}, cols={st['dom_cols']}, units={st['units_found']}, swap_struct={swap_el}, nested_struct={nested_el}`\n\n"
                        f"## Reviewer Checklist (Two Independent Reviewers Required — Do NOT Auto-Sign)\n"
                        f"1. Confirm original PDF/manual edition, units, operator (`<=` or `<`), and valid test procedure.\n"
                        f"2. Confirm whether multi-column values are mutually exclusive conditions (valid) or conjunctive requirements (exclude).\n"
                        f"3. Confirm zero cross-page footnote/near-duplicate leakage with legacy 450 samples or P4 clusters.\n"
                        f"4. Specify exact legal finite lot scope, askable fields, equivalent refs, and maskability for C1/C2/C3/E1.\n\n"
                        f"## Verbatim Parsed Block HTML\n\n```html\n{cand['html'][:6000]}\n```\n",
                        encoding="utf-8",
                    )

                    # Emit 2 blank reviewer rows + 1 blank adjudication slot in review_queue.csv
                    for role_name in ("reviewer_1", "reviewer_2"):
                        review_queue_rows.append({
                            "record_id": f"{fam_id}__{role_name}",
                            "freeze": freeze_id,
                            "family": fam_id,
                            "case_id": "FAMILY_LEVEL_TABLE_REVIEW",
                            "reviewer_id": "",
                            "role": role_name,
                            "doc_version": cand["version_sha256"],
                            "locator": f"{cand['doc_id']}:p{cand['page']}:b{cand['block_idx']}",
                            "scope_basis": "PENDING_HUMAN_VERIFICATION",
                            "worlds_hash": "",
                            "op_unit_limit": "",
                            "dependencies": "",
                            "equivalent_sources": "",
                            "mask_recoverability": "",
                            "field_set": "",
                            "cost_basis": "unit",
                            "independent_action": "",
                            "missing_proof": "",
                            "disagreement": "",
                            "adjudication_id": "",
                            "record_sha256": "",
                            "signed_at": "",
                        })
                else:
                    decision = "LOGGED_ALTERNATE_NOT_SELECTED_ONE_PER_CLUSTER"
                    reason = (
                        f"Cluster already has 1 primary candidate; alternate priority {cand['priority']} "
                        f"({st['aligned_rows']}x{st['dom_cols']}, p.{cand['page']} blk {cand['block_idx']}) logged for transparency."
                    )

                screen_rows.append({
                    "order": order_idx,
                    "tier": tier,
                    "cluster": cluster,
                    "doc_id": cand["doc_id"],
                    "version_sha256": cand["version_sha256"],
                    "pages": str(cand["page"]),
                    "blocks": str(cand["block_idx"]),
                    "scope_basis": "natural_table_segment_pending_review",
                    "table_dependencies": "check_footnotes_in_review_packet",
                    "legacy_check": "PASS_UNBLOCKED_PAGE",
                    "p4_check": "PASS_NON_P4_CLUSTER",
                    "near_duplicate_check": "PENDING_HUMAN_CROSS_DOC_CHECK",
                    "independent_review_status": "PENDING_DUAL_REVIEW",
                    "C1_eligible": c1_el,
                    "C2_eligible": c2_el,
                    "C3_eligible": c3_el,
                    "swap_eligible": swap_el,
                    "nested_eligible": nested_el,
                    "E1_eligible": e1_el,
                    "decision": decision,
                    "reason": reason,
                    "locked_at": locked_at,
                })

    # Log unscheduled tier explicitly as NOT_SCHEDULED
    for qr in queue_rows:
        if qr["tier"] == "screened_or_located":
            order_idx += 1
            screen_rows.append({
                "order": order_idx,
                "tier": qr["tier"],
                "cluster": qr["source_cluster"],
                "doc_id": qr["doc_id"],
                "version_sha256": qr["version_hash"],
                "pages": "NOT_OPENED",
                "blocks": "NOT_OPENED",
                "scope_basis": "not_scheduled",
                "table_dependencies": "not_opened",
                "legacy_check": "pre_filtered",
                "p4_check": qr["p4_decision"],
                "near_duplicate_check": "not_opened",
                "independent_review_status": "NOT_SCHEDULED",
                "C1_eligible": 0,
                "C2_eligible": 0,
                "C3_eligible": 0,
                "swap_eligible": 0,
                "nested_eligible": 0,
                "E1_eligible": 0,
                "decision": "NOT_SCHEDULED_EXPLORATORY_ONLY",
                "reason": "Per protocol.json, screened_or_located tier is exploratory backup only and not scheduled.",
                "locked_at": locked_at,
            })

    _write_csv(run_dir / "source_screen.csv", SOURCE_SCREEN_HEADER, screen_rows)
    if family_registry:
        _write_csv(run_dir / "family_registry.csv", list(family_registry[0].keys()), family_registry)
    else:
        _write_csv(run_dir / "family_registry.csv", ["family_id", "tier", "cluster", "doc_id", "page", "block_idx", "review_status"], [])
    _write_csv(run_dir / "review_queue.csv", REVIEW_QUEUE_HEADER, review_queue_rows)

    # Write DATA_STATUS.md
    n_primary_nr = sum(1 for f in family_registry if f["tier"] == "not_reached")
    n_primary_bnl = sum(1 for f in family_registry if f["tier"] == "budget_no_locator")
    data_status = (
        f"# P5 Data & Review Status (`DATA_STATUS.md`)\n\n"
        f"- **Overall Formal Status**: `UNREVIEWED_NO_FORMAL_NEW_SOURCE_PREDICTIONS`\n"
        f"- **Design Freeze ID**: `{freeze_id}` (locked BEFORE screening any non-dev candidate page)\n"
        f"- **Dev Fixture (`DEV_CLR69`)**: `DEV_ONLY` (`en_manual_007` p.8 blk 90; 30 controlled + 6 E1 inputs; already exposed in P4/review pack)\n"
        f"- **Scheduled Candidate Screening (Structural Only, ZERO Model/Solver Peeking)**:\n"
        f"  - `not_reached` tier (5 Chinese clusters, 6 docs, 1621 unblocked pages): **{n_primary_nr}** primary structural candidate families identified (`PENDING_INDEPENDENT_DUAL_REVIEW`).\n"
        f"  - `budget_no_locator` tier (2 English clusters, 3 docs, 56 unblocked pages): **{n_primary_bnl}** primary structural candidate families identified (`PENDING_INDEPENDENT_DUAL_REVIEW`).\n"
        f"  - `screened_or_located` tier (8 clusters): `NOT_SCHEDULED` (pages never opened).\n"
        f"  - `excluded_p4_family` tier (4 clusters): `EXCLUDED_ENTIRE_CLUSTER`.\n"
        f"- **Independent Dual Review Gate**: `0 / {len(family_registry)}` families independently reviewed by two human reviewers. "
        f"Per `00_给实现模型.md` Step 4 and `docs/02_选材与冻结.md` §5, **no synthetic reviewer signatures were written and formal new-source predictions (`predict`) were intentionally NOT executed**.\n"
        f"- **Exposure Note**: All candidate manuals belong to the existing corpus whose OTHER pages were touched by legacy 450 samples; even after dual human review, they constitute `same_source_new_clause` (never external unseen manuals).\n"
    )
    (run_dir / "DATA_STATUS.md").write_text(data_status, encoding="utf-8")

    return {
        "freeze_id": freeze_id,
        "not_reached_candidates": n_primary_nr,
        "budget_no_locator_candidates": n_primary_bnl,
        "total_primary_candidates": len(family_registry),
        "review_queue_rows": len(review_queue_rows),
        "formal_review_status": "UNREVIEWED_AWAITING_DUAL_HUMAN_SIGN_OFF",
    }
