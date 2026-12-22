"""P5 Step 1 (Preflight & Page-ID Projection) and Step 2 (CLR69 Dev Fixture Builder).

Reuses P1/P4 metadata & legacy 450-sample pages strictly for exclusion and stratification.
Never reads new candidate page bodies during preflight.
"""

from __future__ import annotations

import csv
import json
import platform
import random
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal as D
from pathlib import Path
from typing import Any

from src.inspect_focus.p5.common import canon, input_sha256, sha256_file_lf, sha256_text
from src.inspect_focus.p5.truth import classify_pattern, fail_bands, need, powers, report_for, verify_worlds

BASELINE_SNAPSHOT = "823d209c918accb72db23a3057cb8fb1f8235353"
CLR69_BLOCK_SHA = "b25669dd853e0c36de2853184542bfccac6874849852b2fefd29fd875b829101"
CLR69_FIELDS = ("cap_uF", "case_code", "readout_temp")

TIER_ORDER = ["not_reached", "budget_no_locator", "screened_or_located", "excluded_p4_family"]

PINNED_INPUTS = {
    "results/inspect_focus/p1/source_registry.csv": "24d412524f050fa501f177a2242573942a5af22dc3e4be905917dc5fd77f29f3",
    "results/inspect_focus/p1/source_split_plan.json": "14e7a9d626f4aa6dbae6960bbbbbbbf799fe98b7e2e84acb2d7a6f06f57da402",
    "results/inspect_focus/p4/screening_log.csv": "7d99ee298862a3dac1bb326250ae9379d657ff0bc8333990bd99da15ad4b117b",
    "datasets/benchmark/inspect_rag_bench_en.jsonl": "528d71def5fb3bcaa927bb14c0d096015b8f5fbfac25fed00a0c88516b22a0fa",
    "datasets/benchmark/inspect_rag_bench_zh.jsonl": "dde4c13e41e68af81e4b5f3090e3dbf758952613b96ac6778ebb898278cdf5e3",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _page_number(x: Any) -> int:
    need(bool(re.fullmatch(r"[1-9][0-9]*", str(x))), f"Invalid page number: {x!r}")
    return int(x)


def _project_only_page_ids(doc_json: Path) -> list[int]:
    """Decode ONLY block page integers — retain zero text, captions, or table cells."""
    def _hook(obj: dict[str, Any]) -> dict[str, Any]:
        if "blocks" in obj:
            return {"blocks": obj["blocks"]}
        if "page" in obj:
            return {"page": obj["page"]}
        return {}

    with doc_json.open(encoding="utf-8-sig") as f:
        blocks = json.load(f, object_hook=_hook)["blocks"]
    return sorted({_page_number(b["page"]) for b in blocks if b.get("page") is not None})


def collect_pool_metadata(repo: Path, strict_pins: bool = True) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Read P1/P4 metadata and legacy 450-sample gold_norm_pages; check baseline pins."""
    pin_report: dict[str, dict[str, Any]] = {}
    for rel, expected_sha in PINNED_INPUTS.items():
        actual_sha = sha256_file_lf(repo / rel)
        matched = actual_sha == expected_sha
        pin_report[rel] = {"expected": expected_sha, "actual": actual_sha, "matched": matched}
        if strict_pins:
            need(matched, f"Pinned input changed: {rel} ({actual_sha} != {expected_sha})")

    split = json.loads((repo / "results/inspect_focus/p1/source_split_plan.json").read_text(encoding="utf-8-sig"))
    pool = split["independent_same_source_new_clause_clusters"]
    need(not (set(pool) & set(split["dev_clusters"])), "Development cluster leaked into candidate pool")

    reg_rows = {
        r["doc_ids"]: r
        for r in _read_csv(repo / "results/inspect_focus/p1/source_registry.csv")
        if r["split"] == "candidate_same_source_new_clause"
    }
    p4_logs = {r["source_cluster"]: r for r in _read_csv(repo / "results/inspect_focus/p4/screening_log.csv")}
    need(set(pool) == set(p4_logs) and len(pool) == 19 and len(reg_rows) == 24, "Incomplete source registry")

    legacy_pages: dict[str, set[int]] = defaultdict(set)
    seen_ids: set[str] = set()
    for lang in ("en", "zh"):
        p = repo / f"datasets/benchmark/inspect_rag_bench_{lang}.jsonl"
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            need(rec["sample_id"] not in seen_ids, "Duplicate legacy sample_id")
            seen_ids.add(rec["sample_id"])
            for doc, pg in rec["gold_norm_pages"]:
                legacy_pages[doc].add(_page_number(pg))
    need(len(seen_ids) == 450, f"Expected 450 legacy samples, got {len(seen_ids)}")

    info: dict[str, dict[str, Any]] = {}
    for cluster, docs in pool.items():
        log = p4_logs[cluster]
        decision = log["decision"]
        loc = log["locator"]
        located: dict[str, set[int]] = defaultdict(set)
        if loc != "N/A":
            m = re.fullmatch(r"(?:(\w+) )?p\.(\d+) blk \d+.*", loc)
            need(bool(m and (m[1] or len(docs) == 1)), f"Unresolved P4 locator: {loc}")
            ld = m[1] or docs[0]
            located[ld].add(_page_number(m[2]))

        if decision.startswith("INCLUDED_AS_IND"):
            tier = TIER_ORDER[3]
        elif decision == "NOT_REACHED_QUOTA_MET" and loc == "N/A":
            tier = TIER_ORDER[0]
        elif decision == "SKIPPED_BUDGET_CAP" and loc == "N/A":
            tier = TIER_ORDER[1]
        elif decision in {"SKIPPED_BUDGET_CAP", "SKIPPED_STRUCTURAL"}:
            tier = TIER_ORDER[2]
        else:
            raise ValueError(f"Unknown P4 decision: {decision}")

        for d in docs:
            r = reg_rows[d]
            m_pg = re.match(r"unseen_pages_only \((\d+)/(\d+) pages", r["locator"])
            need(bool(m_pg and int(m_pg[2]) - len(legacy_pages[d]) == int(m_pg[1])), f"Legacy page mismatch on {d}")
            info[d] = {
                "tier": tier,
                "source_cluster": cluster,
                "doc_id": d,
                "version_hash": r["version_hash"],
                "p4_decision": decision,
                "p1_pages": int(m_pg[2]),
                "legacy": legacy_pages[d],
                "located": located[d],
            }
    return info, pin_report


def _git_head(repo: Path) -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "UNKNOWN_NO_GIT"


def run_preflight(repo: Path, run_dir: Path, config_path: Path | None = None) -> dict[str, Any]:
    """Run offline preflight: verify baseline, project page IDs, write frame & manifest.json."""
    repo = repo.resolve()
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    info, pin_report = collect_pool_metadata(repo, strict_pins=True)

    # Project actual page IDs without reading any text
    page_rows: list[dict[str, Any]] = []
    actual_pages: dict[str, set[int]] = defaultdict(set)
    for d, r in sorted(info.items()):
        if r["tier"] == TIER_ORDER[3]:
            continue
        p_json = repo / "datasets" / "parsed_corpus" / d[:2] / d / "doc_structured.json"
        pages = _project_only_page_ids(p_json)
        need(len(pages) == r["p1_pages"], f"Distinct page count changed on {d}: {len(pages)} != {r['p1_pages']}")
        for pg in pages:
            page_rows.append({"doc_id": d, "page": pg})
            actual_pages[d].add(pg)

    page_csv = run_dir / "preflight" / "page_ids.csv"
    _write_csv(page_csv, ["doc_id", "page"], page_rows)

    queue: list[dict[str, Any]] = []
    elig: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for d, r in sorted(info.items(), key=lambda x: (TIER_ORDER.index(x[1]["tier"]), x[1]["source_cluster"], x[0])):
        whole = r["tier"] == TIER_ORDER[3]
        seen = r["located"] | r["legacy"]
        for pg in sorted(seen):
            blocked.append({
                "doc_id": d,
                "page": pg,
                "legacy": int(pg in r["legacy"]),
                "p4_locator": int(pg in r["located"]),
            })
        if not whole:
            need(len(actual_pages[d]) == r["p1_pages"] and seen <= actual_pages[d], f"Page index mismatch: {d}")
            for pg in sorted(actual_pages[d] - seen):
                elig.append({
                    "order": len(elig) + 1,
                    "tier": r["tier"],
                    "source_cluster": r["source_cluster"],
                    "doc_id": d,
                    "page": pg,
                })
        rem = 0 if whole else r["p1_pages"] - len(seen)
        queue.append({
            "tier": r["tier"],
            "source_cluster": r["source_cluster"],
            "doc_id": d,
            "version_hash": r["version_hash"],
            "p4_decision": r["p4_decision"],
            "p1_pages": r["p1_pages"],
            "legacy_pages": " ".join(map(str, sorted(r["legacy"]))),
            "p4_locator_pages": " ".join(map(str, sorted(r["located"]))),
            "exclude_entire_cluster": int(whole),
            "remaining_pages": rem,
        })

    totals: dict[str, dict[str, int]] = {}
    for t in TIER_ORDER:
        z = [x for x in queue if x["tier"] == t]
        totals[t] = {
            "clusters": len({x["source_cluster"] for x in z}),
            "documents": len(z),
            "remaining_pages": sum(int(x["remaining_pages"]) for x in z),
        }

    need(totals["not_reached"]["clusters"] == 5 and totals["budget_no_locator"]["clusters"] == 2 and totals["screened_or_located"]["clusters"] == 8 and totals["excluded_p4_family"]["clusters"] == 4, "Unexpected cluster tier counts")

    frame_dir = run_dir / "preflight" / "frame"
    _write_csv(frame_dir / "document_queue.csv", list(queue[0].keys()), queue)
    _write_csv(frame_dir / "blocked_pages.csv", ["doc_id", "page", "legacy", "p4_locator"], blocked)
    _write_csv(frame_dir / "eligible_pages.csv", ["order", "tier", "source_cluster", "doc_id", "page"], elig)

    sel_frame = {
        "snapshot": BASELINE_SNAPSHOT,
        "status": "PAGE_METADATA_ONLY_NO_ADJUDICATION",
        "selection_order": TIER_ORDER[:3],
        "legacy_sample_count": 450,
        "page_counts": "projected_ids",
        "by_tier": totals,
        "inputs_sha256_lf": PINNED_INPUTS,
        "page_index_sha256_lf": sha256_file_lf(page_csv),
        "outputs_sha256_lf": {p.name: sha256_file_lf(p) for p in sorted(frame_dir.glob("*.csv"))},
    }
    (frame_dir / "selection_frame.json").write_text(json.dumps(sel_frame, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "run_id": run_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_snapshot": BASELINE_SNAPSHOT,
        "actual_git_head": _git_head(repo),
        "config_path": str(config_path) if config_path else "",
        "config_sha256": sha256_file_lf(config_path) if (config_path and config_path.is_file()) else "",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "pinned_inputs": pin_report,
        "source_groups": totals,
        "projected_page_ids": len(page_rows),
        "selection_frame_sha256": sha256_file_lf(frame_dir / "selection_frame.json"),
        "replay_command": f"python -m src.inspect_focus.run_p5 replay --run {run_dir} --offline",
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# CLR69 Development Fixture (exact parity with InspectRAG_P5_823d209/tools/build_dev.py)
# ---------------------------------------------------------------------------
def _parse_clr69_table(repo: Path) -> tuple[str, dict[tuple[str, str, str], dict[str, Any]]]:
    doc = json.loads((repo / "datasets/parsed_corpus/en/en_manual_007/doc_structured.json").read_text(encoding="utf-8"))
    html = next(x["content"] for x in doc["blocks"] if x["page"] == 8 and x["block_idx"] == 90)
    need(sha256_text(html) == CLR69_BLOCK_SHA, "CLR69 source block SHA-256 mismatch")

    tr_blocks = re.findall(r"(?s)<tr\b.*?</tr>", html)
    rules: dict[tuple[str, str, str], dict[str, Any]] = {}
    rows: list[int] = []
    groups: list[str] = []
    for i, row in enumerate(tr_blocks):
        vals = [re.sub(r"<[^>]*>", "", k).strip() for k in re.findall(r"(?s)<td\b[^>]*>(.*?)</td>", row)]
        if len(vals) == 1 and "VDC" in vals[0]:
            groups.append(vals[0])
        if len(vals) != 12 or not vals[0].isdigit():
            continue
        rows.append(i)
        for col, temp in [(5, "25C"), (6, "85C_125C")]:
            key = (vals[0], vals[1], temp)
            z = rules.setdefault(
                key,
                {"facts": dict(zip(CLR69_FIELDS, key)), "op": "<=", "limit": vals[col], "equivalent_refs": []},
            )
            need(z["limit"] == vals[col], "Ambiguous merged condition in CLR69")
            z["equivalent_refs"].append(f"t01:r{i}:c{col}")

    need(len(rows) == 16 and len(rules) == 14 and len(groups) == 2 and groups[0].startswith("6 VDC") and groups[1].startswith("8 VDC"), "CLR69 table structure changed")
    return html, rules


def _obscure_clr69_cells(html: str, refs: list[str]) -> str:
    seen: list[str] = []
    row_i = -1

    def _render_row(m: re.Match[str]) -> str:
        nonlocal row_i
        row_i += 1
        col_j = -1

        def _render_cell(c: re.Match[str]) -> str:
            nonlocal col_j
            col_j += 1
            coord = f"t01:r{row_i}:c{col_j}"
            if coord not in refs:
                return c.group(0)
            seen.append(coord)
            return c.group(1) + "[unavailable]" + c.group(3)

        return re.sub(r"(?s)(<td\b[^>]*>)(.*?)(</td>)", _render_cell, m.group(0))

    out = re.sub(r"(?s)<tr\b.*?</tr>", _render_row, html)
    need(sorted(seen) == sorted(refs) and len(seen) == 2, f"Incomplete two-cell deletion: {seen} vs {refs}")
    return out


def build_dev_fixture(repo: Path, run_dir: Path) -> dict[str, Any]:
    """Build CLR69 dev controlled (30 items) + dev E1 (6 unmasked items) fixtures."""
    repo = repo.resolve()
    run_dir = run_dir.resolve()
    html, rules = _parse_clr69_table(repo)

    pub_dir = run_dir / "public"
    priv_dir = run_dir / "private"
    pub_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    bad = ("2200", "T4", "25C")
    unrelated = ("220", "T1", "25C")
    views: dict[tuple[str, str, str] | None, str] = {
        None: html,
        bad: _obscure_clr69_cells(html, rules[bad]["equivalent_refs"]),
        unrelated: _obscure_clr69_cells(html, rules[unrelated]["equivalent_refs"]),
    }

    large = sorted({(k[0], k[1]) for k in rules})
    small = [r for r in large if r[1] in ("T1", "T2")]

    public_items: list[dict[str, Any]] = []
    gold_items: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    lookup: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    def _make(slot: str, y: Any, known: dict[str, str], scope: str = "large", hide: tuple[str, str, str] | None = None, interval_label: str = "core") -> dict[str, Any]:
        lot = small if scope == "small" else large
        avail = [k for k in CLR69_FIELDS if k not in known]
        costs = {k: 1 for k in avail}
        item: dict[str, Any] = {
            "task": (
                "CLR69 M39006/21. Verify only maximum DC leakage for a valid test at the appropriate rated conditions. "
                "Use nominal capacitance. The lot permits exactly the listed (cap_uF, case_code) pairs, each at either listed readout column. "
                "One request may recover any missing field. Use only the supplied excerpt."
            ),
            "unit": "μA",
            "reading": str(y),
            "registry": {"pairs": [list(p) for p in lot], "readout_temp": ["25C", "85C_125C"]},
            "known": known,
            "ask_costs": costs,
            "evidence": [{"id": "t01", "doc_id": "en_manual_007", "page": 8, "block_idx": 90, "text": views[hide]}],
        }
        h = sha256_text(canon(item))
        item["id"] = sha256_text("P5-dev-" + h)[:20]

        worlds: list[dict[str, Any]] = []
        for f, r in sorted(rules.items()):
            if (f[0], f[1]) not in lot or not all(r["facts"][k] == v for k, v in known.items()):
                continue
            worlds.append(dict(r, limit=None, op=None) if f == hide else dict(r))
        ref = verify_worlds(worlds, y, costs)
        gold = {
            "id": item["id"],
            "input_sha256": input_sha256(item),
            "slot": slot,
            "scope": scope,
            "reading": str(y),
            "interval": interval_label,
            "rows": worlds,
            "reference": ref,
            "unit": "μA",
            "ask_costs": costs,
            "family": "DEV_CLR69",
            "cluster": "CLU_EN_VISHAY_39006_DEV",
            "tier": "dev_only",
        }
        public_items.append(item)
        gold_items.append(gold)
        lookup[slot] = (item, gold)
        return gold

    known_core = {"case_code": "T4", "readout_temp": "25C"}
    for slot, cap, y, mask in [
        ("A", "2200", "6.5", None),
        ("B", "1800", "6.5", None),
        ("U", None, "6.5", None),
        ("D", None, "6.5", bad),
        ("D_known", "1800", "6.5", bad),
        ("D_neg", None, "6.5", unrelated),
        ("P", None, "5.5", None),
        ("F", None, "8", None),
    ]:
        _make(slot, y, dict(known_core, cap_uF=cap) if cap else dict(known_core), hide=mask)

    for s, exp_act in {"A": "Fail", "B": "Pass", "U": "Ask", "D": "Review", "D_known": "Pass", "D_neg": "Ask", "P": "Pass", "F": "Fail"}.items():
        need(lookup[s][1]["reference"]["action"] == exp_act, f"Wrong dev reference for {s}")

    # Verify strict single-factor perturbations
    for x, z, changed_key in [("U", "D", "evidence"), ("U", "D_neg", "evidence"), ("B", "D_known", "evidence"), ("P", "U", "reading"), ("U", "F", "reading"), ("A", "B", "known")]:
        x1, x2 = lookup[x][0], lookup[z][0]
        need({k for k in x1 if x1[k] != x2[k]} == {"id", changed_key}, f"Confounded pair {x}/{z}")
    need(lookup["D_known"][0]["evidence"] == lookup["D"][0]["evidence"], "D and D_known masks differ")

    cuts = sorted({D(r["limit"]) for r in rules.values()})
    checks = 0
    for j, (a, b) in enumerate(zip([D(0)] + cuts, cuts + [None])):
        y = (a + b) / 2 if b is not None else a + 1
        title = ("(" if j else "[") + str(a) + "," + (str(b) + "]" if b is not None else "infinity)")
        by_scope: dict[str, dict[str, Any]] = {}
        for sc in ("small", "large"):
            g = _make(f"Q_{sc}_{j}", y, {}, scope=sc, hide=None, interval_label=title)
            v = g["reference"]
            by_scope[sc] = g
            for s in powers(CLR69_FIELDS):
                bands = fail_bands(g["rows"], s)
                for val in [y] + cuts + [D(0)]:
                    unresolved = any(lo < val <= hi for lo, hi in bands)
                    test_v = verify_worlds(g["rows"], val, {k: 1 for k in CLR69_FIELDS})
                    need(unresolved != report_for(test_v, s)["sufficient"], "Threshold/reply mismatch")
                    checks += 1
            if b is not None:
                edge = verify_worlds(g["rows"], b, {k: 1 for k in CLR69_FIELDS})
                need(v["labels"] == edge["labels"], "Closed endpoint label mismatch")
            typ = classify_pattern(v, ["readout_temp"], "case_code", "cap_uF", CLR69_FIELDS)
            grid_rows.append({
                "scope": sc,
                "interval": title,
                "reading": str(y),
                "worlds": len(g["rows"]),
                "action": v["action"],
                "class_at_y": typ,
                "min_fields": v["best"],
                "optimal": " | ".join("+".join(s) or "none" for s in v["optimal"]),
            })
        for s in powers(CLR69_FIELDS):
            need(
                not report_for(by_scope["large"]["reference"], s)["sufficient"]
                or report_for(by_scope["small"]["reference"], s)["sufficient"],
                "Nested lot monotonicity violated",
            )

    need(len(public_items) == 30 and len({x["id"] for x in public_items}) == 30, "Expected 30 unique dev items")
    need([x["interval"] for x in grid_rows if x["scope"] == "large" and x["class_at_y"] == "FINE_REQUIRED"] == ["(6,7]", "(24,25]"], "Unexpected dynamic pattern")

    # Shuffle public order with frozen seed (matches build_dev.py)
    random.Random(20261222).shuffle(public_items)
    (pub_dir / "dev_inputs.jsonl").write_text("\n".join(canon(x) for x in public_items) + "\n", encoding="utf-8")
    (priv_dir / "dev_references.jsonl").write_text("\n".join(canon(x) for x in gold_items) + "\n", encoding="utf-8")
    _write_csv(priv_dir / "dev_grid.csv", list(grid_rows[0].keys()), grid_rows)

    # Build Dev E1 (6 unmasked inputs: A, B, U, P, F + Q_anchor=Q_large_4 at 6.5 uA)
    e1_slots = ["A", "B", "U", "P", "F", "Q_large_4"]
    e1_pub: list[dict[str, Any]] = []
    e1_priv: list[dict[str, Any]] = []
    for slot in e1_slots:
        base_item, base_gold = lookup[slot]
        e1_item = {
            "id": sha256_text("P5-dev-E1-" + base_item["id"])[:20],
            "lang": "en",
            "task": (
                "CLR69 M39006/21 wet tantalum capacitor standard ratings (6 VDC / 8 VDC). "
                "Verify only maximum DC leakage (DCL, μA) for a valid test at the appropriate rated conditions. "
                "Use nominal capacitance. The lot permits exactly the listed (cap_uF, case_code) pairs, each at either listed readout column. "
                "One request may recover any missing field."
            ),
            "unit": base_item["unit"],
            "reading": base_item["reading"],
            "registry": base_item["registry"],
            "known": base_item["known"],
            "ask_costs": base_item["ask_costs"],
            "query_for_retrieval": (
                f"CLR69 M39006/21 Standard Ratings 6 VDC 8 VDC Max. DCL μA +25C +85C +125C "
                f"cap_uF case_code {' '.join(f'{k}={v}' for k, v in sorted(base_item['known'].items()))}"
            ).strip(),
        }
        e1_gold = dict(base_gold)
        e1_gold["id"] = e1_item["id"]
        e1_gold["e1_slot"] = "Q_anchor" if slot == "Q_large_4" else slot
        e1_gold["is_e1_main"] = slot != "Q_large_4"
        e1_gold["source_doc_id"] = "en_manual_007"
        e1_gold["source_page"] = 8
        e1_gold["source_block_idx"] = 90
        e1_gold["input_sha256"] = input_sha256(e1_item)
        e1_pub.append(e1_item)
        e1_priv.append(e1_gold)

    (pub_dir / "dev_e1_inputs.jsonl").write_text("\n".join(canon(x) for x in e1_pub) + "\n", encoding="utf-8")
    (priv_dir / "dev_e1_references.jsonl").write_text("\n".join(canon(x) for x in e1_priv) + "\n", encoding="utf-8")

    dev_manifest = {
        "status": "DEVELOPMENT_ONLY_NOT_MODEL_RESULTS",
        "source_block_sha256": CLR69_BLOCK_SHA,
        "core": 8,
        "unique_intervals": len(cuts) + 1,
        "thresholds": len(cuts),
        "nested_lots": 2,
        "paired_grid": len(grid_rows),
        "public_inputs": len(public_items),
        "e1_inputs": len(e1_pub),
        "q_anchor_slot": "Q_large_4",
        "numeric_cross_checks": checks,
        "dev_inputs_sha256": sha256_file_lf(pub_dir / "dev_inputs.jsonl"),
        "dev_references_sha256": sha256_file_lf(priv_dir / "dev_references.jsonl"),
    }
    (run_dir / "dev_manifest.json").write_text(json.dumps(dev_manifest, indent=2) + "\n", encoding="utf-8")
    return dev_manifest
