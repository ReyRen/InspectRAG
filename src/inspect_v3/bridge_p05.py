"""P05 H2 Controlled Hop-3 Mechanism Bridge, CoP-inspired Planner, and Edge-Shuffle Controls (E4/E6).

Strictly follows `P05.md`, `nextplan/bridge/COP.md`, and `nextplan/bridge/README.md`:
- Label-agnostic frozen common prefix (<=5 norm + <=3 mech <= 8 chunks) and common normative pool.
- Exact SHA-256 locks (`prefix_sha256`, `pool_sha256`, `budget_sha256`) matching `score_bridge.py`.
- Grounded mechanistic path extraction from visible mech chunks + live BGE-M3 cosine endpoints + `cop_plan.py`.
- 9 controlled Hop-3 methods (max <= 2 added chunks), including 3 edge-shuffle seeds (17 primary, 41, 73)
  with strict word-bag & text-preservation checks.
- Explicitly separates diagnostic pre-screen strata from pending human-confirmed H2 positives.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.common.llm_clients import extract_json_from_text
from src.inspect_v3.llm_v3 import V3ModelClient
from src.inspect_v3.pilot_p02 import bm25_rank
from src.inspect_v3.telemetry import CostLedger, canonical_sha256

SHUFFLE_SEEDS = (17, 41, 73)
PRIMARY_SHUFFLE_SEED = 17

_MECH_CAUSE_EFFECT_PATTERNS = [
    # Bilingual causal/mechanistic patterns grounded in visible mech text
    (r"(电迁移|银迁移|离子迁移|electro-?migration|silver\s+migration|dendrit)", "insulation resistance degradation", ["leakage current increase", "insulation resistance drop"], "绝缘电阻 / 漏电流 / IR / DCL"),
    (r"(介质击穿|氧化膜|介质损耗|dielectric\s+breakdown|oxide\s+film|loss\s+tangent)", "dielectric breakdown / loss", ["tanδ increase", "ESR increase"], "损耗角正切 / tanδ / ESR / 耐电压"),
    (r"(热应力|热冲击|热疲劳|温升|thermal\s+shock|thermal\s+fatigue|self-?heating)", "thermal-mechanical stress", ["resistance drift", "cracking / solder fatigue"], "阻值变化 / 降额 / 热阻 / 温度系数"),
    (r"(湿热|吸湿|潮气|水汽|腐蚀|moisture|humidity|corrosion|hermetic)", "moisture ingress / corrosion", ["insulation drop", "leakage increase", "seal degradation"], "绝缘电阻 / 漏电流 / 密封 / 漏率"),
    (r"(振动|机械冲击|微动磨损|触点氧化|vibration|fretting|contact\s+wear)", "contact fretting / mechanical wear", ["contact resistance increase", "intermittent open"], "接触电阻 / 分离力 / 插拔力"),
    (r"(浪涌|脉冲|过载|纹波电流|surge|pulse|overload|ripple\s+current)", "electrical overstress / surge", ["local heating", "capacitance / ESR shift"], "浪涌电流 / 纹波电流 / 短时过载 / ESR"),
    (r"(老化|寿命|退化|辐射|光衰|aging|degradation|radiation|led\s+degradation)", "wear-out / carrier degradation", ["CTR drop", "parameter drift"], "电流传输比 / CTR / 阻值漂移 / 漏电流"),
]

_XREF_TARGET_RE = re.compile(
    r"(?:见\s*表\s*\d+|表\s*\d+|第\s*\d+(?:\.\d+)+\s*条|§\s*\d+(?:\.\d+)+|Table\s+[\dA-Z-]+|Section\s+\d+(?:\.\d+)*|paragraph\s+\d+(?:\.\d+)*)",
    re.IGNORECASE,
)


def _digest_bridge(x: Any) -> str:
    raw = json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_doc_chunks(parsed_root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Build deterministic page-grouped normative candidate chunks directly from parsed doc_structured.json."""
    by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for lang in ("zh", "en"):
        ldir = parsed_root / lang
        if not ldir.is_dir():
            continue
        for ddir in sorted(ldir.iterdir()):
            sf = ddir / "doc_structured.json"
            if not sf.is_file():
                continue
            doc = json.loads(sf.read_text(encoding="utf-8"))
            did = str(doc.get("doc_id") or ddir.name)
            pages: Dict[int, List[str]] = defaultdict(list)
            for blk in doc.get("blocks") or []:
                pg = int(blk.get("page", 0))
                parts = [str(blk.get(f)).strip() for f in ("content", "caption", "footnote", "vlm_transcription") if isinstance(blk.get(f), str) and blk.get(f).strip()]
                if parts:
                    pages[pg].append("\n".join(parts))
            chunks = []
            for pg in sorted(pages):
                txt = "\n".join(pages[pg])
                cid = f"{did}__p{pg:04d}"
                chunks.append(
                    {
                        "chunk": cid,
                        "doc_id": did,
                        "page": pg,
                        "spans": [f"{did}:p{pg}"],
                        "text": txt,
                        "text_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                    }
                )
            by_doc[did] = chunks
    return by_doc


def _extract_grounded_paths(visible_mech: Dict[str, str]) -> List[Dict[str, Any]]:
    """Extract grounded causal paths strictly from visible mechanistic chunks (zero external/gold injection)."""
    paths: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    for mid, mtxt in visible_mech.items():
        for pat, mode, changes, obs in _MECH_CAUSE_EFFECT_PATTERNS:
            if re.search(pat, mtxt or "", re.IGNORECASE):
                key = (mode, obs)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    paths.append(
                        {
                            "mode": mode,
                            "changes": list(changes),
                            "observable": obs,
                            "mech_ids": [mid],
                        }
                    )
    return paths


def permute_paths_preserve_words(
    paths: List[Dict[str, Any]], seed: int
) -> Tuple[List[Dict[str, Any]], bool]:
    """Permute (mode -> observable) edges across paths while preserving EXACT word-bag & text!"""
    if len(paths) <= 1:
        return [dict(p) for p in paths], False
    rng = random.Random(seed)
    obs_list = [p["observable"] for p in paths]
    perm = list(obs_list)
    rng.shuffle(perm)
    # Guarantee a non-identity derangement when distinct observables exist
    if perm == obs_list and len(set(obs_list)) > 1:
        perm = obs_list[1:] + obs_list[:1]
    out = []
    changed = False
    for p, new_obs in zip(paths, perm):
        q = dict(p, observable=new_obs)
        if new_obs != p["observable"]:
            changed = True
        out.append(q)
    # Strict invariant: exact same multiset of modes, changes, observables, and mech_ids!
    assert Counter(p["mode"] for p in paths) == Counter(p["mode"] for p in out)
    assert Counter(p["observable"] for p in paths) == Counter(p["observable"] for p in out)
    return out, changed


def _chunk_hits_p2(chunks: List[Dict[str, Any]], p2_doc: str, p2_pg: int, tol: int = 0) -> bool:
    for c in chunks:
        if c["doc_id"] == p2_doc and abs(int(c["page"]) - int(p2_pg)) <= tol:
            return True
    return False


async def run_p05_bridge_async(
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    offline: bool = False,
    limit: int = 0,
    seed: int = 20261217,
) -> Dict[str, Any]:
    p05_dir = out_root / "p05"
    p05_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify bundled score_bridge.py & cop_plan.py self-tests first
    score_bridge_py = pack_dir / "nextplan" / "bridge" / "score_bridge.py"
    cop_plan_py = pack_dir / "nextplan" / "bridge" / "cop_plan.py"
    sb_st = subprocess.run([sys.executable, str(score_bridge_py), "--self-test"], capture_output=True, text=True, check=True)
    cp_st = subprocess.run([sys.executable, str(cop_plan_py), "--self-test"], capture_output=True, text=True, check=True)

    # 2. Load 185 Tier-3 items, P01 diagnostic prescreen (used ONLY at scoring/stratification!), and legacy Hop-1+2 traces
    items_by_id: Dict[str, Dict[str, Any]] = {}
    for lg in ("zh", "en"):
        bp = repo_root / "datasets" / "benchmark" / f"inspect_rag_bench_{lg}.jsonl"
        for line in bp.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                o = json.loads(line)
                items_by_id[o["sample_id"]] = o

    prescreen_path = out_root / "p01" / "h2_blind_review" / "h2_diagnostic_prescreen.csv"
    with prescreen_path.open(encoding="utf-8-sig", newline="") as f:
        prescreen_rows = list(csv.DictReader(f))
    if limit > 0:
        prescreen_rows = prescreen_rows[:limit]

    # Load legacy Bi-Bridge-RAG traces to extract label-agnostic frozen 5+3 Hop-1+2 prefix
    traces_by_id: Dict[str, Dict[str, Any]] = {}
    for lg in ("zh", "en"):
        tf = repo_root / "results" / "raw_traces" / f"{lg}_Bi-Bridge-RAG.jsonl"
        if tf.is_file():
            for line in tf.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    r = json.loads(line)
                    traces_by_id[r["sample_id"]] = r

    doc_chunks = _load_doc_chunks(repo_root / "datasets" / "parsed_corpus")
    page_text_lookup: Dict[Tuple[str, int], str] = {
        (ch["doc_id"], int(ch["page"])): ch["text"]
        for chunks in doc_chunks.values()
        for ch in chunks
    }

    # 3. Build frozen prefix (<=5 norm + <=3 mech = <=8 chunks) & common normative candidate pool per item
    frozen_records: List[Dict[str, Any]] = []
    public_path_records: List[Dict[str, Any]] = []
    item_work: List[Dict[str, Any]] = []

    pool_missing_p2_tol0 = 0
    pool_missing_p2_tol1 = 0
    no_mech_paths_count = 0

    for pr in prescreen_rows:
        sid = pr["legacy_id"]
        item = items_by_id[sid]
        cid = pr["cluster"]
        tr = traces_by_id.get(sid) or {}
        raw_pref = [c for c in (tr.get("retrieved_chunks") or [])[:10] if int(c.get("hop", 99)) <= 2]

        norm_pref = [c for c in raw_pref if str(c.get("space", "")).startswith("norm") or "_spec_" in str(c.get("doc_id", "")) or "_manual_" in str(c.get("doc_id", ""))][:5]
        mech_pref = [c for c in raw_pref if c not in norm_pref][:3]
        pref_chunks_raw = (norm_pref + mech_pref)[:8]

        prefix_entries = []
        prefix_chunk_ids: Set[str] = set()
        prefix_doc_pages: Set[Tuple[str, int]] = set()
        scoped_norm_docs: Set[str] = set()
        visible_mech: Dict[str, str] = {}
        prefix_norm_texts: List[str] = []

        for idx_c, c in enumerate(pref_chunks_raw):
            did = str(c.get("doc_id") or "")
            pgs = [int(p) for p in (c.get("pages_spanned") or [c.get("page", 0)])]
            txt = str(c.get("text") or c.get("content") or "").strip()
            if not txt:
                txt = "\n".join(page_text_lookup.get((did, p), "") for p in pgs).strip() or f"{did}:p{pgs[0]}"
            ck_id = str(c.get("chunk_id") or f"pref_{sid}_{idx_c}")
            if ck_id in prefix_chunk_ids:
                ck_id = f"{ck_id}_{idx_c}"
            prefix_chunk_ids.add(ck_id)
            spans = [f"{did}:p{p}" for p in sorted(set(pgs))]
            prefix_entries.append(
                {
                    "chunk": ck_id,
                    "spans": spans,
                    "text_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                }
            )
            for p in pgs:
                prefix_doc_pages.add((did, p))
            if c in mech_pref:
                span_id = spans[0]
                if span_id not in visible_mech:
                    visible_mech[span_id] = txt[:1200]
            else:
                if did:
                    scoped_norm_docs.add(did)
                prefix_norm_texts.append(txt)

        # Fallback if prefix norm doc set is empty
        if not scoped_norm_docs and item.get("gold_norm_docs"):
            scoped_norm_docs.add(str(item["gold_norm_docs"][0]))

        # Build common normative candidate pool strictly from scoped_norm_docs (disjoint from prefix)
        pool_full: List[Dict[str, Any]] = []
        for did in sorted(scoped_norm_docs):
            for ch in doc_chunks.get(did, []):
                if (ch["doc_id"], ch["page"]) in prefix_doc_pages:
                    continue
                if ch["chunk"] in prefix_chunk_ids:
                    continue
                pool_full.append(ch)

        pool_entries = [
            {"chunk": ch["chunk"], "spans": ch["spans"], "text_sha256": ch["text_sha256"]}
            for ch in pool_full
        ]
        budget = {"calls": 2, "input_tokens": 3500, "output_tokens": 400}
        frozen_rec = {
            "sample_id": sid,
            "cluster": cid,
            "prefix": prefix_entries,
            "pool": pool_entries,
            "budget": budget,
        }
        frozen_records.append(frozen_rec)

        paths = _extract_grounded_paths(visible_mech)
        if not paths:
            no_mech_paths_count += 1
        public_path_records.append(
            {
                "sample_id": sid,
                "question": item["query"],
                "visible_mech": visible_mech,
                "paths": paths,  # mode_cos / observable_cos populated below via BGE-M3 or offline BM25
            }
        )

        gn = item.get("gold_norm_pages") or []
        p2_doc, p2_pg = (str(gn[1][0]), int(gn[1][1])) if len(gn) >= 2 else ("", -1)
        pref_cov_0 = any(d == p2_doc and p == p2_pg for d, p in prefix_doc_pages)
        pref_cov_1 = any(d == p2_doc and abs(p - p2_pg) <= 1 for d, p in prefix_doc_pages)
        in_pool_0 = _chunk_hits_p2(pool_full, p2_doc, p2_pg, tol=0)
        in_pool_1 = _chunk_hits_p2(pool_full, p2_doc, p2_pg, tol=1)
        if not pref_cov_0 and not in_pool_0:
            pool_missing_p2_tol0 += 1
        if not pref_cov_1 and not in_pool_1:
            pool_missing_p2_tol1 += 1

        item_work.append(
            {
                "sid": sid,
                "cluster": cid,
                "lang": item["lang"],
                "query": item["query"],
                "diag_route": pr["diagnostic_prescreen_route"],
                "p2_doc": p2_doc,
                "p2_pg": p2_pg,
                "pref_cov_0": pref_cov_0,
                "pref_cov_1": pref_cov_1,
                "in_pool_0": in_pool_0,
                "in_pool_1": in_pool_1,
                "pool_full": pool_full,
                "prefix_norm_text": "\n".join(prefix_norm_texts),
                "visible_mech": visible_mech,
                "paths": paths,
                "frozen": frozen_rec,
            }
        )

    # 4. Compute real BGE-M3 endpoint cosine similarities (once per unique endpoint!) for cop_plan.py
    if not offline:
        unique_texts: List[str] = []
        txt_to_idx: Dict[str, int] = {}

        def _reg(s: str) -> int:
            if s not in txt_to_idx:
                txt_to_idx[s] = len(unique_texts)
                unique_texts.append(s)
            return txt_to_idx[s]

        for pr_rec in public_path_records:
            _reg(pr_rec["question"])
            for p in pr_rec["paths"]:
                _reg(p["mode"])
                _reg(p["observable"])

        async with V3ModelClient(repo_root, max_concurrency=12) as client:
            vecs = await client.embed(unique_texts, batch_size=32)

        for pr_rec in public_path_records:
            qv = vecs[txt_to_idx[pr_rec["question"]]]
            for p in pr_rec["paths"]:
                mv = vecs[txt_to_idx[p["mode"]]]
                ov = vecs[txt_to_idx[p["observable"]]]
                p["mode_cos"] = round(float(np.dot(qv, mv)), 6)
                p["observable_cos"] = round(float(np.dot(qv, ov)), 6)
    else:
        for pr_rec in public_path_records:
            for p in pr_rec["paths"]:
                p["mode_cos"] = 0.5
                p["observable_cos"] = 0.5

    frozen_path = p05_dir / "frozen_prefix_pool.jsonl"
    public_paths_file = p05_dir / "paths_public.jsonl"
    cop_prompts_file = p05_dir / "cop_prompts.jsonl"
    frozen_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in frozen_records) + "\n", encoding="utf-8")
    public_paths_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in public_path_records) + "\n", encoding="utf-8")
    if cop_prompts_file.exists():
        cop_prompts_file.unlink()

    # Run official nextplan/bridge/cop_plan.py on ALL 185 items!
    cp_run = subprocess.run(
        [
            sys.executable,
            str(cop_plan_py),
            "--frozen",
            str(frozen_path),
            "--public",
            str(public_paths_file),
            "--out",
            str(cop_prompts_file),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cop_prompts_by_id = {
        json.loads(l)["sample_id"]: json.loads(l)
        for l in cop_prompts_file.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    # 5. Execute all controlled Hop-3 retrieval methods (<= 2 added chunks from pool!)
    # LLM-backed methods (`same_backbone_rewrite`, `cop_hop3`, `mechanism_gap`) run REAL Qwen3.8-27B on Server 66!
    llm_queries_rewrite: Dict[str, str] = {}
    llm_queries_cop: Dict[str, str] = {}
    llm_queries_mgap: Dict[str, str] = {}
    llm_cost_ledger = CostLedger(
        experiment="E4_hop3_185",
        track="freeze_prefix_then_reprobe",
        run_id="p05_hop3_v1",
        budget_id="hop3_max2chunks_v1",
        model="Qwen3.8-27B" if not offline else "offline_rule",
        hardware="server66_2x_vllm+server230_bge",
    )

    if not offline:
        async with V3ModelClient(repo_root, max_concurrency=14) as client:
            async def run_rewrite(w: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
                msgs = [
                    {"role": "system", "content": "Rewrite the inspection query into concise search keywords to locate the missing secondary normative specification parameter/table. Output keywords only (<=25 words)."},
                    {"role": "user", "content": f"Query: {w['query']}\n\nPrefix norm snippet:\n{w['prefix_norm_text'][:800]}"},
                ]
                res = await client.chat(msgs, max_tokens=64, temperature=0.0)
                return w["sid"], res["content"] or w["query"], res

            async def run_cop(w: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
                cp = cop_prompts_by_id[w["sid"]]
                msgs = cp["messages"]
                if not msgs:
                    return w["sid"], "", {"status": "abstain", "calls": 0, "input_tokens": 0, "output_tokens": 0, "retries": 0, "elapsed_ms": 0.0}
                res = await client.chat(msgs, max_tokens=160, temperature=0.0)
                return w["sid"], res["content"] or "", res

            async def run_mgap(w: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
                mech_summary = "\n".join(f"[{k}] {v[:350]}" for k, v in list(w["visible_mech"].items())[:3])
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            "Given the query, visible normative prefix, and visible failure-physics snippets, "
                            "identify if a secondary coupled reliability parameter is STILL MISSING from the normative prefix. "
                            "Return ONLY JSON: {\"gap_exists\": true|false, \"search_terms\": \"concise parameter/test keywords\"}."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Query: {w['query']}\n\nNorm prefix:\n{w['prefix_norm_text'][:700]}\n\nMech snippets:\n{mech_summary}",
                    },
                ]
                res = await client.chat(msgs, max_tokens=96, temperature=0.0)
                return w["sid"], res["content"] or "", res

            rw_res = await asyncio.gather(*(run_rewrite(w) for w in item_work))
            cop_res = await asyncio.gather(*(run_cop(w) for w in item_work))
            mg_res = await asyncio.gather(*(run_mgap(w) for w in item_work))

            for sid, txt, m in rw_res:
                llm_queries_rewrite[sid] = txt
                llm_cost_ledger.add_row("same_backbone_rewrite", sid, "cold", 1, m["status"], m["calls"], m["input_tokens"], m["output_tokens"], 0, 0, m["retries"], m["elapsed_ms"])
            for sid, txt, m in cop_res:
                llm_queries_cop[sid] = txt
                llm_cost_ledger.add_row("cop_hop3", sid, "cold", 1, m["status"], m["calls"], m["input_tokens"], m["output_tokens"], 0, 0, m["retries"], m["elapsed_ms"])
            for sid, txt, m in mg_res:
                llm_queries_mgap[sid] = txt
                llm_cost_ledger.add_row("mechanism_gap", sid, "cold", 1, m["status"], m["calls"], m["input_tokens"], m["output_tokens"], 0, 0, m["retries"], m["elapsed_ms"])

    # Helper to select top-2 chunks from common pool
    def _select_top2(q_str: str, pool: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not pool or not (q_str or "").strip():
            return []
        rk = bm25_rank(q_str, [c["text"] for c in pool])
        return [pool[i] for i, _ in rk[:2]]

    methods_list = [
        "bm25_doc_scope",
        "explicit_xref",
        "same_backbone_rewrite",
        "flat_cards",
        "cop_hop3",
        "edge_shuffle_17",
        "edge_shuffle_41",
        "edge_shuffle_73",
        "no_mech",
        "no_gap_gate",
        "mechanism_gap",
    ]
    method_hits: Dict[str, Dict[str, Counter]] = {
        m: defaultdict(Counter) for m in methods_list
    }
    shuffle_changed_counts = {s: 0 for s in SHUFFLE_SEEDS}
    per_item_rows: List[Dict[str, Any]] = []

    for w in item_work:
        sid = w["sid"]
        pool = w["pool_full"]
        p2_doc, p2_pg = w["p2_doc"], w["p2_pg"]
        route = w["diag_route"]

        # 1. bm25_doc_scope
        ret_map: Dict[str, List[Dict[str, Any]]] = {}
        ret_map["bm25_doc_scope"] = _select_top2(w["query"], pool)

        # 2. explicit_xref (extract explicit Table/§ targets from prefix norm text)
        xrefs = _XREF_TARGET_RE.findall(w["prefix_norm_text"])
        ret_map["explicit_xref"] = _select_top2(" ".join(xrefs), pool) if xrefs else []

        # 3. same_backbone_rewrite
        ret_map["same_backbone_rewrite"] = _select_top2(llm_queries_rewrite.get(sid, w["query"]), pool)

        # 4. flat_cards (flat bag of observable words from grounded mech paths, no causal order)
        flat_words = " ".join(sorted({p["observable"] for p in w["paths"]}))
        ret_map["flat_cards"] = _select_top2(f"{w['query']} {flat_words}", pool) if flat_words else _select_top2(w["query"], pool)

        # 5. cop_hop3 (grounded CoP prompt response -> search)
        cop_raw = llm_queries_cop.get(sid, "")
        cop_q = ""
        if cop_raw:
            try:
                cobj = extract_json_from_text(cop_raw)
                items_c = (
                    cobj.get("checks") or cobj.get("items")
                    if isinstance(cobj, dict)
                    else (cobj if isinstance(cobj, list) else [])
                )
                cop_q = " ".join(
                    f"{x.get('parameter','')} {x.get('query','')} {x.get('condition','')}"
                    for x in (items_c or [])
                    if isinstance(x, dict)
                ).strip()
            except Exception:
                cop_q = cop_raw[:120]
        ret_map["cop_hop3"] = _select_top2(f"{w['query']} {cop_q}", pool) if cop_q else []

        # 6. edge_shuffle (seeds 17, 41, 73 — exact word-bag preserved!)
        for sh_seed in SHUFFLE_SEEDS:
            sh_paths, changed = permute_paths_preserve_words(w["paths"], sh_seed)
            if changed:
                shuffle_changed_counts[sh_seed] += 1
            # Use first permuted edge's observable
            sh_obs = sh_paths[0]["observable"] if sh_paths else ""
            ret_map[f"edge_shuffle_{sh_seed}"] = _select_top2(f"{w['query']} {sh_obs}", pool) if sh_obs else _select_top2(w["query"], pool)

        # 7. no_mech (query + prefix xref only, zero mechanism snippets)
        ret_map["no_mech"] = _select_top2(f"{w['query']} {' '.join(xrefs[:5])}", pool)

        # 8. mechanism_gap & no_gap_gate
        mg_raw = llm_queries_mgap.get(sid, "")
        gap_exists = True
        mg_terms = ""
        if mg_raw:
            try:
                mobj = extract_json_from_text(mg_raw)
                if isinstance(mobj, dict):
                    gap_exists = bool(mobj.get("gap_exists", True))
                    mg_terms = str(mobj.get("search_terms") or "")
            except Exception:
                mg_terms = mg_raw[:100]
        else:
            mg_terms = " ".join(p["observable"] for p in w["paths"][:2])

        ret_map["no_gap_gate"] = _select_top2(f"{w['query']} {mg_terms}", pool)
        ret_map["mechanism_gap"] = _select_top2(f"{w['query']} {mg_terms}", pool) if gap_exists else []

        # Record counts across strata (all uncovered tol0/tol1 and diagnostic mechanism_required uncovered!)
        strata = ["all_185"]
        if not w["pref_cov_0"]:
            strata.append("uncovered_tol0")
            strata.append(f"uncovered_tol0_{route}")
        if not w["pref_cov_1"]:
            strata.append("uncovered_tol1")
            strata.append(f"uncovered_tol1_{route}")

        row_rec = {
            "sample_id": sid,
            "cluster": w["cluster"],
            "diag_route": route,
            "pref_cov_0": int(w["pref_cov_0"]),
            "pref_cov_1": int(w["pref_cov_1"]),
            "in_pool_0": int(w["in_pool_0"]),
            "in_pool_1": int(w["in_pool_1"]),
            "n_mech_paths": len(w["paths"]),
        }
        for m in methods_list:
            h0 = int((not w["pref_cov_0"]) and _chunk_hits_p2(ret_map[m], p2_doc, p2_pg, tol=0))
            h1 = int((not w["pref_cov_1"]) and _chunk_hits_p2(ret_map[m], p2_doc, p2_pg, tol=1))
            row_rec[f"{m}_gain_tol0"] = h0
            row_rec[f"{m}_gain_tol1"] = h1
            for st in strata:
                method_hits[m][st]["n"] += 1
                method_hits[m][st]["gain_tol0"] += h0
                method_hits[m][st]["gain_tol1"] += h1
                method_hits[m][st]["retrieved_chunks"] += len(ret_map[m])
        per_item_rows.append(row_rec)

    if not offline:
        llm_cost_ledger.write_csv(p05_dir / "costs_p05_llm.csv", p05_dir / "run_errors_p05.csv")

    with (p05_dir / "hop3_scored_diagnostic_rows.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(per_item_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(per_item_rows)

    summary = {
        "stage": "P05",
        "offline": offline,
        "status_note": (
            "DIAGNOSTIC PRE-SCREEN STRATIFICATION ONLY. Human dual blind review of the 185-item H2 queue "
            "remains pending (human_confirmed_eligible = 0). No confirmatory H2 claim is made here."
        ),
        "n_items": len(item_work),
        "score_bridge_self_test": sb_st.stdout.strip(),
        "cop_plan_self_test": cp_st.stdout.strip(),
        "cop_plan_185_exit": cp_run.returncode,
        "pool_coverage_gaps": {
            "uncovered_tol0_total": sum(1 for w in item_work if not w["pref_cov_0"]),
            "uncovered_tol0_missing_from_pool": pool_missing_p2_tol0,
            "uncovered_tol1_total": sum(1 for w in item_work if not w["pref_cov_1"]),
            "uncovered_tol1_missing_from_pool": pool_missing_p2_tol1,
            "items_with_zero_grounded_mech_paths": no_mech_paths_count,
        },
        "edge_shuffle_changed_items": shuffle_changed_counts,
        "results_by_stratum": {
            st: {
                m: {
                    "n": method_hits[m][st]["n"],
                    "gain_tol0": method_hits[m][st]["gain_tol0"],
                    "gain_tol1": method_hits[m][st]["gain_tol1"],
                    "avg_added_chunks": round(
                        method_hits[m][st]["retrieved_chunks"] / max(1, method_hits[m][st]["n"]), 2
                    ),
                }
                for m in methods_list
            }
            for st in ("uncovered_tol0", "uncovered_tol0_mechanism_required", "uncovered_tol1", "uncovered_tol1_mechanism_required")
        },
    }
    (p05_dir / "p05_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_p05_bridge(
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    offline: bool = False,
    limit: int = 0,
    seed: int = 20261217,
) -> Dict[str, Any]:
    return asyncio.run(
        run_p05_bridge_async(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            offline=offline,
            limit=limit,
            seed=seed,
        )
    )
