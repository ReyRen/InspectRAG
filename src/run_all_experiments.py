"""End-to-End Master Orchestrator for InspectRAG v2.1 (Supervisor-Audited Symmetric Pipeline):

1. Builds scope-isolated UnifiedChunkStore (96 authentic documents, 10,510 chunks, BGE-M3 full + no-VLM embeddings, technical BM25).
2. Loads audited InspectRAG-Bench v1.1 (300 ZH + 150 EN = 450 verified tasks).
3. Builds Full-Coverage PoF Causal Hypergraph (`BiBridgeCoupledIndex`) + SOTA Graph Indices (`HopRAG`, `HippoRAG-2`, `HyperGraphRAG`).
4. Enforces strict `PIPELINE_CACHE_VERSION` verification on all raw traces and evaluated rows (zero stale-cache mixing).
5. Supports staged execution per Review Recommendation #2:
   - `--stage index_only`: builds and verifies all offline indices.
   - `--stage pilot`: runs core comparator & controlled Hop-3 attribution suite (`Hybrid-RRF-Rerank`, `LevelRAG`,
     `Bi-Bridge-Hops-2`, `Hop3-GlobalQuery-Reprobe`, `Hop3-SameScope-Reprobe`, `Ablation-wo-CausalHypergraph`, `Bi-Bridge-RAG`).
   - `--stage all`: runs all 10 Main Methods + 2 Controlled Hop-3 Baselines + 7 Ablation/Hop Variants (19 x 450 = 8,550 symmetric runs).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import yaml

from src.baselines.sota_baselines import (
    DOSRAGBaseline,
    DirectLLMBaseline,
    HippoRAG2Baseline,
    HopRAGBaseline,
    HybridRerankBaseline,
    HyperGraphRAGBaseline,
    LevelRAGBaseline,
    SearchO1Baseline,
    StructRAGBaseline,
    build_shared_chunk_graph_annotations,
)
from src.benchmark_gen.generate_benchmark import build_benchmark_for_lang
from src.common.llm_clients import PIPELINE_CACHE_VERSION, UnifiedModelHub
from src.evaluation.evaluator import (
    aggregate_method_table,
    classify_error_bucket,
    compute_deterministic_sample_metrics,
    export_publication_tables_and_figures,
    judge_single_prediction,
)
from src.indexing.bi_bridge_index import (
    BiBridgeCoupledIndex,
    CorpusChunk,
    UnifiedChunkStore,
    build_chunks_from_structured_docs,
)
from src.method.bi_bridge_rag import BiBridgeRAG

PILOT_METHODS: Set[str] = {
    "Hybrid-RRF-Rerank",
    "LevelRAG",
    "Bi-Bridge-Hops-2",
    "Hop3-GlobalQuery-Reprobe",
    "Hop3-SameScope-Reprobe",
    "Ablation-wo-CausalHypergraph",
    "Bi-Bridge-RAG",
}


async def prepare_store_and_indices(
    lang: str,
    all_chunks: List[CorpusChunk],
    hub: UnifiedModelHub,
    index_dir: Path,
    need_graph_baselines: bool = True,
) -> Tuple[
    UnifiedChunkStore,
    BiBridgeCoupledIndex,
    HopRAGBaseline,
    HippoRAG2Baseline,
    HyperGraphRAGBaseline,
]:
    lang_chunks = [c for c in all_chunks if c.lang == lang]
    print(f"[{lang.upper()}] Total scope-isolated chunks: {len(lang_chunks)}")

    emb_path = index_dir / f"embeddings_{lang}.npy"
    emb_novlm_path = index_dir / f"embeddings_novlm_{lang}.npy"

    if emb_path.exists():
        embs = np.load(str(emb_path))
        if len(embs) != len(lang_chunks):
            embs = await hub.embed_texts([c.text for c in lang_chunks])
            np.save(str(emb_path), embs)
    else:
        embs = await hub.embed_texts([c.text for c in lang_chunks])
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(emb_path), embs)

    if emb_novlm_path.exists():
        embs_novlm = np.load(str(emb_novlm_path))
        if len(embs_novlm) != len(lang_chunks):
            embs_novlm = await hub.embed_texts([c.text_no_vlm for c in lang_chunks])
            np.save(str(emb_novlm_path), embs_novlm)
    else:
        embs_novlm = await hub.embed_texts([c.text_no_vlm for c in lang_chunks])
        np.save(str(emb_novlm_path), embs_novlm)

    store = UnifiedChunkStore(lang=lang, chunks=lang_chunks, embeddings=embs, embeddings_novlm=embs_novlm)

    # 1. Bi-Bridge Coupled Index (Sub-Doc Scope Tree + Full-Coverage PoF Causal Hypergraph)
    bi_index = BiBridgeCoupledIndex(store)
    await bi_index.build(hub, index_dir / f"bi_bridge_index_{lang}.pkl")

    hop_rag = HopRAGBaseline(store, hub)
    hippo_rag2 = HippoRAG2Baseline(store, hub)
    hyper_rag = HyperGraphRAGBaseline(store, hub)

    if need_graph_baselines:
        annots = await build_shared_chunk_graph_annotations(
            store, hub, index_dir / f"chunk_graph_annotations_{lang}.json"
        )
        await hop_rag.build_index(annots, index_dir / f"hoprag_index_{lang}.pkl")
        await hippo_rag2.build_index(annots, index_dir / f"hipporag2_index_{lang}.pkl")
        await hyper_rag.build_index(annots, index_dir / f"hypergraphrag_index_{lang}.pkl")

    return store, bi_index, hop_rag, hippo_rag2, hyper_rag


async def run_method_on_samples(
    method_obj: Any,
    method_name: str,
    samples: List[Dict[str, Any]],
    trace_file: Path,
    concurrency: int = 36,
) -> List[Dict[str, Any]]:
    """Run one RAG method over all benchmark samples with strict version-verified line-level checkpointing."""
    valid_ids = {s["sample_id"] for s in samples}
    existing: Dict[str, Dict[str, Any]] = {}
    if trace_file.exists():
        kept_lines: List[str] = []
        dirty = False
        for ln in trace_file.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if obj.get("code_version") == PIPELINE_CACHE_VERSION and obj.get("sample_id") in valid_ids:
                existing[obj["sample_id"]] = obj
                kept_lines.append(ln)
            else:
                dirty = True
        if dirty:
            trace_file.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")

    pending = [s for s in samples if s["sample_id"] not in existing]
    print(f"  -> [{method_name}] Version-Verified Cached: {len(existing)}/{len(samples)}, Pending: {len(pending)}")
    if not pending:
        return [existing[s["sample_id"]] for s in samples]

    trace_file.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    file_lock = asyncio.Lock()
    done_counter = len(existing)

    async def _worker(s: Dict[str, Any]) -> None:
        nonlocal done_counter
        async with sem:
            tr = await method_obj.answer(s["sample_id"], s["query"])
            tr_dict = tr.to_dict()
            tr_dict["method_name"] = method_name
            async with file_lock:
                with open(trace_file, "a", encoding="utf-8") as fw:
                    fw.write(json.dumps(tr_dict, ensure_ascii=False) + "\n")
                existing[s["sample_id"]] = tr_dict
                done_counter += 1
                if done_counter % 50 == 0 or done_counter == len(samples):
                    print(f"     [{method_name}] Completed {done_counter}/{len(samples)}")

    await asyncio.gather(*[_worker(s) for s in pending])
    return [existing[s["sample_id"]] for s in samples]


async def evaluate_method_traces(
    method_name: str,
    samples: List[Dict[str, Any]],
    traces: List[Dict[str, Any]],
    store: UnifiedChunkStore,
    hub: UnifiedModelHub,
    eval_cache_file: Path,
) -> List[Dict[str, Any]]:
    """Evaluate all metrics with strict `judge_version == PIPELINE_CACHE_VERSION` enforcement."""
    cached_eval: Dict[str, Dict[str, Any]] = {}
    if eval_cache_file.exists():
        for ln in eval_cache_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if obj.get("judge_version") == PIPELINE_CACHE_VERSION:
                    cached_eval[f"{obj['method_name']}::{obj['sample_id']}"] = obj

    to_eval: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    for s, tr in zip(samples, traces):
        key = f"{method_name}::{s['sample_id']}"
        det = compute_deterministic_sample_metrics(s, tr, store)
        if key not in cached_eval:
            to_eval.append((s, tr, det))
        else:
            row_prev = cached_eval[key]
            row_prev.update(det)
            tea_v = float(row_prev.get("tea", 0.0))
            row_prev["tea_rule"] = tea_v
            row_prev["error_bucket"] = classify_error_bucket(
                s["tier"], det, tea_v, float(row_prev.get("akr", 0.0))
            )

    if to_eval:
        print(f"  -> [Eval] Judging {len(to_eval)} predictions for {method_name} via deepseek-v4.1-flash-1214...")
        eval_cache_file.parent.mkdir(parents=True, exist_ok=True)
        eval_lock = getattr(hub, "_eval_file_lock", None)
        if eval_lock is None:
            eval_lock = asyncio.Lock()
            setattr(hub, "_eval_file_lock", eval_lock)

        async def _judge_one(item_tuple: Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]) -> None:
            s_i, tr_i, det_i = item_tuple
            row = await judge_single_prediction(s_i, tr_i, det_i, store, hub)
            row["method_name"] = method_name
            async with eval_lock:
                with open(eval_cache_file, "a", encoding="utf-8") as fw:
                    fw.write(json.dumps(row, ensure_ascii=False) + "\n")
                cached_eval[f"{method_name}::{row['sample_id']}"] = row

        await asyncio.gather(*[_judge_one(x) for x in to_eval])
        print(f"  -> [Eval-Done] {method_name} ({len(samples)} samples judged)")

    return [cached_eval[f"{method_name}::{s['sample_id']}"] for s in samples]


async def async_main(stage: str = "all") -> None:
    cfg_path = Path("configs/experiment_config.local.yaml")
    if not cfg_path.exists():
        cfg_path = Path("configs/experiment_config.yaml")
    cfg = yaml.safe_load(os.path.expandvars(cfg_path.read_text(encoding="utf-8")))

    root = Path(".").resolve()
    parsed_root = root / cfg["corpus"]["parsed_dir"]
    index_dir = parsed_root / "_indices"
    bench_dir = root / "datasets" / "benchmark"
    results_dir = root / "results"
    traces_dir = results_dir / "raw_traces"
    eval_jsonl = results_dir / "evaluated_samples.jsonl"

    # Purge stale pre-v2.1 rows from evaluated_samples.jsonl upfront so zero mixed versions exist on disk
    if eval_jsonl.exists() and stage in ("pilot", "all"):
        fresh_lines = []
        for ln in eval_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if obj.get("judge_version") == PIPELINE_CACHE_VERSION:
                    fresh_lines.append(ln)
        eval_jsonl.write_text("\n".join(fresh_lines) + ("\n" if fresh_lines else ""), encoding="utf-8")

    hub = UnifiedModelHub(cfg, cache_dir=parsed_root / "_model_cache")

    try:
        print("=== Building Scope-Isolated Linearized Chunks Across 96 Authentic Documents ===")
        all_chunks = build_chunks_from_structured_docs(parsed_root)
        print(f"Total clean corpus chunks built: {len(all_chunks)}")

        all_eval_rows: List[Dict[str, Any]] = []
        need_graphs = stage in ("index_only", "all")

        for lang, target_n in [("zh", int(cfg["benchmark"]["zh_samples"])), ("en", int(cfg["benchmark"]["en_samples"]))]:
            store, bi_index, hop_rag, hippo_rag2, hyper_rag = await prepare_store_and_indices(
                lang, all_chunks, hub, index_dir, need_graph_baselines=need_graphs
            )

            bench_file = bench_dir / f"inspect_rag_bench_{lang}.jsonl"
            samples = await build_benchmark_for_lang(store, hub, bench_file, target_count=target_n, seed=42)
            print(f"[{lang.upper()}] Audited Benchmark v1.1 ready: {len(samples)} samples.")

            if stage == "index_only":
                continue

            full_suite = [
                # 10 Main Methods
                ("Direct-LLM", DirectLLMBaseline(store, hub)),
                ("Hybrid-RRF-Rerank", HybridRerankBaseline(store, hub)),
                ("DOS-RAG", DOSRAGBaseline(store, hub)),
                ("StructRAG", StructRAGBaseline(store, hub)),
                ("HopRAG", hop_rag),
                ("HippoRAG-2", hippo_rag2),
                ("HyperGraphRAG", hyper_rag),
                ("Search-o1", SearchO1Baseline(store, hub)),
                ("LevelRAG", LevelRAGBaseline(store, hub)),
                ("Bi-Bridge-RAG", BiBridgeRAG(store, bi_index, hub, method_name="Bi-Bridge-RAG", max_hops=3)),
                # Controlled Hop-3 Frozen-Prefix Attribution Baselines (Review Recommendation #3)
                (
                    "Hop3-GlobalQuery-Reprobe",
                    BiBridgeRAG(
                        store,
                        bi_index,
                        hub,
                        method_name="Hop3-GlobalQuery-Reprobe",
                        max_hops=3,
                        hop3_mode="raw_query_global",
                    ),
                ),
                (
                    "Hop3-SameScope-Reprobe",
                    BiBridgeRAG(
                        store,
                        bi_index,
                        hub,
                        method_name="Hop3-SameScope-Reprobe",
                        max_hops=3,
                        hop3_mode="raw_query_scoped",
                    ),
                ),
                # Module Ablations & Hop Convergence
                (
                    "Ablation-wo-ScopedReProbing",
                    BiBridgeRAG(
                        store, bi_index, hub, method_name="Ablation-wo-ScopedReProbing", max_hops=3, use_scoped_reprobing=False
                    ),
                ),
                (
                    "Ablation-wo-BridgeOntology",
                    BiBridgeRAG(
                        store, bi_index, hub, method_name="Ablation-wo-BridgeOntology", max_hops=3, use_bridge_ontology=False
                    ),
                ),
                (
                    "Ablation-wo-CausalHypergraph",
                    BiBridgeRAG(
                        store, bi_index, hub, method_name="Ablation-wo-CausalHypergraph", max_hops=3, use_hypergraph=False
                    ),
                ),
                (
                    "Ablation-wo-VLMLinearization",
                    BiBridgeRAG(
                        store, bi_index, hub, method_name="Ablation-wo-VLMLinearization", max_hops=3, use_vlm_linearization=False
                    ),
                ),
                ("Bi-Bridge-Hops-1", BiBridgeRAG(store, bi_index, hub, method_name="Bi-Bridge-Hops-1", max_hops=1)),
                ("Bi-Bridge-Hops-2", BiBridgeRAG(store, bi_index, hub, method_name="Bi-Bridge-Hops-2", max_hops=2)),
                ("Bi-Bridge-Hops-4", BiBridgeRAG(store, bi_index, hub, method_name="Bi-Bridge-Hops-4", max_hops=4)),
            ]

            methods_suite = (
                [(mn, mo) for mn, mo in full_suite if mn in PILOT_METHODS]
                if stage == "pilot"
                else full_suite
            )

            eval_tasks: List[asyncio.Task] = []
            for m_name, m_obj in methods_suite:
                print(f"\n=== [{lang.upper()}] Executing {m_name} ({len(samples)} samples) ===")
                t_file = traces_dir / f"{lang}_{m_name}.jsonl"
                traces = await run_method_on_samples(m_obj, m_name, samples, t_file, concurrency=38)
                eval_tasks.append(
                    asyncio.create_task(evaluate_method_traces(m_name, samples, traces, store, hub, eval_jsonl))
                )

            lang_eval_results = await asyncio.gather(*eval_tasks)
            for er in lang_eval_results:
                all_eval_rows.extend(er)

        if stage != "index_only" and all_eval_rows:
            # Merge cleanly with any other v2.1-judged methods already on disk
            merged_by_key: Dict[str, Dict[str, Any]] = {}
            if eval_jsonl.exists():
                for ln in eval_jsonl.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        obj = json.loads(ln)
                        if obj.get("judge_version") == PIPELINE_CACHE_VERSION:
                            merged_by_key[f"{obj['method_name']}::{obj['sample_id']}"] = obj
            for er_row in all_eval_rows:
                merged_by_key[f"{er_row['method_name']}::{er_row['sample_id']}"] = er_row

            final_rows = list(merged_by_key.values())
            with open(eval_jsonl, "w", encoding="utf-8") as fw:
                for r_out in final_rows:
                    fw.write(json.dumps(r_out, ensure_ascii=False) + "\n")

            df_all = pd.DataFrame(final_rows)
            pd.set_option("display.max_columns", 30)
            pd.set_option("display.width", 230)
            print(f"\n=== SUMMARY TABLE ({stage.upper()}, rows={len(df_all)}) ===")
            print(aggregate_method_table(df_all).to_string(index=False))

            export_publication_tables_and_figures(df_all, results_dir)
            print("\n=== ALL TABLES & FIGURES EXPORTED TO results/tables/ AND results/figures/ ===")
    finally:
        await hub.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["all", "pilot", "index_only"])
    args = parser.parse_args()
    asyncio.run(async_main(stage=args.stage))
