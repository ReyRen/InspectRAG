"""End-to-End Master Orchestrator for InspectRAG (Phases 3, 4, 5, and 6):

1. Builds UnifiedChunkStore (MinerU + VLM chunks, BGE-M3 dense + no-VLM embeddings, technical BM25) for ZH & EN.
2. Constructs & verifies InspectRAG-Bench (300 ZH + 150 EN = 450 stratified Tier-1/2/3 multi-hop QA samples).
3. Builds Bi-Bridge Coupled Index + SOTA Graph Indices (HopRAG, HippoRAG-2, HyperGraphRAG).
4. Runs all 10 Main Methods + 7 Ablation/Hop-Sensitivity Variants resumably with full trajectory logging.
5. Evaluates all 18 metrics, runs paired Wilcoxon & 2000-bootstrap significance tests, and exports CSV/LaTeX tables & 300-DPI figures.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from src.common.llm_clients import UnifiedModelHub
from src.evaluation.evaluator import (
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


async def prepare_store_and_indices(
    lang: str,
    all_chunks: List[CorpusChunk],
    hub: UnifiedModelHub,
    index_dir: Path,
) -> Tuple[UnifiedChunkStore, BiBridgeCoupledIndex, HopRAGBaseline, HippoRAG2Baseline, HyperGraphRAGBaseline]:
    lang_chunks = [c for c in all_chunks if c.lang == lang]
    print(f"[{lang.upper()}] Total linearized chunks: {len(lang_chunks)}")

    emb_path = index_dir / f"embeddings_{lang}.npy"
    emb_novlm_path = index_dir / f"embeddings_novlm_{lang}.npy"

    if emb_path.exists():
        embs = np.load(str(emb_path))
        if len(embs) != len(lang_chunks):
            embs = await hub.embed_texts([c.text for c in lang_chunks])
            np.save(str(emb_path), embs)
    else:
        print(f"[{lang.upper()}] Embedding {len(lang_chunks)} chunks with BGE-M3...")
        embs = await hub.embed_texts([c.text for c in lang_chunks])
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(emb_path), embs)

    if emb_novlm_path.exists():
        embs_novlm = np.load(str(emb_novlm_path))
        if len(embs_novlm) != len(lang_chunks):
            embs_novlm = await hub.embed_texts([c.text_no_vlm for c in lang_chunks])
            np.save(str(emb_novlm_path), embs_novlm)
    else:
        print(f"[{lang.upper()}] Embedding no-VLM chunks (for w/o VLM ablation)...")
        embs_novlm = await hub.embed_texts([c.text_no_vlm for c in lang_chunks])
        np.save(str(emb_novlm_path), embs_novlm)

    store = UnifiedChunkStore(lang=lang, chunks=lang_chunks, embeddings=embs, embeddings_novlm=embs_novlm)

    # 1. Bi-Bridge Coupled Index
    bi_index = BiBridgeCoupledIndex(store)
    await bi_index.build(hub, index_dir / f"bi_bridge_index_{lang}.pkl")

    # 2. Shared Graph Annotations + HopRAG / HippoRAG-2 / HyperGraphRAG indices
    annots = await build_shared_chunk_graph_annotations(
        store, hub, index_dir / f"chunk_graph_annotations_{lang}.json"
    )
    hop_rag = HopRAGBaseline(store, hub)
    await hop_rag.build_index(annots, index_dir / f"hoprag_index_{lang}.pkl")

    hippo_rag2 = HippoRAG2Baseline(store, hub)
    await hippo_rag2.build_index(annots, index_dir / f"hipporag2_index_{lang}.pkl")

    hyper_rag = HyperGraphRAGBaseline(store, hub)
    await hyper_rag.build_index(annots, index_dir / f"hypergraphrag_index_{lang}.pkl")

    return store, bi_index, hop_rag, hippo_rag2, hyper_rag


async def run_method_on_samples(
    method_obj: Any,
    method_name: str,
    samples: List[Dict[str, Any]],
    trace_file: Path,
    concurrency: int = 12,
) -> List[Dict[str, Any]]:
    """Run one RAG method over all benchmark samples with line-level checkpointing."""
    existing: Dict[str, Dict[str, Any]] = {}
    if trace_file.exists():
        for ln in trace_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[obj["sample_id"]] = obj

    pending = [s for s in samples if s["sample_id"] not in existing]
    print(f"  -> [{method_name}] Cached: {len(existing)}/{len(samples)}, Pending: {len(pending)}")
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
    """Evaluate all 18 metrics with per-(method, sample) resumable checkpointing."""
    cached_eval: Dict[str, Dict[str, Any]] = {}
    if eval_cache_file.exists():
        for ln in eval_cache_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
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
            row_prev["error_bucket"] = classify_error_bucket(
                s["tier"], det, float(row_prev.get("tea", det["tea_rule"])), float(row_prev.get("akr", 0.0))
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

    hub = UnifiedModelHub(cfg, cache_dir=parsed_root / "_model_cache")

    try:
        print("=== Building Unified Linearized Chunks Across 97 Parsed Documents ===")
        all_chunks = build_chunks_from_structured_docs(parsed_root)
        print(f"Total corpus chunks built: {len(all_chunks)}")

        all_eval_rows: List[Dict[str, Any]] = []

        for lang, target_n in [("zh", int(cfg["benchmark"]["zh_samples"])), ("en", int(cfg["benchmark"]["en_samples"]))]:
            store, bi_index, hop_rag, hippo_rag2, hyper_rag = await prepare_store_and_indices(
                lang, all_chunks, hub, index_dir
            )

            bench_file = bench_dir / f"inspect_rag_bench_{lang}.jsonl"
            samples = await build_benchmark_for_lang(store, hub, bench_file, target_count=target_n, seed=42)
            print(f"[{lang.upper()}] Benchmark ready: {len(samples)} samples.")

            if stage == "index_and_bench_only":
                continue

            # Assemble all 10 Main Methods + 7 Ablation/Hop Variants
            methods_suite = [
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
                # Ablations & Hop Convergence
                ("Ablation-wo-ScopedReProbing", BiBridgeRAG(store, bi_index, hub, method_name="Ablation-wo-ScopedReProbing", max_hops=3, use_scoped_reprobing=False)),
                ("Ablation-wo-BridgeOntology", BiBridgeRAG(store, bi_index, hub, method_name="Ablation-wo-BridgeOntology", max_hops=3, use_bridge_ontology=False)),
                ("Ablation-wo-CausalHypergraph", BiBridgeRAG(store, bi_index, hub, method_name="Ablation-wo-CausalHypergraph", max_hops=3, use_hypergraph=False)),
                ("Ablation-wo-VLMLinearization", BiBridgeRAG(store, bi_index, hub, method_name="Ablation-wo-VLMLinearization", max_hops=3, use_vlm_linearization=False)),
                ("Bi-Bridge-Hops-1", BiBridgeRAG(store, bi_index, hub, method_name="Bi-Bridge-Hops-1", max_hops=1)),
                ("Bi-Bridge-Hops-2", BiBridgeRAG(store, bi_index, hub, method_name="Bi-Bridge-Hops-2", max_hops=2)),
                ("Bi-Bridge-Hops-4", BiBridgeRAG(store, bi_index, hub, method_name="Bi-Bridge-Hops-4", max_hops=4)),
            ]

            eval_tasks: List[asyncio.Task] = []
            for m_name, m_obj in methods_suite:
                print(f"\n=== [{lang.upper()}] Executing {m_name} ({len(samples)} samples) ===")
                t_file = traces_dir / f"{lang}_{m_name}.jsonl"
                traces = await run_method_on_samples(m_obj, m_name, samples, t_file, concurrency=40)
                # Overlap cloud Judge evaluation in background while GPUs immediately start the next method!
                eval_tasks.append(
                    asyncio.create_task(evaluate_method_traces(m_name, samples, traces, store, hub, eval_jsonl))
                )

            lang_eval_results = await asyncio.gather(*eval_tasks)
            for er in lang_eval_results:
                all_eval_rows.extend(er)

        if stage != "index_and_bench_only" and all_eval_rows:
            # Persist refreshed deterministic fields cleanly across all cached + newly evaluated rows
            with open(eval_jsonl, "w", encoding="utf-8") as fw:
                for er_row in all_eval_rows:
                    fw.write(json.dumps(er_row, ensure_ascii=False) + "\n")
            df_all = pd.DataFrame(all_eval_rows)
            export_publication_tables_and_figures(df_all, results_dir)
            print("\n=== ALL TABLES & FIGURES EXPORTED TO results/tables/ AND results/figures/ ===")
    finally:
        await hub.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["all", "index_and_bench_only"])
    args = parser.parse_args()
    asyncio.run(async_main(stage=args.stage))
