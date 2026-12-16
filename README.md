# InspectRAG: Bipartite Ontology Bridging & Instance-Scoped Evidence Closure for Electronic Component Reliability Verification

This repository contains the complete dataset manifest, parsed multimodal structured corpus, **`InspectRAG-Bench`** bilingual multi-hop benchmark (`450` tasks), reproducible implementation of **`Bi-Bridge RAG`** and **9 baselines** (including 2025 SOTA Graph/Hypergraph/Structure/Agentic RAG methods) + **7 ablations & hop-sensitivity variants**, and all **7,650 evaluated experimental traces, statistical tables, and 300-DPI/vector figures**.

---

## 1. Repository Structure

```text
InspectRAG/
├── configs/
│   └── experiment_config.yaml          # Unified experiment & endpoint configuration (env-var parameterized)
├── datasets/
│   ├── original/                       # Chinese industrial specifications, datasheets & reliability books
│   ├── english_open/                   # 51 open NASA / ECSS / MIL standards, datasheets & PoF literature
│   │   ├── README.md
│   │   └── dataset_manifest.json       # Official download URLs, page counts & SHA256 checksums
│   ├── parsed_corpus/
│   │   ├── corpus_catalog.json         # Catalog of all 97 bilingual PDFs (6,427 pages)
│   │   ├── zh/*/doc_structured.json    # 46 MinerU v4 + VLM-transcribed Chinese documents
│   │   └── en/*/doc_structured.json    # 51 MinerU v4 + VLM-transcribed English documents
│   └── benchmark/
│       ├── inspect_rag_bench_zh.jsonl  # 300 stratified Tier-1/2/3 Chinese verification tasks
│       └── inspect_rag_bench_en.jsonl  # 150 stratified Tier-1/2/3 English verification tasks
├── src/
│   ├── common/llm_clients.py           # Async least-loaded multi-GPU LLM/Embedding/Reranker/Judge hub + SQLite cache
│   ├── preprocessing/parse_corpus.py   # Lossless PDF splitter, MinerU v4 table stitcher & VLM curve transcriber
│   ├── indexing/bi_bridge_index.py     # UnifiedChunkStore (7,569 chunks) & Dense-Symbolic Bipartite Coupled Index
│   ├── method/bi_bridge_rag.py         # Proposed Bi-Bridge RAG & configurable ablation/hop variants
│   ├── baselines/sota_baselines.py     # 9 baselines: Direct-LLM, Hybrid-RRF, DOS-RAG, StructRAG, HopRAG,
│   │                                   #   HippoRAG-2, HyperGraphRAG, Search-o1, LevelRAG
│   ├── benchmark_gen/generate_benchmark.py
│   ├── evaluation/evaluator.py         # Multi-hop closure, decomposed contamination, Wilcoxon/bootstrap & plots
│   ├── smoke_test.py                   # End-to-end 10-method smoke verification
│   └── run_all_experiments.py          # Resumable master experiment runner
└── results/
    ├── evaluated_samples.jsonl         # Full 7,650 sample-level evaluation records (17 methods x 450 tasks)
    ├── raw_traces/                     # 34 JSONL files containing full retrieved chunks, hop traces & outputs
    ├── tables/                         # Main, language-split, Tier 1-3, Multi-Hop Core (2b), family, ablation,
    │                                   #   paired p-value, error taxonomy & contamination decomposition (Table 7)
    └── figures/                        # 5 camera-ready figures in both 300-DPI PNG and vector PDF formats
```

---

## 2. Main Experimental Summary (`InspectRAG-Bench`, `N = 450`: `300 ZH + 150 EN`)

All methods share the identical `7,569`-chunk MinerU+VLM corpus, `BAAI/bge-m3` dense retriever, `BAAI/bge-reranker-v2-m3` cross-encoder, top-`K = 10` retrieval budget, and frozen `Qwen3.8-27B` backbone (`temperature = 0.0`), evaluated independently by `deepseek-v4.1-flash-1214`:

| Method | Venue / Paradigm | Mech-R@10 | Coupled-R@10 | Joint-Hit@10 | Closure@10 | AKR | CPD-F1 | MCC | True-SMCR↓ | Ans-WMCit↓ | Norm-R@10 | TEA | CJA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Direct-LLM` | Zero-Retrieval | 0.00 | 0.00 | 0.00 | 0.00 | 41.16 | 48.09 | 61.94 | -- | -- | 0.00 | 64.44 | 54.22 |
| `Hybrid-RRF-Rerank` | Single-Turn Hybrid | 9.59 | 46.49 | 25.56 | 2.70 | 57.15 | 68.66 | 68.39 | 19.59 | 20.89 | 74.11 | 85.78 | 58.44 |
| `DOS-RAG` | EMNLP 2025 | 7.27 | 41.62 | 20.00 | 1.62 | 53.25 | 66.43 | 66.94 | 11.48 | 12.22 | 62.44 | 83.78 | 55.78 |
| `StructRAG` | ICLR 2025 | 9.59 | 46.49 | 25.56 | 2.70 | 57.92 | 69.77 | 70.06 | 19.59 | 19.33 | 74.11 | 85.33 | 60.22 |
| `HopRAG` | ACL 2025 | 8.72 | 44.86 | 23.33 | 2.16 | 56.44 | 68.89 | 67.89 | 16.41 | 18.00 | 72.22 | 85.56 | 55.56 |
| `HippoRAG-2` | ICML 2025 | 9.30 | 46.49 | 24.89 | 2.16 | 56.10 | 68.40 | 68.06 | 20.35 | 20.67 | 72.67 | 84.22 | 56.89 |
| `HyperGraphRAG` | NeurIPS 2025 | 9.01 | 46.49 | 25.33 | 1.62 | 56.36 | 67.82 | 68.67 | 18.86 | 19.33 | 74.11 | 86.00 | 57.56 |
| `Search-o1` | EMNLP 2025 | 6.10 | 40.54 | 22.22 | 0.54 | 60.13 | 70.38 | 70.50 | 13.88 | 17.33 | 69.67 | 86.67 | 58.44 |
| `LevelRAG` | 2025 Multi-Hop SOTA | 16.28 | 41.62 | 28.44 | 3.24 | 57.39 | 68.62 | 68.44 | 22.29 | 21.56 | 71.00 | 85.11 | 61.11 |
| **`Bi-Bridge-RAG` (Ours)** | **Proposed** | **19.48** | **51.35** | **33.56** | **4.86** | **65.24** | **71.09** | **71.72** | **9.11** | **12.00** | **75.56** | **90.00** | **70.89** |

*(See `results/tables/table2b_multihop_core_results.csv` for the Multi-Hop `Tier-2 + Tier-3` `N=344` evaluation, `results/tables/table4_ablation_and_hops.csv` for full module ablations & hop convergence, `results/tables/table5_statistical_significance.csv` for paired Wilcoxon & 2,000-iteration bootstrap tests, and `results/tables/table7_contamination_decomposition.csv` for Gold-Norm vs. General-Standard vs. True Wrong-Sibling Contamination decomposition.)*

---

## 3. Reproducing the Experiments

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `configs/experiment_config.yaml` to `configs/experiment_config.local.yaml` (gitignored) or export environment variables (`BACKBONE_BASE_URL_1`, `BACKBONE_API_KEY`, `EMBEDDING_BASE_URL`, `RERANKER_BASE_URL`, `JUDGE_BASE_URL`, `JUDGE_API_KEY`).
3. Run the full indexing, inference, evaluation, and table/figure generation suite:
   ```bash
   PYTHONPATH=. python -u src/run_all_experiments.py --stage all
   ```
