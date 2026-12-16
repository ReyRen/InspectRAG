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
│   ├── indexing/bi_bridge_index.py     # UnifiedChunkStore (7,569 chunks) & Shared-Ontology Bipartite Coupled Index
│   ├── method/bi_bridge_rag.py         # Proposed Bi-Bridge RAG & configurable ablation/hop variants
│   ├── baselines/sota_baselines.py     # 9 baselines: Direct-LLM, Hybrid-RRF, DOS-RAG, StructRAG, HopRAG,
│   │                                   #   HippoRAG-2, HyperGraphRAG, Search-o1, LevelRAG
│   ├── benchmark_gen/generate_benchmark.py
│   ├── evaluation/evaluator.py         # 18 metrics, Wilcoxon & 2000-bootstrap tests, CSV/LaTeX tables & PDF/PNG plots
│   ├── smoke_test.py                   # End-to-end 10-method smoke verification
│   └── run_all_experiments.py          # Resumable master experiment runner
└── results/
    ├── evaluated_samples.jsonl         # Full 7,650 sample-level evaluation records (17 methods x 450 tasks)
    ├── raw_traces/                     # 34 JSONL files containing full retrieved chunks, hop traces & outputs
    ├── tables/                         # Main, language-split, Tier 1-3, component-family, ablation, p-value & error tables
    └── figures/                        # 5 camera-ready figures in both 300-DPI PNG and vector PDF formats
```

---

## 2. Main Experimental Summary (`InspectRAG-Bench`, `N = 450`: `300 ZH + 150 EN`)

All methods share the identical `7,569`-chunk MinerU+VLM corpus, `BAAI/bge-m3` dense retriever, `BAAI/bge-reranker-v2-m3` cross-encoder, top-`K = 10` retrieval budget, and frozen `Qwen3.8-27B` backbone (`temperature = 0.0`), evaluated independently by `deepseek-v4.1-flash-1214`:

| Method | Venue / Paradigm | Norm-R@10 | Mech-R@10 | Joint-Hit@10 | nDCG@10 | CMCR↓ | CJA | Comp-F1 | TEA | AKR | MCC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Direct-LLM` | Zero-Retrieval | 0.00 | 0.00 | 0.00 | 0.00 | -- | 54.22 | 46.31 | 64.44 | 41.16 | 61.94 |
| `Hybrid-RRF-Rerank` | Single-Turn Hybrid | 74.11 | 9.59 | 25.56 | 50.17 | 20.30 | 58.44 | 47.91 | 85.78 | 57.15 | 68.39 |
| `DOS-RAG` | EMNLP 2025 | 62.44 | 7.27 | 20.00 | 31.27 | 11.97 | 55.78 | 44.74 | 83.78 | 53.25 | 66.94 |
| `StructRAG` | ICLR 2025 | 74.11 | 9.59 | 25.56 | 50.17 | 20.30 | 60.22 | 51.23 | 85.33 | 57.92 | 70.06 |
| `HopRAG` | ACL 2025 | 72.22 | 8.72 | 23.33 | 49.55 | 16.98 | 55.56 | 44.60 | 85.56 | 56.44 | 67.89 |
| `HippoRAG-2` | ICML 2025 | 72.67 | 9.30 | 24.89 | 49.59 | 21.12 | 56.89 | 46.36 | 84.22 | 56.10 | 68.06 |
| `HyperGraphRAG` | NeurIPS 2025 | 74.11 | 9.01 | 25.33 | 49.90 | 19.48 | 57.56 | 45.61 | 86.00 | 56.36 | 68.67 |
| `Search-o1` | EMNLP 2025 | 69.67 | 6.10 | 22.22 | 48.48 | 15.07 | 58.44 | 49.28 | **86.67** | 60.13 | 70.50 |
| `LevelRAG` | 2025 Multi-Hop SOTA | 71.00 | 16.28 | 28.44 | 50.03 | 24.15 | 61.11 | 52.45 | 85.11 | 57.39 | 68.44 |
| **`Bi-Bridge-RAG` (Ours)** | **Proposed** | **75.22** | **20.64** | **34.44** | **51.82** | **10.91** | **70.00** | **62.48** | 86.22 | **65.01** | **70.83** |

*(Note: All paired Wilcoxon signed-rank tests comparing `Bi-Bridge-RAG` against all 9 baselines on `Joint-Hit@10`, `CMCR↓`, `CJA`, and `AKR` achieve $p < 6 \times 10^{-4}$; see `results/tables/table5_statistical_significance.csv`.)*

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
