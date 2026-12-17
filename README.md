# InspectRAG: Bipartite Ontology Bridging & Sub-Document Instance-Scoped Evidence Closure for Electronic Component Reliability Verification

This repository contains the complete dataset manifest, parsed multimodal structured corpus (**96 authentic bilingual PDFs**, excluding corrupt `en_spec_001`, linearized into **10,510 sub-document scope-isolated chunks**), **`InspectRAG-Bench v1.1`** forensically audited bilingual multi-hop benchmark (`450` tasks, with original `v1.0` preserved in `datasets/benchmark/v1_0_original/`), reproducible implementation of **`Bi-Bridge RAG`** and **9 baselines** (including 2025 SOTA Graph/Hypergraph/Structure/Agentic RAG methods) + **2 controlled Hop-3 frozen-prefix baselines** + **7 module ablations & hop-sensitivity variants**, and all **8,550 symmetrically evaluated experimental traces, statistical tables, and 300-DPI/vector figures**.

---

## 1. Repository Structure

```text
InspectRAG/
├── configs/
│   └── experiment_config.yaml          # Unified experiment & endpoint configuration (env-var parameterized)
├── datasets/
│   ├── original/                       # Chinese industrial specifications, datasheets & reliability books
│   ├── english_open/                   # Open NASA / ECSS / MIL standards, datasheets & PoF literature
│   │   ├── README.md
│   │   └── dataset_manifest.json       # Official download URLs, page counts & SHA256 checksums
│   ├── parsed_corpus/
│   │   ├── corpus_catalog.json         # Corpus catalog (en_spec_001 excluded via CORRUPT_EXCLUDED_DOCS)
│   │   ├── zh/*/doc_structured.json    # 46 MinerU v4 + VLM-transcribed Chinese documents
│   │   └── en/*/doc_structured.json    # 50 authentic MinerU v4 + VLM-transcribed English documents
│   └── benchmark/
│       ├── v1_0_original/              # Archived v1.0 benchmark files for full audit traceability
│       ├── v1_1_audit_changelog.jsonl  # Item-level forensic audit & repair changelog
│       ├── inspect_rag_bench_zh.jsonl  # 300 verified Tier-1/2/3 Chinese verification tasks (v1.1)
│       └── inspect_rag_bench_en.jsonl  # 150 verified Tier-1/2/3 English verification tasks (v1.1)
├── src/
│   ├── common/llm_clients.py           # Async least-inflight multi-GPU hub + versioned SQLite cache (v2.1_audited_symmetric)
│   ├── preprocessing/parse_corpus.py   # Lossless PDF splitter, MinerU v4 table stitcher & VLM curve transcriber
│   ├── indexing/bi_bridge_index.py     # Scope-isolated UnifiedChunkStore (10,510 chunks) & Full-Coverage PoF Causal Hypergraph
│   ├── method/bi_bridge_rag.py         # Proposed Bi-Bridge RAG, controlled Hop-3 modes & symmetric synthesis prompt
│   ├── baselines/sota_baselines.py     # 9 baselines (all strictly <= 10 chunks, max_tokens=3400): Direct-LLM, Hybrid-RRF,
│   │                                   #   DOS-RAG, StructRAG, HopRAG, HippoRAG-2, HyperGraphRAG, Search-o1, LevelRAG
│   ├── benchmark_gen/generate_benchmark.py
│   ├── evaluation/evaluator.py         # Exact/approx closure, 4-way sub-doc contamination, exact McNemar & clustered bootstrap
│   ├── smoke_test.py                   # End-to-end smoke verification
│   └── run_all_experiments.py          # Staged master runner (--stage index_only | pilot | all)
└── results/
    ├── evaluated_samples.jsonl         # Full 8,550 sample-level evaluation records (19 methods x 450 tasks)
    ├── raw_traces/                     # 38 JSONL files containing retrieved chunks (<= 10), hop traces & finish_reason
    ├── tables/                         # Main, language-split, Tier 1-3, Multi-Hop Core (2b), family, ablation,
    │                                   #   Controlled Hop-3 (4b), clustered-bootstrap/McNemar p-values (5) & 4-way contamination (7)
    └── figures/                        # 5 camera-ready figures in both 300-DPI PNG and vector PDF formats
```

---

## 2. Main Symmetric Experimental Summary (`InspectRAG-Bench v1.1`, `N = 450`: `300 ZH + 150 EN`)

All 19 methods share the **exact same `10,510`-chunk scope-isolated corpus**, **`BAAI/bge-m3`** dense retriever, **`BAAI/bge-reranker-v2-m3`** cross-encoder, **strict `<= 10` chunk input cap**, **unified `Qwen3.8-27B` backbone across both offline graph/hypergraph indexing and online inference** (`temperature = 0.0`, symmetric `max_tokens = 3400`, identical `build_final_synthesis_prompt`), and **independent blind judging via `deepseek-v4.1-flash-1214`** (pure Judge `TEA`, zero rule-override mixing):

| Method | Venue / Paradigm | Mech-R@10 | Coupled-R@10 | Joint-Hit@10 | Closure@10 | Strict-Clos@10 | AKR | CPD-F1 | Doc-SMCR↓ | True-SMCR↓ | Aff-WMCit↓ | Norm-R@10 | TEA | CJA | Comp-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Direct-LLM` | Zero-Retrieval | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 42.42 | 46.88 | -- | -- | -- | 0.00 | 27.78 | 58.67 | 51.44 |
| `Hybrid-RRF-Rerank` | Single-Turn Hybrid | 10.17 | 77.30 | 25.11 | 5.95 | 3.78 | 62.65 | 70.78 | 26.04 | 41.28 | 32.44 | 83.44 | 63.56 | 64.89 | 63.13 |
| `DOS-RAG` | EMNLP 2025 | 6.98 | 68.11 | 19.78 | 3.78 | 0.54 | 59.23 | 68.10 | 15.98 | 32.51 | 26.44 | 71.67 | 58.00 | 62.22 | 60.13 |
| `StructRAG` | ICLR 2025 | 10.17 | 77.30 | 25.11 | 5.95 | 3.78 | 63.46 | 70.35 | 26.04 | 41.28 | 36.22 | 83.44 | 64.67 | 65.33 | 58.63 |
| `HopRAG` | ACL 2025 | 7.85 | 77.30 | 24.00 | 5.41 | 1.08 | 62.98 | 70.93 | 20.29 | 36.21 | 29.78 | 83.33 | 64.89 | 66.22 | 60.08 |
| `HippoRAG-2` | ICML 2025 | 10.76 | 73.51 | 24.89 | 5.41 | 3.24 | 61.59 | 70.71 | 28.47 | 43.17 | 32.67 | 81.22 | 63.11 | 64.44 | 63.13 |
| `HyperGraphRAG` | NeurIPS 2025 | 7.85 | 78.38 | 24.00 | 3.24 | 2.70 | 62.30 | 70.33 | 24.43 | 38.87 | 34.67 | 84.67 | 65.56 | 65.78 | 63.87 |
| `Search-o1` | EMNLP 2025 | 4.36 | 68.11 | 20.44 | 2.16 | 1.08 | 63.50 | 71.95 | 18.11 | 30.29 | 30.44 | 78.44 | 68.67 | 68.00 | 65.26 |
| `LevelRAG` | 2025 Multi-Hop SOTA | 13.37 | 73.51 | 29.56 | 8.65 | 3.24 | 63.42 | 70.70 | 23.80 | 36.40 | 32.44 | 84.22 | 66.67 | 67.33 | 64.53 |
| **`Bi-Bridge-RAG` (Ours)** | **Proposed** | **32.27** | **81.62** | **44.22** | **21.08** | **16.22** | **65.01** | **72.46** | **9.51** | **23.05** | **23.11** | **87.67** | 68.22 | **71.56** | **69.56** |

*(See `results/tables/table4_ablation_and_hops.csv` for full module ablations & hop convergence, `results/tables/table4b_controlled_hop3_tier3.csv` for frozen-prefix Hop-3 attribution, `results/tables/table5_statistical_significance.csv` for Exact Two-Sided McNemar & Primary-Document-Clustered 2,000-iteration Bootstrap tests, and `results/tables/table7_contamination_decomposition.csv` for 4-way sub-document contamination & exclusion-aware citation decomposition.)*

---

## 3. Reproducing the Experiments

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `configs/experiment_config.yaml` to `configs/experiment_config.local.yaml` (gitignored) or export environment variables (`BACKBONE_BASE_URL_1`, `BACKBONE_API_KEY`, `EMBEDDING_BASE_URL`, `RERANKER_BASE_URL`, `JUDGE_BASE_URL`, `JUDGE_API_KEY`).
3. Run staged indexing, pilot verification, or the full 19-method symmetric evaluation suite:
   ```bash
   PYTHONPATH=. python -u src/run_all_experiments.py --stage index_only
   PYTHONPATH=. python -u src/run_all_experiments.py --stage pilot
   PYTHONPATH=. python -u src/run_all_experiments.py --stage all
   ```
