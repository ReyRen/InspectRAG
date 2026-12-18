# InspectRAG v3 Claim Status & Scientific Boundary Log (P08)

| Claim | Primary Contrast | Units / Clusters | Delta (95% CI) | Raw p / Holm p | Current Scientific Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **H1** | `conditional_bundle` vs `same_backbone_contrast` | 6 / 5 | 0.0000 [0.0000, 0.0000] | 1.0000 / 1.0000 | `dev_diagnostic_only_pending_blind_adjudication` |
| **H2** | `mechanism_gap` vs `bm25_doc_scope` | 21 / 16 | -0.0476 [-0.1667, 0.0000] | 1.0000 / 1.0000 | `pending_p01_human_review_and_high_falsification_risk` |
| **H3** | `branch_replay` vs `unknown_abstain` | 6 / 5 | 1.0000 [1.0000, 1.0000] | 0.0625 / 0.1875 | `dev_diagnostic_supported_pending_blind_adjudication` |
| **E3** | `inspect_v3` vs `bm25` | 0 / 0 | NA [NA, NA] | NA / NA | `pending_manual_cloudflare_download` |

## Key Scientific Conclusions & Remaining Gates
1. **H1 & H3 (Strongest Verified Technical Mechanisms — Dev Diagnostic)**: On the 48-item counterfactual suite, `conditional_bundle` / `branch_replay` achieves **48/48 valid proofs, 6/6 H1, 6/6 H3, 0/14 unsafe pass, 0/12 unsupported pass**, and **12/12 post-supplement recompute** via `minimum_request.py`, whereas real `Qwen3.8-27B` baselines (`direct`, `hybrid_rrf_rerank`, `levelrag`, `bi_bridge_76afa3c`, `same_backbone_contrast`) score `0/6` on H3 (`24–28/48` valid, `4–7/14` unsafe passes) and even 2-step `search_o1` scores `2/6` H3 (`41/48` valid). Every ablation (`-cross_reference`, `-contrast`, `-unknown_state`, `-completeness`, `-counterexample`) degrades cleanly.
2. **H2 (Honest Falsification Finding)**: On the 185 Tier-3 items, deterministic pre-screen confirms only `21` (`tol=0`) / `16` (`tol=1`) uncovered `mechanism_required` candidates before human filtering. Controlled Hop-3 experiments (`bm25_doc_scope`, `explicit_xref`, `same_backbone_rewrite`, `flat_cards`, `cop_hop3`, `edge_shuffle_{17,41,73}`, `mechanism_gap`) show whether graph topology adds beyond simple doc-scoped BM25 — **do NOT claim H2 confirmatory support until P01 dual human blind review confirms sufficient independent clusters**.
3. **E1 & E5 Disjoint Internal Holdout (`158` items / `23` clusters, Pre-Adjudication Diagnostic)**: Real `Qwen3.8-27B` paired runs and `selective.py` calibration (fitted on 16 calibration clusters, scored on 23 disjoint holdout clusters + 40 evidence-deleted U counterfactuals) are completely reproducible via `paired.py` and `cost_report.py`.
4. **Three Explicit Remaining External/Human Gates for Final Publication Freeze**:
   - Complete dual independent human blind review over `p01/h2_blind_review/h2_blind_review_pack.jsonl` and `p01/full450_audit/full450_blind_review_pack.jsonl`;
   - Manually download `TechDatasheetQA_v1.2.0_2026-12-14.zip` from `https://data.mendeley.com/datasets/pcdsrf6kyr/1` (Cloudflare-gated) to unlock E3 24-PDF blind test;
   - Mount local HuggingFace `bge-m3` / `bge-reranker-v2-m3` and `atr-router.zip` inside `/storage-md0/renyuan/external_tools/ATR` to execute full learned ATR.
