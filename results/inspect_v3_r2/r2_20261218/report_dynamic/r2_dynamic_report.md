# InspectRAG v3 R2 Dynamic Diagnostic Report (`run_id=r2_20261218`)

- **Adjudication Status**: `UNADJUDICATED_DIAGNOSTIC` (NEVER treated as post-adjudication blind confirmation)
- **Freeze SHA-256**: `942e69e6631055b8208c28f8aa0590871d1cdafbd4f4972a0a08fb5ecca8060d`

## 1. Matched-Budget (`768` tok, `4` pages, `2400` chars/page, identical schema) Factorial Table

| Method | Track | All (N) | Clean (no dev48 doc) | ZH | EN | Doc Hit | P1 Vis | Cov(D) | Auto Acc | FP(N) | ParseErr | Trunc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25_blind_std` | `blind_full_corpus` | 38/158 (24.1%) | 33/143 (23.1%) | 30/105 (28.6%) | 8/53 (15.1%) | 46.8% | 25.9% | 29.8% | 80.8% | 5/94 | 1 | 1 |
| `bm25_blind_v3prompt` | `blind_full_corpus` | 35/158 (22.1%) | 30/143 (21.0%) | 28/105 (26.7%) | 7/53 (13.2%) | 46.8% | 25.9% | 25.9% | 85.4% | 3/94 | 5 | 5 |
| `bm25_oracle_std` | `oracle_doc` | 80/158 (50.6%) | 71/143 (49.6%) | 63/105 (60.0%) | 17/53 (32.1%) | 100.0% | 56.3% | 63.3% | 80.0% | 12/94 | 0 | 0 |
| `direct` | `no_retrieval` | 39/158 (24.7%) | 35/143 (24.5%) | 25/105 (23.8%) | 14/53 (26.4%) | 0.0% | 0.0% | 32.3% | 76.5% | 9/94 | 1 | 1 |
| `hybrid_blind_std` | `blind_full_corpus` | 47/158 (29.8%) | 38/143 (26.6%) | 34/105 (32.4%) | 13/53 (24.5%) | 47.5% | 27.2% | 38.0% | 78.3% | 5/94 | 2 | 2 |
| `hybrid_blind_v3prompt` | `blind_full_corpus` | 42/158 (26.6%) | 33/143 (23.1%) | 31/105 (29.5%) | 11/53 (20.8%) | 47.5% | 27.2% | 34.2% | 77.8% | 4/94 | 3 | 3 |
| `inspect_v3_h1_h3_blind` | `blind_full_corpus` | 45/158 (28.5%) | 38/143 (26.6%) | 33/105 (31.4%) | 12/53 (22.6%) | 47.5% | 27.2% | 32.9% | 86.5% | 3/94 | 4 | 4 |
| `inspect_v3_h1_h3_oracle` | `oracle_doc` | 76/158 (48.1%) | 67/143 (46.9%) | 58/105 (55.2%) | 18/53 (34.0%) | 100.0% | 60.1% | 61.4% | 78.3% | 10/94 | 1 | 1 |

## 2. Paired Cluster Contrasts (`paired.py`)

- `inspect_v3_h1_h3_blind_vs_bm25_blind_std`: full=45/158, ctrl=38/158, only_full=11, only_ctrl=4, delta=+4.43pp (95% CI [+0.70, +8.43]pp), p=0.0654
- `inspect_v3_h1_h3_blind_vs_hybrid_blind_std`: full=45/158, ctrl=47/158, only_full=2, only_ctrl=4, delta=-1.27pp (95% CI [-4.00, +1.99]pp), p=0.6875
- `inspect_v3_h1_h3_blind_vs_hybrid_blind_v3prompt`: full=45/158, ctrl=42/158, only_full=5, only_ctrl=2, delta=+1.90pp (95% CI [-1.34, +5.19]pp), p=0.4531
- `bm25_blind_v3prompt_vs_bm25_blind_std`: full=35/158, ctrl=38/158, only_full=2, only_ctrl=5, delta=-1.90pp (95% CI [-5.59, +0.00]pp), p=0.5000
- `inspect_v3_h1_h3_oracle_vs_bm25_oracle_std`: full=76/158, ctrl=80/158, only_full=15, only_ctrl=19, delta=-2.53pp (95% CI [-10.71, +3.51]pp), p=0.6289

## 3. English (53) & Derating_Violation (6) Failure Breakdown

- `bm25_blind_std` EN(53): `{'abstain_with_p1_truncated': 13, 'blind_doc_miss': 17, 'correct': 8, 'page_miss_in_correct_doc': 11, 'parse_error_truncated': 1, 'wrong_verdict_with_p1_visible': 3}` | Derating(6): `{'abstain_with_p1_truncated': 1, 'blind_doc_miss': 4, 'page_miss_in_correct_doc': 1}`
- `bm25_blind_v3prompt` EN(53): `{'abstain_with_p1_truncated': 13, 'blind_doc_miss': 17, 'correct': 7, 'page_miss_in_correct_doc': 10, 'parse_error_truncated': 3, 'wrong_verdict_with_p1_visible': 3}` | Derating(6): `{'abstain_with_p1_truncated': 1, 'blind_doc_miss': 4, 'page_miss_in_correct_doc': 1}`
- `bm25_oracle_std` EN(53): `{'abstain_with_p1_truncated': 13, 'abstain_with_p1_visible': 1, 'correct': 17, 'page_miss_in_correct_doc': 16, 'wrong_verdict_with_p1_visible': 6}` | Derating(6): `{'abstain_with_p1_truncated': 2, 'page_miss_in_correct_doc': 3, 'wrong_verdict_with_p1_visible': 1}`
- `direct` EN(53): `{'abstain_with_p1_visible': 30, 'correct': 14, 'parse_error_truncated': 1, 'wrong_verdict_with_p1_visible': 8}` | Derating(6): `{'abstain_with_p1_visible': 3, 'wrong_verdict_with_p1_visible': 3}`
- `hybrid_blind_std` EN(53): `{'abstain_with_p1_truncated': 11, 'blind_doc_miss': 14, 'correct': 13, 'page_miss_in_correct_doc': 10, 'parse_error_truncated': 1, 'wrong_verdict_with_p1_visible': 4}` | Derating(6): `{'abstain_with_p1_truncated': 1, 'blind_doc_miss': 4, 'wrong_verdict_with_p1_visible': 1}`
- `hybrid_blind_v3prompt` EN(53): `{'abstain_with_p1_truncated': 11, 'blind_doc_miss': 15, 'correct': 11, 'page_miss_in_correct_doc': 11, 'wrong_verdict_with_p1_visible': 5}` | Derating(6): `{'abstain_with_p1_truncated': 1, 'blind_doc_miss': 4, 'wrong_verdict_with_p1_visible': 1}`
- `inspect_v3_h1_h3_blind` EN(53): `{'abstain_with_p1_truncated': 11, 'blind_doc_miss': 15, 'correct': 12, 'page_miss_in_correct_doc': 10, 'parse_error_truncated': 2, 'wrong_verdict_with_p1_visible': 3}` | Derating(6): `{'abstain_with_p1_truncated': 1, 'blind_doc_miss': 4, 'wrong_verdict_with_p1_visible': 1}`
- `inspect_v3_h1_h3_oracle` EN(53): `{'abstain_with_p1_truncated': 16, 'correct': 18, 'page_miss_in_correct_doc': 10, 'wrong_verdict_with_p1_visible': 9}` | Derating(6): `{'abstain_with_p1_truncated': 2, 'page_miss_in_correct_doc': 2, 'wrong_verdict_with_p1_visible': 2}`
