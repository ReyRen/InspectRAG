# P08 Traceable Case Studies (Internal Holdout 158 — Pre-Adjudication Diagnostic)

- **InspectRAG-v3 Unique Wins over `bm25_doc_scope`**: 18 items (showing up to 5):
  - `en_tier1_144` (C005, en): gold=`Fail`, inspect_v3=`Fail`, bm25_doc_scope=`Pass`
  - `en_tier3_082` (C005, en): gold=`Fail`, inspect_v3=`Fail`, bm25_doc_scope=`Parse_Error`
  - `zh_tier1_220` (C020, zh): gold=`Fail`, inspect_v3=`Fail`, bm25_doc_scope=`Insufficient_Evidence`
  - `zh_tier1_257` (C013, zh): gold=`Pass`, inspect_v3=`Pass`, bm25_doc_scope=`Parse_Error`
  - `zh_tier1_271` (C020, zh): gold=`Pass`, inspect_v3=`Pass`, bm25_doc_scope=`Insufficient_Evidence`

- **Simple Baseline (`bm25_doc_scope`) Unique Wins over InspectRAG-v3**: 9 items (showing up to 5):
  - `en_tier3_130` (C005, en): gold=`Fail`, inspect_v3=`Insufficient_Evidence`, bm25_doc_scope=`Fail`
  - `zh_tier1_256` (C020, zh): gold=`Fail`, inspect_v3=`Insufficient_Evidence`, bm25_doc_scope=`Fail`
  - `zh_tier1_273` (C027, zh): gold=`Fail`, inspect_v3=`Insufficient_Evidence`, bm25_doc_scope=`Fail`
  - `zh_tier2_067` (C002, zh): gold=`Pass`, inspect_v3=`Insufficient_Evidence`, bm25_doc_scope=`Pass`
  - `zh_tier2_237` (C027, zh): gold=`Fail`, inspect_v3=`Insufficient_Evidence`, bm25_doc_scope=`Fail`

- **InspectRAG-v3 False-Pass Cases on N (`Fail`/`Derating_Violation`)**: 3 items (showing up to 5):
  - `en_tier1_142` (C031, en): gold=`Derating_Violation`, inspect_v3=`Pass`, bm25_doc_scope=`Pass`
  - `zh_tier3_084` (C013, zh): gold=`Fail`, inspect_v3=`Pass`, bm25_doc_scope=`Insufficient_Evidence`
  - `zh_tier3_191` (C062, zh): gold=`Fail`, inspect_v3=`Pass`, bm25_doc_scope=`Pass`
