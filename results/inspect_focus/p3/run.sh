#!/usr/bin/env bash
set -euo pipefail

# Reproducible P3 pipeline (zero credentials; uses V3ModelClient env/local config)
REPO="${REPO:-/storage-md0/renyuan/InspectRAG}"
PACK="${PACK:-/storage-md0/renyuan/InspectRAG_P3_9eb8f29}"
PREP="${PREP:-/storage-md0/renyuan/inspect_p3_dev_01}"
P3_OUT="${P3_OUT:-$REPO/results/inspect_focus/p3}"
PY="${PY:-/storage-md0/renyuan/.venvs/inspectrag/bin/python}"

mkdir -p "$P3_OUT/p2_audit" "$P3_OUT/logic"

echo "=== 1. Pack offline check.py & prepare.py ==="
"$PY" -B "$PACK/check.py" --repo "$REPO"
if [ ! -d "$PREP" ]; then
  "$PY" -B "$PACK/prepare.py" --repo "$REPO" --out "$PREP"
fi

echo "=== 2. P2 archived & strict provenance audits + P3 logic + unit tests ==="
"$PY" -B "$PACK/audit_p2.py" --repo "$REPO" > "$P3_OUT/p2_audit/archived_audit_p2.json"
"$PY" -B "$REPO/src/inspect_focus/audit_p2_strict.py" --repo "$REPO" --out "$P3_OUT/p2_audit/strict_p2_regrade.json"
"$PY" -B "$REPO/src/inspect_focus/p3_logic.py" --prepared-dir "$PREP" --out "$P3_OUT/logic"
"$PY" -B "$REPO/src/inspect_focus/test_p3.py" --repo "$REPO"

echo "=== 3. Dry-run check on public inputs coordinate indexer & reading parser (0 LLM) ==="
"$PY" -B -c "
import json
from pathlib import Path
from src.inspect_focus.run_p3_c2 import annotate_public_evidence, parse_record_reading, mask_reading_value_preserve_unit
items = [json.loads(l) for l in Path('$PREP/public/inputs.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
assert len(items) == 21
for it in items:
    val, unit = parse_record_reading(it['query'])
    mq = mask_reading_value_preserve_unit(it['query'])
    assert unit in mq or ('µA' in mq and unit == 'μA'), (unit, mq)
    txt, coords = annotate_public_evidence(it['evidence'])
    assert len(coords) >= 5
print('Dry-run public parser/indexer OK on all 21 items')
"

echo "=== 4. Run P3 2-arm raw-text experiment (Qwen3.8-27B, temp=0, 2x1536 tokens/arm) ==="
"$PY" -B "$REPO/src/inspect_focus/run_p3_c2.py" \
  --repo "$REPO" \
  --public-inputs "$PREP/public/inputs.jsonl" \
  --out "$P3_OUT" \
  --max-tokens-per-call 1536 \
  --max-concurrency 6

echo "=== 5. Run unmodified pack score.py offline ==="
rm -rf "$P3_OUT/scores"
"$PY" -B "$PACK/score.py" \
  --data "$PREP" \
  --predictions "$P3_OUT/world_proofs.jsonl" \
  --out "$P3_OUT/scores"

echo "=== 6. Run offline isolation replay (0 LLM) ==="
"$PY" -B "$REPO/src/inspect_focus/run_p3_c2.py" \
  --repo "$REPO" \
  --public-inputs "$PREP/public/inputs.jsonl" \
  --out "$P3_OUT" \
  --prepared-dir "$PREP" \
  --replay-only
