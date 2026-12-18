"""Offline contract unit tests for P04 TechDatasheetQA converter & E3 scorer."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.inspect_v3.techdatasheet_p04 import build_contract_roundtrip_fixture

PACK = Path("/storage-md0/renyuan/InspectRAG_BM25_probe_76afa3c")


class TestP04ExternalContract(unittest.TestCase):
    def test_contract_roundtrip_and_full_135_schema(self) -> None:
        scorer = PACK / "nextplan" / "external" / "score_external.py"
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            dev_gold, dev_pred, full_135 = build_contract_roundtrip_fixture(tdp)
            out_dev = tdp / "dev_report.json"
            proc = subprocess.run(
                [sys.executable, str(scorer), "--dev-only", "--gold", str(dev_gold), "--pred", str(dev_pred), "--out", str(out_dev)],
                capture_output=True,
                text=True,
                check=True,
            )
            rep = json.loads(out_dev.read_text(encoding="utf-8"))
            self.assertEqual(rep["split"], "dev")
            self.assertEqual(rep["groups"]["lookup_dev"]["joint"]["hits"], 20)
            self.assertEqual(rep["groups"]["lookup_dev"]["joint"]["n"], 20)

            # Verify 135-row manifest passes strict prepare() counts (20 dev + 40 lookup + 32/24/14/5 structure)
            manifest_rows = [json.loads(l) for l in full_135.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(manifest_rows), 135)
            test_preds = [
                {
                    "id": r["id"],
                    "status": "ok",
                    "answer": r["answer"],
                    "evidence": r["evidence"],
                }
                for r in manifest_rows
                if r["split"] == "test"
            ]
            self.assertEqual(len(test_preds), 115)
            tp_file = tdp / "test_preds.jsonl"
            tp_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test_preds) + "\n", encoding="utf-8")
            out_test = tdp / "test_report.json"
            subprocess.run(
                [sys.executable, str(scorer), "--gold", str(full_135), "--pred", str(tp_file), "--out", str(out_test)],
                capture_output=True,
                text=True,
                check=True,
            )
            trep = json.loads(out_test.read_text(encoding="utf-8"))
            self.assertEqual(trep["groups"]["lookup"]["joint"]["n"], 40)
            self.assertEqual(trep["groups"]["structure"]["joint"]["n"], 75)


if __name__ == "__main__":
    unittest.main(verbosity=2)
