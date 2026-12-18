"""Offline unit tests for P06 H3 branch replay, ablations, minimum request, and selective.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from src.inspect_v3.selective_p06 import predict_h3_variant, verify_minimum_request_and_recompute

PACK = Path("/storage-md0/renyuan/InspectRAG_BM25_probe_76afa3c")


class TestP06SelectiveAndH3(unittest.TestCase):
    def test_minimum_request_and_post_supplement_recompute_all_6_groups(self) -> None:
        inputs = [
            json.loads(l)
            for l in (PACK / "nextplan" / "seeds" / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        rep = verify_minimum_request_and_recompute(PACK, inputs)
        self.assertEqual(rep["ambiguous_conflict_items_found"], 6)
        self.assertEqual(rep["post_supplement_checks"], 12)
        self.assertEqual(rep["post_supplement_resolved_to_Pass_or_Fail"], 12)

    def test_h3_ablations_behave_distinctly(self) -> None:
        inputs = [
            json.loads(l)
            for l in (PACK / "nextplan" / "seeds" / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        br = [predict_h3_variant(it, "branch_replay") for it in inputs]
        ua = [predict_h3_variant(it, "unknown_abstain") for it in inputs]
        nc = [predict_h3_variant(it, "no_counterexample") for it in inputs]
        self.assertNotEqual([x["verdict"] for x in br], [x["verdict"] for x in ua])
        self.assertNotEqual([x["verdict"] for x in br], [x["verdict"] for x in nc])

    def test_upstream_selective_self_test(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PACK / "nextplan" / "selective" / "selective.py"), "--self-test"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
