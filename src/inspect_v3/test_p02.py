"""Offline contract & integrity unit tests for P02 (blinding, cache invalidation, units, failure preservation)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.inspect_v3.pilot_p02 import predict_rule_baseline
from src.inspect_v3.telemetry import ContentHashCache, CostLedger, evidence_fingerprint
from src.inspect_v3.units_expr import (
    UNK,
    abs_resistance_change,
    combine_branch_verdicts,
    compare_op,
    convert_unit,
    eval_linear_r_limit,
    eval_min_ir_limit,
    rel_resistance_change_pct,
    replay_branches,
)

PACK = Path("/storage-md0/renyuan/InspectRAG_BM25_probe_76afa3c")


class TestP02Contracts(unittest.TestCase):
    def test_same_query_different_evidence_invalidates_cache(self) -> None:
        inputs = [
            json.loads(l)
            for l in (PACK / "nextplan" / "seeds" / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        # Find two items with identical query text but different evidence (variant 'a' vs 'missing')
        by_q: dict[str, list[dict]] = {}
        for x in inputs:
            by_q.setdefault(x["query"], []).append(x)
        same_q_pairs = [v for v in by_q.values() if len(v) >= 2]
        self.assertTrue(len(same_q_pairs) >= 6, "Expected >=6 same-query different-evidence pairs in dev48")

        with tempfile.TemporaryDirectory() as td:
            cache = ContentHashCache(Path(td) / "test.sqlite")
            for pair in same_q_pairs:
                a, b = pair[0], pair[1]
                self.assertNotEqual(evidence_fingerprint(a["evidence"]), evidence_fingerprint(b["evidence"]))
                ka = ContentHashCache.make_key("direct", "Qwen3.8-27B", "v1", a["query"], a["evidence"])
                kb = ContentHashCache.make_key("direct", "Qwen3.8-27B", "v1", b["query"], b["evidence"])
                self.assertNotEqual(ka, kb)
                cache.set(ka, {"verdict": "Pass"})
                self.assertIsNone(cache.get(kb), "Deleting evidence MUST NOT reuse cached answer!")
            cache.close()

    def test_unit_equivalence_boundary_and_expressions(self) -> None:
        self.assertEqual(convert_unit("0.08", "Ω", "mΩ"), convert_unit("80", "mΩ", "mΩ"))
        self.assertEqual(convert_unit("1.0008", "kΩ", "Ω"), convert_unit("1000.8", "Ω", "Ω"))
        self.assertEqual(compare_op("50", "<=", "50"), "Pass")
        self.assertEqual(compare_op("50", "<", "50"), "Fail")
        self.assertEqual(rel_resistance_change_pct("1000", "Ω", "1.0008", "kΩ"), convert_unit("0.08", "%", "%"))
        self.assertEqual(abs_resistance_change("0.800", "Ω", "0.860", "Ω", "Ω"), convert_unit("0.060", "Ω", "Ω"))
        self.assertEqual(str(eval_linear_r_limit("1.5", "0.800", "0.05")), "0.062000")
        self.assertEqual(eval_min_ir_limit("10000", "100", "39", "pF"), convert_unit("10000", "MΩ", "MΩ"))
        self.assertEqual(combine_branch_verdicts(["Pass", "Pass"], exhaustive=True), "Pass")
        self.assertEqual(combine_branch_verdicts(["Pass", "Fail"], exhaustive=True), UNK)
        self.assertEqual(combine_branch_verdicts(["Pass", "Pass"], exhaustive=False), UNK)

    def test_empty_evidence_and_foreign_citation_rejected(self) -> None:
        pred = predict_rule_baseline({"id": "empty1", "query": "DK2 80 mΩ", "evidence": []}, "bm25_raw")
        self.assertEqual(pred["verdict"], UNK)
        self.assertEqual(pred["branches"], [])

        v, rep = replay_branches(
            [{"evidence_ids": ["ghost_id"], "op": "<=", "limit": "100", "value": "80", "unit": "mΩ"}],
            available_evidence_ids={"real_id"},
        )
        self.assertEqual(v, UNK)
        self.assertEqual(rep, [])

    def test_failed_row_preserved_in_cost_and_error_ledgers(self) -> None:
        ledger = CostLedger("E1", "test", "r1", "b1", "m1", "hw1")
        ledger.add_row("direct", "q1", "cold", 1, "parse_error", calls=1, input_tokens=50, output_tokens=10, elapsed_ms=12.5, error_reason="bad_json")
        self.assertEqual(len(ledger.rows), 1)
        self.assertEqual(len(ledger.errors), 1)
        self.assertEqual(ledger.errors[0]["include_in_denominator"], "1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
