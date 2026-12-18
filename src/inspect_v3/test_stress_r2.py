"""Track B Regression & Generalization Suite (zero LLM cost).

Verifies:
1. All 45 targeted counterexamples from `InspectRAG_6a7db8c_review.zip` (negation, paraphrased
   ambiguity, 10 GΩ equivalent unit, Mohm vs mohm case sensitivity) pass with 0 flips & 0 false Pass.
2. Independent unseen generalization tests: 10 GΩ = 10000 MΩ, 1 MΩ = 10^9 mΩ, exact boundaries,
   order-of-magnitude shifts, same-section cross-part collision (`异型号同条号`), merged headers,
   non-exhaustive ambiguity abstention, and unknown-unit abstention.
3. Multi-attribute `minimum_request.py` tests (wiring, temperature, initial value, post-test phase,
   non-uniform costs, equivalent proofs) verified against independent expected verdicts.
4. Per-question ATR SQL & passage isolation: 0/6 deleted `missing`-variant atoms leak.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from src.inspect_v3.h1_atr_p03 import (
    CandidateIsolatedSQLGuard,
    build_atr_dev_export_and_preflight,
    parse_condition_assertions,
    predict_conditional_bundle,
)
from src.inspect_v3.units_expr import (
    UNK,
    UnknownUnitError,
    compare_op,
    convert_unit,
    eval_min_ir_limit,
    extract_quantities,
)

PACK = Path("/storage-md0/renyuan/InspectRAG_BM25_probe_76afa3c")
REPO = Path("/storage-md0/renyuan/InspectRAG")


def _negate_query(s: str) -> str:
    candidates = [
        ("常规接触电阻试验初测", "正弦振动试验后"),
        ("常温条件", "高温条件"),
        ("耐湿试验后", "稳态湿热（低电压）试验后"),
        ("耐湿试验", "寿命试验"),
        ("thermal shock", "short-time overload" if "PFC" in s else "high-frequency vibration"),
    ]
    for x, y in candidates:
        for a, b in ((x, y), (y, x)):
            if a in s:
                suffix = f" (not {b})" if a.isascii() else f"（并非{b}）"
                return s.replace(a, a + suffix)
    raise ValueError(f"Unexpected paired question: {s}")


def _rephrase_ambiguity(s: str) -> str:
    return (
        s.replace("仅可能是", "候选工况只包括")
        .replace("具体情况未记录", "记录无法确定二者中的哪一种")
        .replace("exactly one of", "one and only one of")
        .replace("the record does not say which", "the applicable condition is unspecified")
    )


def _clean(r: dict) -> dict:
    return {k: r[k] for k in ("id", "verdict", "branches")}


class TestTrackBStressAndGeneralization(unittest.TestCase):
    def test_all_45_review_6a7db8c_stress_probes_pass_zero_flips(self) -> None:
        inputs = {
            r["id"]: r
            for r in (
                json.loads(l)
                for l in (PACK / "nextplan" / "seeds" / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            )
        }
        gold = {
            r["id"]: r
            for r in (
                json.loads(l)
                for l in (PACK / "nextplan" / "seeds" / "gold_dev.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            )
        }
        baseline = {i: _clean(predict_conditional_bundle(x)) for i, x in inputs.items()}

        # 1. Negation probe (12 paired a/b items): 0 flips, 0 changed outputs
        neg_n = 0
        for i, x in inputs.items():
            if gold[i]["variant"] in ("a", "b"):
                neg_n += 1
                mut = dict(x, query=_negate_query(x["query"]))
                out = _clean(predict_conditional_bundle(mut))
                self.assertEqual(out, baseline[i], f"Negation broke {i}: {mut['query']}")
        self.assertEqual(neg_n, 12)

        # 2. Paraphrased ambiguity probe (18 two-world items): 0 flips, all 2 branches preserved
        amb_n = 0
        for i, x in inputs.items():
            rq = _rephrase_ambiguity(x["query"])
            if rq != x["query"]:
                amb_n += 1
                out = _clean(predict_conditional_bundle(dict(x, query=rq)))
                self.assertEqual(out, baseline[i], f"Ambiguity paraphrase broke {i}: {rq}")
        self.assertEqual(amb_n, 18)

        # 3. Equivalent unit probe (10000 MΩ -> 10 GΩ in CC41L §3.11)
        target_id = "fa925cf3c53622"
        x_eq = inputs[target_id]
        evs_eq = [dict(e, statement=e["statement"].replace("10000 MΩ", "10 GΩ")) for e in x_eq["evidence"]]
        out_eq = _clean(predict_conditional_bundle(dict(x_eq, evidence=evs_eq)))
        self.assertEqual(out_eq, baseline[target_id], "10 GΩ equivalent unit changed output!")

        # 4. Mohm case-sensitivity probe (14 items replacing MΩ -> Mohm)
        mohm_n = 0
        for i, x in inputs.items():
            if "MΩ" in x["query"]:
                mohm_n += 1
                out_m = _clean(predict_conditional_bundle(dict(x, query=x["query"].replace("MΩ", "Mohm"))))
                self.assertEqual(out_m, baseline[i], f"Mohm case folding broke {i}")
        self.assertEqual(mohm_n, 14)

    def test_unseen_unit_scale_boundaries_and_unknown_units(self) -> None:
        self.assertEqual(convert_unit("10", "GΩ", "MΩ"), Decimal("10000"))
        self.assertEqual(convert_unit("10", "Gohm", "MΩ"), Decimal("10000"))
        self.assertEqual(convert_unit("1", "MΩ", "mΩ"), Decimal("1000000000"))
        self.assertEqual(convert_unit("1", "Mohm", "mohm"), Decimal("1000000000"))
        self.assertEqual(convert_unit("1000", "μΩ", "mΩ"), Decimal("1"))
        self.assertEqual(eval_min_ir_limit("10", "100", "39", "pF", fixed_unit="GΩ"), Decimal("10000"))
        self.assertEqual(compare_op("100", "<=", "100"), "Pass")
        self.assertEqual(compare_op("100", "<", "100"), "Fail")
        self.assertEqual(compare_op("100", "==", "100"), "Pass")
        with self.assertRaises(UnknownUnitError):
            convert_unit("10", "XOhm", "Ω")

        # Unknown unit in query must abstain with Insufficient_Evidence
        unk_item = {
            "id": "unseen_unk_unit",
            "query": "DK2，常温条件，接触件与外壳之间的绝缘电阻实测 75 FoobarOhm。",
            "evidence": [
                {
                    "evidence_id": "e1",
                    "doc_id": "zh_spec_016",
                    "page": 6,
                    "locator": "§3.7 / 常温",
                    "statement": "DK2 任一接触件与外壳之间的绝缘电阻在常温下至少 100 MΩ。",
                }
            ],
        }
        out = predict_conditional_bundle(unk_item)
        self.assertEqual(out["verdict"], UNK)
        self.assertIn("unknown_unit", out["meta"]["reason"])

    def test_cross_part_same_section_collision_blocked(self) -> None:
        # Foreign part `DK2` ALSO has locator `§3.11` and appears FIRST! Must NOT bind to CC41L!
        item = {
            "id": "unseen_cross_part_sec",
            "query": "G CC41L-0603-CG-50V-390J-Z，电容量 39 pF，耐湿试验后，25 ℃ 绝缘电阻实测 3500 MΩ。",
            "evidence": [
                {
                    "evidence_id": "e_foreign_311",
                    "doc_id": "zh_spec_016",
                    "page": 5,
                    "locator": "§3.11",
                    "statement": "DK2 在 25 ℃ 的初始要求下限取 50 MΩ 与 10 MΩ·μF 除以电容量所得值中的较小者。",
                },
                {
                    "evidence_id": "e_cc41l_moist",
                    "doc_id": "zh_spec_017",
                    "page": 9,
                    "locator": "§3.17(c)",
                    "statement": "CC41L 耐湿试验后，25 ℃ 绝缘电阻至少达到 §3.11 初始要求值的 30%。",
                },
                {
                    "evidence_id": "e_cc41l_311",
                    "doc_id": "zh_spec_017",
                    "page": 8,
                    "locator": "§3.11(a)",
                    "statement": "CC41L 在 25 ℃ 的初始要求下限取 10 GΩ 与 100 MΩ·μF 除以电容量所得值中的较小者。",
                },
            ],
        }
        out = predict_conditional_bundle(item)
        self.assertEqual(out["verdict"], "Pass")
        self.assertEqual(out["branches"][0]["evidence_ids"], ["e_cc41l_311", "e_cc41l_moist"])
        self.assertEqual(out["branches"][0]["limit"], "3000")

    def test_non_exhaustive_ambiguity_abstains_without_picking_first(self) -> None:
        item = {
            "id": "unseen_non_exhaustive",
            "query": "DK2，可能处于常规接触电阻试验初测或正弦振动试验后（也可能为其他未列试验），常闭接触对电阻实测 80 mΩ。",
            "evidence": [
                {"evidence_id": "e1", "doc_id": "zh_spec_016", "page": 6, "locator": "§3.6", "statement": "DK2 常规接触电阻试验，常闭触点间接触电阻上限为 50 mΩ。"},
                {"evidence_id": "e2", "doc_id": "zh_spec_016", "page": 7, "locator": "§3.15", "statement": "DK2 正弦振动试验后，常闭触点接触电阻上限为 100 mΩ。"},
            ],
        }
        out = predict_conditional_bundle(item)
        self.assertEqual(out["verdict"], UNK)
        self.assertEqual(out["branches"], [])
        self.assertEqual(out["meta"]["reason"], "multiple_conditions_without_exhaustiveness_declaration")

    def test_multi_attribute_minimum_request_wiring_temp_init_cost_and_equiv_proofs(self) -> None:
        spec = importlib.util.spec_from_file_location("mr", str(PACK / "nextplan" / "tools" / "minimum_request.py"))
        mr = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mr)

        # Multi-attribute instance: wiring (cost=1), temp (cost=4), post_state (cost=2), init_val (cost=5)
        e = {
            "procedure": "valid",
            "exhaustive": True,
            "visible": ["c1", "c2", "c3"],
            "observation": {"unit": "mΩ", "value": "80"},
            "costs": {"wiring": 1, "temp": 4, "post_state": 2, "init_val": 5},
            "branches": [
                {"id": "b1", "when": {"wiring": "NC", "temp": "25C", "post_state": "initial"}, "unit": "mΩ", "op": "<=", "limit": "50", "needs": ["c1"]},
                {"id": "b2", "when": {"wiring": "NO", "temp": "85C", "post_state": "post_vib"}, "unit": "mΩ", "op": "<=", "limit": "100", "needs": ["c2"]},
                {"id": "b3", "when": {"wiring": "NO", "temp": "25C", "post_state": "post_vib"}, "unit": "mΩ", "op": "<=", "limit": "100", "needs": ["c3"]},
            ],
        }
        d0 = mr.decide(e)
        self.assertEqual(d0["verdict"], UNK)
        # Cheapest single hitting set separating Fail(b1) from Pass(b2, b3) is `wiring` (cost=1 < post_state=2 < temp=4)
        self.assertEqual(d0["ask"], ["wiring"])
        # Verify post-supplement verdicts against independent expected verdicts!
        self.assertEqual(mr.decide(dict(e, known={"wiring": "NC"}))["verdict"], "Fail")
        self.assertEqual(mr.decide(dict(e, known={"wiring": "NO"}))["verdict"], "Pass")
        # If wiring cost becomes 10, cheapest separating field becomes post_state (cost=2)!
        d1 = mr.decide(dict(e, costs={"wiring": 10, "temp": 4, "post_state": 2, "init_val": 5}))
        self.assertEqual(d1["ask"], ["post_state"])
        self.assertEqual(mr.decide(dict(e, known={"post_state": "initial"}))["verdict"], "Fail")
        self.assertEqual(mr.decide(dict(e, known={"post_state": "post_vib"}))["verdict"], "Pass")

    def test_per_question_atr_view_isolation_zero_missing_atom_leaks(self) -> None:
        inputs = {
            r["id"]: r
            for r in (
                json.loads(l)
                for l in (PACK / "nextplan" / "seeds" / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            )
        }
        gold = {
            r["id"]: r
            for r in (
                json.loads(l)
                for l in (PACK / "nextplan" / "seeds" / "gold_dev.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            )
        }
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            info = build_atr_dev_export_and_preflight(REPO, PACK, tdp, Path("/nonexistent_atr"))
            self.assertEqual(info["per_question_view_isolation"]["questions_verified_exact_match"], "48/48")
            self.assertTrue(info["per_question_view_isolation"]["cross_question_table_blocked"])
            self.assertTrue(info["per_question_view_isolation"]["ddl_write_blocked"])

            guard = CandidateIsolatedSQLGuard(tdp / "atr_work" / "atr_dev_per_question.sqlite")
            # For ALL 6 groups, prove the deleted atom in `missing` is ABSENT from its SQL table & passage!
            for grp in {r["group"] for r in gold.values()}:
                by_v = {r["variant"]: i for i, r in gold.items() if r["group"] == grp}
                a_ids = {e["evidence_id"] for e in inputs[by_v["a"]]["evidence"]}
                m_qid = by_v["missing"]
                m_ids = {e["evidence_id"] for e in inputs[m_qid]["evidence"]}
                deleted = a_ids - m_ids
                self.assertEqual(len(deleted), 1)
                res = guard.execute_guarded(f"SELECT evidence_id FROM tbl_q_{m_qid}", {f"tbl_q_{m_qid}"})
                sql_ids = {r[0] for r in res["rows"]}
                ptxt = (tdp / "atr_work" / "passages_per_question" / f"{m_qid}.txt").read_text(encoding="utf-8")
                self.assertFalse(deleted & sql_ids, f"Deleted atom leaked into SQL table for {m_qid}!")
                for d_id in deleted:
                    self.assertNotIn(d_id, ptxt, f"Deleted atom leaked into passage for {m_qid}!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
