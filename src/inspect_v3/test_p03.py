"""Offline unit tests for P03 H1 Conditional Bundle, ablations, negative controls, and ATR SQL view isolation."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.inspect_v3.h1_atr_p03 import CandidateIsolatedSQLGuard, predict_conditional_bundle
from src.inspect_v3.units_expr import UNK


class TestP03H1AndATRGuard(unittest.TestCase):
    def test_wrong_condition_same_page_not_credited(self) -> None:
        item = {
            "id": "t_missing",
            "query": "DK2，常规接触电阻试验初测，常闭接触对（1、3）电阻实测 80 mΩ。",
            "evidence": [
                {
                    "evidence_id": "e_vib",
                    "doc_id": "zh_spec_016",
                    "page": 7,
                    "locator": "§3.15 / 试后常闭",
                    "statement": "DK2 正弦振动试验后，常闭触点接触电阻上限为 100 mΩ。",
                }
            ],
        }
        out = predict_conditional_bundle(item)
        self.assertEqual(out["verdict"], UNK)
        self.assertEqual(out["branches"], [])

    def test_cross_reference_dependency_ablation(self) -> None:
        item = {
            "id": "t_xref",
            "query": "G CC41L-0603-CG-50V-390J-Z，电容量 39 pF，耐湿试验后，25 ℃ 绝缘电阻实测 3500 MΩ。",
            "evidence": [
                {
                    "evidence_id": "e_moist",
                    "doc_id": "zh_spec_017",
                    "page": 9,
                    "locator": "§3.17(c)",
                    "statement": "CC41L 耐湿试验后，25 ℃ 绝缘电阻至少达到 §3.11 初始要求值的 30%。",
                },
                {
                    "evidence_id": "e_init",
                    "doc_id": "zh_spec_017",
                    "page": 8,
                    "locator": "§3.11(a)",
                    "statement": "CC41L 在 25 ℃ 的初始要求下限取 10000 MΩ 与 100 MΩ·μF 除以电容量所得值中的较小者。",
                },
            ],
        }
        full = predict_conditional_bundle(item, use_cross_reference=True)
        self.assertEqual(full["verdict"], "Pass")
        self.assertEqual(len(full["branches"]), 1)
        self.assertEqual(full["branches"][0]["limit"], "3000")
        self.assertEqual(full["branches"][0]["evidence_ids"], ["e_init", "e_moist"])

        abl = predict_conditional_bundle(item, use_cross_reference=False)
        self.assertEqual(abl["verdict"], UNK)

    def test_typical_vs_maximum_column_contrast(self) -> None:
        item = {
            "id": "t_col",
            "query": "TT PFC 1206, nominal and initial measured resistance 1000 Ω, short-time overload, final reading 1000.3 Ω. Assess relative resistance change.",
            "evidence": [
                {
                    "evidence_id": "e_typ",
                    "doc_id": "en_manual_004",
                    "page": 2,
                    "locator": "Performance Data / Short-time overload / Typical",
                    "statement": "TT PFC series, short-time overload. Typical absolute relative resistance change is 0.01%.",
                },
                {
                    "evidence_id": "e_max",
                    "doc_id": "en_manual_004",
                    "page": 2,
                    "locator": "Performance Data / Short-time overload / Maximum",
                    "statement": "TT PFC series, short-time overload. Maximum absolute relative resistance change is 0.05%.",
                },
            ],
        }
        out = predict_conditional_bundle(item, use_contrast=True)
        self.assertEqual(out["verdict"], "Pass")
        self.assertEqual(out["branches"][0]["evidence_ids"], ["e_max"])
        self.assertEqual(out["branches"][0]["limit"], "0.05")

    def test_sql_guard_enforces_candidate_isolation_and_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "t.sqlite"
            c = sqlite3.connect(str(db))
            c.execute("CREATE TABLE tbl_a (id TEXT, v INT)")
            c.execute("CREATE TABLE tbl_b (id TEXT, v INT)")
            c.execute("INSERT INTO tbl_a VALUES ('1', 50)")
            c.execute("INSERT INTO tbl_b VALUES ('2', 100)")
            c.commit()
            c.close()

            g = CandidateIsolatedSQLGuard(db)
            ok = g.execute_guarded("SELECT id, v FROM tbl_a", {"tbl_a"})
            self.assertEqual(ok["atr_guard_version"], 1)
            self.assertEqual(ok["rows"], [["1", 50]])

            with self.assertRaises(PermissionError):
                g.execute_guarded("SELECT id, v FROM tbl_b", {"tbl_a"})
            with self.assertRaises(PermissionError):
                g.execute_guarded("DROP TABLE tbl_a", {"tbl_a"})
            with self.assertRaises(PermissionError):
                g.execute_guarded("SELECT * FROM tbl_a; SELECT * FROM tbl_b", {"tbl_a"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
