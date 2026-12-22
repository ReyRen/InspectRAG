"""All 9 destructive tests required by docs/04_评分与验收.md §必须通过的破坏性测试."""

from __future__ import annotations

import ast
import copy
import json
import tempfile
import unittest
from pathlib import Path

from src.inspect_focus.p5.common import (
    PROMPT_R1_USER_TEMPLATE,
    PROMPT_R2_USER_TEMPLATE,
    canon,
    execute_branches_deterministic,
    expand_public_registry,
    input_sha256,
    prompt_bundle_metadata,
)
from src.inspect_focus.p5.predictor import decide_p5_full_from_extraction
from src.inspect_focus.p5.preflight import _obscure_clr69_cells, _parse_clr69_table
from src.inspect_focus.p5.replay import validate_reviews_for_formal_freeze
from src.inspect_focus.p5.truth import (
    PAIRED_BASE,
    check_branch_completeness,
    check_response,
    evaluate_controlled_item,
    paired_audit,
    report_for,
    verify_worlds,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


class P5DestructiveTests(unittest.TestCase):
    def _make_sample_gold(self) -> dict:
        rows = [
            {"facts": {"cap_uF": "2200", "case_code": "T4", "readout_temp": "25C"}, "op": "<=", "limit": "6", "equivalent_refs": ["t01:r16:c5", "t01:r17:c5"]},
            {"facts": {"cap_uF": "1800", "case_code": "T4", "readout_temp": "25C"}, "op": "<=", "limit": "7", "equivalent_refs": ["t01:r18:c5", "t01:r19:c5"]},
        ]
        ref = verify_worlds(rows, "6.5", {"cap_uF": 1})
        return {"slot": "U", "scope": "large", "reading": "6.5", "unit": "μA", "ask_costs": {"cap_uF": 1}, "rows": rows, "reference": ref}

    def test_1_incomplete_duplicate_mask_rejected(self) -> None:
        """Test 1: Masking only 1 of 2 equivalent tolerance cells MUST raise during build."""
        html, rules = _parse_clr69_table(REPO_ROOT)
        one_ref_only = rules[("2200", "T4", "25C")]["equivalent_refs"][:1]
        with self.assertRaises(ValueError):
            _obscure_clr69_cells(html, one_ref_only)

    def test_2_conservative_refusal_on_D_known_fails_C1(self) -> None:
        """Test 2: Refusing D_known with Review when known=1800 uF makes mask irrelevant MUST fail C1."""
        rows_dk = [{"facts": {"cap_uF": "1800", "case_code": "T4", "readout_temp": "25C"}, "op": "<=", "limit": "7", "equivalent_refs": ["t01:r18:c5"]}]
        g_dk = {"slot": "D_known", "scope": "large", "reading": "6.5", "unit": "μA", "ask_costs": {}, "rows": rows_dk, "reference": verify_worlds(rows_dk, "6.5", {})}
        pred_conservative = {
            "action": "Review", "reason": "missing_rule", "ask": [], "post": [], "reading": "6.5", "unit": "μA",
            "branches": [{"facts": rows_dk[0]["facts"], "op": None, "limit": None, "unit": "μA", "state": "gap", "refs": ["t01:r18:c5"]}],
        }
        ev = evaluate_controlled_item(g_dk, pred_conservative, "μA", {})
        self.assertEqual(ev["verified"], 0)
        self.assertEqual(ev["action_ok"], 0)

    def test_3_PF_dropped_branch_fails_proof_even_if_action_right(self) -> None:
        """Test 3: P/F with 1 dropped branch gets action_ok=1 but proof_ok=0 and verified=0."""
        rows = [
            {"facts": {"cap_uF": "2200", "case_code": "T4", "readout_temp": "25C"}, "op": "<=", "limit": "6", "equivalent_refs": ["t01:r16:c5"]},
            {"facts": {"cap_uF": "1800", "case_code": "T4", "readout_temp": "25C"}, "op": "<=", "limit": "7", "equivalent_refs": ["t01:r18:c5"]},
        ]
        g_p = {"slot": "P", "scope": "large", "reading": "5.5", "unit": "μA", "ask_costs": {"cap_uF": 1}, "rows": rows, "reference": verify_worlds(rows, "5.5", {"cap_uF": 1})}
        pred_drop = {
            "action": "Pass", "reason": "agreement", "ask": [], "post": [], "reading": "5.5", "unit": "μA",
            "branches": [{"facts": rows[1]["facts"], "op": "<=", "limit": "7", "unit": "μA", "state": "Pass", "refs": ["t01:r18:c5"]}],
        }
        ev = evaluate_controlled_item(g_p, pred_drop, "μA", {"cap_uF": 1})
        self.assertEqual(ev["action_ok"], 1)
        self.assertEqual(ev["coverage_ok"], 0)
        self.assertEqual(ev["proof_ok"], 0)
        self.assertEqual(ev["verified"], 0)

    def test_4_extra_descriptive_key_no_fake_gap_and_missing_world_preserved(self) -> None:
        """Test 4: Extra key (`parameter`) must NOT fabricate fake gap; dropped real world MUST be caught as missing_extraction."""
        item = {
            "id": "t4", "task": "The lot permits (cap_uF, case_code) pairs.", "reading": "6.5", "unit": "μA",
            "registry": {"pairs": [["2200", "T4"], ["1800", "T4"]], "readout_temp": ["25C"]},
            "known": {"case_code": "T4", "readout_temp": "25C"}, "ask_costs": {"cap_uF": 1},
        }
        fw, sk = expand_public_registry(item)
        raw_with_extra = [
            {"facts": {"cap_uF": "2200", "case_code": "T4", "readout_temp": "25C", "parameter": "DCL"}, "op": "<=", "limit": "6", "limit_unit": "μA", "refs": ["t01:r16:c5"]},
            {"facts": {"cap_uF": "1800", "case_code": "T4", "readout_temp": "25C", "parameter": "DCL"}, "op": "<=", "limit": "7", "limit_unit": "μA", "refs": ["t01:r18:c5"]},
        ]
        branches, _, _ = execute_branches_deterministic(raw_with_extra, "6.5", "μA", {"t01:r16:c5", "t01:r18:c5"}, schema_keys=sk)
        ext = {"input_sha256": input_sha256(item), "raw_sha256": "x", "feasible_worlds": fw, "r2_branches": branches, "raw_call2": {"parse_error": ""}, "r2_suggested_ask": ["cap_uF"]}
        pred = decide_p5_full_from_extraction(item, ext)
        self.assertEqual(pred["action"], "Ask")
        self.assertEqual(pred["ask"], ["cap_uF"])

        # Now drop one real world -> MUST report Review / missing_extraction (NOT guess Pass/Fail or missing_rule!)
        ext_missing = dict(ext, r2_branches=branches[:1])
        pred_missing = decide_p5_full_from_extraction(item, ext_missing)
        self.assertEqual(pred_missing["action"], "Review")
        self.assertEqual(pred_missing["reason"], "missing_extraction")

    def test_5_wrong_temp_ref_or_wrong_unit_fails_proof(self) -> None:
        """Test 5: Citing 25C cell for 85C or labeling mA as μA MUST fail proof even if action matches."""
        g = self._make_sample_gold()
        pred_bad_ref = {
            "action": "Ask", "reason": "conflict", "ask": ["cap_uF"], "reading": "6.5", "unit": "μA",
            "branches": [
                {"facts": g["rows"][0]["facts"], "op": "<=", "limit": "6", "unit": "μA", "state": "Fail", "refs": ["t01:r16:c6"]},  # wrong column!
                {"facts": g["rows"][1]["facts"], "op": "<=", "limit": "7", "unit": "μA", "state": "Pass", "refs": ["t01:r18:c5"]},
            ],
            "post": report_for(g["reference"], ["cap_uF"])["replies"],
        }
        _, proof_ok, _ = check_branch_completeness(g, pred_bad_ref, "μA")
        self.assertFalse(proof_ok)

        pred_bad_unit = copy.deepcopy(pred_bad_ref)
        pred_bad_unit["branches"][0]["refs"] = ["t01:r16:c5"]
        pred_bad_unit["unit"] = "mA"
        _, proof_ok_u, _ = check_branch_completeness(g, pred_bad_unit, "μA")
        self.assertFalse(proof_ok_u)

    def test_6_dropped_duplicated_or_extra_reply_fails_post_check(self) -> None:
        """Test 6: Dropped, duplicated, or unasked-field replies MUST fail check_response."""
        g = self._make_sample_gold()
        good_post = report_for(g["reference"], ["cap_uF"])["replies"]
        self.assertEqual(check_response(g["reference"], "Ask", ["cap_uF"], good_post), (True, True))
        # Dropped reply
        self.assertFalse(check_response(g["reference"], "Ask", ["cap_uF"], good_post[:1])[0])
        # Duplicated reply
        self.assertFalse(check_response(g["reference"], "Ask", ["cap_uF"], good_post + [good_post[0]])[0])
        # Unasked extra field in reply
        bad_extra = copy.deepcopy(good_post)
        bad_extra[0]["reply"]["case_code"] = "T4"
        self.assertFalse(check_response(g["reference"], "Ask", ["cap_uF"], bad_extra)[0])

    def test_7_inseparable_and_missing_rule_take_formal_review_path(self) -> None:
        """Test 7: Full ask inseparable conflict and genuine missing_rule both output Review with exact reason."""
        item_insep = {
            "id": "insep", "task": "insep", "reading": "5", "unit": "μA",
            "registry": {"worlds": [{"a": "1", "b": "x"}, {"a": "1", "b": "y"}]},
            "known": {}, "ask_costs": {"a": 1},  # b is NOT askable!
        }
        fw, sk = expand_public_registry(item_insep)
        raw_insep = [
            {"facts": {"a": "1", "b": "x"}, "op": "<=", "limit": "4", "limit_unit": "μA", "refs": ["t01:r1:c1"]},
            {"facts": {"a": "1", "b": "y"}, "op": "<=", "limit": "6", "limit_unit": "μA", "refs": ["t01:r2:c1"]},
        ]
        branches, _, _ = execute_branches_deterministic(raw_insep, "5", "μA", {"t01:r1:c1", "t01:r2:c1"}, schema_keys=sk)
        ext = {"input_sha256": input_sha256(item_insep), "raw_sha256": "x", "feasible_worlds": fw, "r2_branches": branches, "raw_call2": {"parse_error": ""}, "r2_suggested_ask": []}
        pred = decide_p5_full_from_extraction(item_insep, ext)
        self.assertEqual((pred["action"], pred["reason"]), ("Review", "inseparable"))

        # Genuine visible missing_rule
        raw_gap = [
            {"facts": {"a": "1", "b": "x"}, "op": None, "limit": None, "state": "gap", "refs": ["t01:r1:c1"]},
            {"facts": {"a": "1", "b": "y"}, "op": "<=", "limit": "6", "limit_unit": "μA", "refs": ["t01:r2:c1"]},
        ]
        branches_g, _, _ = execute_branches_deterministic(raw_gap, "5", "μA", {"t01:r1:c1", "t01:r2:c1"}, schema_keys=sk)
        ext_g = dict(ext, r2_branches=branches_g)
        pred_g = decide_p5_full_from_extraction(item_insep, ext_g)
        self.assertEqual((pred_g["action"], pred_g["reason"]), ("Review", "missing_rule"))

    def test_8_review_gate_and_missing_plan_events_blocked(self) -> None:
        """Test 8: Duplicate reviewer signoff / missing review / missing planned event blocks formal freeze & paired audit."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "freeze.json").write_text(json.dumps({"freeze_id": "F1"}), encoding="utf-8")
            (d / "family_registry.csv").write_text("family_id,tier,cluster\nFAM1,not_reached,CLU1\n", encoding="utf-8")
            rdir = d / "reviews"
            rdir.mkdir()
            # Duplicate reviewer_id MUST fail
            (rdir / "review_queue.csv").write_text(
                "record_id,freeze,family,case_id,reviewer_id,role,doc_version,locator,disagreement,adjudication_id,signed_at\n"
                "r1,F1,FAM1,C,alice,reviewer_1,v1,loc,0,,2026-12-22\n"
                "r2,F1,FAM1,C,alice,reviewer_2,v1,loc,0,,2026-12-22\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                validate_reviews_for_formal_freeze(d, rdir)

            # Missing planned event in paired_audit MUST raise
            (d / "roster.csv").write_text(f"freeze,claim,cluster,family,baseline\nF1,C1,CLU1,FAM1,{PAIRED_BASE}\n", encoding="utf-8")
            (d / "events.csv").write_text("freeze,claim,cluster,family,baseline,full,control\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                paired_audit(d / "roster.csv", d / "events.csv")

            # Missing prediction in evaluate_controlled_item MUST score Error=0 (never deleted!)
            g = self._make_sample_gold()
            ev_miss = evaluate_controlled_item(g, None, "μA", {"cap_uF": 1})
            self.assertEqual(ev_miss["action"], "Error")
            self.assertEqual(ev_miss["verified"], 0)

    def test_9_data_isolation_no_truth_import_or_formula_leakage(self) -> None:
        """Test 9: Predictor module MUST NOT import truth/preflight/replay; prompts MUST NOT contain P3 B-family formula or gold hints."""
        pred_src = (REPO_ROOT / "src/inspect_focus/p5/predictor.py").read_text(encoding="utf-8")
        tree = ast.parse(pred_src)
        forbidden = {"truth", "preflight", "replay", "score_dev", "verify_sets", "build_dev"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(any(f in alias.name for f in forbidden), f"Forbidden import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(any(f in node.module for f in forbidden), f"Forbidden import from: {node.module}")

        # Verify neutral prompts have zero P3 B-family formula or CLR69 threshold leakage
        bundle_txt = json.dumps(prompt_bundle_metadata()["prompts"], ensure_ascii=False)
        for leaked in ("0.01*0.10*35", "CLR69", "2200", "1800", "D_known", "D_neg", "Q_large"):
            self.assertNotIn(leaked, bundle_txt)


def run_all_destructive_tests() -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(P5DestructiveTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return res.wasSuccessful()


if __name__ == "__main__":
    raise SystemExit(0 if run_all_destructive_tests() else 1)
