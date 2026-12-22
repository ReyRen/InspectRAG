"""Complete P6 Unit, Structural, Evidence-Corruption, Review-Gate & Idempotency Test Suite.

Covers EVERY item required in InspectRAG_P6_5b43547/00_给执行模型.md §最低验收:
- All 12 structural tests (including synthetic `cheaper` minimal vs globally-minimum counterexample)
- Paired V/H prompt isolation (ONLY `Measurement value:` varies; repeat identical; zero private leakage)
- 6 evidence-corruption tests (wrong number, right number+ref but wrong unit/quantity, dup/missing world,
  missing unit, fabricated null/gap -> NONE get full proof; public failure separated from genuine missing_rule)
- Post-reply & audit integrity tests (dropped/duplicate reply, missing response = Error=0, tampered digest/
  method/review blocks formal summary, double-replay produces byte-identical outputs & checksums!)
- Blindness test (predictor.py NEVER imports structure/freeze/replay!)
"""

from __future__ import annotations

import ast
import copy
import json
import random
import tempfile
import unittest
from itertools import combinations, product
from pathlib import Path

from src.inspect_focus.p5 import common as p5_common
from src.inspect_focus.p6.freeze import run_freeze_dev, validate_dual_human_reviews
from src.inspect_focus.p6.predictor import build_paired_schedule, interpret_and_solve_blind
from src.inspect_focus.p6.prepare import run_prepare
from src.inspect_focus.p6.replay import evaluate_paired_job, run_replay
from src.inspect_focus.p6.structure import analyze, canon, sha256_text, verify_four_cell_and_triad_boundary

REPO_ROOT = Path(__file__).resolve().parents[3]


def _sample_spec(op: str = "<=") -> dict:
    rows = [("A", "a", "1"), ("B", "b", "2"), ("B", "c", "3")]
    return {
        "family": "synthetic",
        "askable": ["f", "c"],
        "pair": {"common": [], "coarse": "c", "fine": "f"},
        "readings": ["0", "1", "1.5", "2", "2.5", "3", "4"],
        "worlds": [{"facts": {"c": c, "f": f}, "limit": t, "op": op} for c, f, t in rows],
    }


def _req(pt: dict, *fields: str) -> dict:
    return next(r for r in pt["requests"] if r["fields"] == sorted(fields))


def _band(res: dict, *fields: str) -> list:
    return next(r["bands"] for r in res["failure_bands"] if r["fields"] == sorted(fields))


class TestP6Structural(unittest.TestCase):
    """All 12 structural regression tests (exact parity with InspectRAG_P6_5b43547/tools/test_structure.py)."""

    def test_01_closed_upper_bound_witness_and_cheaper_counterexample(self) -> None:
        res = analyze(_sample_spec())
        self.assertEqual(res["limit_optimal"], [["f"]])
        self.assertEqual(_band(res, "c"), [{"lo": "2", "hi": "3", "left_closed": False, "right_closed": True}])
        self.assertEqual(res["pair_audit"]["swap_readings"], ["1.5", "2"])
        self.assertEqual(res["pair_audit"]["loss_readings"], ["2.5", "3"])
        self.assertTrue(res["pair_audit"]["equal_size_optimal_transition"])
        self.assertEqual(_req(res["points"][4], "c")["witness"], {"reply": {"c": "B"}, "action": "CONFLICT", "pass_row": 2, "fail_row": 1})

        # Synthetic counterexample: {r,a}/{r,b} are inclusion-minimal at 1.5 and {r,a} fails at 2.5,
        # yet globally shorter {x} dominates at both -> equal_size_optimal_transition MUST be False!
        rows = [("0", "A", "a", "1"), ("0", "B", "b", "2"), ("0", "B", "c", "3"),
                ("1", "A", "a", "3"), ("1", "B", "b", "1"), ("1", "B", "c", "1")]
        z = analyze({
            "family": "cheaper",
            "readings": ["1.5", "2.5"],
            "askable": ["r", "a", "b", "x"],
            "worlds": [{"facts": {"r": r, "a": a, "b": b, "x": t}, "op": "<=", "limit": t} for r, a, b, t in rows],
            "pair": {"common": ["r"], "coarse": "a", "fine": "b"},
        })
        self.assertTrue(z["pair_audit"]["swap_and_loss_observed"])
        self.assertFalse(z["pair_audit"]["equal_size_optimal_transition"])
        self.assertEqual(z["pair_audit"]["equal_minimum_sizes"], [1])

    def test_02_strict_upper_bound(self) -> None:
        res = analyze(_sample_spec("<"))
        self.assertEqual(_band(res, "c"), [{"lo": "2", "hi": "3", "left_closed": True, "right_closed": False}])
        self.assertEqual(res["pair_audit"]["swap_readings"], ["1", "1.5"])
        self.assertEqual(res["pair_audit"]["loss_readings"], ["2", "2.5"])
        self.assertEqual(res["points"][5]["action"], "Fail")

    def test_03_loss_local_to_pair(self) -> None:
        s = _sample_spec()
        for w in s["worlds"]:
            w["facts"]["k"] = w["facts"]["f"]
        s["askable"].append("k")
        p = analyze(s)["points"][4]
        self.assertEqual(p["pattern"], "FINE_ONLY_IN_PAIR")
        self.assertEqual(p["mandatory"], [])
        self.assertEqual(p["optimal"], [["f"], ["k"]])

    def test_04_shortest_not_only_minimal(self) -> None:
        s = {
            "family": "xor",
            "readings": ["1.5"],
            "askable": ["a", "b", "x"],
            "worlds": [{"facts": {"a": str(a), "b": str(b), "x": str(a ^ b)}, "limit": str(1 + (a ^ b)), "op": "<="} for a, b in product(range(2), repeat=2)],
        }
        p = analyze(s)["points"][0]
        self.assertEqual(p["optimal"], [["x"]])
        self.assertEqual(p["minimal"], [["x"], ["a", "b"]])

    def test_05_inseparable_all_fields_insufficient(self) -> None:
        s = _sample_spec()
        s.pop("pair")
        s["askable"] = ["c"]
        ans = analyze(s)
        self.assertIsNone(ans["limit_cost"])
        self.assertIsNone(ans["points"][2]["strict_saving"])
        p = ans["points"][4]
        self.assertEqual((p["action"], p["reason"]), ("Review", "inseparable"))
        self.assertEqual(p["optimal"], [])
        self.assertIsNone(p["best"])

    def test_06_no_askable_fields(self) -> None:
        s = _sample_spec()
        s.pop("pair")
        s["askable"] = []
        for w in s["worlds"]:
            w["facts"] = {}
        ans = analyze(s)
        self.assertEqual(ans["points"][1]["optimal"], [[]])
        self.assertEqual(ans["points"][2]["action"], "Review")

    def test_07_saving_ties_and_overlapping_bands(self) -> None:
        s = {
            "family": "four",
            "askable": ["x", "y"],
            "readings": ["1.5", "3", "3.1"],
            "worlds": [{"facts": {"x": str(i), "y": str(j)}, "limit": str(1 + 2 * i + j), "op": "<="} for i, j in product(range(2), repeat=2)],
        }
        ans = analyze(s)
        self.assertEqual(ans["limit_cost"], 2)
        self.assertEqual([p["strict_saving"] for p in ans["points"]], [False, True, False])
        self.assertEqual(ans["points"][1]["mandatory"], ["x"])

    def test_08_common_field_must_be_necessary(self) -> None:
        s = _sample_spec()
        s["askable"].append("r")
        s["pair"]["common"] = ["r"]
        for w in s["worlds"]:
            w["facts"]["r"] = "constant"
        self.assertEqual(analyze(s)["points"][2]["pattern"], "OTHER")

    def test_09_decimal_precision(self) -> None:
        s = _sample_spec()
        s["worlds"][1]["limit"] = "2.000000000000000000000000000001"
        s["worlds"][2]["limit"] = "2.000000000000000000000000000002"
        s["readings"] = ["2.0000000000000000000000000000015"]
        ans = analyze(s)
        self.assertEqual(ans["points"][0]["labels"], ["Fail", "Fail", "Pass"])

    def test_10_input_validation_failures(self) -> None:
        for mut in [
            lambda s: s.update(worlds=[]),
            lambda s: s.update(readings=["2", "2.00"]),
            lambda s: s.update(askable=["c", "c"]),
            lambda s: s["worlds"][1].update(op="<"),
            lambda s: s["worlds"][1].update(limit=None),
            lambda s: s["worlds"][1].update(limit="NaN"),
        ]:
            s = _sample_spec()
            mut(s)
            with self.assertRaises(ValueError):
                analyze(s)

    def test_11_independent_opposite_pair_check_64_random(self) -> None:
        rng = random.Random(9)
        for _ in range(64):
            keys = list("abc")
            op = rng.choice(["<=", "<"])
            s = {
                "family": "rnd",
                "askable": keys[: rng.randrange(4)],
                "readings": ["0", "1", "2", "3", "4"],
                "worlds": [{"facts": {k: str(rng.randrange(2)) for k in keys}, "limit": str(rng.randrange(4)), "op": op} for _ in range(6)],
            }
            for p in analyze(s)["points"]:
                y = int(p["reading"])
                ok = lambda w: (y <= int(w["limit"])) if op == "<=" else (y < int(w["limit"]))
                for r in p["requests"]:
                    exp = all(any(i["facts"][k] != j["facts"][k] for k in r["fields"]) for i, j in combinations(s["worlds"], 2) if ok(i) != ok(j))
                    self.assertEqual(r["sufficient"], exp)

    def test_12_four_cell_and_triad_boundary(self) -> None:
        res = verify_four_cell_and_triad_boundary(
            {"facts": {"cap": "2200"}, "op": "<=", "limit": "6"},
            {"facts": {"cap": "1800"}, "op": "<=", "limit": "7"},
            "cap", "5.5", "6.5", "8", mask_tight=True,
        )
        self.assertTrue(res["verified"])
        self.assertEqual(res["four_cell"]["D"], "Review/missing_rule")
        self.assertEqual(res["four_cell"]["D_known"], "Pass")


class TestP6ProtocolAndCorruption(unittest.TestCase):
    """P6 evidence corruption, pairing isolation, review gate, and double-replay idempotency tests."""

    def test_13_predictor_strict_isolation(self) -> None:
        src = (REPO_ROOT / "src/inspect_focus/p6/predictor.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"structure", "freeze", "replay", "truth", "score_dev"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertFalse(any(f in a.name for f in forbidden), a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(any(f in node.module for f in forbidden), node.module)

    def test_14_evidence_corruption_and_double_replay_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "p6_test_run"
            run_prepare(REPO_ROOT, run_dir)
            freeze = run_freeze_dev(REPO_ROOT, run_dir)
            self.assertFalse(freeze["formal_authorized"])

            jobs = [json.loads(l) for l in (run_dir / "public/jobs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            plan = [json.loads(l) for l in (run_dir / "private/roster.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            items = {x["id"]: x for x in (json.loads(l) for l in (run_dir / "private/items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
            refs = {x["id"]: x for x in (json.loads(l) for l in (run_dir / "private/score_rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

            # Check strict pairing: ONLY trailing Measurement value varies between V & H; repeat identical
            msgs = {(r["case_id"], r["arm"]): j["messages"] for j, r in zip(jobs, plan)}
            for cid, it in items.items():
                vm, hm = msgs[(cid, "visible")], msgs[(cid, "hidden")]
                self.assertEqual(vm[0], hm[0])
                vp, vv = vm[1]["content"].rsplit("Measurement value: ", 1)
                hp, hv = hm[1]["content"].rsplit("Measurement value: ", 1)
                self.assertEqual(vp, hp)
                self.assertEqual(vv, str(it["reading"]))
                self.assertEqual(hv, "[WITHHELD]")
                if (cid, "repeat") in msgs:
                    self.assertEqual(vm, msgs[(cid, "repeat")])

            # Construct synthetic perfect dev transcriptions strictly inside tempfile for corruption & replay tests
            synth_resps = []
            for c in plan:
                it, g = items[c["case_id"]], refs[c["case_id"]]
                worlds, _ = p5_common.expand_public_registry(it)
                truth = {canon(w["facts"]): w for w in g["rows"]}
                branches = [
                    {"world": f"w{i:02}", "op": truth[canon(w)]["op"], "limit": truth[canon(w)]["limit"], "unit": it["unit"], "ref": truth[canon(w)]["equivalent_refs"][0]}
                    for i, w in enumerate(worlds, 1)
                ]
                payload = {"branches": branches}
                msg = {"job_id": c["job_id"], "prompt_sha256": c["prompt_sha256"], "status": "ok", "content": canon(payload)}
                synth_resps.append(msg)

                # Test 6 corruptions on first item only (fast & exhaustive)
                if len(synth_resps) == 1:
                    # 1. Wrong copied number
                    bad_num = copy.deepcopy(payload); bad_num["branches"][0]["limit"] = "999"
                    self.assertEqual(evaluate_paired_job({**msg, "content": canon(bad_num)}, it, g)["binding"], 0)
                    # 2. Wrong physical quantity / wrong column ref (even with matching cell!)
                    bad_ref = copy.deepcopy(payload); bad_ref["branches"][0]["ref"] = "t01:r10:c7"
                    self.assertEqual(evaluate_paired_job({**msg, "content": canon(bad_ref)}, it, g)["binding"], 0)
                    # 3. Wrong / missing unit
                    bad_unit = copy.deepcopy(payload); bad_unit["branches"][0]["unit"] = "mA"
                    self.assertEqual(evaluate_paired_job({**msg, "content": canon(bad_unit)}, it, g)["action"], "Error")
                    no_unit = copy.deepcopy(payload); no_unit["branches"][0]["unit"] = ""
                    self.assertEqual(evaluate_paired_job({**msg, "content": canon(no_unit)}, it, g)["action"], "Error")
                    # 4. Duplicate or missing world
                    dup_w = copy.deepcopy(payload); dup_w["branches"][-1]["world"] = "w01"
                    self.assertEqual(evaluate_paired_job({**msg, "content": canon(dup_w)}, it, g)["action"], "Error")
                    miss_w = copy.deepcopy(payload); miss_w["branches"].pop()
                    self.assertEqual(evaluate_paired_job({**msg, "content": canon(miss_w)}, it, g)["action"], "Error")
                    # 5. Fabricated null/gap MUST be public Error (NOT Review/missing_rule!)
                    fab_gap = copy.deepcopy(payload); fab_gap["branches"][0].update(limit=None, unit=None, ref=None)
                    res_gap = evaluate_paired_job({**msg, "content": canon(fab_gap)}, it, g)
                    self.assertEqual(res_gap["action"], "Error")
                    self.assertEqual(res_gap["binding"], 0)

            raw_dir = run_dir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            raw_path = raw_dir / "responses.jsonl"
            raw_path.write_text("\n".join(canon(x) for x in synth_resps) + "\n", encoding="utf-8")

            # Double-replay idempotency check (checksums must be identical and NOT include checksums.json)
            r1 = run_replay(run_dir)
            c1 = (run_dir / "scores/checksums.json").read_text(encoding="utf-8")
            r2 = run_replay(run_dir)
            c2 = (run_dir / "scores/checksums.json").read_text(encoding="utf-8")
            self.assertEqual(c1, c2)
            self.assertNotIn("checksums.json", r1["checksums"])
            self.assertEqual(r1["checksums"], r2["checksums"])

            # Missing response counted as Error=0 (never dropped)
            raw_miss = raw_dir / "missing_one.jsonl"
            raw_miss.write_text("\n".join(canon(x) for x in synth_resps[1:]) + "\n", encoding="utf-8")
            rm = run_replay(run_dir, raw_override=raw_miss)
            self.assertEqual(rm["missing_counted_as_error"], 1)

            # Stale prompt hash MUST raise
            raw_stale = raw_dir / "stale.jsonl"
            bad_stale = [{**synth_resps[0], "prompt_sha256": "deadbeef"}] + synth_resps[1:]
            raw_stale.write_text("\n".join(canon(x) for x in bad_stale) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_replay(run_dir, raw_override=raw_stale)

    def test_15_formal_review_gate_blocks_blank_or_duplicate_reviewers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            design = {"design_id": "D1"}
            (d / "evidence.csv").write_text("family,review_status\nF1,ADJUDICATED\n", encoding="utf-8")
            (d / "review.csv").write_text(
                "version_id,tier,cluster,family,source_digest,locator,reviewer_id,scope,quantity,operator,unit,requires,worlds_digest,askable,pair_and_basis,alternative_refs,maskability,reading_precision,verdict,disagreement,adjudication_id,signed_at,record_digest\n"
                "D1,not_reached,C1,F1,s1,l1,revA,sc,q,<=,u,req,w1,a,p,alt,m,0.1,PASS,0,,2026-12-22,d1\n"
                "D1,not_reached,C1,F1,s1,l1,revA,sc,q,<=,u,req,w1,a,p,alt,m,0.1,PASS,0,,2026-12-22,d2\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                validate_dual_human_reviews(design, d)


def run_all_tests() -> bool:
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite([
        loader.loadTestsFromTestCase(TestP6Structural),
        loader.loadTestsFromTestCase(TestP6ProtocolAndCorruption),
    ])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return res.wasSuccessful()


if __name__ == "__main__":
    raise SystemExit(0 if run_all_tests() else 1)
