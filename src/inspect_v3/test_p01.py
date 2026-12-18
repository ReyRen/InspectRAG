"""Offline verification tests for P00 & P01 deliverables."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path("/storage-md0/renyuan/InspectRAG")
PACK = Path("/storage-md0/renyuan/InspectRAG_BM25_probe_76afa3c")
V3 = REPO / "results" / "inspect_v3"
P01 = V3 / "p01"

FORBIDDEN_BLIND_KEYS = {
    "gold_compliance_label",
    "reference_answer",
    "atomic_keypoints",
    "gold_threshold_value",
    "gold_coupled_params",
    "gold_norm_pages",
    "gold_mech_pages",
    "predicted_label",
    "judge_raw_json",
    "model_answer",
    "legacy_id",
}


class TestP00AndP01(unittest.TestCase):
    def test_p00_artifacts_exist(self) -> None:
        for rel in (
            "p00/sha256_check.txt",
            "p00/verify_output.txt",
            "p00/minimum_request_demo.json",
            "p00/env_check.txt",
            "p00/step_init.txt",
            "p00/version_diff_and_env.md",
            "progress.csv",
        ):
            p = V3 / rel
            self.assertTrue(p.is_file() and p.stat().st_size > 0, f"Missing or empty P00 artifact: {p}")

    def test_h2_blind_review_pack_strict_blinding_and_alignment(self) -> None:
        q_path = PACK / "nextplan" / "seeds" / "bridge_review_queue.csv"
        with q_path.open(encoding="utf-8-sig", newline="") as f:
            expected_queue = list(csv.DictReader(f))
        self.assertEqual(len(expected_queue), 185)

        pack_rows = [
            json.loads(line)
            for line in (P01 / "h2_blind_review" / "h2_blind_review_pack.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(pack_rows), 185)
        for row, exp in zip(pack_rows, expected_queue):
            self.assertEqual(row["review_id"], exp["review_id"])
            self.assertEqual(row["query_sha256"], exp["query_sha256"])
            leaked = FORBIDDEN_BLIND_KEYS & set(row.keys())
            self.assertFalse(leaked, f"Leaked forbidden keys into H2 blind pack: {leaked}")

        for fn in ("h2_review_reviewer_a.csv", "h2_review_reviewer_b.csv"):
            with (P01 / "h2_blind_review" / fn).open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 185)
            for r in rows:
                self.assertEqual(r["review_status"], "pending")
                self.assertEqual(r["legacy_id"], "")
                self.assertEqual(r["route"], "")

        prescreen = json.loads((P01 / "h2_blind_review" / "h2_feasibility_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(prescreen["human_reviewed"], 0)
        self.assertEqual(prescreen["human_confirmed_positives"], 0)
        self.assertEqual(prescreen["human_pending"], 185)
        self.assertEqual(sum(prescreen["diagnostic_route_counts_all_185"].values()), 185)
        self.assertNotIn("unresolved", prescreen["diagnostic_route_counts_all_185"])

    def test_full450_audit_linkage_blinding_and_judge_check(self) -> None:
        summary = json.loads((P01 / "p01_summary.json").read_text(encoding="utf-8"))
        fa = summary["full450_audit"]
        self.assertEqual(fa["total_items"], 450)
        self.assertEqual(fa["human_review_pending"], 450)
        self.assertEqual(fa["insufficient_evidence_gold_count"], 0)
        self.assertEqual(fa["audit76_linked_by_query_sha256"]["false_pass_17_matched"], 17)
        self.assertEqual(fa["audit76_linked_by_query_sha256"]["screen_87_matched"], 87)
        ja = fa["judge_anchoring_across_8550_eval_rows"]
        self.assertEqual(ja["total_eval_rows"], 8550)
        self.assertEqual(ja["four_values_equal_example"], 6449)
        self.assertEqual(ja["whole_example_json_equal"], 1263)
        self.assertEqual(ja["keypoint_count_mismatch"], 55)

        blind450 = [
            json.loads(line)
            for line in (P01 / "full450_audit" / "full450_blind_review_pack.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(len(blind450), 450)
        for row in blind450:
            leaked = FORBIDDEN_BLIND_KEYS & set(row.keys())
            self.assertFalse(leaked, f"Leaked forbidden keys into 450 blind pack: {leaked}")

        audit_jsonl = [
            json.loads(line)
            for line in (V3 / "audit.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(audit_jsonl), 450)
        self.assertTrue(all(r["human_review_status"] == "pending" for r in audit_jsonl))

    def test_cluster_split_zero_leakage(self) -> None:
        sp = json.loads((P01 / "splits" / "split.json").read_text(encoding="utf-8"))
        self.assertTrue(sp["zero_leakage_assertions_passed"])
        self.assertEqual(sp["n_items"], 450)
        seen_sids: set[str] = set()
        docs_by_split: dict[str, set[str]] = {}
        sid_to_split: dict[str, str] = {}
        for cm in sp["clusters"]:
            b = cm["assigned_split"]
            docs_by_split.setdefault(b, set())
            for d in cm["primary_docs"].split("|"):
                if d:
                    docs_by_split[b].add(d)
            for s in cm["sample_ids"]:
                self.assertNotIn(s, seen_sids)
                seen_sids.add(s)
                sid_to_split[s] = b
        self.assertEqual(len(seen_sids), 450)
        splits = list(docs_by_split.keys())
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                overlap = docs_by_split[splits[i]] & docs_by_split[splits[j]]
                self.assertFalse(overlap, f"Doc overlap between {splits[i]} and {splits[j]}: {overlap}")

        with (P01 / "full450_audit" / "dedup_report.csv").open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if int(r["exact_norm_dup"]) == 1 or float(r["char4_jaccard"]) >= 0.55:
                    self.assertEqual(sid_to_split[r["id_a"]], sid_to_split[r["id_b"]])

    def test_stage_guard_rejects_unimplemented_reserved_stage(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.run_inspect_v3",
                "--plan",
                str(PACK / "nextplan" / "configs" / "plan.json"),
                "--stage",
                "index",
                "--offline",
            ],
            cwd=str(REPO),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("NotImplementedError", proc.stderr)

    def test_legacy_76afa3c_results_untouched(self) -> None:
        eval_file = REPO / "results" / "evaluated_samples.jsonl"
        self.assertTrue(eval_file.is_file())
        with eval_file.open(encoding="utf-8") as f:
            n_lines = sum(1 for _ in f)
        self.assertEqual(n_lines, 8550)
        traces = list((REPO / "results" / "raw_traces").glob("*.jsonl"))
        self.assertEqual(len(traces), 38, f"Expected 38 raw trace files, found {len(traces)}")
        self.assertTrue((REPO / "results" / "tables").is_dir())
        self.assertTrue((REPO / "results" / "figures").is_dir())
        self.assertTrue((REPO / "src" / "run_all_experiments.py").is_file())
        if (REPO / ".git").exists():
            proc = subprocess.run(
                ["git", "diff", "--name-only"],
                cwd=str(REPO),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.stdout.strip(), "", f"Tracked legacy files modified: {proc.stdout}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
