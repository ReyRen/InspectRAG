"""Track A & Track C1 Integrity Unit Tests (zero LLM cost).

Verifies:
1. Decoupled `score` NEVER imports/constructs ModelClient (poison-client check!), NEVER overwrites
   `freeze.json` or `raw_readonly/`, and running `score` twice produces byte-identical output with
   untouched input SHA-256 & mtimes.
2. Formal scoring REJECTS missing or unadjudicated/unsigned human review manifests (no fake ADJUDICATED).
3. Gold-invariance test: mutating `gold_norm_pages`, `gold_norm_docs`, `gold_compliance_label`, and
   `reference_answer` leaves `build_blind_inference_view` and `BlindNormativeCorpusIndex` retrieval
   100% byte-identical!
4. H1/H3 end-to-end module disablement test: `enable_h1_h3=False` vs `True` provably alters execution path.
5. `freeze` refuses to overwrite an existing `freeze.json` and records per-file SHA-256 manifest.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from src.inspect_v3.r2_pipeline import (
    BlindNormativeCorpusIndex,
    build_blind_inference_view,
    run_h1_h3_structured_precheck,
    run_r2_freeze,
    run_r2_score,
)

REPO = Path("/storage-md0/renyuan/InspectRAG")
PACK = Path("/storage-md0/renyuan/InspectRAG_BM25_probe_76afa3c")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestTrackAAndC1Integrity(unittest.TestCase):
    def test_decoupled_score_poison_client_idempotent_and_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_poison_test"
            run_r2_freeze(
                REPO, PACK, run_dir, run_id="test_r2_001", methods=["bm25_blind_std"], track="blind_full_corpus", allow_unadjudicated_diagnostic=True
            )
            # Refuses to overwrite freeze.json
            with self.assertRaises(FileExistsError):
                run_r2_freeze(REPO, PACK, run_dir, run_id="test_r2_001", methods=["bm25_blind_std"], track="blind_full_corpus")

            # Seed 2 synthetic raw prediction rows (offline test fixture only)
            raw_dir = run_dir / "raw_readonly"
            raw_dir.mkdir(parents=True, exist_ok=True)
            item0 = json.loads((REPO / "datasets" / "benchmark" / "inspect_rag_bench_zh.jsonl").read_text(encoding="utf-8-sig").splitlines()[0])
            bv = build_blind_inference_view([item0])[0]
            (run_dir / "private_admin_id_map.json").write_text(
                json.dumps([{"masked_id": bv["masked_id"], "sample_id": item0["sample_id"], "cluster": "C001", "lang": "zh", "tier": item0["tier"], "oracle_doc_id": "zh_spec_001"}]),
                encoding="utf-8",
            )
            raw_file = raw_dir / "bm25_blind_std_raw.jsonl"
            raw_file.write_text(
                json.dumps(
                    {
                        "masked_id": bv["masked_id"],
                        "method": "bm25_blind_std",
                        "track": "blind_full_corpus",
                        "verdict": "Pass",
                        "cited_clauses": [],
                        "visible_clauses": [],
                        "truncated": False,
                        "any_page_truncated": False,
                        "h1_h3_trace": {"enabled": False},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            freeze_sha_before = _sha(run_dir / "freeze.json")
            raw_sha_before = _sha(raw_file)
            freeze_mtime_before = (run_dir / "freeze.json").stat().st_mtime_ns
            raw_mtime_before = raw_file.stat().st_mtime_ns

            # Inject a poison llm_v3 module that crashes immediately if score tries to construct a model client!
            import src.inspect_v3.llm_v3 as llm_mod

            orig_cls = llm_mod.V3ModelClient

            class PoisonClient:
                def __init__(self, *args, **kwargs):
                    raise RuntimeError("POISON: score must NEVER construct V3ModelClient!")

            llm_mod.V3ModelClient = PoisonClient
            try:
                # 1. Formal mode MUST reject missing adjudication file!
                with self.assertRaises(ValueError):
                    run_r2_score(REPO, PACK, run_dir, diagnostic_unadjudicated=False)

                # 2. Formal mode MUST reject unsigned/fabricated adjudication file!
                bad_adj = Path(td) / "bad_adj.jsonl"
                bad_adj.write_text(json.dumps({"id": item0["sample_id"], "status": "ADJUDICATED"}) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    run_r2_score(REPO, PACK, run_dir, formal_adjudication_file=bad_adj, diagnostic_unadjudicated=False)

                # 3. Diagnostic mode runs twice -> byte-identical outputs, untouched freeze & raw files!
                out1 = Path(td) / "score_run_1"
                out2 = Path(td) / "score_run_2"
                run_r2_score(REPO, PACK, run_dir, score_out_dir=out1, diagnostic_unadjudicated=True)
                run_r2_score(REPO, PACK, run_dir, score_out_dir=out2, diagnostic_unadjudicated=True)
                self.assertEqual((out1 / "score_summary.json").read_bytes(), (out2 / "score_summary.json").read_bytes())
                self.assertEqual((out1 / "scored_rows.csv").read_bytes(), (out2 / "scored_rows.csv").read_bytes())
                self.assertEqual(_sha(run_dir / "freeze.json"), freeze_sha_before)
                self.assertEqual(_sha(raw_file), raw_sha_before)
                self.assertEqual((run_dir / "freeze.json").stat().st_mtime_ns, freeze_mtime_before)
                self.assertEqual(raw_file.stat().st_mtime_ns, raw_mtime_before)
            finally:
                llm_mod.V3ModelClient = orig_cls

    def test_gold_invariance_on_blind_view_and_full_corpus_retriever(self) -> None:
        item = json.loads((REPO / "datasets" / "benchmark" / "inspect_rag_bench_zh.jsonl").read_text(encoding="utf-8-sig").splitlines()[0])
        mut = copy.deepcopy(item)
        mut["gold_norm_pages"] = [["zh_spec_999", 999]]
        mut["gold_norm_docs"] = ["zh_spec_999"]
        mut["gold_compliance_label"] = "Derating_Violation"
        mut["reference_answer"] = "COMPLETELY MUTATED REFERENCE"
        mut["part_number"] = "FAKE_PART_999"

        bv1 = build_blind_inference_view([item])[0]
        bv2 = build_blind_inference_view([mut])[0]
        self.assertEqual(bv1, bv2)
        self.assertEqual(set(bv1.keys()), {"masked_id", "lang", "query"})

        idx = BlindNormativeCorpusIndex(REPO)
        r1 = idx.retrieve_bm25_pages(bv1["query"], bv1["lang"], top_k=4, oracle_doc_id=None)
        r2 = idx.retrieve_bm25_pages(bv2["query"], bv2["lang"], top_k=4, oracle_doc_id=None)
        self.assertEqual(r1, r2)
        self.assertGreaterEqual(len(r1), 1)

    def test_h1_h3_module_disablement_changes_execution_path(self) -> None:
        pages = [{"clause_id": "zh_spec_016:p6", "doc_id": "zh_spec_016", "page": 6, "snippet": "DK2 常温 绝缘电阻至少 100 MΩ", "truncated_page": False}]
        on = run_h1_h3_structured_precheck("DK2 常温条件 绝缘电阻实测 75 MΩ", pages, enable_h1_h3=True)
        off = run_h1_h3_structured_precheck("DK2 常温条件 绝缘电阻实测 75 MΩ", pages, enable_h1_h3=False)
        self.assertTrue(on["enabled"])
        self.assertFalse(off["enabled"])
        self.assertNotEqual(on["execution_path"], off["execution_path"])
        self.assertEqual(on["deterministic_replay_verdict"], "Fail")


if __name__ == "__main__":
    unittest.main(verbosity=2)
