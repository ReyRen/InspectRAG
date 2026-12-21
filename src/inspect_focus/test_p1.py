"""Offline verification & regression test suite for P1 deliverables.

Checks:
1. Exact byte-for-byte parity of Family C core 7 items' query and primary table block t01
   against tools/raw_demo.py, plus unified headers/footnotes across A, B, C.
2. Public isolation: strictly {id, query, evidence}, opaque hex IDs, zero slot/gold/
   part-code/clause-number leaks in queries.
3. Re-runs run_family_diff_audit directly from serialized public/*.jsonl inputs.
4. Two explicit negative regression tests:
   - RegTest 1a/1b: Injecting clause-number leak into Family B query or mutating
     unrelated query prose between A and B MUST fail the public-input auditor.
   - RegTest 2a/2b: Tampering with public evidence (e.g. reverting D to match U
     while leaving cached private hash stale, or mutating A/B public evidence)
     MUST fail the public-input auditor.
5. B4 explicitly flagged DEV_HYPOTHESIS_UNREVIEWED and excluded from B/A..D_neg feasible worlds.
6. Template schema exact match for source_registry.csv & review_queue_abc.csv; zero forged signatures.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.inspect_focus.build_p1 import (
    CLAUSE_LEAK_RE,
    REVIEW_HEADER,
    SOURCE_REGISTRY_HEADER,
    run_family_diff_audit,
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_regression_tests(
    core_pub: list[dict],
    core_prv: list[dict],
    ctrl_pub: list[dict],
    ctrl_prv: list[dict],
) -> dict[str, bool]:
    """Verify the public-input auditor catches BOTH injected error classes."""
    results: dict[str, bool] = {}

    # RegTest 1a: Inject clause-number leakage into Family B query
    cp_1a = copy.deepcopy(core_pub)
    b_a_id = next(r["id"] for r in core_prv if r["family"] == "B" and r["slot"] == "A")
    for item in cp_1a:
        if item["id"] == b_a_id:
            item["query"] = item["query"].replace("2000h 85℃ 鉴定试验", "第 3.11.1 条 2000h 85℃ 鉴定试验")
    aud_1a = run_family_diff_audit(cp_1a, core_prv, ctrl_pub, ctrl_prv)
    assert aud_1a["global_checks"]["all_families_passed"] is False, "RegTest 1a failed to catch clause leak!"
    assert len(aud_1a["global_checks"]["clause_number_leaks_in_query"]) >= 1
    results["regtest_1a_catches_clause_number_leak"] = True

    # RegTest 1b: Mutate unrelated prose in Family A slot B query (keeping private metadata unchanged)
    cp_1b = copy.deepcopy(core_pub)
    a_b_id = next(r["id"] for r in core_prv if r["family"] == "A" and r["slot"] == "B")
    for item in cp_1b:
        if item["id"] == a_b_id:
            item["query"] = item["query"].replace("试验程序有效", "试验程序基本有效")
    aud_1b = run_family_diff_audit(cp_1b, core_prv, ctrl_pub, ctrl_prv)
    assert aud_1b["global_checks"]["all_families_passed"] is False, "RegTest 1b failed to catch query diff!"
    assert aud_1b["families"]["A"]["A_vs_B_switch_only"] is False
    results["regtest_1b_catches_unrelated_query_mutation"] = True

    # RegTest 2a: Tamper with public evidence of C/D (revert masked cell to 0.5 while private hash stays stale)
    cp_2a = copy.deepcopy(core_pub)
    c_d_id = next(r["id"] for r in core_prv if r["family"] == "C" and r["slot"] == "D")
    for item in cp_2a:
        if item["id"] == c_d_id:
            item["evidence"][0]["text"] = item["evidence"][0]["text"].replace("[unavailable]", "0.5")
    aud_2a = run_family_diff_audit(cp_2a, core_prv, ctrl_pub, ctrl_prv)
    assert aud_2a["global_checks"]["all_families_passed"] is False, "RegTest 2a failed to catch public D tampering!"
    assert c_d_id in aud_2a["global_checks"]["public_private_sha256_mismatches"]
    assert aud_2a["families"]["C"]["U_to_D_counterexample_delete_and_isolation"] is False
    results["regtest_2a_catches_public_D_tampering_and_stale_hash"] = True

    # RegTest 2b: Tamper with public evidence of A/B (add trailing space while private hash stays stale)
    cp_2b = copy.deepcopy(core_pub)
    for item in cp_2b:
        if item["id"] == a_b_id:
            item["evidence"][0]["text"] = item["evidence"][0]["text"] + " "
    aud_2b = run_family_diff_audit(cp_2b, core_prv, ctrl_pub, ctrl_prv)
    assert aud_2b["global_checks"]["all_families_passed"] is False, "RegTest 2b failed to catch public A/B evidence drift!"
    assert a_b_id in aud_2b["global_checks"]["public_private_sha256_mismatches"]
    assert aud_2b["families"]["A"]["A_vs_B_switch_only"] is False
    results["regtest_2b_catches_public_AB_evidence_drift"] = True

    return results


def verify_p1(p1_dir: Path, raw_demo_public: Path | None = None) -> dict:
    core_pub = load_jsonl(p1_dir / "public" / "dev_abc_core.jsonl")
    ctrl_pub = load_jsonl(p1_dir / "public" / "dev_abc_controls.jsonl")
    core_prv = load_jsonl(p1_dir / "private" / "dev_abc_core_expected.jsonl")
    ctrl_prv = load_jsonl(p1_dir / "private" / "dev_abc_controls_expected.jsonl")
    split_plan = json.loads((p1_dir / "source_split_plan.json").read_text(encoding="utf-8"))

    # 1. Counts & ID integrity
    assert len(core_pub) == len(core_prv) == 21
    assert len(ctrl_pub) == len(ctrl_prv) == 6
    all_pub = core_pub + ctrl_pub
    all_prv = core_prv + ctrl_prv
    pub_ids = [r["id"] for r in all_pub]
    prv_ids = [r["id"] for r in all_prv]
    assert len(set(pub_ids)) == 27 and set(pub_ids) == set(prv_ids)

    hex12 = re.compile(r"^[0-9a-f]{12}$")
    for r in all_pub:
        assert set(r.keys()) == {"id", "query", "evidence"}
        assert hex12.match(r["id"])
        assert isinstance(r["evidence"], list) and len(r["evidence"]) >= 4
        for code in ("106", "156", "336"):
            assert code not in r["query"], f"Capacitance code {code} leaked in {r['id']}"
        assert not CLAUSE_LEAK_RE.search(r["query"]), f"Clause number leaked in {r['id']}: {r['query']}"
        for bad_hint in ("DEV_ONLY", "missing_rule", "expected_action", "world_id", "A1", "B1", "C1"):
            assert bad_hint not in r["query"]

    # 2. Fresh direct audit from serialized public files (never just reading saved audit json)
    fresh_audit = run_family_diff_audit(core_pub, core_prv, ctrl_pub, ctrl_prv)
    assert fresh_audit["global_checks"]["all_families_passed"] is True
    assert fresh_audit["global_checks"]["public_private_sha256_mismatches"] == []
    assert fresh_audit["global_checks"]["clause_number_leaks_in_query"] == []

    # 3. Family C parity with tools/raw_demo.py (id, query, and primary table block t01 + appended header/footnote)
    c_parity_checked = False
    if raw_demo_public is not None and raw_demo_public.exists():
        demo_rows = {r["id"]: r for r in load_jsonl(raw_demo_public)}
        core_by_id = {r["id"]: r for r in core_pub}
        assert len(demo_rows) == 7
        for did, dro in demo_rows.items():
            assert core_by_id[did]["id"] == dro["id"]
            assert core_by_id[did]["query"] == dro["query"]
            assert core_by_id[did]["evidence"][0] == dro["evidence"][0]
            ev_texts = "\n".join(e["text"] for e in core_by_id[did]["evidence"])
            assert "Document Number: 40011" in ev_texts and "Failure rate:" in ev_texts
        c_parity_checked = True

    # 4. Unified headers/footnotes & B4 guard & §3.11.2 distractor
    pub_by_id = {r["id"]: r for r in all_pub}
    for pr in all_prv:
        ev_joined = "\n".join(e["text"] for e in pub_by_id[pr["id"]]["evidence"])
        if pr["family"] == "A":
            assert "Q/ EL011A-2010" in ev_joined and "可伐合金" in ev_joined
        elif pr["family"] == "B":
            assert "Q/MM20047-95" in ev_joined and "表2" in ev_joined
            assert "3.11.2" in ev_joined and "125" in ev_joined
            if pr["slot"] in ("A", "B", "U", "P", "F", "D", "D_neg"):
                assert pr["b4_in_feasible_worlds"] is False
            else:
                assert pr["b4_in_feasible_worlds"] is True
                assert "DEV_HYPOTHESIS_UNREVIEWED" in pr["b4_policy"]
        elif pr["family"] == "C":
            assert "CWR11" in ev_joined and "Document Number: 40011" in ev_joined and "Failure rate:" in ev_joined
        assert pr["status"] == "DEV_ONLY_UNREVIEWED"

    # 5. Run negative regression tests
    reg_results = run_regression_tests(core_pub, core_prv, ctrl_pub, ctrl_prv)

    # 6. Registry & blind review queue schema checks
    with (p1_dir / "source_registry.csv").open(encoding="utf-8") as f:
        reg_reader = csv.DictReader(f)
        assert reg_reader.fieldnames == SOURCE_REGISTRY_HEADER
        reg_rows = list(reg_reader)
    assert len(reg_rows) == 67
    reg_by_doc = {r["doc_ids"]: r for r in reg_rows}
    assert reg_by_doc["en_spec_001"]["split"] == "excluded"
    assert reg_by_doc["zh_spec_007"]["split"] == "excluded"
    assert split_plan["completely_unseen_valid_docs_in_current_repo"] == 0

    with (p1_dir / "review_queue_abc.csv").open(encoding="utf-8") as f:
        rev_reader = csv.DictReader(f)
        assert rev_reader.fieldnames == REVIEW_HEADER
        rev_rows = list(rev_reader)
    assert len(rev_rows) == 27
    blank_cols = [
        "reviewer_id", "domain_basis", "world_rule_map", "op_unit_formula",
        "proof_ids", "world_labels", "expected_action", "missing_evidence",
        "askable_fields", "cost_basis", "conflicts", "final_adjudicated_record_hash", "signed_at",
    ]
    for rr in rev_rows:
        assert rr["role"] == "PENDING_BLIND_REVIEW"
        for col in blank_cols:
            assert rr[col] == ""

    return {
        "status": "PASS",
        "core_items": len(core_pub),
        "control_items": len(ctrl_pub),
        "c_raw_demo_t01_and_query_parity": c_parity_checked,
        "regression_tests": reg_results,
        "registry_rows": len(reg_rows),
        "review_queue_rows": len(rev_rows),
        "independent_ssnc_clusters": split_plan["independent_same_source_new_clause_clusters_count"],
        "completely_unseen_valid_docs_in_repo": split_plan["completely_unseen_valid_docs_in_current_repo"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify P1 deliverables & regression tests offline.")
    parser.add_argument("--p1-dir", type=Path, required=True)
    parser.add_argument("--raw-demo-public", type=Path, default=None)
    args = parser.parse_args()
    res = verify_p1(args.p1_dir, args.raw_demo_public)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
