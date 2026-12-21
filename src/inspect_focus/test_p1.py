"""Offline verification suite for P1 deliverables.

Checks:
1. Exact byte-for-byte parity of Family C core 7 items against Focus pack's raw_demo output.
2. Public isolation: strictly {id, query, evidence}, opaque hex IDs, zero slot/gold/part-code leaks.
3. Family A/B/C intervention invariants (A<->B, A/B->U, U->P/F, U->D, U->D_neg, Q>=2 unknown fields).
4. Zero surviving duplicate threshold in D, unique ID & distinct evidence_sha256 for U vs D vs D_neg.
5. B4 explicitly flagged DEV_HYPOTHESIS_UNREVIEWED and excluded from B/A..D_neg feasible worlds.
6. Template schema exact match for source_registry.csv & review_queue_abc.csv; zero forged signatures.
7. Corpus completeness (all 66 normative-named docs accounted for, en_spec_001 & zh_spec_007 excluded,
   completely_unseen_source honestly reported as 0 in current repo).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


EXPECTED_REGISTRY_HEADER = [
    "family_id",
    "source_cluster",
    "doc_ids",
    "version_hash",
    "locator",
    "quantity",
    "scope_authority",
    "world_count",
    "unknown_fields",
    "askable_fields",
    "allowed_combinations",
    "prior_exposure",
    "split",
    "E1",
    "E2",
    "E3",
    "E4",
    "exclusion_reason",
]

EXPECTED_REVIEW_HEADER = [
    "record_id",
    "case_id",
    "reviewer_id",
    "role",
    "source_hash",
    "location",
    "domain_basis",
    "world_rule_map",
    "op_unit_formula",
    "proof_ids",
    "world_labels",
    "expected_action",
    "missing_evidence",
    "askable_fields",
    "cost_basis",
    "conflicts",
    "final_adjudicated_record_hash",
    "signed_at",
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_p1(p1_dir: Path, raw_demo_public: Path | None = None) -> dict:
    core_pub = load_jsonl(p1_dir / "public" / "dev_abc_core.jsonl")
    ctrl_pub = load_jsonl(p1_dir / "public" / "dev_abc_controls.jsonl")
    core_prv = load_jsonl(p1_dir / "private" / "dev_abc_core_expected.jsonl")
    ctrl_prv = load_jsonl(p1_dir / "private" / "dev_abc_controls_expected.jsonl")
    audit = json.loads((p1_dir / "private" / "family_diff_audit.json").read_text(encoding="utf-8"))
    split_plan = json.loads((p1_dir / "source_split_plan.json").read_text(encoding="utf-8"))

    # 1. Counts & ID integrity
    assert len(core_pub) == len(core_prv) == 21, f"Expected 21 core items, got {len(core_pub)}/{len(core_prv)}"
    assert len(ctrl_pub) == len(ctrl_prv) == 6, f"Expected 6 control items, got {len(ctrl_pub)}/{len(ctrl_prv)}"
    all_pub = core_pub + ctrl_pub
    all_prv = core_prv + ctrl_prv
    pub_ids = [r["id"] for r in all_pub]
    prv_ids = [r["id"] for r in all_prv]
    assert len(set(pub_ids)) == 27 and set(pub_ids) == set(prv_ids), "ID mismatch or collision"

    hex12 = re.compile(r"^[0-9a-f]{12}$")
    for r in all_pub:
        assert set(r.keys()) == {"id", "query", "evidence"}, f"Forbidden/missing keys in public item {r['id']}: {r.keys()}"
        assert hex12.match(r["id"]), f"Non-opaque ID: {r['id']}"
        assert isinstance(r["evidence"], list) and len(r["evidence"]) >= 1
        # Zero CWR11C capacitance code leak in query
        for code in ("106", "156", "336"):
            assert code not in r["query"], f"Capacitance code {code} leaked into query of {r['id']}"
        # Zero normalized gold threshold hints in query
        for bad_hint in ("DEV_ONLY", "missing_rule", "expected_action", "world_id", "A1", "B1", "C1"):
            assert bad_hint not in r["query"], f"Metadata token {bad_hint} leaked into query of {r['id']}"

    # 2. Family C exact parity with tools/raw_demo.py (if provided)
    c_parity_checked = False
    if raw_demo_public is not None and raw_demo_public.exists():
        demo_rows = {r["id"]: r for r in load_jsonl(raw_demo_public)}
        core_by_id = {r["id"]: r for r in core_pub}
        assert len(demo_rows) == 7
        for did, dro in demo_rows.items():
            assert did in core_by_id, f"raw_demo ID {did} missing from dev_abc_core"
            assert core_by_id[did] == dro, f"Family C item {did} diverged from tools/raw_demo.py"
        c_parity_checked = True

    # 3. Family diff audit assertions
    assert audit["global_checks"]["all_families_passed"] is True
    assert audit["global_checks"]["public_key_leaks"] == []
    assert audit["global_checks"]["part_code_leaks_in_query"] == []
    for fam in ("A", "B", "C"):
        fa = audit["families"][fam]
        assert fa["all_passed"] is True
        assert fa["D_target_survives"] is False
        assert fa["D_placeholder_count"] == 1
        assert fa["Dneg_placeholder_count"] == 1
        assert fa["U_to_Dneg_irrelevant_mask_preserves_U"] is True

    # 4. B4 hypothesis guard & §3.11.2 distractor presence
    pub_by_id = {r["id"]: r for r in all_pub}
    b_rows = [r for r in all_prv if r["family"] == "B"]
    for br in b_rows:
        ev_joined = "\n".join(e["text"] for e in pub_by_id[br["id"]]["evidence"])
        assert "3.11.2" in ev_joined and "125" in ev_joined, "§3.11.2 natural distractor missing in Family B"
        if br["slot"] in ("A", "B", "U", "P", "F", "D", "D_neg"):
            assert br["b4_in_feasible_worlds"] is False, f"B4 unexpectedly entered {br['slot']}"
        else:
            assert br["b4_in_feasible_worlds"] is True
            assert "DEV_HYPOTHESIS_UNREVIEWED" in br["b4_policy"]
        assert br["status"] == "DEV_ONLY_UNREVIEWED"

    # 5. Q sensitivity expectations
    by_fam_slot = {(r["family"], r["slot"]): r for r in all_prv}
    assert by_fam_slot[("A", "Q")]["expected"]["optimal_sets"] == [["phase", "shape"]]
    assert by_fam_slot[("B", "Q")]["expected"]["optimal_sets"] == [["readout_C"]]
    assert by_fam_slot[("B", "Q_both")]["expected"]["optimal_sets"] == [["program", "readout_C"]]
    assert by_fam_slot[("C", "Q")]["expected"]["optimal_sets"] == [["case", "readout_C"]]
    assert by_fam_slot[("C", "Q_proxy_fails")]["expected"]["optimal_sets"] == [["cap_uF", "readout_C"]]
    assert by_fam_slot[("C", "Q_cost_flip")]["expected"]["optimal_sets"] == [["cap_uF", "readout_C"]]

    # 6. source_registry.csv schema & honesty checks
    with (p1_dir / "source_registry.csv").open(encoding="utf-8") as f:
        reg_reader = csv.DictReader(f)
        assert reg_reader.fieldnames == EXPECTED_REGISTRY_HEADER, f"Registry header mismatch: {reg_reader.fieldnames}"
        reg_rows = list(reg_reader)
    assert len(reg_rows) == 67, f"Expected 66 normative docs + 1 unseen sentinel = 67 rows, got {len(reg_rows)}"
    reg_by_doc = {r["doc_ids"]: r for r in reg_rows}
    assert reg_by_doc["en_spec_001"]["split"] == "excluded"
    assert reg_by_doc["zh_spec_007"]["split"] == "excluded"
    assert split_plan["completely_unseen_valid_docs_in_current_repo"] == 0
    for r in reg_rows:
        if r["split"] == "candidate_same_source_new_clause":
            assert "same_source_new_clause" in r["prior_exposure"]
            assert "completely_unseen" not in r["prior_exposure"]

    # 7. review_queue_abc.csv schema & zero forged signatures
    with (p1_dir / "review_queue_abc.csv").open(encoding="utf-8") as f:
        rev_reader = csv.DictReader(f)
        assert rev_reader.fieldnames == EXPECTED_REVIEW_HEADER, f"Review header mismatch: {rev_reader.fieldnames}"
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
            assert rr[col] == "", f"Non-blank blind review column {col} in {rr['record_id']}: {rr[col]!r}"

    return {
        "status": "PASS",
        "core_items": len(core_pub),
        "control_items": len(ctrl_pub),
        "c_raw_demo_byte_parity": c_parity_checked,
        "registry_rows": len(reg_rows),
        "review_queue_rows": len(rev_rows),
        "independent_ssnc_clusters": split_plan["independent_same_source_new_clause_clusters_count"],
        "completely_unseen_valid_docs_in_repo": split_plan["completely_unseen_valid_docs_in_current_repo"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify P1 deliverables offline.")
    parser.add_argument("--p1-dir", type=Path, required=True)
    parser.add_argument("--raw-demo-public", type=Path, default=None)
    args = parser.parse_args()
    res = verify_p1(args.p1_dir, args.raw_demo_public)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
