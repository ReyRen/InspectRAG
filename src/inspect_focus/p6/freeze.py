"""P6 `freeze` stage: strict dual-human-review gate for formal new sources,
plus explicit `DEV_ONLY` freeze path for the CLR69 development closed-loop.

NEVER fabricates human reviewer signatures or lifts formal restrictions in DEV mode.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal as D
from pathlib import Path
from typing import Any

from src.inspect_focus.p5 import common as p5_common
from src.inspect_focus.p6.predictor import build_paired_schedule
from src.inspect_focus.p6.structure import canon, sha256_file_lf, sha256_text


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(canon(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def validate_dual_human_reviews(design_doc: dict[str, Any], reviews_dir: Path) -> dict[str, Any]:
    """Verify two independent substantive human review records per family + evidence table.

    Checks not only reviewer names, but substantive agreement on source_digest, worlds_digest,
    quantity, operator, unit, askable, and third-party adjudication on any disagreement.
    """
    rev_csv = reviews_dir / "review.csv"
    ev_csv = reviews_dir / "evidence.csv"
    _require(rev_csv.is_file(), f"Missing review.csv in {reviews_dir}")
    _require(ev_csv.is_file(), f"Missing evidence.csv in {reviews_dir}")

    rev_rows = _read_csv(rev_csv)
    ev_rows = _read_csv(ev_csv)
    _require(bool(rev_rows), "review.csv is empty — no independent human reviews present")
    _require(bool(ev_rows), "evidence.csv is empty — no adjudicated evidence rows present")

    design_id = design_doc["design_id"]
    by_fam: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rev_rows:
        _require(r.get("version_id") == design_id, f"Review version_id mismatch: {r.get('version_id')} != {design_id}")
        fam = (r.get("family") or "").strip()
        _require(bool(fam), "Blank family in review.csv")
        by_fam[fam].append(r)

    ev_by_fam: dict[str, list[dict[str, str]]] = defaultdict(list)
    for er in ev_rows:
        ev_by_fam[(er.get("family") or "").strip()].append(er)

    adjudicated: list[dict[str, Any]] = []
    for fam, recs in sorted(by_fam.items()):
        _require(len(recs) >= 2, f"Family {fam} has fewer than 2 independent reviews")
        r1, r2 = recs[0], recs[1]
        id1, id2 = (r1.get("reviewer_id") or "").strip(), (r2.get("reviewer_id") or "").strip()
        _require(bool(id1) and bool(id2), f"Blank reviewer_id on {fam}")
        _require(id1 != id2, f"Duplicate reviewer_id ({id1}) on {fam}")
        for field in ("source_digest", "locator", "scope", "quantity", "operator", "unit", "worlds_digest", "askable", "verdict", "signed_at", "record_digest"):
            _require(bool((r1.get(field) or "").strip()) and bool((r2.get(field) or "").strip()), f"Missing {field} on {fam}")

        # Substantive agreement check across both reviewers
        substantive_keys = ("source_digest", "quantity", "operator", "unit", "worlds_digest", "askable")
        diff_keys = [k for k in substantive_keys if r1[k].strip() != r2[k].strip()]
        flagged_disagreement = any((r.get("disagreement") or "").strip().lower() in ("1", "true", "yes") for r in (r1, r2))
        if diff_keys or flagged_disagreement:
            adj1 = (r1.get("adjudication_id") or "").strip()
            adj2 = (r2.get("adjudication_id") or "").strip()
            _require(bool(adj1) and adj1 == adj2 and adj1 not in (id1, id2), f"Disagreement on {fam} ({diff_keys}) requires distinct third-party adjudication_id")

        fam_ev = ev_by_fam.get(fam, [])
        _require(bool(fam_ev), f"Family {fam} has no rows in evidence.csv")
        _require(all((e.get("review_status") or "").strip().upper() == "ADJUDICATED" for e in fam_ev), f"Unadjudicated evidence rows on {fam}")

        adjudicated.append({
            "family": fam,
            "tier": r1.get("tier", ""),
            "cluster": r1.get("cluster", ""),
            "source_digest": r1["source_digest"],
            "worlds_digest": r1["worlds_digest"],
            "reviewers": [id1, id2],
            "adjudication_id": (r1.get("adjudication_id") or "").strip(),
        })

    return {
        "verified": True,
        "design_id": design_id,
        "adjudicated_families": adjudicated,
        "review_csv_sha256": sha256_file_lf(rev_csv),
        "evidence_csv_sha256": sha256_file_lf(ev_csv),
    }


def run_freeze_formal(run_dir: Path, reviews_dir: Path) -> dict[str, Any]:
    """Freeze formal new-source items ONLY after dual substantive human review passes."""
    run_dir = run_dir.resolve()
    design_path = run_dir / "design.json"
    _require(design_path.is_file(), "Missing design.json — run `prepare` first")
    design = json.loads(design_path.read_text(encoding="utf-8"))
    ver = validate_dual_human_reviews(design, reviews_dir)

    freeze_doc = {
        "freeze_id": "P6-FORMAL-" + sha256_text(canon(ver))[:12],
        "status": "FORMAL_ADJUDICATED",
        "formal_authorized": True,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "design_id": design["design_id"],
        "design_sha256": sha256_file_lf(design_path),
        "review_validation": ver,
    }
    (run_dir / "freeze.json").write_text(json.dumps(freeze_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return freeze_doc


def run_freeze_dev(repo: Path, run_dir: Path) -> dict[str, Any]:
    """Freeze the CLR69 development paired schedule (`DEV_ONLY` — NEVER authorizes formal inference)."""
    repo = repo.resolve()
    run_dir = run_dir.resolve()
    design_path = run_dir / "design.json"
    _require(design_path.is_file(), "Missing design.json — run `prepare` first")
    design = json.loads(design_path.read_text(encoding="utf-8"))

    p5_dir = repo / "results/inspect_focus/p5/p5_dev_v2"
    pub_all = [json.loads(l) for l in (p5_dir / "public/dev_inputs.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    priv_all = [json.loads(l) for l in (p5_dir / "private/dev_references.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]

    # Select ONLY CLR69 Q items using purely public properties (no known fields, 3 askable fields)
    batch = [x for x in pub_all if not x["known"] and len(x["ask_costs"]) == 3]
    qrows = [g for g in priv_all if g["slot"].startswith("Q_")]
    _require({x["id"] for x in batch} == {g["id"] for g in qrows} and len(batch) == 22, "CLR69 22-item public/private mismatch")

    jobs, roster_plan = build_paired_schedule(batch, seed=int(design["seed"]))
    _require(len(jobs) == 46 and len(roster_plan) == 46, f"Expected 46 paired jobs, got {len(jobs)}")

    pub_dir = run_dir / "public"
    priv_dir = run_dir / "private"
    _write_jsonl(pub_dir / "jobs.jsonl", jobs)
    _write_jsonl(priv_dir / "roster.jsonl", roster_plan)
    _write_jsonl(priv_dir / "items.jsonl", batch)
    _write_jsonl(priv_dir / "score_rows.jsonl", qrows)

    # Human-readable roster.csv
    roster_csv_rows = [
        {"job_id": r["job_id"], "case_id": r["case_id"], "arm": r["arm"], "prompt_sha256": r["prompt_sha256"]}
        for r in roster_plan
    ]
    _write_csv(run_dir / "roster.csv", ["job_id", "case_id", "arm", "prompt_sha256"], roster_csv_rows)

    file_hashes = {
        "design.json": sha256_file_lf(design_path),
        "public/jobs.jsonl": sha256_file_lf(pub_dir / "jobs.jsonl"),
        "private/roster.jsonl": sha256_file_lf(priv_dir / "roster.jsonl"),
        "private/items.jsonl": sha256_file_lf(priv_dir / "items.jsonl"),
        "private/score_rows.jsonl": sha256_file_lf(priv_dir / "score_rows.jsonl"),
        "roster.csv": sha256_file_lf(run_dir / "roster.csv"),
    }
    freeze_id = "P6-DEV-" + sha256_text(canon(file_hashes))[:12]
    freeze_doc = {
        "freeze_id": freeze_id,
        "status": "DEV_ONLY_UNADJUDICATED_FOR_FORMAL_INFERENCE",
        "formal_authorized": False,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "design_id": design["design_id"],
        "model": design["paired_protocol"]["model"],
        "temperature": design["paired_protocol"]["temperature"],
        "max_tokens": design["paired_protocol"]["max_tokens"],
        "max_retries": design["paired_protocol"]["max_retries"],
        "seed": design["seed"],
        "jobs_expected": len(jobs),
        "files_sha256": file_hashes,
    }
    (run_dir / "freeze.json").write_text(json.dumps(freeze_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return freeze_doc
