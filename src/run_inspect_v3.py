"""InspectRAG v3 Unified CLI Entrypoint (P00-P08).

Preserves legacy `src/run_all_experiments.py` and all historical `76afa3c` results untouched.
Outputs strictly under `plan.json["output_root"]` (default: `results/inspect_v3`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.inspect_v3.audit_p01 import run_p01_audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="InspectRAG v3 reproducible CLI (P00-P08)")
    parser.add_argument("--plan", type=Path, required=True, help="Path to nextplan/configs/plan.json")
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "audit",
            "index",
            "pilot",
            "h1",
            "external",
            "bridge",
            "selective",
            "freeze",
            "infer",
            "score",
            "report",
        ],
        help="Pipeline stage to execute",
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Path to InspectRAG repository root")
    parser.add_argument(
        "--pack-dir",
        type=Path,
        default=None,
        help="Path to extracted InspectRAG_BM25_probe_76afa3c root (defaults to parent of nextplan/)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Override output root (defaults to plan output_root)")
    parser.add_argument("--inputs", type=Path, default=None, help="Optional input JSONL path")
    parser.add_argument("--experiment", type=str, default="all", help="Experiment ID (E1-E7 or all)")
    parser.add_argument("--track", type=str, default="all", help="Experiment track")
    parser.add_argument("--methods", type=str, default="all", help="Comma-separated method IDs or all")
    parser.add_argument("--split", type=str, default="dev", help="Dataset split (dev|cal|test|all)")
    parser.add_argument("--lang", choices=["all", "zh", "en"], default="all", help="Optional language subset")
    parser.add_argument("--limit", type=int, default=0, help="Optional item cap for smoke debugging (0 = all)")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed (defaults to plan.json seed)")
    parser.add_argument("--offline", action="store_true", help="Strictly forbid any external model/API calls")
    parser.add_argument("--resume", action="store_true", help="Resume from content-hashed checkpoints")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    repo_root = args.repo.resolve()
    pack_dir = args.pack_dir.resolve() if args.pack_dir else plan_path.parents[2]
    out_root = args.out.resolve() if args.out else (repo_root / plan.get("output_root", "results/inspect_v3"))
    seed = args.seed if args.seed is not None else int(plan.get("seed", 20261217))

    if args.stage == "audit":
        summary = run_p01_audit(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            seed=seed,
            lang_filter=args.lang,
            limit=args.limit,
        )
        p01_summary = out_root / "p01" / "p01_summary.json"
        p01_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "pilot":
        from src.inspect_v3.pilot_p02 import run_p02_pilot

        summary = run_p02_pilot(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            offline=args.offline,
            limit=args.limit,
            seed=seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "h1":
        from src.inspect_v3.h1_atr_p03 import run_p03_h1

        summary = run_p03_h1(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            offline=args.offline,
            seed=seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "external":
        from src.inspect_v3.techdatasheet_p04 import run_p04_external

        summary = run_p04_external(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            split=args.split,
            offline=args.offline,
            seed=seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "bridge":
        from src.inspect_v3.bridge_p05 import run_p05_bridge

        summary = run_p05_bridge(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            offline=args.offline,
            limit=args.limit,
            seed=seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "selective":
        from src.inspect_v3.selective_p06 import run_p06_selective

        summary = run_p06_selective(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            offline=args.offline,
            seed=seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage in ("freeze", "infer", "score"):
        from src.inspect_v3.freeze_infer_p07 import run_p07_stage

        summary = run_p07_stage(
            stage=args.stage,
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            offline=args.offline,
            seed=seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "report":
        from src.inspect_v3.report_p08 import run_p08_report

        summary = run_p08_report(
            repo_root=repo_root,
            pack_dir=pack_dir,
            out_root=out_root,
            seed=seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    raise NotImplementedError(f"Stage '{args.stage}' is not implemented.")


if __name__ == "__main__":
    sys.exit(main())
