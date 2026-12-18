"""InspectRAG v3 Unified CLI Entrypoint (P00-P08 + R2 Decoupled Freeze/Infer/Score).

Preserves legacy `src/run_all_experiments.py`, historical `76afa3c` results, and `results/inspect_v3/`
completely untouched. R2 runs write exclusively to `results/inspect_v3_r2/<run_id>/`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from src.inspect_v3.audit_p01 import run_p01_audit
from src.inspect_v3.r2_pipeline import VALID_R2_METHODS, VALID_R2_TRACKS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="InspectRAG v3 reproducible CLI (P00-P08 + R2)")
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
            "e7_fair",
            "h2_cop_diag",
            "h3_calc",
            "report",
            "report_r2",
        ],
        help="Pipeline stage to execute",
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Path to InspectRAG repository root")
    parser.add_argument("--pack-dir", type=Path, default=None, help="Path to extracted handoff pack root")
    parser.add_argument("--out", type=Path, default=None, help="Override output root")
    parser.add_argument("--run-id", type=str, default="r2_run_default", help="Unique run ID for R2 isolated directories")
    parser.add_argument("--inputs", type=Path, default=None, help="Optional input JSONL path")
    parser.add_argument("--experiment", type=str, default="all", help="Experiment ID (E1-E7 or all)")
    parser.add_argument("--track", type=str, default="all", help="Experiment track")
    parser.add_argument("--methods", type=str, default="all", help="Comma-separated method IDs or all")
    parser.add_argument("--split", type=str, default="dev", help="Dataset split (dev|cal|test|all)")
    parser.add_argument("--lang", choices=["all", "zh", "en"], default="all", help="Optional language subset")
    parser.add_argument("--limit", type=int, default=0, help="Optional item cap for smoke debugging (0 = all)")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed (defaults to plan.json seed)")
    parser.add_argument("--offline", action="store_true", help="Strictly forbid any external model/API calls")
    parser.add_argument("--resume", action="store_true", help="Resume from immutable checkpoints")
    parser.add_argument(
        "--diagnostic-unadjudicated",
        action="store_true",
        help="Explicitly run unadjudicated diagnostic scoring into isolated diagnostic_unadjudicated/ dir",
    )
    parser.add_argument(
        "--adjudication-file",
        type=Path,
        default=None,
        help="Independent human adjudication JSONL required for formal scoring",
    )
    return parser


def _parse_r2_methods(methods_arg: str) -> list[str]:
    if methods_arg == "all":
        return list(VALID_R2_METHODS)
    chosen = [m.strip() for m in methods_arg.split(",") if m.strip()]
    unknown = [m for m in chosen if m not in VALID_R2_METHODS]
    if unknown:
        raise ValueError(f"Unsupported --methods: {unknown}. Valid R2 methods: {list(VALID_R2_METHODS)}")
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    repo_root = args.repo.resolve()
    pack_dir = args.pack_dir.resolve() if args.pack_dir else plan_path.parents[2]
    out_root = args.out.resolve() if args.out else (repo_root / plan.get("output_root", "results/inspect_v3"))
    r2_root = args.out.resolve() if args.out else (repo_root / "results" / "inspect_v3_r2")
    run_dir = r2_root / args.run_id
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

        summary = run_p03_h1(repo_root=repo_root, pack_dir=pack_dir, out_root=out_root, offline=args.offline, seed=seed)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "external":
        from src.inspect_v3.techdatasheet_p04 import E3_METHODS, run_p04_external

        if args.methods != "all":
            req = [m.strip() for m in args.methods.split(",") if m.strip()]
            bad = [m for m in req if m not in E3_METHODS]
            if bad:
                raise ValueError(f"Unsupported E3 --methods: {bad}. Valid: {E3_METHODS}")
        summary = run_p04_external(
            repo_root=repo_root, pack_dir=pack_dir, out_root=out_root, split=args.split, offline=args.offline, seed=seed
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "bridge":
        from src.inspect_v3.bridge_p05 import run_p05_bridge

        summary = run_p05_bridge(
            repo_root=repo_root, pack_dir=pack_dir, out_root=out_root, offline=args.offline, limit=args.limit, seed=seed
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "selective":
        from src.inspect_v3.selective_p06 import run_p06_selective

        summary = run_p06_selective(repo_root=repo_root, pack_dir=pack_dir, out_root=out_root, offline=args.offline, seed=seed)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    # --- R2 Strictly Decoupled Stages (NEVER overwrite legacy results/inspect_v3!) ---
    if args.stage == "freeze":
        from src.inspect_v3.r2_pipeline import run_r2_freeze

        if args.track not in VALID_R2_TRACKS:
            raise ValueError(f"Unsupported --track: {args.track}. Valid: {VALID_R2_TRACKS}")
        methods = _parse_r2_methods(args.methods)
        summary = run_r2_freeze(
            repo_root=repo_root,
            pack_dir=pack_dir,
            run_dir=run_dir,
            run_id=args.run_id,
            methods=methods,
            track=args.track,
            seed=seed,
            allow_unadjudicated_diagnostic=args.diagnostic_unadjudicated,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "infer":
        if args.offline:
            raise ValueError("--stage infer requires live model inference; cannot run with --offline.")
        from src.inspect_v3.r2_pipeline import run_r2_infer_async

        methods = _parse_r2_methods(args.methods)
        summary = asyncio.run(
            run_r2_infer_async(
                repo_root=repo_root,
                pack_dir=pack_dir,
                run_dir=run_dir,
                methods=methods,
                limit=args.limit,
                resume=args.resume,
                seed=seed,
            )
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "score":
        # 100% read-only offline scoring: NEVER imports V3ModelClient, NEVER rewrites freeze.json or raw_readonly!
        from src.inspect_v3.r2_pipeline import run_r2_score

        summary = run_r2_score(
            repo_root=repo_root,
            pack_dir=pack_dir,
            run_dir=run_dir,
            formal_adjudication_file=args.adjudication_file,
            diagnostic_unadjudicated=args.diagnostic_unadjudicated,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "e7_fair":
        if args.offline:
            raise ValueError("--stage e7_fair requires live timing; cannot run with --offline.")
        from src.inspect_v3.r2_pipeline import run_fair_e7_benchmark_async

        methods = _parse_r2_methods(args.methods)
        summary = asyncio.run(
            run_fair_e7_benchmark_async(
                repo_root=repo_root, pack_dir=pack_dir, run_dir=run_dir, methods=methods, seed=seed
            )
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "h2_cop_diag":
        if args.offline:
            raise ValueError("--stage h2_cop_diag requires live LLM; cannot run with --offline.")
        from src.inspect_v3.r2_pipeline import run_h2_cop_diagnostic_async

        summary = asyncio.run(run_h2_cop_diagnostic_async(repo_root=repo_root, run_dir=run_dir, sample_n=(args.limit or 30)))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "h3_calc":
        if args.offline:
            raise ValueError("--stage h3_calc requires live LLM; cannot run with --offline.")
        from src.inspect_v3.r2_pipeline import run_multibranch_calculator_dev48_async

        summary = asyncio.run(run_multibranch_calculator_dev48_async(repo_root=repo_root, pack_dir=pack_dir, run_dir=run_dir))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "report_r2":
        from src.inspect_v3.r2_pipeline import generate_r2_dynamic_report

        summary = generate_r2_dynamic_report(pack_dir=pack_dir, run_dir=run_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "report":
        from src.inspect_v3.report_p08 import run_p08_report

        summary = run_p08_report(repo_root=repo_root, pack_dir=pack_dir, out_root=out_root, seed=seed)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    raise NotImplementedError(f"Stage '{args.stage}' is not implemented.")


if __name__ == "__main__":
    sys.exit(main())
