"""InspectRAG P6 Standalone CLI (`python -m src.inspect_focus.run_p6 <subcommand>`).

Implements all 5 required formal interfaces from InspectRAG_P6_5b43547/00_给执行模型.md + `test`:
  prepare    : Lock design.json, index eligible HTML tables (`source_screen.csv`), emit blank dual-review sheets
  freeze     : Verify two independent human reviews (formal) OR `--dev` for CLR69 DEV_ONLY schedule freeze
  structure  : Truth-side structure analyzer (`structures.jsonl`, `witnesses.csv`, 4-cell/triad boundary check)
  predict    : Strictly blind single-endpoint V/H paired extraction, `requests.jsonl`, `post_replies.jsonl`
  replay     : Idempotent offline audit (`0` LLM calls) emitting events, results_by_source, claims, summary & checksums
  test       : Run all 15 tests (12 structural + pairing/corruption/review-gate/idempotency)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.inspect_focus.p6.freeze import run_freeze_dev, run_freeze_formal
from src.inspect_focus.p6.predictor import materialize_requests_and_replies, run_live_predict
from src.inspect_focus.p6.prepare import run_prepare
from src.inspect_focus.p6.replay import run_replay
from src.inspect_focus.p6.structure import write_structure_artifacts
from src.inspect_focus.p6.tests import run_all_tests


def main() -> None:
    parser = argparse.ArgumentParser(description="InspectRAG P6 standalone runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--repo", type=Path, default=REPO_ROOT)
    p_prep.add_argument("--out", type=Path, required=True)

    p_frz = sub.add_parser("freeze")
    p_frz.add_argument("--repo", type=Path, default=REPO_ROOT)
    p_frz.add_argument("--run", type=Path, required=True)
    p_frz.add_argument("--reviews", type=Path, default=None)
    p_frz.add_argument("--dev", action="store_true", help="Freeze CLR69 DEV_ONLY schedule (never authorizes formal)")

    p_str = sub.add_parser("structure")
    p_str.add_argument("--specs", type=Path, nargs="+", required=True)
    p_str.add_argument("--out", type=Path, required=True)

    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--repo", type=Path, default=REPO_ROOT)
    p_pred.add_argument("--run", type=Path, required=True)
    p_pred.add_argument("--dev", action="store_true", help="Allow live run on DEV_ONLY frozen schedule")
    p_pred.add_argument("--from-raw", type=Path, default=None, help="Materialize requests & post_replies from archived raw responses (0 calls)")

    p_rep = sub.add_parser("replay")
    p_rep.add_argument("--run", type=Path, required=True)
    p_rep.add_argument("--raw", type=Path, default=None)
    p_rep.add_argument("--offline", action="store_true")

    sub.add_parser("test")

    args = parser.parse_args()
    if args.cmd == "prepare":
        print(json.dumps(run_prepare(args.repo, args.out), indent=2, ensure_ascii=False))
    elif args.cmd == "freeze":
        if args.dev:
            print(json.dumps(run_freeze_dev(args.repo, args.run), indent=2, ensure_ascii=False))
        else:
            if args.reviews is None:
                raise SystemExit("Formal `freeze` requires `--reviews <REVIEW_DIR>` (or pass `--dev` for CLR69 DEV_ONLY).")
            print(json.dumps(run_freeze_formal(args.run, args.reviews), indent=2, ensure_ascii=False))
    elif args.cmd == "structure":
        specs = [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.specs]
        print(json.dumps(write_structure_artifacts(specs, args.out), indent=2, ensure_ascii=False))
    elif args.cmd == "predict":
        if args.from_raw is not None:
            print(json.dumps(materialize_requests_and_replies(args.run, args.from_raw), indent=2, ensure_ascii=False))
        else:
            print(json.dumps(asyncio.run(run_live_predict(args.repo, args.run, allow_dev=args.dev)), indent=2, ensure_ascii=False))
    elif args.cmd == "replay":
        print(json.dumps(run_replay(args.run, raw_override=args.raw), indent=2, ensure_ascii=False))
    elif args.cmd == "test":
        raise SystemExit(0 if run_all_tests() else 1)


if __name__ == "__main__":
    main()
