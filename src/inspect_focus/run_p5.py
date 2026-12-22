"""InspectRAG P5 CLI Entrypoint (`python -m src.inspect_focus.run_p5 <subcommand>`).

Implements all 7 subcommands specified in InspectRAG_P5_823d209/00_给实现模型.md:
  preflight  : offline page-ID projection, baseline pin checks, selection frame & manifest.json
  build-dev  : CLR69 30-item controlled + 6-item E1 dev fixtures with 2,112 numeric cross-checks
  run-dev    : Qwen3.8-27B CLR69 dev closed-loop (controlled shared extraction + E1 BM25 + 3 arms)
  screen     : Stage-1 design freeze (`freeze.json`) FIRST, then strict structural candidate screening
  freeze     : Stage-2 formal freeze gated by genuine dual independent human review records
  predict    : Formal new-source prediction (strictly blocked until Stage-2 dual review freeze passes)
  replay     : Offline recomputation of all tables, patterns, E1, paired audit & summary.md (`0` LLM calls)
  test       : Run all 9 destructive tests from docs/04_评分与验收.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.inspect_focus.p5.common import canon
from src.inspect_focus.p5.predictor import (
    decide_control_from_extraction,
    decide_p5_full_from_extraction,
    resolve_all_legal_replies_from_frozen,
    run_shared_two_round_extraction,
    run_standard_rag_item,
)
from src.inspect_focus.p5.preflight import build_dev_fixture, run_preflight
from src.inspect_focus.p5.replay import run_offline_replay, validate_reviews_for_formal_freeze
from src.inspect_focus.p5.retrieval import retrieve_and_archive_e1
from src.inspect_focus.p5.screener import screen_candidates, write_design_freeze
from src.inspect_focus.p5.tests import run_all_destructive_tests
from src.inspect_v3.llm_v3 import V3ModelClient


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(canon(x) for x in items) + ("\n" if items else ""), encoding="utf-8")


async def _run_dev_async(repo: Path, run_dir: Path, max_tokens: int, temperature: float, concurrency: int, e1_chars_per_page: int) -> dict[str, Any]:
    dev_inputs = [json.loads(l) for l in (run_dir / "public/dev_inputs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    e1_inputs = [json.loads(l) for l in (run_dir / "public/dev_e1_inputs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Step A: Archive BM25 E1 retrieval BEFORE any E1 LLM calls
    e1_ret_records = retrieve_and_archive_e1(
        repo=repo,
        e1_items=e1_inputs,
        out_path=run_dir / "retrieval/dev_e1_bm25.jsonl",
        top_pages=4,
        chars_per_page=e1_chars_per_page,
        k1=1.5,
        b=0.75,
    )
    e1_ret_by_id = {r["id"]: r for r in e1_ret_records}

    # Build E1 runtime items with locked retrieved pages attached
    e1_runtime_items: list[dict[str, Any]] = []
    for it in e1_inputs:
        it_run = dict(it)
        it_run["evidence"] = e1_ret_by_id[it["id"]]["evidence"]
        e1_runtime_items.append(it_run)

    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    async with V3ModelClient(repo, max_concurrency=concurrency, timeout_s=180.0) as client:
        # 1. Controlled Dev 30 items (shared 2-round extraction -> 60 calls)
        ctrl_extractions = await asyncio.gather(
            *(run_shared_two_round_extraction(client, it, max_tokens=max_tokens, temperature=temperature) for it in dev_inputs)
        )
        # 2. Dev E1 6 items: shared 2-round extraction (12 calls) + standard_rag 2-round (12 calls)
        e1_extractions = await asyncio.gather(
            *(run_shared_two_round_extraction(client, it, max_tokens=max_tokens, temperature=temperature) for it in e1_runtime_items)
        )
        e1_std_results = await asyncio.gather(
            *(run_standard_rag_item(client, it, max_tokens=max_tokens, temperature=temperature) for it in e1_runtime_items)
        )

    # Save raw responses ONCE
    _write_jsonl(raw_dir / "dev_shared_extraction.jsonl", ctrl_extractions)
    _write_jsonl(raw_dir / "dev_e1_shared_extraction.jsonl", e1_extractions)
    _write_jsonl(raw_dir / "dev_e1_raw_standard_rag.jsonl", [r for r, _ in e1_std_results])

    # Decide first-round requests BEFORE resolving any replies, and lock `requests.jsonl` on disk!
    ctrl_by_id = {it["id"]: it for it in dev_inputs}
    e1_by_id = {it["id"]: it for it in e1_runtime_items}

    dev_ctrl_preds = [decide_control_from_extraction(ctrl_by_id[e["id"]], e) for e in ctrl_extractions]
    dev_full_preds = [decide_p5_full_from_extraction(ctrl_by_id[e["id"]], e) for e in ctrl_extractions]

    e1_ctrl_preds = [decide_control_from_extraction(e1_by_id[e["id"]], e) for e in e1_extractions]
    e1_full_preds = [decide_p5_full_from_extraction(e1_by_id[e["id"]], e) for e in e1_extractions]
    e1_std_preds = [p for _, p in e1_std_results]

    # Lock ALL first-round requests BEFORE running deterministic post-reply resolution
    requests_locked: list[dict[str, Any]] = []
    for split_name, plist in [
        ("dev_controlled", dev_ctrl_preds),
        ("dev_controlled", dev_full_preds),
        ("dev_e1", e1_ctrl_preds),
        ("dev_e1", e1_full_preds),
        ("dev_e1", e1_std_preds),
    ]:
        for p in plist:
            requests_locked.append({
                "split": split_name,
                "id": p["id"],
                "method": p["method"],
                "input_sha256": p["input_sha256"],
                "action": p["action"],
                "reason": p["reason"],
                "ask": p["ask"],
                "suggested_ask": p.get("suggested_ask", []),
                "error": p.get("error", ""),
            })
    _write_jsonl(run_dir / "requests.jsonl", requests_locked)

    # Deterministic all-legal-reply resolution (`0` LLM calls) AFTER `requests.jsonl` is locked!
    post_log: list[dict[str, Any]] = []
    for split_name, imap, plist in [
        ("dev_controlled", ctrl_by_id, dev_ctrl_preds),
        ("dev_controlled", ctrl_by_id, dev_full_preds),
        ("dev_e1", e1_by_id, e1_ctrl_preds),
        ("dev_e1", e1_by_id, e1_full_preds),
        ("dev_e1", e1_by_id, e1_std_preds),
    ]:
        for p in plist:
            post = resolve_all_legal_replies_from_frozen(imap[p["id"]], p)
            p["post"] = post
            if post:
                post_log.append({
                    "split": split_name,
                    "id": p["id"],
                    "method": p["method"],
                    "ask": p["ask"],
                    "post": post,
                })
    _write_jsonl(run_dir / "post_replies.jsonl", post_log)

    # Save finalized per-method prediction JSONLs
    _write_jsonl(raw_dir / "dev_pred_same_llm_multibranch_plus_greedy.jsonl", dev_ctrl_preds)
    _write_jsonl(raw_dir / "dev_pred_full.jsonl", dev_full_preds)
    _write_jsonl(raw_dir / "dev_e1_pred_same_llm_multibranch_plus_greedy.jsonl", e1_ctrl_preds)
    _write_jsonl(raw_dir / "dev_e1_pred_full.jsonl", e1_full_preds)
    _write_jsonl(raw_dir / "dev_e1_pred_standard_rag.jsonl", e1_std_preds)

    return {
        "dev_controlled_items": len(dev_inputs),
        "dev_e1_items": len(e1_inputs),
        "requests_locked": len(requests_locked),
        "post_reply_records": len(post_log),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="InspectRAG P5 runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--repo", type=Path, default=REPO_ROOT)
    p_pre.add_argument("--config", type=Path, default=None)
    p_pre.add_argument("--out", type=Path, required=True)

    p_bdev = sub.add_parser("build-dev")
    p_bdev.add_argument("--repo", type=Path, default=REPO_ROOT)
    p_bdev.add_argument("--run", type=Path, required=True)

    p_rdev = sub.add_parser("run-dev")
    p_rdev.add_argument("--repo", type=Path, default=REPO_ROOT)
    p_rdev.add_argument("--run", type=Path, required=True)
    p_rdev.add_argument("--max-tokens", type=int, default=4096)
    p_rdev.add_argument("--temperature", type=float, default=0.0)
    p_rdev.add_argument("--concurrency", type=int, default=8)
    p_rdev.add_argument("--e1-chars-per-page", type=int, default=8000)

    p_scr = sub.add_parser("screen")
    p_scr.add_argument("--repo", type=Path, default=REPO_ROOT)
    p_scr.add_argument("--config", type=Path, default=None)
    p_scr.add_argument("--run", type=Path, required=True)

    p_frz = sub.add_parser("freeze")
    p_frz.add_argument("--run", type=Path, required=True)
    p_frz.add_argument("--reviews", type=Path, required=True)

    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--run", type=Path, required=True)

    p_rep = sub.add_parser("replay")
    p_rep.add_argument("--run", type=Path, required=True)
    p_rep.add_argument("--offline", action="store_true")

    sub.add_parser("test")

    args = parser.parse_args()

    if args.cmd == "preflight":
        out = run_preflight(args.repo, args.out, args.config)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "build-dev":
        out = build_dev_fixture(args.repo, args.run)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "run-dev":
        out = asyncio.run(_run_dev_async(args.repo, args.run, args.max_tokens, args.temperature, args.concurrency, args.e1_chars_per_page))
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "screen":
        # Lock Stage-1 Design Freeze BEFORE opening any candidate page!
        if not (args.run / "freeze.json").is_file():
            write_design_freeze(args.repo, args.run, args.config)
        out = screen_candidates(args.repo, args.run)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "freeze":
        out = validate_reviews_for_formal_freeze(args.run, args.reviews)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "predict":
        # Formal new-source prediction requires completed Stage-2 dual review freeze!
        f_doc = json.loads((args.run / "freeze.json").read_text(encoding="utf-8"))
        if not f_doc.get("independent_dual_review_completed"):
            raise SystemExit(
                "BLOCKED: Formal new-source `predict` cannot run until two independent human reviewers "
                "complete and adjudicate `review_queue.csv` and `freeze --reviews` passes."
            )
    elif args.cmd == "replay":
        out = run_offline_replay(args.run)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "test":
        ok = run_all_destructive_tests()
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
