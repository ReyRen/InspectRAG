"""Content-hash cache, per-request cost ledger (templates/costs.csv), and error/index accounting."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

COST_HEADER = [
    "experiment",
    "track",
    "run_id",
    "budget_id",
    "model",
    "hardware",
    "method",
    "sample_id",
    "state",
    "repeat",
    "status",
    "calls",
    "input_tokens",
    "output_tokens",
    "reranked",
    "sql_calls",
    "retries",
    "elapsed_ms",
]

RUN_ERROR_HEADER = [
    "run_id",
    "experiment",
    "method",
    "masked_id",
    "stage",
    "status",
    "reason",
    "trace_file",
    "include_in_denominator",
]

INDEX_COST_HEADER = [
    "run_id",
    "method",
    "source_snapshot",
    "hardware",
    "extract_s",
    "build_s",
    "cpu_hours",
    "gpu_hours",
    "index_bytes",
    "peak_vram_mb",
    "offline_input_tokens",
    "offline_output_tokens",
    "notes",
]


def canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def evidence_fingerprint(evidence: Any) -> str:
    """Order-invariant SHA-256 over the exact visible evidence passed to a predictor.

    Deleting, altering, or adding any evidence item changes this digest, preventing stale reuse.
    """
    if isinstance(evidence, list):
        norm = sorted(canonical_sha256(e) for e in evidence)
        return canonical_sha256(norm)
    return canonical_sha256(evidence)


class ContentHashCache:
    """Thread-safe SQLite cache strictly keyed by (method, model, prompt_ver, query_sha, evidence_sha, extra)."""

    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS v3_cache (k TEXT PRIMARY KEY, v TEXT, ts REAL)"
            )
            self.conn.commit()

    @staticmethod
    def make_key(
        method: str,
        model: str,
        prompt_version: str,
        query: str,
        evidence: Any,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        payload = {
            "method": method,
            "model": model,
            "prompt_version": prompt_version,
            "query_sha256": hashlib.sha256((query or "").encode("utf-8")).hexdigest(),
            "evidence_sha256": evidence_fingerprint(evidence),
            "extra": extra or {},
        }
        return canonical_sha256(payload)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            cur = self.conn.execute("SELECT v FROM v3_cache WHERE k = ?", (key,))
            row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: Dict[str, Any]) -> None:
        raw = json.dumps(value, ensure_ascii=False)
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO v3_cache (k, v, ts) VALUES (?, ?, ?)",
                (key, raw, time.time()),
            )
            self.conn.commit()

    def close(self) -> None:
        with self.lock:
            self.conn.close()


class CostLedger:
    """Collects per-question cost rows matching nextplan/templates/costs.csv exactly."""

    def __init__(
        self,
        experiment: str,
        track: str,
        run_id: str,
        budget_id: str,
        model: str,
        hardware: str,
    ):
        self.meta = {
            "experiment": experiment,
            "track": track,
            "run_id": run_id,
            "budget_id": budget_id,
            "model": model,
            "hardware": hardware,
        }
        self.rows: List[Dict[str, Any]] = []
        self.errors: List[Dict[str, Any]] = []

    def add_row(
        self,
        method: str,
        sample_id: str,
        state: str,
        repeat: int,
        status: str,
        calls: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        reranked: int = 0,
        sql_calls: int = 0,
        retries: int = 0,
        elapsed_ms: float = 0.0,
        error_reason: str = "",
        trace_file: str = "",
        stage: str = "infer",
    ) -> None:
        assert state in ("cold", "warm"), f"Invalid state: {state}"
        assert status in ("ok", "abstain", "error", "timeout", "parse_error", "budget_exhausted")
        row = dict(
            self.meta,
            method=str(method).strip(),
            sample_id=str(sample_id).strip(),
            state=state,
            repeat=str(int(repeat)),
            status=status,
            calls=str(max(0, int(calls))),
            input_tokens=str(max(0, int(input_tokens))),
            output_tokens=str(max(0, int(output_tokens))),
            reranked=str(max(0, int(reranked))),
            sql_calls=str(max(0, int(sql_calls))),
            retries=str(max(0, int(retries))),
            elapsed_ms=f"{max(0.0, float(elapsed_ms)):.3f}",
        )
        self.rows.append(row)
        if status not in ("ok", "abstain"):
            self.errors.append(
                {
                    "run_id": self.meta["run_id"],
                    "experiment": self.meta["experiment"],
                    "method": str(method).strip(),
                    "masked_id": str(sample_id).strip(),
                    "stage": stage,
                    "status": status,
                    "reason": error_reason or status,
                    "trace_file": trace_file,
                    "include_in_denominator": "1",
                }
            )

    def write_csv(self, costs_path: Path, errors_path: Optional[Path] = None) -> None:
        costs_path.parent.mkdir(parents=True, exist_ok=True)
        with costs_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COST_HEADER)
            w.writeheader()
            w.writerows(self.rows)
        if errors_path is not None:
            errors_path.parent.mkdir(parents=True, exist_ok=True)
            with errors_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=RUN_ERROR_HEADER)
                w.writeheader()
                w.writerows(self.errors)


def write_index_costs(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COST_HEADER)
        w.writeheader()
        for r in rows:
            w.writerow(r)
