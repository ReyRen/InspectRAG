"""Clean async LLM / Embedding / Reranker client wrapper for InspectRAG v3.

Never hardcodes or logs API keys. Loads endpoints from configs/experiment_config.local.yaml
or environment variables, preferring healthy Server 66 Qwen3.8-27B endpoints.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import yaml

from src.common.llm_clients import extract_json_from_text, strip_think_tags


def load_v3_endpoints(repo_root: Path) -> Dict[str, Any]:
    local_cfg = repo_root / "configs" / "experiment_config.local.yaml"
    cfg: Dict[str, Any] = {}
    if local_cfg.is_file():
        cfg = yaml.safe_load(local_cfg.read_text(encoding="utf-8")) or {}
    eps = cfg.get("endpoints") or {}
    b_cfg = dict(eps.get("backbone_llm") or {})
    # Prefer live Server 66 dual-instance Qwen3.8-27B if local yaml still points to stopped 67
    urls = list(b_cfg.get("base_urls") or [])
    if not urls or any("172.18.127.67" in u for u in urls):
        urls = [
            os.environ.get("BACKBONE_BASE_URL_1", "http://172.18.127.66:19502/v1"),
            os.environ.get("BACKBONE_BASE_URL_2", "http://172.18.127.66:19503/v1"),
        ]
    b_cfg["base_urls"] = [u.rstrip("/") for u in urls]
    b_cfg["model"] = os.environ.get("BACKBONE_MODEL", b_cfg.get("model", "Qwen3.8-27B"))
    b_cfg["api_key"] = os.environ.get("BACKBONE_API_KEY", b_cfg.get("api_key", ""))

    e_cfg = dict(eps.get("embedding") or {})
    e_cfg["base_url"] = os.environ.get(
        "EMBEDDING_BASE_URL", e_cfg.get("base_url", "http://172.18.36.230:18084/v1")
    ).rstrip("/")
    e_cfg["model"] = os.environ.get("EMBEDDING_MODEL", e_cfg.get("model", "bge-m3:latest"))

    r_cfg = dict(eps.get("reranker") or {})
    r_cfg["base_url"] = os.environ.get(
        "RERANKER_BASE_URL", r_cfg.get("base_url", "http://172.18.36.230:18083/v1")
    ).rstrip("/")
    r_cfg["model"] = os.environ.get("RERANKER_MODEL", r_cfg.get("model", "bge-reranker-v2-m3"))

    return {"backbone": b_cfg, "embedding": e_cfg, "reranker": r_cfg}


class V3ModelClient:
    """Async client with exact per-call token/latency/retry accounting and zero credential leakage."""

    def __init__(self, repo_root: Path, max_concurrency: int = 16, timeout_s: float = 90.0):
        ep = load_v3_endpoints(repo_root)
        self.backbone_urls: List[str] = ep["backbone"]["base_urls"]
        self.backbone_model: str = ep["backbone"]["model"]
        self._backbone_key: str = ep["backbone"]["api_key"]
        self.embed_url: str = ep["embedding"]["base_url"]
        self.embed_model: str = ep["embedding"]["model"]
        self.rerank_url: str = ep["reranker"]["base_url"]
        self.rerank_model: str = ep["reranker"]["model"]
        self._sem = asyncio.Semaphore(max_concurrency)
        self._rr_idx = 0
        self.timeout_s = timeout_s
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "V3ModelClient":
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout_s, connect=10.0))
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _next_url(self) -> str:
        u = self.backbone_urls[self._rr_idx % len(self.backbone_urls)]
        self._rr_idx += 1
        return u

    async def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """Single LLM call with wall-clock timing, retries, and exact token accounting."""
        assert self._client is not None, "Use V3ModelClient as async context manager"
        headers = {"Content-Type": "application/json"}
        if self._backbone_key:
            headers["Authorization"] = f"Bearer {self._backbone_key}"

        payload = {
            "model": self.backbone_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t_submit = time.perf_counter()
        retries = 0
        last_err = ""
        async with self._sem:
            t_start = time.perf_counter()
            queue_wait_ms = (t_start - t_submit) * 1000.0
            for attempt in range(max_retries + 1):
                url = f"{self._next_url()}/chat/completions"
                t_call = time.perf_counter()
                try:
                    resp = await self._client.post(url, headers=headers, json=payload)
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    data = resp.json()
                    choice = data["choices"][0]
                    msg = choice["message"]
                    finish_reason = str(choice.get("finish_reason") or "")
                    raw_content = msg.get("content") or ""
                    cleaned = strip_think_tags(raw_content)
                    usage = data.get("usage") or {}
                    now = time.perf_counter()
                    return {
                        "status": "ok",
                        "content": cleaned,
                        "raw_content": raw_content,
                        "finish_reason": finish_reason,
                        "truncated": finish_reason == "length",
                        "calls": 1,
                        "input_tokens": int(usage.get("prompt_tokens") or 0),
                        "output_tokens": int(usage.get("completion_tokens") or 0),
                        "retries": retries,
                        "queue_wait_ms": queue_wait_ms,
                        "service_ms": (now - t_call) * 1000.0,
                        "elapsed_ms": (now - t_submit) * 1000.0,
                        "error": "",
                    }
                except httpx.TimeoutException as e:
                    last_err = f"timeout: {e}"
                    retries += 1
                except Exception as e:
                    last_err = str(e)
                    retries += 1
                if attempt < max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))

        now = time.perf_counter()
        return {
            "status": "timeout" if "timeout" in last_err.lower() else "error",
            "content": "",
            "raw_content": "",
            "finish_reason": "error",
            "truncated": False,
            "calls": 1,
            "input_tokens": 0,
            "output_tokens": 0,
            "retries": retries,
            "queue_wait_ms": queue_wait_ms,
            "service_ms": (now - t_start) * 1000.0,
            "elapsed_ms": (now - t_submit) * 1000.0,
            "error": last_err[:300],
        }

    async def embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        assert self._client is not None
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        vecs: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:6000] if t else " " for t in texts[i : i + batch_size]]
            resp = await self._client.post(
                f"{self.embed_url}/embeddings",
                json={"model": self.embed_model, "input": batch},
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            data.sort(key=lambda x: x["index"])
            vecs.extend([d["embedding"] for d in data])
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    async def rerank(self, query: str, documents: List[str], top_n: Optional[int] = None) -> List[Tuple[int, float]]:
        """Call local BGE-Reranker-v2-M3 on Server 230, returning [(doc_idx, score), ...] sorted desc."""
        assert self._client is not None
        if not documents:
            return []
        body: Dict[str, Any] = {
            "model": self.rerank_model,
            "query": query[:2000],
            "documents": [d[:3000] for d in documents],
        }
        if top_n is not None:
            body["top_n"] = min(top_n, len(documents))
        resp = await self._client.post(f"{self.rerank_url}/rerank", json=body)
        resp.raise_for_status()
        res = resp.json().get("results") or []
        out = [(int(r["index"]), float(r["relevance_score"])) for r in res]
        out.sort(key=lambda x: -x[1])
        return out
