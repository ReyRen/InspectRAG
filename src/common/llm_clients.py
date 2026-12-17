"""Unified deterministic client layer for:
- Backbone LLM: Qwen3.8-27B (dual-instance load-balanced on 172.18.127.66:19502 & :19503)
- VLM: Qwen3-VL-30B-A3B-Instruct (on 172.18.127.67:19600)
- Embedding: BAAI/bge-m3 (on 172.18.36.230:18084)
- Reranker: BAAI/bge-reranker-v2-m3 (on 172.18.36.230:18083)
- Judge LLM: deepseek-v4.1-flash-1214 (Aliyun MaaS OpenAI-compatible endpoint)
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np


PIPELINE_CACHE_VERSION = "v2.1_audited_symmetric"


def strip_think_tags(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1].strip()
    return cleaned


def extract_json_from_text(text: str) -> Any:
    """Robustly parse JSON object or array from LLM output (tolerating // line comments)."""
    cleaned = strip_think_tags(text)
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    cand = fenced.group(1).strip() if fenced else cleaned
    cand_nocomment = re.sub(r"//.*?$", "", cand, flags=re.MULTILINE)
    for target in (cand, cand_nocomment):
        try:
            return json.loads(target)
        except Exception:
            pass
        for open_ch, close_ch in [("{", "}"), ("[", "]")]:
            s = target.find(open_ch)
            e = target.rfind(close_ch)
            if s != -1 and e != -1 and e > s:
                try:
                    return json.loads(target[s : e + 1])
                except Exception:
                    continue
    raise ValueError(f"Could not parse JSON from response: {cleaned[:300]}")


class DiskCache:
    """Thread-safe SQLite key-value cache for deterministic, resumable experiments."""

    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS kv_cache (k TEXT PRIMARY KEY, v TEXT, ts REAL)"
            )
            self.conn.commit()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            cur = self.conn.execute("SELECT v FROM kv_cache WHERE k = ?", (key,))
            row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, val: Dict[str, Any]) -> None:
        raw = json.dumps(val, ensure_ascii=False)
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO kv_cache (k, v, ts) VALUES (?, ?, ?)",
                (key, raw, time.time()),
            )
            self.conn.commit()


class UnifiedModelHub:
    """Central async hub managing LLM, Judge, Embedding, and Reranker calls with token accounting."""

    def __init__(self, cfg: Dict[str, Any], cache_dir: Path):
        self.cfg = cfg
        self.llm_cache = DiskCache(cache_dir / "llm_responses.sqlite")
        self.emb_cache = DiskCache(cache_dir / "embeddings.sqlite")

        b_cfg = cfg["endpoints"]["backbone_llm"]
        self.backbone_urls = [u.rstrip("/") for u in b_cfg["base_urls"]]
        self._inflight: Dict[str, int] = {u: 0 for u in self.backbone_urls}
        self._cooldown_until: Dict[str, float] = {u: 0.0 for u in self.backbone_urls}
        self.backbone_key = b_cfg["api_key"]
        self.backbone_model = b_cfg["model"]
        self.backbone_sem = asyncio.Semaphore(int(b_cfg.get("max_concurrency", 44)))

        # Unified Single-Backbone Offline Indexing Pool: 100% Qwen3.8-27B (zero 4B small-model mixing, zero Judge-model leakage)
        self.fast_index_sem = asyncio.Semaphore(56)

        j_cfg = cfg["endpoints"]["judge_llm"]
        self.judge_url = j_cfg["base_url"].rstrip("/")
        self.judge_key = j_cfg["api_key"]
        self.judge_model = j_cfg["model"]
        self.judge_sem = asyncio.Semaphore(int(j_cfg.get("max_concurrency", 28)))

        e_cfg = cfg["endpoints"]["embedding"]
        self.emb_url = e_cfg["base_url"].rstrip("/")
        self.emb_model = e_cfg["model"]
        self.emb_dim = int(e_cfg.get("dimension", 1024))
        self.emb_batch = int(e_cfg.get("batch_size", 32))
        self.emb_sem = asyncio.Semaphore(24)

        r_cfg = cfg["endpoints"]["reranker"]
        self.rerank_url = r_cfg["base_url"].rstrip("/")
        self.rerank_model = r_cfg["model"]
        self.rerank_sem = asyncio.Semaphore(24)

        self._http: Optional[httpx.AsyncClient] = None

    async def client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(360.0, connect=10.0),
                limits=httpx.Limits(max_connections=200, max_keepalive_connections=80),
            )
        return self._http

    async def close(self) -> None:
        if self._http and not self._http.is_closed:
            await self._http.aclose()

    async def chat_backbone(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 2048,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Call Qwen3.8-27B on 172.18.127.66 (:19502/:19503). Returns content, reasoning, prompt_tokens, completion_tokens."""
        key_raw = json.dumps(
            {
                "ver": PIPELINE_CACHE_VERSION,
                "m": self.backbone_model,
                "msgs": messages,
                "mt": max_tokens,
                "t": temperature,
                "seed": 42,
                "think": enable_thinking,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        ckey = "bb_" + hashlib.sha256(key_raw.encode("utf-8")).hexdigest()
        if use_cache:
            cached = self.llm_cache.get(ckey)
            if cached is not None:
                return cached

        payload: Dict[str, Any] = {
            "model": self.backbone_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        headers = {"Authorization": f"Bearer {self.backbone_key}"}
        cli = await self.client()

        async with self.backbone_sem:
            last_err = None
            for attempt in range(8):
                now = time.time()
                healthy_urls = [u for u in self.backbone_urls if self._cooldown_until[u] <= now]
                if not healthy_urls:
                    healthy_urls = list(self.backbone_urls)
                base_url = min(healthy_urls, key=lambda u: self._inflight[u])
                self._inflight[base_url] += 1
                try:
                    t0 = time.perf_counter()
                    r = await cli.post(f"{base_url}/chat/completions", json=payload, headers=headers)
                    r.raise_for_status()
                    data = r.json()
                    choice0 = data["choices"][0]
                    msg = choice0["message"]
                    finish_reason = str(choice0.get("finish_reason") or "stop")
                    raw_content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    content = strip_think_tags(raw_content)
                    if not content and reasoning:
                        if enable_thinking and attempt == 0:
                            payload["chat_template_kwargs"] = {"enable_thinking": False}
                            continue
                        content = strip_think_tags(reasoning)[-max_tokens:]
                    usage = data.get("usage") or {}
                    out = {
                        "content": content,
                        "reasoning": reasoning,
                        "finish_reason": finish_reason,
                        "max_tokens": max_tokens,
                        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                        "completion_tokens": int(usage.get("completion_tokens", 0)),
                        "latency_s": round(time.perf_counter() - t0, 3),
                    }
                    if use_cache and content:
                        self.llm_cache.set(ckey, out)
                    return out
                except httpx.ConnectError as exc:
                    last_err = exc
                    self._cooldown_until[base_url] = time.time() + 15.0
                    continue
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    await asyncio.sleep(1.5 * (attempt + 1))
                finally:
                    self._inflight[base_url] = max(0, self._inflight[base_url] - 1)
            raise RuntimeError(f"Backbone LLM failed after retries: {last_err}")

    async def chat_fast_index(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 900,
    ) -> Dict[str, Any]:
        """Offline hypergraph/KG indexing call strictly unified onto the same Qwen3.8-27B backbone with least-inflight routing."""
        key_raw = json.dumps(
            {
                "ver": PIPELINE_CACHE_VERSION,
                "m": self.backbone_model,
                "fast_idx_27b": True,
                "msgs": messages,
                "mt": max_tokens,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        ckey = "fi27b_" + hashlib.sha256(key_raw.encode("utf-8")).hexdigest()
        cached = self.llm_cache.get(ckey)
        if cached is not None:
            return cached

        cli = await self.client()
        headers = {"Authorization": f"Bearer {self.backbone_key}"}
        payload: Dict[str, Any] = {
            "model": self.backbone_model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        async with self.fast_index_sem:
            last_err = None
            for attempt in range(6):
                now = time.time()
                healthy_urls = [u for u in self.backbone_urls if self._cooldown_until[u] <= now] or list(self.backbone_urls)
                b_url = min(healthy_urls, key=lambda u: self._inflight[u])
                self._inflight[b_url] += 1
                try:
                    r = await cli.post(f"{b_url}/chat/completions", json=payload, headers=headers)
                    r.raise_for_status()
                    data = r.json()
                    msg = data["choices"][0]["message"]
                    content = strip_think_tags(msg.get("content") or "")
                    out = {"content": content}
                    if content:
                        self.llm_cache.set(ckey, out)
                    return out
                except httpx.ConnectError as exc:
                    last_err = exc
                    self._cooldown_until[b_url] = time.time() + 15.0
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(1.0 * (attempt + 1))
                finally:
                    self._inflight[b_url] = max(0, self._inflight[b_url] - 1)
            raise RuntimeError(f"Unified 27B index LLM failed: {last_err}")

    async def chat_judge(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 3072,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Call Judge model (deepseek-v4.1-flash-1214 on Aliyun MaaS)."""
        key_raw = json.dumps(
            {
                "ver": PIPELINE_CACHE_VERSION,
                "m": self.judge_model,
                "msgs": messages,
                "mt": max_tokens,
                "t": temperature,
                "th": enable_thinking,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        ckey = "jg_" + hashlib.sha256(key_raw.encode("utf-8")).hexdigest()
        if use_cache:
            cached = self.llm_cache.get(ckey)
            if cached is not None:
                return cached

        payload: Dict[str, Any] = {
            "model": self.judge_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "enable_thinking": enable_thinking,
        }
        headers = {"Authorization": f"Bearer {self.judge_key}"}
        cli = await self.client()

        async with self.judge_sem:
            last_err = None
            for attempt in range(4):
                try:
                    t0 = time.perf_counter()
                    r = await cli.post(f"{self.judge_url}/chat/completions", json=payload, headers=headers)
                    r.raise_for_status()
                    data = r.json()
                    choice0 = data["choices"][0]
                    msg = choice0["message"]
                    finish_reason = str(choice0.get("finish_reason") or "stop")
                    content = strip_think_tags(msg.get("content") or "")
                    usage = data.get("usage") or {}
                    out = {
                        "content": content,
                        "finish_reason": finish_reason,
                        "max_tokens": max_tokens,
                        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                        "completion_tokens": int(usage.get("completion_tokens", 0)),
                        "latency_s": round(time.perf_counter() - t0, 3),
                    }
                    if use_cache and content:
                        self.llm_cache.set(ckey, out)
                    return out
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(2.0 * (attempt + 1))
            raise RuntimeError(f"Judge LLM failed after retries: {last_err}")

    async def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Compute L2-normalized 1024-d BGE-M3 embeddings with disk caching."""
        if not texts:
            return np.zeros((0, self.emb_dim), dtype=np.float32)

        safe_texts = [t[:6000] if t and t.strip() else " " for t in texts]
        results: List[Optional[List[float]]] = [None] * len(safe_texts)
        missing_indices: List[int] = []

        for idx, st in enumerate(safe_texts):
            ckey = "emb_" + hashlib.sha256(st.encode("utf-8")).hexdigest()
            cached = self.emb_cache.get(ckey)
            if cached is not None:
                results[idx] = cached["vec"]
            else:
                missing_indices.append(idx)

        cli = await self.client()
        for b_start in range(0, len(missing_indices), self.emb_batch):
            batch_idxs = missing_indices[b_start : b_start + self.emb_batch]
            batch_inputs = [safe_texts[i] for i in batch_idxs]
            payload = {
                "model": self.emb_model,
                "input": batch_inputs,
                "encoding_format": "float",
            }
            async with self.emb_sem:
                for attempt in range(4):
                    try:
                        r = await cli.post(f"{self.emb_url}/embeddings", json=payload)
                        r.raise_for_status()
                        items = sorted(r.json()["data"], key=lambda x: x["index"])
                        for i_pos, item in zip(batch_idxs, items):
                            vec = item["embedding"]
                            results[i_pos] = vec
                            ckey = "emb_" + hashlib.sha256(safe_texts[i_pos].encode("utf-8")).hexdigest()
                            self.emb_cache.set(ckey, {"vec": vec})
                        break
                    except Exception as exc:
                        if attempt == 3:
                            raise RuntimeError(f"Embedding failed: {exc}") from exc
                        await asyncio.sleep(1.5 * (attempt + 1))

        arr = np.array(results, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return arr / norms

    async def rerank(self, query: str, documents: List[str], top_n: Optional[int] = None) -> List[Tuple[int, float]]:
        """Rerank candidate passages via BGE-Reranker-v2-m3 (:18083/v1/rerank). Returns [(orig_idx, score)]."""
        if not documents:
            return []
        safe_q = (query or " ")[:1500]
        safe_docs = [(d or " ")[:4500] for d in documents]
        k = min(top_n or len(safe_docs), len(safe_docs))

        payload = {
            "model": self.rerank_model,
            "query": safe_q,
            "documents": safe_docs,
            "top_n": k,
        }
        cli = await self.client()
        async with self.rerank_sem:
            for attempt in range(3):
                try:
                    r = await cli.post(f"{self.rerank_url}/rerank", json=payload)
                    r.raise_for_status()
                    res_items = r.json().get("results", [])
                    ranked = [
                        (int(it["index"]), float(it.get("relevance_score", it.get("score", 0.0))))
                        for it in res_items
                    ]
                    ranked.sort(key=lambda x: x[1], reverse=True)
                    return ranked[:k]
                except Exception as exc:
                    if attempt == 2:
                        # Fallback order if single transient failure
                        return [(i, 0.0) for i in range(k)]
                    await asyncio.sleep(1.0 * (attempt + 1))
        return [(i, 0.0) for i in range(k)]
