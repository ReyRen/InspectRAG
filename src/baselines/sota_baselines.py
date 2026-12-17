"""9 Reproducible Baselines (Foundational Anchors + 2025 Top-Venue SOTA Methods):

1. Direct-LLM            (Zero-Retrieval Reasoning Lower Bound)
2. Hybrid-RRF+Rerank     (Industrial Single-Turn Anchor: BM25 + BGE-M3 + BGE-Reranker-v2-m3)
3. DOS-RAG               (EMNLP 2025: Document's Original Structure + Contiguous Expansion Long-Context RAG)
4. StructRAG             (ICLR 2025: Inference-Time Hybrid Table/Tree/Graph Information Structurization)
5. HopRAG                (ACL 2025: Pseudo-Query Logic-Aware Passage Graph + Retrieve-Reason-Prune)
6. HippoRAG-2            (ICML 2025: Open-IE Phrase-Passage Graph + Recognition Filtering + Personalized PageRank)
7. HyperGraphRAG         (NeurIPS 2025: n-ary Relational Hypergraph + Dual Entity/Hyperedge Retrieval)
8. Search-o1             (EMNLP 2025: Agentic Search Loop + Reason-in-Documents Distillation)
9. LevelRAG              (2025 SOTA: High-Level Multi-Hop Planner + Low-Level Sparse/Dense Rewriters)

All methods run over the identical `UnifiedChunkStore` and frozen `Qwen3.8-27B` backbone.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np

from src.common.llm_clients import PIPELINE_CACHE_VERSION, UnifiedModelHub, extract_json_from_text
from src.indexing.bi_bridge_index import UnifiedChunkStore, tokenize_technical
from src.method.bi_bridge_rag import (
    RAGPredictionTrace,
    RetrievedChunkRecord,
    build_final_synthesis_prompt,
    format_evidence_context,
    format_evidence_context_with_count,
    parse_structured_footer,
)


def _make_records(store: UnifiedChunkStore, idxs_scores: List[Tuple[int, float]], hop: int = 1) -> List[RetrievedChunkRecord]:
    recs: List[RetrievedChunkRecord] = []
    for idx, sc in idxs_scores[:10]:
        ch = store.chunks[idx]
        recs.append(
            RetrievedChunkRecord(
                chunk_id=ch.chunk_id,
                doc_id=ch.doc_id,
                filename=ch.filename,
                page=ch.page,
                pages_spanned=ch.pages_spanned,
                space=ch.space,
                hop=hop,
                score=round(float(sc), 4),
                model_scope=ch.model_scope,
            )
        )
    return recs


# ============================================================================
# Shared Offline Graph Annotation Extractor (for HopRAG, HippoRAG-2, HyperGraphRAG)
# ============================================================================

async def build_shared_chunk_graph_annotations(
    store: UnifiedChunkStore,
    hub: UnifiedModelHub,
    cache_path: Path,
) -> List[Dict[str, Any]]:
    """Multi-chunk batched extraction (4 chunks/call) of Open-IE triples, n-ary hyperedges, and logical pseudo-queries."""
    if cache_path.exists():
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list) and len(loaded) == len(store.chunks):
            return loaded
        print(f"[GraphAnnot-{store.lang}] Chunk count changed ({len(loaded)} -> {len(store.chunks)}), rebuilding annotations...")

    n_total = len(store.chunks)
    print(f"[GraphAnnot-{store.lang}] Extracting triples, hyperedges & pseudo-queries for {n_total} chunks (4x packed)...")

    def _fallback_one(idx: int) -> Dict[str, Any]:
        ch = store.chunks[idx]
        ents = tokenize_technical(ch.breadcrumb + " " + ch.text[:300])[:8]
        return {
            "chunk_idx": idx,
            "entities": ents,
            "triples": [[ents[0], "related_to", ents[1]]] if len(ents) >= 2 else [],
            "hyperedges": [{"desc": f"{ch.filename} {ch.breadcrumb}: {ch.text[:180]}", "nodes": ents[:5]}],
            "pseudo_queries": [f"{ch.filename} {ch.breadcrumb}"],
        }

    async def _annot_pack(idxs: List[int]) -> List[Dict[str, Any]]:
        pack_blocks = []
        for local_k, ci in enumerate(idxs):
            pack_blocks.append(f"--- ITEM {local_k} ---\n{store.chunks[ci].text[:950]}")
        joined = "\n\n".join(pack_blocks)

        if store.lang == "zh":
            prompt = (
                f"从以下 {len(idxs)} 个编号片段中分别提取图索引信息，严格输出长度为 {len(idxs)} 的 JSON 数组（不要解释）：\n"
                '[{"item": 0, "entities": ["实体/型号/参数1", "实体2"], '
                '"triples": [["头实体", "关系", "尾实体"]], '
                '"hyperedges": [{"desc": "多元高阶关系(含条件/参数/阈值/机理)", "nodes": ["节点1", "节点2", "节点3"]}], '
                '"pseudo_queries": ["逻辑衔接后续问题1"]}]\n\n'
                f"{joined}"
            )
        else:
            prompt = (
                f"For each of the {len(idxs)} numbered items below, extract graph indexing metadata as a strict JSON array of {len(idxs)} objects:\n"
                '[{"item": 0, "entities": ["entity/model/param1", "entity2"], '
                '"triples": [["subject", "relation", "object"]], '
                '"hyperedges": [{"desc": "n-ary technical relation (condition, parameter, limit, mechanism)", "nodes": ["node1", "node2", "node3"]}], '
                '"pseudo_queries": ["follow-up logical question bridged by this passage"]}]\n\n'
                f"{joined}"
            )

        parsed_list: List[Any] = []
        try:
            res = await hub.chat_fast_index([{"role": "user", "content": prompt}], max_tokens=1200)
            raw_obj = extract_json_from_text(res["content"])
            if isinstance(raw_obj, list):
                parsed_list = raw_obj
            elif isinstance(raw_obj, dict) and isinstance(raw_obj.get("items"), list):
                parsed_list = raw_obj["items"]
        except Exception:
            parsed_list = []

        out_pack: List[Dict[str, Any]] = []
        for local_k, ci in enumerate(idxs):
            obj = parsed_list[local_k] if local_k < len(parsed_list) and isinstance(parsed_list[local_k], dict) else {}
            ch = store.chunks[ci]
            ents = [str(x).strip() for x in (obj.get("entities") or []) if str(x).strip()][:10]
            triples = [
                [str(t[0]).strip(), str(t[1]).strip(), str(t[2]).strip()]
                for t in (obj.get("triples") or [])
                if isinstance(t, (list, tuple)) and len(t) >= 3
            ][:6]
            hedges = []
            for h in (obj.get("hyperedges") or [])[:4]:
                if isinstance(h, dict) and h.get("desc"):
                    nodes = [str(n).strip() for n in (h.get("nodes") or []) if str(n).strip()]
                    hedges.append({"desc": str(h["desc"]).strip(), "nodes": nodes[:8]})
            pqs = [str(q).strip() for q in (obj.get("pseudo_queries") or []) if str(q).strip()][:3]

            if not ents:
                fb = _fallback_one(ci)
                ents, triples, hedges, pqs = fb["entities"], triples or fb["triples"], hedges or fb["hyperedges"], pqs or fb["pseudo_queries"]
            if not pqs:
                pqs = [f"{ch.filename} {ch.breadcrumb}"]
            out_pack.append(
                {
                    "chunk_idx": ci,
                    "entities": ents,
                    "triples": triples,
                    "hyperedges": hedges,
                    "pseudo_queries": pqs,
                }
            )
        return out_pack

    packs = [list(range(i, min(i + 6, n_total))) for i in range(0, n_total, 6)]
    done_chunks = 0

    async def _tracked_pack(pk: List[int]) -> List[Dict[str, Any]]:
        nonlocal done_chunks
        out_p = await _annot_pack(pk)
        done_chunks += len(out_p)
        if done_chunks % 600 < len(out_p) or done_chunks == n_total:
            print(f"[GraphAnnot-{store.lang}] Progress (Qwen3.8-27B): {done_chunks}/{n_total}")
        return out_p

    all_pack_res = await asyncio.gather(*[_tracked_pack(pk) for pk in packs])
    annotations: List[Dict[str, Any]] = [item for pk_out in all_pack_res for item in pk_out]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(annotations, ensure_ascii=False), encoding="utf-8")
    return annotations


# ============================================================================
# 1. Direct-LLM (No Retrieval)
# ============================================================================

class DirectLLMBaseline:
    method_name = "Direct-LLM"

    def __init__(self, store: UnifiedChunkStore, hub: UnifiedModelHub):
        self.store = store
        self.hub = hub

    async def answer(self, sample_id: str, query: str) -> RAGPredictionTrace:
        t0 = time.perf_counter()
        if self.store.lang == "zh":
            msgs = [
                {
                    "role": "system",
                    "content": (
                        "你是电子元器件可靠性专家。请依靠你的专业知识简洁紧凑地回答用户的元器件检测验证、参数耦合与失效机理问题（正文控制在 550~850 字以内，严禁反复试算猜测；若缺乏具体型号规范依据可填 Insufficient_Evidence）。\n"
                        "在回答末尾必须附带JSON块：\n"
                        '```json\n{"compliance_judgment": "Pass 或 Fail 或 Derating_Violation 或 Insufficient_Evidence", '
                        '"extracted_threshold": "标准阈值(若未知填 N/A)", "coupled_parameters": ["耦合参数1"]}\n```'
                    ),
                },
                {"role": "user", "content": query},
            ]
        else:
            msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are an EEE component reliability expert. Concisely answer the component verification, parameter coupling, "
                        "and failure mechanism query (350-500 words, no repetitive scratchpad guessing; use Insufficient_Evidence if model-specific spec limits are unknown). End your response with a strict JSON block:\n"
                        '```json\n{"compliance_judgment": "Pass or Fail or Derating_Violation or Insufficient_Evidence", '
                        '"extracted_threshold": "standard limit (or N/A)", "coupled_parameters": ["coupled_param_1"]}\n```'
                    ),
                },
                {"role": "user", "content": query},
            ]
        res = await self.hub.chat_backbone(msgs, max_tokens=3400, enable_thinking=False)
        ans = res["content"]
        return RAGPredictionTrace(
            sample_id=sample_id,
            method_name=self.method_name,
            lang=self.store.lang,
            final_answer=ans,
            structured_judgment=parse_structured_footer(ans),
            retrieved_chunks=[],
            num_hops=0,
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            latency_s=round(time.perf_counter() - t0, 3),
            max_completion_tokens=int(res.get("max_tokens", 3400)),
            finish_reason=str(res.get("finish_reason", "stop")),
            actual_input_chunks=0,
            code_version=PIPELINE_CACHE_VERSION,
        )


# ============================================================================
# 2. Hybrid-RRF + Cross-Encoder Rerank
# ============================================================================

class HybridRerankBaseline:
    method_name = "Hybrid-RRF-Rerank"

    def __init__(self, store: UnifiedChunkStore, hub: UnifiedModelHub, top_k: int = 10):
        self.store = store
        self.hub = hub
        self.top_k = top_k

    async def answer(self, sample_id: str, query: str) -> RAGPredictionTrace:
        t0 = time.perf_counter()
        q_vec = (await self.hub.embed_texts([query]))[0]
        cands = self.store.hybrid_search(query, q_vec, top_k=32)
        reranked = await self.hub.rerank(query, [self.store.chunks[i].text for i, _ in cands], top_n=self.top_k)
        picks = [(cands[r_pos][0], sc) for r_pos, sc in reranked][:10]

        ctx, n_in = format_evidence_context_with_count(self.store, [i for i, _ in picks], max_chunks=10)
        msgs = build_final_synthesis_prompt(self.store.lang, query, ctx)
        res = await self.hub.chat_backbone(msgs, max_tokens=3400, enable_thinking=False)
        ans = res["content"]
        return RAGPredictionTrace(
            sample_id=sample_id,
            method_name=self.method_name,
            lang=self.store.lang,
            final_answer=ans,
            structured_judgment=parse_structured_footer(ans),
            retrieved_chunks=_make_records(self.store, picks, hop=1),
            num_hops=1,
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            latency_s=round(time.perf_counter() - t0, 3),
            max_completion_tokens=int(res.get("max_tokens", 3400)),
            finish_reason=str(res.get("finish_reason", "stop")),
            actual_input_chunks=n_in,
            code_version=PIPELINE_CACHE_VERSION,
        )


# ============================================================================
# 3. DOS-RAG (EMNLP 2025: Document's Original Structure Long-Context RAG)
# ============================================================================

class DOSRAGBaseline:
    method_name = "DOS-RAG"

    def __init__(self, store: UnifiedChunkStore, hub: UnifiedModelHub, seed_k: int = 6):
        self.store = store
        self.hub = hub
        self.seed_k = seed_k

    async def answer(self, sample_id: str, query: str) -> RAGPredictionTrace:
        t0 = time.perf_counter()
        q_vec = (await self.hub.embed_texts([query]))[0]
        cands = self.store.hybrid_search(query, q_vec, top_k=28)
        reranked = await self.hub.rerank(query, [self.store.chunks[i].text for i, _ in cands], top_n=self.seed_k)
        seeds = [(cands[r_pos][0], sc) for r_pos, sc in reranked]

        # Expand contiguous neighbors within each document and restore original document passage order
        expanded_scores: Dict[int, float] = {}
        doc_rank_order: List[str] = []
        for idx, sc in seeds:
            did = self.store.chunks[idx].doc_id
            if did not in doc_rank_order:
                doc_rank_order.append(did)
            expanded_scores[idx] = max(expanded_scores.get(idx, -99.0), sc)
            doc_idxs = self.store.doc_to_indices[did]
            pos = doc_idxs.index(idx)
            for nb_off in (-1, 1):
                if 0 <= pos + nb_off < len(doc_idxs):
                    nb_i = doc_idxs[pos + nb_off]
                    expanded_scores[nb_i] = max(expanded_scores.get(nb_i, -99.0), sc - 0.05)

        # Order passages by document rank, then strictly in original document physical order (DOS principle)
        ordered_picks: List[Tuple[int, float]] = []
        for did in doc_rank_order:
            for ci in self.store.doc_to_indices[did]:
                if ci in expanded_scores:
                    ordered_picks.append((ci, expanded_scores[ci]))
        ordered_picks = ordered_picks[:10]

        ctx, n_in = format_evidence_context_with_count(self.store, [i for i, _ in ordered_picks], max_chunks=10, max_chars=28000)
        msgs = build_final_synthesis_prompt(self.store.lang, query, ctx)
        res = await self.hub.chat_backbone(msgs, max_tokens=3400, enable_thinking=False)
        ans = res["content"]
        return RAGPredictionTrace(
            sample_id=sample_id,
            method_name=self.method_name,
            lang=self.store.lang,
            final_answer=ans,
            structured_judgment=parse_structured_footer(ans),
            retrieved_chunks=_make_records(self.store, ordered_picks, hop=1),
            num_hops=1,
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            latency_s=round(time.perf_counter() - t0, 3),
            max_completion_tokens=int(res.get("max_tokens", 3400)),
            finish_reason=str(res.get("finish_reason", "stop")),
            actual_input_chunks=n_in,
            code_version=PIPELINE_CACHE_VERSION,
        )


# ============================================================================
# 4. StructRAG (ICLR 2025: Inference-Time Hybrid Information Structurization)
# ============================================================================

class StructRAGBaseline:
    method_name = "StructRAG"

    def __init__(self, store: UnifiedChunkStore, hub: UnifiedModelHub, top_k: int = 10):
        self.store = store
        self.hub = hub
        self.top_k = top_k

    async def answer(self, sample_id: str, query: str) -> RAGPredictionTrace:
        t0 = time.perf_counter()
        p_tok, c_tok = 0, 0

        # Step 1: Hybrid retrieval
        q_vec = (await self.hub.embed_texts([query]))[0]
        cands = self.store.hybrid_search(query, q_vec, top_k=32)
        reranked = await self.hub.rerank(query, [self.store.chunks[i].text for i, _ in cands], top_n=self.top_k)
        picks = [(cands[r_pos][0], sc) for r_pos, sc in reranked][:10]
        raw_ctx, n_in = format_evidence_context_with_count(self.store, [i for i, _ in picks], max_chunks=10, max_chars=20000)

        # Step 2: Inference-time Router + Hybrid Structurizer (Table + Causal Dependency Graph)
        if self.store.lang == "zh":
            struct_prompt = (
                "你是StructRAG信息结构化路由器与重构器。请针对用户问题，先选择最优混合结构类型（参数对照表 + 因果依赖树），"
                "然后将零散文档片段重构为高密度的【结构化参数约束表】与【机理关联树】（保留每个数据点的 `[doc_id, Page X]` 引用）：\n\n"
                f"问题：{query}\n\n原始片段：\n{raw_ctx}"
            )
        else:
            struct_prompt = (
                "You are the StructRAG hybrid structure router and structurizer. Select the optimal hybrid structure "
                "(Parametric Comparison Table + Causal Dependency Tree) for the query, and reorganize the scattered "
                "chunks into a clean Markdown Parametric Table and Causal Tree (preserving `[doc_id, Page X]` citations):\n\n"
                f"Query: {query}\n\nRaw Chunks:\n{raw_ctx}"
            )
        s_res = await self.hub.chat_backbone([{"role": "user", "content": struct_prompt}], max_tokens=1100, enable_thinking=False)
        p_tok += s_res["prompt_tokens"]
        c_tok += s_res["completion_tokens"]

        combined_ctx = f"[StructRAG Reorganized Hybrid Representation]\n{s_res['content']}\n\n[Supporting Raw Passages]\n{raw_ctx[:14000]}"
        msgs = build_final_synthesis_prompt(self.store.lang, query, combined_ctx)
        res = await self.hub.chat_backbone(msgs, max_tokens=3400, enable_thinking=False)
        p_tok += res["prompt_tokens"]
        c_tok += res["completion_tokens"]
        ans = res["content"]

        return RAGPredictionTrace(
            sample_id=sample_id,
            method_name=self.method_name,
            lang=self.store.lang,
            final_answer=ans,
            structured_judgment=parse_structured_footer(ans),
            retrieved_chunks=_make_records(self.store, picks, hop=1),
            num_hops=1,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_s=round(time.perf_counter() - t0, 3),
            max_completion_tokens=int(res.get("max_tokens", 3400)),
            finish_reason=str(res.get("finish_reason", "stop")),
            actual_input_chunks=n_in,
            code_version=PIPELINE_CACHE_VERSION,
        )


# ============================================================================
# 5. HopRAG (ACL 2025: Logic-Aware Passage Graph + Retrieve-Reason-Prune)
# ============================================================================

class HopRAGBaseline:
    method_name = "HopRAG"

    def __init__(self, store: UnifiedChunkStore, hub: UnifiedModelHub):
        self.store = store
        self.hub = hub
        self.adj: Dict[int, List[Tuple[int, float]]] = defaultdict(list)

    async def build_index(self, annotations: List[Dict[str, Any]], cache_path: Path) -> None:
        if cache_path.exists():
            data = pickle.loads(cache_path.read_bytes())
            if isinstance(data, dict) and data.get("__num_chunks__") == len(self.store.chunks):
                self.adj = data["adj"]
                return

        print(f"[HopRAG-{self.store.lang}] Building pseudo-query logic passage graph ({len(self.store.chunks)} chunks)...")
        pq_texts = [" ; ".join(a["pseudo_queries"]) for a in annotations]
        pq_vecs = await self.hub.embed_texts(pq_texts)
        sim_mat = pq_vecs @ self.store.embeddings.T  # [N, N]
        np.fill_diagonal(sim_mat, -1.0)
        for i in range(len(self.store.chunks)):
            top_nb = np.argsort(-sim_mat[i])[:10]
            self.adj[i] = [(int(j), float(sim_mat[i, j])) for j in top_nb if sim_mat[i, j] > 0.48]

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(pickle.dumps({"__num_chunks__": len(self.store.chunks), "adj": dict(self.adj)}))

    async def answer(self, sample_id: str, query: str) -> RAGPredictionTrace:
        t0 = time.perf_counter()
        p_tok, c_tok = 0, 0
        q_vec = (await self.hub.embed_texts([query]))[0]

        # Hop 1: Initial passage retrieval
        cands = self.store.hybrid_search(query, q_vec, top_k=20)
        rr1 = await self.hub.rerank(query, [self.store.chunks[i].text for i, _ in cands], top_n=5)
        frontier = [(cands[pos][0], sc) for pos, sc in rr1]
        visited: Set[int] = {i for i, _ in frontier}
        records = _make_records(self.store, frontier, hop=1)

        # Hop 2: Logic-graph neighbor expansion + LLM Reason-and-Prune
        nb_pool: Dict[int, float] = {}
        for u, _ in frontier:
            for v, edge_w in self.adj.get(u, []):
                if v not in visited:
                    nb_pool[v] = max(nb_pool.get(v, 0.0), edge_w)

        actual_hops = 1
        if nb_pool:
            # Reason sub-need from Hop 1 passages
            h1_snip = "\n".join(self.store.chunks[i].text[:700] for i, _ in frontier[:3])
            reason_p = (
                f"Query: {query}\nRetrieved Hop-1 Context:\n{h1_snip}\n\n"
                "Write ONE concise follow-up search query to find missing physical mechanisms, coupled parameters, or derating limits:"
            )
            r_res = await self.hub.chat_backbone([{"role": "user", "content": reason_p}], max_tokens=128, enable_thinking=False)
            p_tok += r_res["prompt_tokens"]
            c_tok += r_res["completion_tokens"]
            sub_q = r_res["content"].strip() or query

            nb_list = [i for i, _ in sorted(nb_pool.items(), key=lambda x: x[1], reverse=True)[:24]]
            rr2 = await self.hub.rerank(sub_q, [self.store.chunks[i].text for i in nb_list], top_n=5)
            hop2_picks = [(nb_list[pos], sc) for pos, sc in rr2]
            records.extend(_make_records(self.store, hop2_picks, hop=2))
            frontier.extend(hop2_picks)
            actual_hops = 2

        ctx, n_in = format_evidence_context_with_count(self.store, [i for i, _ in frontier[:10]], max_chunks=10)
        msgs = build_final_synthesis_prompt(self.store.lang, query, ctx)
        gen = await self.hub.chat_backbone(msgs, max_tokens=3400, enable_thinking=False)
        p_tok += gen["prompt_tokens"]
        c_tok += gen["completion_tokens"]
        ans = gen["content"]

        return RAGPredictionTrace(
            sample_id=sample_id,
            method_name=self.method_name,
            lang=self.store.lang,
            final_answer=ans,
            structured_judgment=parse_structured_footer(ans),
            retrieved_chunks=records[:10],
            num_hops=actual_hops,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_s=round(time.perf_counter() - t0, 3),
            max_completion_tokens=int(gen.get("max_tokens", 3400)),
            finish_reason=str(gen.get("finish_reason", "stop")),
            actual_input_chunks=n_in,
            code_version=PIPELINE_CACHE_VERSION,
        )


# ============================================================================
# 6. HippoRAG 2 (ICML 2025: Phrase-Passage Graph + Recognition Memory + PPR)
# ============================================================================

class HippoRAG2Baseline:
    method_name = "HippoRAG-2"

    def __init__(self, store: UnifiedChunkStore, hub: UnifiedModelHub):
        self.store = store
        self.hub = hub
        self.graph = nx.Graph()
        self.phrase_list: List[str] = []
        self.phrase_vecs: Optional[np.ndarray] = None
        self.triple_records: List[Dict[str, Any]] = []
        self.triple_vecs: Optional[np.ndarray] = None

    async def build_index(self, annotations: List[Dict[str, Any]], cache_path: Path) -> None:
        if cache_path.exists():
            data = pickle.loads(cache_path.read_bytes())
            if data.get("__num_chunks__") == len(self.store.chunks):
                self.graph = data["graph"]
                self.phrase_list = data["phrase_list"]
                self.phrase_vecs = data["phrase_vecs"]
                self.triple_records = data["triple_records"]
                self.triple_vecs = data["triple_vecs"]
                return

        print(f"[HippoRAG2-{self.store.lang}] Building heterogeneous Phrase-Passage PPR graph...")
        phrase_set: Set[str] = set()
        for idx, ann in enumerate(annotations):
            p_node = f"CHUNK:{idx}"
            self.graph.add_node(p_node, kind="chunk", idx=idx)
            for ent in ann["entities"]:
                en = ent.lower().strip()
                if len(en) >= 2:
                    phrase_set.add(en)
                    self.graph.add_edge(f"PHR:{en}", p_node, weight=1.0)
            for s, r, o in ann["triples"]:
                sn, on = s.lower().strip(), o.lower().strip()
                if len(sn) >= 2 and len(on) >= 2:
                    phrase_set.add(sn)
                    phrase_set.add(on)
                    self.graph.add_edge(f"PHR:{sn}", f"PHR:{on}", weight=1.2)
                    self.graph.add_edge(f"PHR:{sn}", p_node, weight=1.0)
                    self.graph.add_edge(f"PHR:{on}", p_node, weight=1.0)
                    self.triple_records.append(
                        {"text": f"({s}, {r}, {o})", "subj": sn, "obj": on, "chunk_idx": idx}
                    )

        self.phrase_list = sorted(phrase_set)
        if self.phrase_list:
            self.phrase_vecs = await self.hub.embed_texts(self.phrase_list)
            # Synonymy edges between top cosine-similar phrases (>= 0.88) in blocks
            n_p = len(self.phrase_list)
            blk = 1024
            for s_i in range(0, n_p, blk):
                e_i = min(s_i + blk, n_p)
                sims = self.phrase_vecs[s_i:e_i] @ self.phrase_vecs.T
                for row_k in range(e_i - s_i):
                    g_i = s_i + row_k
                    sims[row_k, g_i] = -1.0
                    top_m = np.where(sims[row_k] >= 0.88)[0][:4]
                    for g_j in top_m:
                        self.graph.add_edge(f"PHR:{self.phrase_list[g_i]}", f"PHR:{self.phrase_list[int(g_j)]}", weight=0.85)

        if self.triple_records:
            self.triple_vecs = await self.hub.embed_texts([t["text"] for t in self.triple_records])

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(
            pickle.dumps(
                {
                    "__num_chunks__": len(self.store.chunks),
                    "graph": self.graph,
                    "phrase_list": self.phrase_list,
                    "phrase_vecs": self.phrase_vecs,
                    "triple_records": self.triple_records,
                    "triple_vecs": self.triple_vecs,
                }
            )
        )

    async def answer(self, sample_id: str, query: str) -> RAGPredictionTrace:
        t0 = time.perf_counter()
        p_tok, c_tok = 0, 0
        q_vec = (await self.hub.embed_texts([query]))[0]

        personalization: Dict[str, float] = {}

        # 1. Recognition Memory: Triple retrieval + LLM filtering
        if self.triple_vecs is not None and len(self.triple_records) > 0:
            t_sims = self.triple_vecs @ q_vec
            top_t_idxs = np.argsort(-t_sims)[:15]
            cand_triples = [f"[{k}] {self.triple_records[int(ti)]['text']}" for k, ti in enumerate(top_t_idxs)]
            filt_p = (
                f"Query: {query}\nCandidate Knowledge Triples:\n" + "\n".join(cand_triples) +
                "\n\nSelect indices of triples relevant to answering or multi-hop bridging the query. Output JSON: {\"keep\": [0, 2]}"
            )
            f_res = await self.hub.chat_backbone([{"role": "user", "content": filt_p}], max_tokens=128, enable_thinking=False)
            p_tok += f_res["prompt_tokens"]
            c_tok += f_res["completion_tokens"]
            try:
                kept = extract_json_from_text(f_res["content"]).get("keep", list(range(5)))
            except Exception:
                kept = list(range(5))
            for k in kept:
                if isinstance(k, int) and 0 <= k < len(top_t_idxs):
                    tr = self.triple_records[int(top_t_idxs[k])]
                    personalization[f"PHR:{tr['subj']}"] = personalization.get(f"PHR:{tr['subj']}", 0.0) + 1.0
                    personalization[f"PHR:{tr['obj']}"] = personalization.get(f"PHR:{tr['obj']}", 0.0) + 1.0

        # 2. Dense passage reset probabilities (HippoRAG 2 passage integration)
        dense_cands = self.store.hybrid_search(query, q_vec, top_k=15)
        for idx, sc in dense_cands:
            p_node = f"CHUNK:{idx}"
            if p_node in self.graph:
                personalization[p_node] = personalization.get(p_node, 0.0) + 0.35 * float(sc * 30.0)

        if personalization:
            ppr = nx.pagerank(self.graph, alpha=0.5, personalization=personalization, weight="weight", max_iter=50)
            chunk_scores = [
                (int(node.split(":")[1]), score)
                for node, score in ppr.items()
                if node.startswith("CHUNK:")
            ]
            chunk_scores.sort(key=lambda x: x[1], reverse=True)
            top_pool = [i for i, _ in chunk_scores[:24]]
        else:
            top_pool = [i for i, _ in dense_cands]

        rr = await self.hub.rerank(query, [self.store.chunks[i].text for i in top_pool], top_n=10)
        picks = [(top_pool[pos], sc) for pos, sc in rr]

        ctx, n_in = format_evidence_context_with_count(self.store, [i for i, _ in picks[:10]], max_chunks=10)
        msgs = build_final_synthesis_prompt(self.store.lang, query, ctx)
        gen = await self.hub.chat_backbone(msgs, max_tokens=3400, enable_thinking=False)
        p_tok += gen["prompt_tokens"]
        c_tok += gen["completion_tokens"]
        ans = gen["content"]

        return RAGPredictionTrace(
            sample_id=sample_id,
            method_name=self.method_name,
            lang=self.store.lang,
            final_answer=ans,
            structured_judgment=parse_structured_footer(ans),
            retrieved_chunks=_make_records(self.store, picks[:10], hop=2),
            num_hops=2,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_s=round(time.perf_counter() - t0, 3),
            max_completion_tokens=int(gen.get("max_tokens", 3400)),
            finish_reason=str(gen.get("finish_reason", "stop")),
            actual_input_chunks=n_in,
            code_version=PIPELINE_CACHE_VERSION,
        )


# ============================================================================
# 7. HyperGraphRAG (NeurIPS 2025: n-ary Hypergraph Knowledge Representation)
# ============================================================================

class HyperGraphRAGBaseline:
    method_name = "HyperGraphRAG"

    def __init__(self, store: UnifiedChunkStore, hub: UnifiedModelHub):
        self.store = store
        self.hub = hub
        self.hyperedges: List[Dict[str, Any]] = []
        self.he_vecs: Optional[np.ndarray] = None
        self.ent_to_hes: Dict[str, List[int]] = defaultdict(list)
        self.ent_list: List[str] = []
        self.ent_vecs: Optional[np.ndarray] = None

    async def build_index(self, annotations: List[Dict[str, Any]], cache_path: Path) -> None:
        if cache_path.exists():
            data = pickle.loads(cache_path.read_bytes())
            if data.get("__num_chunks__") == len(self.store.chunks):
                self.hyperedges = data["hyperedges"]
                self.he_vecs = data["he_vecs"]
                self.ent_to_hes = data["ent_to_hes"]
                self.ent_list = data["ent_list"]
                self.ent_vecs = data["ent_vecs"]
                return

        print(f"[HyperGraphRAG-{self.store.lang}] Building n-ary hypergraph index...")
        for idx, ann in enumerate(annotations):
            for h in ann["hyperedges"]:
                he_id = len(self.hyperedges)
                nodes = [n.lower().strip() for n in h.get("nodes", []) if len(n.strip()) >= 2]
                self.hyperedges.append({"he_id": he_id, "desc": h["desc"], "nodes": nodes, "chunk_idx": idx})
                for nd in nodes:
                    self.ent_to_hes[nd].append(he_id)

        if self.hyperedges:
            self.he_vecs = await self.hub.embed_texts([h["desc"] for h in self.hyperedges])
        self.ent_list = sorted(self.ent_to_hes.keys())
        if self.ent_list:
            self.ent_vecs = await self.hub.embed_texts(self.ent_list)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(
            pickle.dumps(
                {
                    "__num_chunks__": len(self.store.chunks),
                    "hyperedges": self.hyperedges,
                    "he_vecs": self.he_vecs,
                    "ent_to_hes": dict(self.ent_to_hes),
                    "ent_list": self.ent_list,
                    "ent_vecs": self.ent_vecs,
                }
            )
        )

    async def answer(self, sample_id: str, query: str) -> RAGPredictionTrace:
        t0 = time.perf_counter()
        q_vec = (await self.hub.embed_texts([query]))[0]

        he_scores: Dict[int, float] = defaultdict(float)
        # Channel 1: Direct hyperedge semantic retrieval
        if self.he_vecs is not None and len(self.hyperedges) > 0:
            sims = self.he_vecs @ q_vec
            for hi in np.argsort(-sims)[:20]:
                he_scores[int(hi)] += float(sims[int(hi)])

        # Channel 2: Entity-channel incidence expansion across n-ary hyperedges
        if self.ent_vecs is not None and len(self.ent_list) > 0:
            esims = self.ent_vecs @ q_vec
            for ei in np.argsort(-esims)[:12]:
                ent_name = self.ent_list[int(ei)]
                w = float(esims[int(ei)])
                for hi in self.ent_to_hes.get(ent_name, [])[:15]:
                    he_scores[hi] += 0.65 * w

        top_hes = sorted(he_scores.items(), key=lambda x: x[1], reverse=True)[:18]
        he_facts = []
        cand_chunks: List[int] = []
        seen_c: Set[int] = set()
        for hi, _ in top_hes:
            he = self.hyperedges[hi]
            ch = self.store.chunks[he["chunk_idx"]]
            he_facts.append(f"- [{ch.doc_id}, Page {ch.page}] {he['desc']} (Entities: {', '.join(he['nodes'][:6])})")
            if he["chunk_idx"] not in seen_c:
                seen_c.add(he["chunk_idx"])
                cand_chunks.append(he["chunk_idx"])

        # Fuse with chunk-level retrieval as in HyperGraphRAG dual fusion
        for ci, _ in self.store.hybrid_search(query, q_vec, top_k=16):
            if ci not in seen_c:
                seen_c.add(ci)
                cand_chunks.append(ci)

        rr = await self.hub.rerank(query, [self.store.chunks[i].text for i in cand_chunks], top_n=10)
        picks = [(cand_chunks[pos], sc) for pos, sc in rr][:10]

        hyper_header = "[HyperGraphRAG n-ary Relational Hyperedges]\n" + "\n".join(he_facts[:10]) + "\n\n"
        ev_body, n_in = format_evidence_context_with_count(self.store, [i for i, _ in picks], max_chunks=10, max_chars=23000)
        ctx = hyper_header + ev_body
        msgs = build_final_synthesis_prompt(self.store.lang, query, ctx)
        res = await self.hub.chat_backbone(msgs, max_tokens=3400, enable_thinking=False)
        ans = res["content"]

        return RAGPredictionTrace(
            sample_id=sample_id,
            method_name=self.method_name,
            lang=self.store.lang,
            final_answer=ans,
            structured_judgment=parse_structured_footer(ans),
            retrieved_chunks=_make_records(self.store, picks, hop=2),
            num_hops=2,
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            latency_s=round(time.perf_counter() - t0, 3),
            max_completion_tokens=int(res.get("max_tokens", 3400)),
            finish_reason=str(res.get("finish_reason", "stop")),
            actual_input_chunks=n_in,
            code_version=PIPELINE_CACHE_VERSION,
        )


# ============================================================================
# 8. Search-o1 (EMNLP 2025: Agentic Search Loop + Reason-in-Documents)
# ============================================================================

class SearchO1Baseline:
    method_name = "Search-o1"

    def __init__(self, store: UnifiedChunkStore, hub: UnifiedModelHub, max_turns: int = 3):
        self.store = store
        self.hub = hub
        self.max_turns = max_turns

    async def answer(self, sample_id: str, query: str) -> RAGPredictionTrace:
        t0 = time.perf_counter()
        p_tok, c_tok = 0, 0
        seen_idx: Set[int] = set()
        all_picks: List[Tuple[int, float]] = []
        records: List[RetrievedChunkRecord] = []
        distilled_notes: List[str] = []

        actual_turns = 0
        for turn in range(1, self.max_turns + 1):
            # Agentic planner decides next search query or STOP
            notes_so_far = "\n".join(distilled_notes) if distilled_notes else "(None yet)"
            plan_p = (
                f"Question: {query}\n\nDistilled Evidence So Far:\n{notes_so_far}\n\n"
                "You are Search-o1. Decide if another search query is needed to answer all parts of the question "
                "(spec threshold compliance, physical meaning/failure mechanism, coupled parameters). "
                "Output strict JSON: {\"need_search\": true/false, \"search_query\": \"concise search query\"}"
            )
            pl_res = await self.hub.chat_backbone([{"role": "user", "content": plan_p}], max_tokens=180, enable_thinking=False)
            p_tok += pl_res["prompt_tokens"]
            c_tok += pl_res["completion_tokens"]
            try:
                pl_obj = extract_json_from_text(pl_res["content"])
            except Exception:
                pl_obj = {"need_search": turn == 1, "search_query": query}

            if turn > 1 and not pl_obj.get("need_search", False):
                break

            sq = str(pl_obj.get("search_query") or query).strip()
            actual_turns = turn
            sq_vec = (await self.hub.embed_texts([sq]))[0]
            cands = [(i, sc) for i, sc in self.store.hybrid_search(sq, sq_vec, top_k=24) if i not in seen_idx]
            if not cands:
                break

            remaining_budget = 10 - len(all_picks)
            if remaining_budget <= 0:
                break
            rr = await self.hub.rerank(sq, [self.store.chunks[i].text for i, _ in cands], top_n=min(4, remaining_budget))
            turn_picks = [(cands[pos][0], sc) for pos, sc in rr][:remaining_budget]
            for idx, sc in turn_picks:
                seen_idx.add(idx)
                all_picks.append((idx, sc))
            records.extend(_make_records(self.store, turn_picks, hop=turn))

            # Reason-in-Documents module: distill retrieved docs into concise cited notes
            doc_ctx = format_evidence_context(self.store, [i for i, _ in turn_picks], max_chars=9000)
            rid_p = (
                f"Original Question: {query}\nCurrent Sub-Search: {sq}\nRetrieved Documents:\n{doc_ctx}\n\n"
                "Perform Reason-in-Documents: extract exact numerical thresholds, formulas, physical mechanisms, "
                "and `[doc_id, Page N]` citations relevant to the question in <= 220 words:"
            )
            rid_res = await self.hub.chat_backbone([{"role": "user", "content": rid_p}], max_tokens=400, enable_thinking=False)
            p_tok += rid_res["prompt_tokens"]
            c_tok += rid_res["completion_tokens"]
            distilled_notes.append(f"[Turn {turn} Search='{sq}']: {rid_res['content']}")

        ev_body, n_in = format_evidence_context_with_count(self.store, [i for i, _ in all_picks[:10]], max_chunks=10, max_chars=20000)
        full_ctx = (
            "[Search-o1 Reason-in-Documents Trajectory]\n"
            + "\n".join(distilled_notes)
            + "\n\n[Retrieved Passages]\n"
            + ev_body
        )
        msgs = build_final_synthesis_prompt(self.store.lang, query, full_ctx)
        gen = await self.hub.chat_backbone(msgs, max_tokens=3400, enable_thinking=False)
        p_tok += gen["prompt_tokens"]
        c_tok += gen["completion_tokens"]
        ans = gen["content"]

        return RAGPredictionTrace(
            sample_id=sample_id,
            method_name=self.method_name,
            lang=self.store.lang,
            final_answer=ans,
            structured_judgment=parse_structured_footer(ans),
            retrieved_chunks=records[:10],
            num_hops=max(1, actual_turns),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_s=round(time.perf_counter() - t0, 3),
            max_completion_tokens=int(gen.get("max_tokens", 3400)),
            finish_reason=str(gen.get("finish_reason", "stop")),
            actual_input_chunks=n_in,
            code_version=PIPELINE_CACHE_VERSION,
        )


# ============================================================================
# 9. LevelRAG (2025: High-Level Logic Planner + Low-Level Sparse/Dense Rewriters)
# ============================================================================

class LevelRAGBaseline:
    method_name = "LevelRAG"

    def __init__(self, store: UnifiedChunkStore, hub: UnifiedModelHub):
        self.store = store
        self.hub = hub

    async def answer(self, sample_id: str, query: str) -> RAGPredictionTrace:
        t0 = time.perf_counter()
        p_tok, c_tok = 0, 0

        # High-Level Planner + Low-Level Sparse/Dense Collaborative Query Rewriting
        plan_p = (
            f"Query: {query}\n\n"
            "You are LevelRAG High-Level Logic Planner & Low-Level Query Rewriter. Decompose the query into 3 atomic "
            "sub-goals (1. spec parameter check, 2. failure mechanism/rationale, 3. correlated parameters/derating), "
            "and for each sub-goal provide BOTH a BM25 keyword query and a semantic dense query. Output strict JSON:\n"
            '{"sub_tasks": [{"sparse_q": "exact keywords & codes", "dense_q": "natural language semantic query"}]}'
        )
        pl_res = await self.hub.chat_backbone([{"role": "user", "content": plan_p}], max_tokens=450, enable_thinking=False)
        p_tok += pl_res["prompt_tokens"]
        c_tok += pl_res["completion_tokens"]
        try:
            sub_tasks = extract_json_from_text(pl_res["content"]).get("sub_tasks", [])[:3]
        except Exception:
            sub_tasks = [{"sparse_q": query, "dense_q": query}]
        if not sub_tasks:
            sub_tasks = [{"sparse_q": query, "dense_q": query}]

        dense_qs = [str(st.get("dense_q") or query) for st in sub_tasks]
        d_vecs = await self.hub.embed_texts(dense_qs)

        seen_idx: Set[int] = set()
        all_picks: List[Tuple[int, float]] = []
        records: List[RetrievedChunkRecord] = []

        for h_i, (st, dvec) in enumerate(zip(sub_tasks, d_vecs), 1):
            sp_q = str(st.get("sparse_q") or query)
            dn_q = str(st.get("dense_q") or query)
            # Low-level sparse + dense hybrid search over global store
            cands_sp = self.store.hybrid_search(sp_q, dvec, top_k=14, dense_weight=0.25)
            cands_dn = self.store.hybrid_search(dn_q, dvec, top_k=14, dense_weight=0.80)
            merged_map: Dict[int, float] = {}
            for idx, sc in cands_sp + cands_dn:
                if idx not in seen_idx:
                    merged_map[idx] = merged_map.get(idx, 0.0) + sc
            sub_pool = [i for i, _ in sorted(merged_map.items(), key=lambda x: x[1], reverse=True)[:16]]
            if not sub_pool:
                continue
            rr = await self.hub.rerank(dn_q, [self.store.chunks[i].text for i in sub_pool], top_n=4)
            picks = [(sub_pool[pos], sc) for pos, sc in rr[:3]]
            for idx, sc in picks:
                seen_idx.add(idx)
                all_picks.append((idx, sc))
            records.extend(_make_records(self.store, picks, hop=h_i))

        # Round 2 verification check by High-Level Planner
        if len(all_picks) < 8:
            q_vec = (await self.hub.embed_texts([query]))[0]
            extra = [(i, sc) for i, sc in self.store.hybrid_search(query, q_vec, top_k=12) if i not in seen_idx][:3]
            all_picks.extend(extra)
            records.extend(_make_records(self.store, extra, hop=len(sub_tasks) + 1))

        ctx, n_in = format_evidence_context_with_count(self.store, [i for i, _ in all_picks[:10]], max_chunks=10)
        msgs = build_final_synthesis_prompt(self.store.lang, query, ctx)
        gen = await self.hub.chat_backbone(msgs, max_tokens=3400, enable_thinking=False)
        p_tok += gen["prompt_tokens"]
        c_tok += gen["completion_tokens"]
        ans = gen["content"]

        return RAGPredictionTrace(
            sample_id=sample_id,
            method_name=self.method_name,
            lang=self.store.lang,
            final_answer=ans,
            structured_judgment=parse_structured_footer(ans),
            retrieved_chunks=records[:10],
            num_hops=len(sub_tasks),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_s=round(time.perf_counter() - t0, 3),
            max_completion_tokens=int(gen.get("max_tokens", 3400)),
            finish_reason=str(gen.get("finish_reason", "stop")),
            actual_input_chunks=n_in,
            code_version=PIPELINE_CACHE_VERSION,
        )
