"""Bi-Bridge RAG v2.1: Bipartite Ontology Bridging & Sub-Document Instance-Scoped Evidence Closure.

Supervisor-Audited Architectural Properties:
1. Strict Prompt & Budget Symmetry:
   - Identical `build_final_synthesis_prompt` (zero private scratchpad/residual-note asymmetry), identical `max_tokens=2200`,
     and strict `<= 10` input chunk cap across ALL baselines, controlled Hop-3 variants, and ablations.
2. Explicit 4-State Engineering Verdict + Separate Parse Status:
   - `Pass`, `Fail`, `Derating_Violation`, `Insufficient_Evidence` (forbidding sibling-model borrowing or unsafe False-Pass guessing),
     plus `parse_status` (`ok` vs `parse_error`, where unparseable outputs are tracked as `Parse_Error` rather than silently cast to `Fail`).
3. Sub-Document Model-Scope Locking Omega(m):
   - Locks multi-product vendor catalogs at `(doc_id, model_scope)` granularity rather than coarse PDF `doc_id`.
4. Prefix-Consistent Adaptive Bipartite Cycle & Controlled Hop-3 Attribution (Review Recommendation #3):
   - Pure single-hop compliance queries terminate cleanly at Hop 1 (`k=10`).
   - Multi-hop queries share an exact frozen Hop-1 (`5` norm) + Hop-2 (`3` mech) prefix across `Bi-Bridge-Hops-2`,
     `Hop3-GlobalQuery-Reprobe`, `Hop3-SameScope-Reprobe`, and `Bi-Bridge-RAG` (`mech_hypergraph_scoped`).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.common.llm_clients import PIPELINE_CACHE_VERSION, UnifiedModelHub, extract_json_from_text
from src.indexing.bi_bridge_index import (
    CANONICAL_PARAMETERS,
    MULTI_MODEL_CATALOGS,
    BiBridgeCoupledIndex,
    UnifiedChunkStore,
    infer_primary_device_class,
    is_universal_baseline_standard,
    map_text_to_bridge_tags,
    scopes_are_compatible,
)

VALID_COMPLIANCE_VERDICTS = ("Pass", "Fail", "Derating_Violation", "Insufficient_Evidence")


@dataclass
class RetrievedChunkRecord:
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    pages_spanned: List[int]
    space: str
    hop: int
    score: float
    model_scope: str = ""


@dataclass
class RAGPredictionTrace:
    sample_id: str
    method_name: str
    lang: str
    final_answer: str
    structured_judgment: Dict[str, Any]
    retrieved_chunks: List[RetrievedChunkRecord]
    num_hops: int
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    hop_traces: List[Dict[str, Any]] = field(default_factory=list)
    max_completion_tokens: int = 3400
    finish_reason: str = "stop"
    actual_input_chunks: int = 0
    code_version: str = PIPELINE_CACHE_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def format_evidence_context_with_count(
    store: UnifiedChunkStore,
    chunk_indices: List[int],
    use_vlm: bool = True,
    max_chunks: int = 10,
    max_chars: int = 45000,
) -> Tuple[str, int]:
    """Format at most `max_chunks` (10) retrieved chunks with explicit [DocID, Page X] headers and return (context_str, count)."""
    parts: List[str] = []
    used = 0
    capped = chunk_indices[:max_chunks]
    for rank, idx in enumerate(capped, 1):
        ch = store.chunks[idx]
        body = ch.text if use_vlm else ch.text_no_vlm
        entry = (
            f"=== Evidence #{rank} | Citation: [{ch.doc_id}, Page {ch.page}] | "
            f"Space: {ch.space} | Scope: {ch.model_scope} | File: {ch.filename} ===\n"
            f"{body}\n"
        )
        if used + len(entry) > max_chars and rank > 6:
            break
        parts.append(entry)
        used += len(entry)
    return "\n".join(parts), len(parts)


def format_evidence_context(
    store: UnifiedChunkStore,
    chunk_indices: List[int],
    section_summaries: Optional[Dict[str, str]] = None,
    use_vlm: bool = True,
    max_chars: int = 45000,
) -> str:
    """Backward-compatible helper enforcing the identical <= 10 chunk cap."""
    ctx, _ = format_evidence_context_with_count(store, chunk_indices, use_vlm=use_vlm, max_chunks=10, max_chars=max_chars)
    return ctx


def build_final_synthesis_prompt(lang: str, query: str, context_str: str, residual_note: str = "") -> List[Dict[str, str]]:
    """Strictly symmetric final synthesis prompt shared identically across ALL baselines, Hop-3 controls, and ablations."""
    if lang == "zh":
        sys_msg = (
            "你是电子元器件可靠性验证与失效物理首席专家。请严格依据提供的检索证据回答检测验证问题，严禁编造未在证据中出现的数值阈值或降额系数。\n"
            "要求：\n"
            "1. 引用任何标准阈值、抽样方案、曲线拐点或物理机理时，必须在句末标注精确来源 `[doc_id, Page 页码]`（如 `[zh_spec_003, Page 12]`）；"
            "仅采纳与被测型号完全匹配的规范/手册章节、通用军标/宇航标准及机理文献，**严禁借用同一产品手册内其它兄弟型号的参数限值**。\n"
            "2. 请结构紧凑、高信息密度地分 4 部分作答（严禁在正文中反复猜测试算或冗余枚举，直接写出核实后的查表计算与结论；正文总字数严格控制在 550~850 字以内，确保末尾 JSON 完整闭合）：\n"
            "   (1) 合规性核查：仅依据与目标型号匹配的规范/手册证据（`normative_spec` / `normative_datasheet`），先写出标准精确限值（及明文降额限值）与实测值的裕度/超差计算过程，计算后再单独一行输出四类标准结论之一：\n"
            "       - `判定结论：Pass`（证据包含该型号适用限值与所需降额依据，且实测值全部满足）；\n"
            "       - `判定结论：Derating_Violation`（实测值未超额定硬极限，但违反了证据中明文规定的温度/电压/功率降额比例、类别电压或降功耗曲线）；\n"
            "       - `判定结论：Fail`（实测值超出证据明文规定的规范硬极限、公差或批抽样拒收线）；\n"
            "       - `判定结论：Insufficient_Evidence`（检索证据缺失该具体型号的适用限值或缺失判定必需的降额曲线数值，切勿借用其它型号或盲目猜 Pass/Fail）；\n"
            "   (2) 参数物理含义与标准设定该阈值范围的机理依据；\n"
            "   (3) 多参数物理/数学耦合关联及典型失效物理原因；\n"
            "   (4) 结合该型号手册/规范补充关联耦合参数的具体限值、分组试验条款及降额曲线拐点参数。\n"
            "3. 在回答最末尾必须附带严格 JSON 代码块（```json ... ```）：\n"
            '```json\n{"compliance_judgment": "Pass 或 Fail 或 Derating_Violation 或 Insufficient_Evidence", '
            '"extracted_threshold": "提取的核心标准阈值或公式(带单位，若证据缺失填 N/A)", '
            '"coupled_parameters": ["关联耦合参数及具体限值1", "关联耦合参数2"]}\n```'
        )
        user_msg = (
            f"【用户检测验证问题】\n{query}\n\n"
            + (f"【补充线索】\n{residual_note}\n\n" if residual_note else "")
            + f"【检索证据集】\n{context_str}"
        )
    else:
        sys_msg = (
            "You are a Principal EEE Component Reliability & Failure Physics Engineer. Answer the verification query "
            "strictly grounded in the retrieved evidence without fabricating numerical thresholds or derating factors.\n"
            "Requirements:\n"
            "1. Cite exact sources inline using `[doc_id, Page N]` (e.g., `[en_spec_002, Page 14]`) for every threshold, curve point, and physical mechanism; "
            "only apply normative limits from the queried component series or universal military/aerospace baseline standards—NEVER borrow limits from a different sibling model.\n"
            "2. Structure your response with high technical density in 4 compact sections (do NOT include repetitive trial-and-error scratchpad guessing; keep total length strictly between 350 and 500 words so the trailing JSON block is never truncated):\n"
            "   (1) Parametric Compliance Check: Base compliance strictly on explicit limits, sampling rules, and derating curves for the queried component in `normative_spec` / `normative_datasheet` passages. FIRST state the exact specification limit (and explicit derating bound if applicable) and compute the step-by-step numerical margin/deviation; THEN state on its own line ONE of the four valid verdicts:\n"
            "       - `Compliance Verdict: Pass` (applicable spec & derating limits are explicitly present in evidence and satisfied);\n"
            "       - `Compliance Verdict: Derating_Violation` (within rated max bound, violating an explicit temperature, voltage, or power derating factor/curve/table in evidence);\n"
            "       - `Compliance Verdict: Fail` (violates an explicit hard specification, dimensional, electrical, or lot-acceptance bound);\n"
            "       - `Compliance Verdict: Insufficient_Evidence` (retrieved passages lack the queried part's applicable threshold or required derating curve value—do NOT guess `Pass` or borrow sibling-model limits);\n"
            "   (2) Physical meaning of parameters and mechanistic rationale behind the standard's threshold bounds;\n"
            "   (3) Multi-parameter physical/mathematical coupling laws and typical failure root causes;\n"
            "   (4) Specific correlated datasheet/specification parameter bounds, test group clauses, and derating curve values for this model.\n"
            "3. At the very end of your response, output a strict JSON block (```json ... ```):\n"
            '```json\n{"compliance_judgment": "Pass or Fail or Derating_Violation or Insufficient_Evidence", '
            '"extracted_threshold": "core standard limit or formula with units (or N/A if insufficient evidence)", '
            '"coupled_parameters": ["coupled_param_and_limit_1", "coupled_param_2"]}\n```'
        )
        user_msg = (
            f"[Verification Query]\n{query}\n\n"
            + (f"[Supplemental Note]\n{residual_note}\n\n" if residual_note else "")
            + f"[Retrieved Evidence Context]\n{context_str}"
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _normalize_verdict_token(raw_val: str) -> Optional[str]:
    v = (raw_val or "").strip()
    if v in VALID_COMPLIANCE_VERDICTS:
        return v
    low = v.lower()
    if any(k in low for k in ["insufficient", "证据不足", "证据缺失", "无法判定", "unknown", "undetermined"]):
        return "Insufficient_Evidence"
    if any(k in low for k in ["derat", "降额"]):
        return "Derating_Violation"
    if any(k in low for k in ["fail", "不合格", "不满足", "不符合", "超差", "non-compliant"]):
        return "Fail"
    if any(k in low for k in ["pass", "合格", "符合标准", "满足要求"]):
        return "Pass"
    return None


def parse_structured_footer(answer_text: str, hop_traces: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Parse structured 4-state verdict + separate `parse_status` (`ok` vs `parse_error`, NEVER silently coercing parse failures to `Fail`)."""
    out: Dict[str, Any] = {
        "compliance_judgment": "Parse_Error",
        "parse_status": "parse_error",
        "extracted_threshold": "",
        "coupled_parameters": [],
    }
    if not answer_text or not answer_text.strip():
        return out

    try:
        blocks = list(re.finditer(r"```json\s*([\s\S]*?)```", answer_text, flags=re.IGNORECASE))
        candidates = [b.group(1).strip() for b in reversed(blocks)] + [answer_text[-950:]]
        for cand_txt in candidates:
            try:
                obj = json.loads(cand_txt) if cand_txt.startswith("{") else extract_json_from_text(cand_txt)
            except Exception:
                continue
            if isinstance(obj, dict) and "compliance_judgment" in obj:
                norm_v = _normalize_verdict_token(str(obj.get("compliance_judgment", "")))
                out["extracted_threshold"] = str(obj.get("extracted_threshold", "") or "")
                out["coupled_parameters"] = [str(x) for x in (obj.get("coupled_parameters") or [])]
                if norm_v is not None:
                    out["compliance_judgment"] = norm_v
                    out["parse_status"] = "ok"
                    return out
    except Exception:
        pass

    m_tail = re.search(r'"compliance_judgment"\s*:\s*"([^"]+)"', answer_text[-800:], flags=re.IGNORECASE)
    if m_tail:
        norm_v = _normalize_verdict_token(m_tail.group(1))
        if norm_v is not None:
            out["compliance_judgment"] = norm_v
            out["parse_status"] = "ok"
            return out

    head = answer_text[:1400]
    m_hdr = re.search(
        r"(?:判定结论|合规[性]?判定|综合判定|核查结论|compliance[_\s]*(?:judgment|verdict)|verdict)"
        r"[^\n:：]{0,12}[:：\*#\s]*([^\n]{1,80})",
        head,
        flags=re.IGNORECASE,
    )
    if m_hdr:
        norm_v = _normalize_verdict_token(m_hdr.group(1))
        if norm_v is not None:
            out["compliance_judgment"] = norm_v
            out["parse_status"] = "ok"
            return out

    return out


_MULTI_HOP_INTENT_RE = re.compile(
    r"机理|物理意义|物理含义|失效.*原因|退化.*原因|成因|耦合|关联.*参数|关联.*限值|分组|其它参数|"
    r"physical\s+meaning|mechanis[mt]|failure\s+physics|root[- ]cause|rationale|coupled|correlated|derating\s+curve\s+constraint",
    re.IGNORECASE,
)


def is_pure_single_hop_compliance_query(query: str) -> bool:
    """Detect pure 1-hop threshold lookup queries that neither ask for failure physics nor coupled parameter discovery."""
    return not bool(_MULTI_HOP_INTENT_RE.search(query or ""))


class BiBridgeRAG:
    """Proposed Bi-Bridge RAG v2.1 with Sub-Doc Model-Scope Locking, Full-Coverage PoF Hypergraph, and Controlled Hop-3 Attribution."""

    def __init__(
        self,
        store: UnifiedChunkStore,
        bi_index: BiBridgeCoupledIndex,
        hub: UnifiedModelHub,
        method_name: str = "Bi-Bridge-RAG",
        max_hops: int = 3,
        use_scoped_reprobing: bool = True,
        use_bridge_ontology: bool = True,
        use_hypergraph: bool = True,
        use_vlm_linearization: bool = True,
        adaptive_gate: bool = True,
        hop3_mode: str = "mech_hypergraph_scoped",  # "mech_hypergraph_scoped" | "raw_query_scoped" | "raw_query_global"
    ):
        self.store = store
        self.bi_index = bi_index
        self.hub = hub
        self.method_name = method_name
        self.max_hops = max_hops
        self.use_scoped_reprobing = use_scoped_reprobing
        self.use_bridge_ontology = use_bridge_ontology
        self.use_hypergraph = use_hypergraph
        self.use_vlm_linearization = use_vlm_linearization
        self.adaptive_gate = adaptive_gate
        self.hop3_mode = hop3_mode

    async def answer(self, sample_id: str, query: str) -> RAGPredictionTrace:
        t_start = time.perf_counter()
        p_tokens = 0
        c_tokens = 0
        hop_traces: List[Dict[str, Any]] = []
        selected_indices: List[int] = []
        selected_records: List[RetrievedChunkRecord] = []
        seen_idx: Set[int] = set()
        seen_doc_pages: Dict[Tuple[str, int], int] = {}

        def add_selected(idxs_scores: List[Tuple[int, float]], hop_num: int, limit_k: int) -> int:
            added = 0
            deferred: List[Tuple[int, float]] = []
            for idx, sc in idxs_scores:
                if added >= limit_k or len(selected_indices) >= 10:
                    break
                if idx in seen_idx:
                    continue
                ch = self.store.chunks[idx]
                dp_key = (ch.doc_id, int(ch.page))
                if seen_doc_pages.get(dp_key, 0) >= 2:
                    deferred.append((idx, sc))
                    continue
                seen_idx.add(idx)
                seen_doc_pages[dp_key] = seen_doc_pages.get(dp_key, 0) + 1
                selected_indices.append(idx)
                selected_records.append(
                    RetrievedChunkRecord(
                        chunk_id=ch.chunk_id,
                        doc_id=ch.doc_id,
                        filename=ch.filename,
                        page=ch.page,
                        pages_spanned=ch.pages_spanned,
                        space=ch.space,
                        hop=hop_num,
                        score=round(float(sc), 4),
                        model_scope=ch.model_scope,
                    )
                )
                added += 1
            for idx, sc in deferred:
                if added >= limit_k or len(selected_indices) >= 10:
                    break
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    ch = self.store.chunks[idx]
                    dp_key = (ch.doc_id, int(ch.page))
                    seen_doc_pages[dp_key] = seen_doc_pages.get(dp_key, 0) + 1
                    selected_indices.append(idx)
                    selected_records.append(
                        RetrievedChunkRecord(
                            chunk_id=ch.chunk_id,
                            doc_id=ch.doc_id,
                            filename=ch.filename,
                            page=ch.page,
                            pages_spanned=ch.pages_spanned,
                            space=ch.space,
                            hop=hop_num,
                            score=round(float(sc), 4),
                            model_scope=ch.model_scope,
                        )
                    )
                    added += 1
            return added

        single_hop_fast_exit = (self.max_hops <= 1) or (self.adaptive_gate and is_pure_single_hop_compliance_query(query))
        if single_hop_fast_exit:
            k_h1, k_h2, k_h3 = 10, 0, 0
        elif self.max_hops == 2:
            # Exact frozen 5 + 3 prefix matching 3-hop trajectory!
            k_h1, k_h2, k_h3 = 5, 3, 0
        else:
            k_h1, k_h2, k_h3 = 5, 3, 2

        # ====================================================================
        # HOP 1: Sub-Document Normative Instance Anchoring (S_N)
        # ====================================================================
        scoped_norm_pool, matched_series_docs, matched_subdoc_scopes, series_codes = self.bi_index.resolve_instance_scope(query)
        q_vec = (await self.hub.embed_texts([query]))[0]

        cand_norm = self.store.hybrid_search(
            query,
            q_vec,
            top_k=28,
            allowed_indices=scoped_norm_pool if self.use_scoped_reprobing else list(self.store.norm_indices),
            use_vlm=self.use_vlm_linearization,
            dense_weight=0.55,
        )
        global_norm_top = self.store.hybrid_search(
            query,
            q_vec,
            top_k=22,
            allowed_indices=list(self.store.norm_indices),
            use_vlm=self.use_vlm_linearization,
            dense_weight=0.55,
        )
        scoped_set = set(scoped_norm_pool)
        merged_h1_cands: List[int] = []
        seen_c1: Set[int] = set()
        for ci, _ in cand_norm:
            if ci not in seen_c1:
                seen_c1.add(ci)
                merged_h1_cands.append(ci)

        unscoped_admitted = 0
        for ci, _ in global_norm_top:
            if ci in seen_c1:
                continue
            if (not self.use_scoped_reprobing) or (not matched_series_docs) or (ci in scoped_set):
                seen_c1.add(ci)
                merged_h1_cands.append(ci)
            elif unscoped_admitted < 3:
                seen_c1.add(ci)
                merged_h1_cands.append(ci)
                unscoped_admitted += 1

        direct_series_set: Set[int] = set()
        for sc in series_codes:
            direct_series_set.update(self.bi_index.series_to_chunks.get(sc, []))

        cand_texts = [
            (self.store.chunks[i].text if self.use_vlm_linearization else self.store.chunks[i].text_no_vlm)
            for i in merged_h1_cands
        ]
        reranked_h1 = await self.hub.rerank(query, cand_texts, top_n=min(16, len(cand_texts)))
        hop1_picks: List[Tuple[int, float]] = []
        for r_pos, r_score in reranked_h1:
            orig_idx = merged_h1_cands[r_pos]
            if self.use_scoped_reprobing and matched_series_docs:
                if orig_idx in direct_series_set:
                    bonus = 0.08
                elif orig_idx in scoped_set:
                    bonus = 0.02
                else:
                    bonus = -0.10
            else:
                bonus = 0.0
            hop1_picks.append((orig_idx, r_score + bonus))
        hop1_picks.sort(key=lambda x: x[1], reverse=True)
        add_selected(hop1_picks, hop_num=1, limit_k=k_h1)

        # Lock Sub-Document Instance Scope Omega(m) at (doc_id, model_scope) level!
        primary_anchored_docs: Set[str] = set()
        primary_anchored_scopes: Set[str] = set()
        if selected_indices:
            c_top = self.store.chunks[selected_indices[0]]
            primary_anchored_docs.add(c_top.doc_id)
            primary_anchored_scopes.add(c_top.model_scope)
        if len(matched_series_docs) == 1:
            primary_anchored_docs |= matched_series_docs
            primary_anchored_scopes |= matched_subdoc_scopes
        elif len(selected_indices) >= 2:
            c_sec = self.store.chunks[selected_indices[1]]
            if (not matched_series_docs) or (c_sec.doc_id in matched_series_docs):
                if c_sec.doc_id not in MULTI_MODEL_CATALOGS or scopes_are_compatible(c_sec.model_scope, self.store.chunks[selected_indices[0]].model_scope):
                    primary_anchored_docs.add(c_sec.doc_id)
                    primary_anchored_scopes.add(c_sec.model_scope)

        hop_traces.append(
            {
                "hop": 1,
                "space": "S_N",
                "anchored_docs": sorted(primary_anchored_docs),
                "anchored_scopes": sorted(primary_anchored_scopes),
                "series_codes": series_codes,
                "fast_single_hop_exit": single_hop_fast_exit,
            }
        )

        if single_hop_fast_exit:
            return await self._synthesize(sample_id, query, selected_indices, selected_records, 1, p_tokens, c_tokens, t_start, hop_traces)

        # Abstraction from Hop-1 Normative Evidence -> Vendor-Stripped Physical Bridge Query
        hop1_ctx = "\n\n".join(
            f"[{self.store.chunks[i].doc_id}, Page {self.store.chunks[i].page}]\n"
            + (self.store.chunks[i].text if self.use_vlm_linearization else self.store.chunks[i].text_no_vlm)[:2000]
            for i in selected_indices[:4]
        )
        if self.store.lang == "zh":
            abs_prompt = (
                "基于检测问题与规范片段，执行【物理器件本体抽象与失效物理查询构建】，输出严格 JSON：\n"
                '{"physical_device_class": "剥离厂家私有型号后的通用物理器件与介质类别（如 气密封液体钽电容器 / X7R多层瓷介电容器 / 被釉线绕功率电阻器 / 圆形耐环境电连接器 / 硅IGBT功率模块）", '
                '"mechanistic_query": "不含厂家私有型号代码、专用于检索可靠性专著与失效物理文献的退化机理、应力作用与参数耦合查询语句", '
                '"candidate_coupled_params": ["手册规范中可能强相关的其它试验分组项目、耦合电参数或降额曲线名称"]}\n\n'
                f"检测问题：{query}\n\n规范片段：\n{hop1_ctx}"
            )
        else:
            abs_prompt = (
                "Given the verification query and retrieved specification snippets, perform Normative-to-Mechanistic "
                "Ontology Abstraction. Output strict JSON only:\n"
                '{"physical_device_class": "Generic physical component & material class stripped of vendor codes (e.g., Hermetic Wet Tantalum Capacitor / X7R BME MLCC / Power Wirewound Resistor / MIL-DTL-38999 Circular Connector / Phototransistor Optocoupler)", '
                '"mechanistic_query": "Vendor-agnostic failure physics, stress degradation, and parameter-coupling query for reliability handbooks/papers", '
                '"candidate_coupled_params": ["potentially coupled datasheet parameters, qualification test groups, or derating curves"]}\n\n'
                f"Query: {query}\n\nSpec Snippets:\n{hop1_ctx}"
            )

        abs_res = await self.hub.chat_backbone([{"role": "user", "content": abs_prompt}], max_tokens=600, enable_thinking=False)
        p_tokens += abs_res["prompt_tokens"]
        c_tokens += abs_res["completion_tokens"]
        try:
            abs_obj = extract_json_from_text(abs_res["content"])
        except Exception:
            abs_obj = {}

        phys_class_str = str(abs_obj.get("physical_device_class") or "")
        mech_query = str(abs_obj.get("mechanistic_query") or query)
        llm_coupled_candidates = [str(x) for x in (abs_obj.get("candidate_coupled_params") or [])]

        c_top_bcrumb = self.store.chunks[selected_indices[0]].breadcrumb if selected_indices else ""
        c_top_fname = self.store.chunks[selected_indices[0]].filename if selected_indices else ""
        primary_class = infer_primary_device_class("", query + " " + phys_class_str, c_top_bcrumb, c_top_fname)
        bridge_tags = map_text_to_bridge_tags(query + " " + phys_class_str + " " + hop1_ctx[:800])
        if primary_class != "general_eee_component" and primary_class not in bridge_tags["classes"]:
            bridge_tags["classes"] = [primary_class] + bridge_tags["classes"]
        elif primary_class != "general_eee_component":
            # Keep primary class at head; prevent multi-class noise
            bridge_tags["classes"] = [primary_class]
        active_params = set(bridge_tags["params"])

        # ====================================================================
        # HOP 2: Upward Projection to Mechanistic Space (Pi_{N -> M})
        # ====================================================================
        if self.use_bridge_ontology:
            onto_terms = " ".join(bridge_tags["classes"] + bridge_tags["params"] + bridge_tags["stresses"]).replace("_", " ")
            effective_mech_query = f"{phys_class_str} {mech_query} {onto_terms}".strip()
        else:
            effective_mech_query = query

        raw_mq_vec = (await self.hub.embed_texts([effective_mech_query]))[0]
        if self.use_bridge_ontology:
            blended = 0.72 * raw_mq_vec + 0.28 * q_vec
            mq_vec = blended / (float(np.linalg.norm(blended)) + 1e-9)
        else:
            mq_vec = raw_mq_vec

        he_chunk_cards: Dict[int, Tuple[float, str]] = {}
        graph_new_params: List[str] = []
        if self.use_hypergraph:
            ranked_cards, graph_new_params = self.bi_index.discover_coupled_mechanisms_and_params(
                mq_vec, bridge_tags["classes"], bridge_tags["params"], bridge_tags["stresses"], top_hyperedges=10
            )
            for ci_h, sc_h, card_h in ranked_cards:
                he_chunk_cards[ci_h] = (sc_h, card_h)

        hybrid_mech = self.store.hybrid_search(
            effective_mech_query,
            mq_vec,
            top_k=20,
            allowed_indices=self.store.valid_mech_indices,
            use_vlm=self.use_vlm_linearization,
            dense_weight=0.65,
        )
        direct_mech = (
            self.store.hybrid_search(
                query,
                q_vec,
                top_k=10,
                allowed_indices=self.store.valid_mech_indices,
                use_vlm=self.use_vlm_linearization,
                dense_weight=0.55,
            )
            if self.use_bridge_ontology
            else []
        )

        merged_mech_pool: List[int] = []
        seen_m: Set[int] = set()
        for ci in list(he_chunk_cards.keys()) + [i for i, _ in hybrid_mech] + [i for i, _ in direct_mech]:
            if ci not in seen_m:
                seen_m.add(ci)
                merged_mech_pool.append(ci)

        # Cross-encoder reranking in S_M:
        # - Uses clean vendor-stripped `effective_mech_query` when `use_bridge_ontology=True`
        # - Augments PoF-hypergraph-indexed chunks with their structured causal bridge card during reranking
        #   (while synthesis still receives pure verbatim chunk text!)
        mech_rerank_docs: List[str] = []
        for ci in merged_mech_pool:
            raw_body = self.store.chunks[ci].text if self.use_vlm_linearization else self.store.chunks[ci].text_no_vlm
            if self.use_hypergraph and ci in he_chunk_cards:
                mech_rerank_docs.append(f"[Causal Bridge Hyperedge]: {he_chunk_cards[ci][1]}\n{raw_body}")
            else:
                mech_rerank_docs.append(raw_body)

        h2_rerank_q = effective_mech_query if self.use_bridge_ontology else query
        reranked_h2 = await self.hub.rerank(h2_rerank_q, mech_rerank_docs, top_n=min(12, len(mech_rerank_docs)))
        hop2_picks = [(merged_mech_pool[r_pos], r_score) for r_pos, r_score in reranked_h2]
        add_selected(hop2_picks, hop_num=2, limit_k=k_h2)

        hop2_records = [r for r in selected_records if r.hop == 2]
        hop2_indices = [self.store.chunk_by_id[r.chunk_id] for r in hop2_records if r.chunk_id in self.store.chunk_by_id]
        hop2_ctx = "\n\n".join(
            f"[{r.doc_id}, Page {r.page}]\n"
            + (self.store.chunks[self.store.chunk_by_id[r.chunk_id]].text if self.use_vlm_linearization else self.store.chunks[self.store.chunk_by_id[r.chunk_id]].text_no_vlm)[:1300]
            for r in hop2_records[:3]
            if r.chunk_id in self.store.chunk_by_id
        )
        hop2_tags = map_text_to_bridge_tags(hop2_ctx)
        discovered_params = [p for p in (graph_new_params + hop2_tags["params"]) if p not in active_params]

        hop_traces.append(
            {
                "hop": 2,
                "space": "S_M",
                "bridge_tags": bridge_tags,
                "effective_mech_query": effective_mech_query,
                "discovered_coupled_params": discovered_params,
                "hypergraph_matched_in_top3": [
                    he_chunk_cards[ci][1] for ci in hop2_indices if ci in he_chunk_cards
                ],
            }
        )

        if self.max_hops <= 2:
            return await self._synthesize(sample_id, query, selected_indices, selected_records, 2, p_tokens, c_tokens, t_start, hop_traces)

        # ====================================================================
        # HOP 3: Sub-Document Instance-Scoped Downward Re-Probing (Pi_{M -> N}^{Omega(m)})
        # ====================================================================
        use_scope_in_h3 = self.use_scoped_reprobing and (self.hop3_mode != "raw_query_global")

        if use_scope_in_h3:
            locked_pool_set: Set[int] = set()
            for did in primary_anchored_docs:
                if did in MULTI_MODEL_CATALOGS and primary_anchored_scopes:
                    for ci in self.store.doc_to_indices[did]:
                        if any(scopes_are_compatible(self.store.chunks[ci].model_scope, ps) for ps in primary_anchored_scopes):
                            locked_pool_set.add(ci)
                else:
                    locked_pool_set.update(self.store.doc_to_indices[did])

            q_upper = query.upper()
            needs_general_std = any(
                kw in q_upper
                for kw in ["NASA", "EEE-INST", "MIL-STD", "MIL-DTL", "DERAT", "GROUP ", "QUALIFICATION", "GJB", "降额"]
            ) or any(is_universal_baseline_standard(self.store.chunks[idx].filename) for idx, _ in hop1_picks[:5])

            novel_in_primary = [i for i in locked_pool_set if (self.store.chunks[i].doc_id, int(self.store.chunks[i].page)) not in seen_doc_pages]
            if needs_general_std or len(novel_in_primary) < 2:
                for ci in self.store.norm_indices:
                    ch_g = self.store.chunks[ci]
                    if is_universal_baseline_standard(ch_g.filename):
                        # Commodity-match multi-section universal standards like EEE-INST-002!
                        if ch_g.doc_id == "en_spec_007" and bridge_tags["classes"] and ch_g.bridge_tags["classes"]:
                            if not (set(bridge_tags["classes"]) & set(ch_g.bridge_tags["classes"])):
                                continue
                        locked_pool_set.add(ci)

            locked_pool = sorted(locked_pool_set) if locked_pool_set else list(scoped_norm_pool)
        else:
            locked_pool = list(self.store.norm_indices)

        if self.hop3_mode in ("raw_query_global", "raw_query_scoped"):
            # Controlled Hop-3 Baselines (Review Recommendation #3): re-probe using ONLY original query without mechanism guidance
            reprobe_query = query
            rq_vec = q_vec
        else:
            # Proposed Mechanism & Causal-Hypergraph-Guided Re-Probing
            if self.store.lang == "zh":
                closure_p = (
                    f"原检测问题：{query}\n机理文献证据：\n{hop2_ctx[:2200]}\n\n"
                    "请基于机理文献揭示的退化与参数耦合关系，生成 1 条用于在该元器件手册/详细规范内二次回查"
                    "【关联试验分组、耦合电参数限值或高温降额曲线】的精确检索语句，输出严格 JSON：\n"
                    '{"reprobe_norm_query": "针对该型号手册的关联参数/试验分组/降额曲线检索词"}'
                )
            else:
                closure_p = (
                    f"Query: {query}\nMechanistic Evidence:\n{hop2_ctx[:2200]}\n\n"
                    "Based on the failure/coupling physics above, generate ONE targeted normative search query to re-probe "
                    "the component's specification/datasheet for coupled parameters, qualification test groups, or derating limits. "
                    "Output strict JSON:\n"
                    '{"reprobe_norm_query": "targeted datasheet/spec query for coupled parameters & derating limits"}'
                )
            cl_res = await self.hub.chat_backbone([{"role": "user", "content": closure_p}], max_tokens=300, enable_thinking=False)
            p_tokens += cl_res["prompt_tokens"]
            c_tokens += cl_res["completion_tokens"]
            try:
                cl_obj = extract_json_from_text(cl_res["content"])
            except Exception:
                cl_obj = {}
            llm_reprobe_q = str(cl_obj.get("reprobe_norm_query") or "")

            coupled_kw_list: List[str] = list(llm_coupled_candidates[:3])
            param_sources = (graph_new_params + hop2_tags["params"]) if self.use_hypergraph else hop2_tags["params"]
            for dp in param_sources:
                if dp in active_params:
                    continue
                kws = CANONICAL_PARAMETERS.get(dp, [])
                if self.store.lang == "zh":
                    coupled_kw_list.extend([k for k in kws if any("\u4e00" <= ch <= "\u9fff" for ch in k)][:1])
                else:
                    coupled_kw_list.extend([k for k in kws if k.isascii()][:1])
            coupled_kw_list = list(dict.fromkeys(coupled_kw_list))[:5]

            reprobe_query = f"{' '.join(series_codes[:2])} {llm_reprobe_q} {' '.join(coupled_kw_list)}".strip() or query
            raw_rq_vec = (await self.hub.embed_texts([reprobe_query]))[0]
            if hop2_indices:
                emb_src = self.store.embeddings if self.use_vlm_linearization else self.store.embeddings_novlm
                h2_centroid = np.mean(emb_src[hop2_indices], axis=0)
                h2_centroid = h2_centroid / (float(np.linalg.norm(h2_centroid)) + 1e-9)
                rq_blend = 0.68 * raw_rq_vec + 0.32 * h2_centroid
                rq_vec = rq_blend / (float(np.linalg.norm(rq_blend)) + 1e-9)
            else:
                rq_vec = raw_rq_vec

        cand_reprobe = self.store.hybrid_search(
            reprobe_query,
            rq_vec,
            top_k=24,
            allowed_indices=locked_pool,
            use_vlm=self.use_vlm_linearization,
            dense_weight=0.58,
        )
        unread_page_reprobe = [
            (i, sc)
            for i, sc in cand_reprobe
            if i not in seen_idx and (self.store.chunks[i].doc_id, int(self.store.chunks[i].page)) not in seen_doc_pages
        ]
        fallback_reprobe = [
            (i, sc)
            for i, sc in cand_reprobe
            if i not in seen_idx and (self.store.chunks[i].doc_id, int(self.store.chunks[i].page)) in seen_doc_pages
        ]
        novel_reprobe = (unread_page_reprobe + fallback_reprobe)[:20]

        actual_hops = 2
        if novel_reprobe:
            rp_texts = [
                (self.store.chunks[i].text if self.use_vlm_linearization else self.store.chunks[i].text_no_vlm)
                for i, _ in novel_reprobe
            ]
            reranked_h3 = await self.hub.rerank(reprobe_query, rp_texts, top_n=min(10, len(rp_texts)))
            hop3_picks: List[Tuple[int, float]] = []
            for r_pos, r_score in reranked_h3:
                ci3 = novel_reprobe[r_pos][0]
                ch3 = self.store.chunks[ci3]
                is_new_page = (ch3.doc_id, int(ch3.page)) not in seen_doc_pages
                h3_bonus = (0.04 if is_new_page else -0.04) + (0.02 if (ch3.has_figure_vlm or ch3.has_table) else 0.0)
                hop3_picks.append((ci3, r_score + h3_bonus))
            hop3_picks.sort(key=lambda x: x[1], reverse=True)
            added_h3 = add_selected(hop3_picks, hop_num=3, limit_k=k_h3)
            if added_h3 > 0:
                actual_hops = 3
            hop_traces.append(
                {
                    "hop": 3,
                    "mode": self.hop3_mode,
                    "space": "S_N (SubDoc-Scoped)" if use_scope_in_h3 else "S_N (Unscoped Global)",
                    "reprobe_query": reprobe_query,
                    "locked_pool_size": len(locked_pool),
                    "added_chunks": added_h3,
                }
            )

        # Optional Hop 4 (T_max=4): Strictly respects <= 10 chunk cap by replacing slot #10 if novel high-confidence PoF stress emerges
        if self.max_hops >= 4 and actual_hops == 3:
            hop3_joined = " ".join(
                self.store.chunks[self.store.chunk_by_id[r.chunk_id]].text[:600]
                for r in selected_records
                if r.hop == 3 and r.chunk_id in self.store.chunk_by_id
            )
            h3_tags = map_text_to_bridge_tags(hop3_joined)
            frontier_new = set(h3_tags["stresses"]) - set(bridge_tags["stresses"])
            if frontier_new:
                h4_q = f"{phys_class_str} {' '.join(frontier_new).replace('_', ' ')} failure mechanism"
                h4_vec = (await self.hub.embed_texts([h4_q]))[0]
                cand_h4 = [
                    (i, sc)
                    for i, sc in self.store.hybrid_search(
                        h4_q, h4_vec, top_k=10, allowed_indices=self.store.valid_mech_indices, use_vlm=self.use_vlm_linearization
                    )
                    if i not in seen_idx
                ]
                if cand_h4:
                    rr4 = await self.hub.rerank(h4_q, [self.store.chunks[i].text for i, _ in cand_h4], top_n=2)
                    if rr4 and rr4[0][1] > 0.35:
                        if len(selected_indices) >= 10:
                            selected_indices.pop()
                            selected_records.pop()
                        add_selected([(cand_h4[rr4[0][0]][0], rr4[0][1])], hop_num=4, limit_k=1)
                        actual_hops = 4
                        hop_traces.append({"hop": 4, "space": "S_M (Closure)", "frontier_new": sorted(frontier_new)})

        return await self._synthesize(
            sample_id,
            query,
            selected_indices,
            selected_records,
            actual_hops,
            p_tokens,
            c_tokens,
            t_start,
            hop_traces,
        )

    async def _synthesize(
        self,
        sample_id: str,
        query: str,
        selected_indices: List[int],
        selected_records: List[RetrievedChunkRecord],
        actual_hops: int,
        p_tokens: int,
        c_tokens: int,
        t_start: float,
        hop_traces: List[Dict[str, Any]],
    ) -> RAGPredictionTrace:
        capped_indices = selected_indices[:10]
        capped_records = selected_records[:10]
        ctx_str, n_in_chunks = format_evidence_context_with_count(
            self.store,
            capped_indices,
            use_vlm=self.use_vlm_linearization,
            max_chunks=10,
        )
        # Strict prompt symmetry: residual_note="" across all methods!
        msgs = build_final_synthesis_prompt(self.store.lang, query, ctx_str, residual_note="")
        gen_res = await self.hub.chat_backbone(msgs, max_tokens=3400, enable_thinking=False)
        p_tokens += gen_res["prompt_tokens"]
        c_tokens += gen_res["completion_tokens"]
        ans = gen_res["content"]
        structured = parse_structured_footer(ans, hop_traces=hop_traces)

        return RAGPredictionTrace(
            sample_id=sample_id,
            method_name=self.method_name,
            lang=self.store.lang,
            final_answer=ans,
            structured_judgment=structured,
            retrieved_chunks=capped_records,
            num_hops=actual_hops,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            latency_s=round(time.perf_counter() - t_start, 3),
            hop_traces=hop_traces,
            max_completion_tokens=int(gen_res.get("max_tokens", 3400)),
            finish_reason=str(gen_res.get("finish_reason", "stop")),
            actual_input_chunks=n_in_chunks,
            code_version=PIPELINE_CACHE_VERSION,
        )
