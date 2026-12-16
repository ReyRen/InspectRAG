"""Bi-Bridge RAG: Bipartite Ontology Bridging & Instance-Scoped Evidence Closure.

Implements:
- `BiBridgeRAG`: Full proposed algorithm (T_max=3, matched 10-chunk budget: 4 Hop-1 Norm + 3 Hop-2 Mech + 3 Hop-3 Scoped Norm)
- 5 Clean Ablation Configurations via constructor flags:
  1) `use_scoped_reprobing=False`     -> w/o Instance-Scoped Re-Probing
  2) `use_bridge_ontology=False`      -> w/o Bipartite Bridge Ontology (raw query expansion)
  3) `use_hypergraph=False`           -> w/o Causal Coupling Hypergraph (TOC + vector only)
  4) `use_vlm_linearization=False`    -> w/o VLM Figure/Curve Linearization
  5) `max_hops=1, 2, 3, 4`            -> Iteration Convergence & Frontier Closure analysis
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.common.llm_clients import UnifiedModelHub, extract_json_from_text
from src.indexing.bi_bridge_index import (
    BiBridgeCoupledIndex,
    CANONICAL_PARAMETERS,
    UnifiedChunkStore,
    is_universal_baseline_standard,
    map_text_to_bridge_tags,
)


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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def format_evidence_context(
    store: UnifiedChunkStore,
    chunk_indices: List[int],
    section_summaries: Optional[Dict[str, str]] = None,
    use_vlm: bool = True,
    max_chars: int = 45000,
) -> str:
    """Format retrieved chunks with explicit [DocID, Page X] headers for grounded citation."""
    parts: List[str] = []
    seen_secs: Set[str] = set()
    used = 0
    for rank, idx in enumerate(chunk_indices, 1):
        ch = store.chunks[idx]
        body = ch.text if use_vlm else ch.text_no_vlm
        sec_prefix = ""
        if section_summaries and ch.space == "mechanistic_knowledge" and ch.section_id not in seen_secs:
            seen_secs.add(ch.section_id)
            summ = section_summaries.get(ch.section_id)
            if summ:
                sec_prefix = f"[Section Context Summary]: {summ}\n"
        entry = (
            f"=== Evidence #{rank} | Citation: [{ch.doc_id}, Page {ch.page}] | "
            f"Space: {ch.space} | File: {ch.filename} ===\n"
            f"{sec_prefix}{body}\n"
        )
        if used + len(entry) > max_chars and rank > 6:
            break
        parts.append(entry)
        used += len(entry)
    return "\n".join(parts)


def build_final_synthesis_prompt(lang: str, query: str, context_str: str, residual_note: str = "") -> List[Dict[str, str]]:
    """Unified final generation prompt ensuring structured compliance output + inline [doc_id, Page N] citations."""
    if lang == "zh":
        sys_msg = (
            "你是电子元器件可靠性验证与失效物理首席专家。请严格依据提供的检索证据回答用户的检测验证问题，严禁编造未在证据中出现的数值阈值。\n"
            "要求：\n"
            "1. 在正文中引用任何标准阈值、抽样方案、曲线拐点或物理机理时，必须在句末标注精确来源格式 `[doc_id, Page 页码]`（例如 `[zh_spec_003, Page 12]`）；仅引用与目标被测型号匹配的规范/手册、通用军标/宇航标准及机理文献，严禁引用其它无关兄弟型号手册的参数。\n"
            "2. 请结构紧凑、高信息密度地分4部分作答（正文总字数控制在 900~1200 字以内，确保第4部分与末尾 JSON 完整输出、绝不截断）：\n"
            "   (1) 合规性核查：严格且仅依据【规范与手册证据（normative_spec / normative_datasheet）】中的明文数值限值、抽样判据与降额曲线，**先逐项写出标准精确限值与实测值的裕度/超差计算过程**，**计算完成后**再单独一行明确写出 `判定结论：Pass`（符合规范限值且满足降额）、`判定结论：Derating_Violation`（未超额定极限但违反宇航/军用温度、电压或功率降额系数/曲线）或 `判定结论：Fail`（超出规范硬极限或抽样拒收判据）。注意：切勿因机理文献讨论潜在失效模式而将符合规范限值与降额要求的实测值误判为 Fail；\n"
            "   (2) 参数物理含义与标准设定该阈值范围的机理依据；\n"
            "   (3) 多参数物理/数学耦合关联及典型失效物理原因；\n"
            "   (4) 结合型号手册/规范补充全部关联耦合参数的具体限值、分组试验条款及降额曲线拐点参数。\n"
            "3. 在回答的最末尾，必须附带一个标准 JSON 代码块（```json ... ```），格式严格为：\n"
            '```json\n{"compliance_judgment": "Pass 或 Fail 或 Derating_Violation", '
            '"extracted_threshold": "提取的核心标准阈值或公式(带单位)", '
            '"coupled_parameters": ["关联耦合参数及具体限值1", "关联耦合参数2"]}\n```'
        )
        user_msg = (
            f"【用户检测验证问题】\n{query}\n\n"
            + (f"【双空间证据闭包耦合线索】\n{residual_note}\n\n" if residual_note else "")
            + f"【检索证据集】\n{context_str}"
        )
    else:
        sys_msg = (
            "You are a Principal EEE Component Reliability & Failure Physics Engineer. Answer the verification query "
            "strictly grounded in the retrieved evidence without hallucinating numerical thresholds.\n"
            "Requirements:\n"
            "1. Cite exact sources inline using `[doc_id, Page N]` (e.g., `[en_spec_002, Page 14]`) for every threshold, curve point, and physical mechanism; only cite normative specs/datasheets matching the queried component series, universal military/aerospace baseline standards, and mechanistic literature—NEVER cite parameters from a conflicting sibling part series.\n"
            "2. Structure your response with ultra-high technical density in 4 compact numbered sections (keep total length strictly between 400 and 520 words / under 3,200 characters so all 4 sections and the trailing JSON block are succinct and complete):\n"
            "   (1) Parametric Compliance Check: Base compliance strictly on explicit limits, sampling rules, and derating curves in `normative_spec` / `normative_datasheet` passages (NEVER misclassify a compliant measurement as `Fail` merely because `mechanistic_knowledge` passages discuss failure physics). FIRST state the exact specification limit (plus both absolute maximum rating and NASA/ECSS/MIL/datasheet derating factor or curve limit when applicable) and compute the step-by-step numerical margin/deviation; THEN state on its own line `Compliance Verdict: Pass` (meets spec & derating), `Compliance Verdict: Derating_Violation` (within absolute maximum / rated limit, i.e. measured <= rated max, ONLY violating a temperature, voltage, or power derating factor/curve), or `Compliance Verdict: Fail` (violates a hard specification, dimensional, electrical, or lot acceptance limit);\n"
            "   (2) Physical meaning of parameters and mechanistic rationale behind the standard's threshold bounds;\n"
            "   (3) Multi-parameter physical/mathematical coupling laws and typical failure root causes;\n"
            "   (4) Specific correlated datasheet/specification parameter bounds, test group clauses, and derating curve knee/limit values for this model.\n"
            "3. At the very end of your response, output a strict JSON block (```json ... ```):\n"
            '```json\n{"compliance_judgment": "Pass or Fail or Derating_Violation", '
            '"extracted_threshold": "core standard limit or formula with units", '
            '"coupled_parameters": ["coupled_param_and_limit_1", "coupled_param_2"]}\n```'
        )
        user_msg = (
            f"[Verification Query]\n{query}\n\n"
            + (f"[Bipartite Evidence Closure Coupling Clues]\n{residual_note}\n\n" if residual_note else "")
            + f"[Retrieved Evidence Context]\n{context_str}"
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def parse_structured_footer(answer_text: str, hop_traces: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Extract structured compliance judgment, prioritizing complete JSON, partial JSON, and explicit opening verdict headers."""
    default: Dict[str, Any] = {"compliance_judgment": "Unknown", "extracted_threshold": "", "coupled_parameters": []}
    try:
        blocks = list(re.finditer(r"```json\s*([\s\S]*?)```", answer_text, flags=re.IGNORECASE))
        if blocks:
            obj = json.loads(blocks[-1].group(1).strip())
            if isinstance(obj, dict):
                cj = str(obj.get("compliance_judgment", "Unknown")).strip()
                default["extracted_threshold"] = str(obj.get("extracted_threshold", ""))
                default["coupled_parameters"] = list(obj.get("coupled_parameters") or [])
                if cj in ("Pass", "Fail", "Derating_Violation"):
                    default["compliance_judgment"] = cj
                    return default
        obj = extract_json_from_text(answer_text[-900:])
        if isinstance(obj, dict) and "compliance_judgment" in obj:
            cj = str(obj.get("compliance_judgment", "Unknown")).strip()
            default["extracted_threshold"] = str(obj.get("extracted_threshold", ""))
            default["coupled_parameters"] = list(obj.get("coupled_parameters") or [])
            if cj in ("Pass", "Fail", "Derating_Violation"):
                default["compliance_judgment"] = cj
                return default
    except Exception:
        pass

    # Partial/truncated JSON field match at tail
    m_tail = re.search(r'"compliance_judgment"\s*:\s*"([^"]+)"', answer_text[-700:], flags=re.IGNORECASE)
    if m_tail:
        raw_v = m_tail.group(1).strip().lower()
        if "derat" in raw_v or "降额" in raw_v:
            default["compliance_judgment"] = "Derating_Violation"
            return default
        if "fail" in raw_v or "不合格" in raw_v:
            default["compliance_judgment"] = "Fail"
            return default
        if "pass" in raw_v or "合格" in raw_v:
            default["compliance_judgment"] = "Pass"
            return default

    # Explicit verdict header in opening compliance section (first 850 chars, before mechanistic failure discussion)
    head = answer_text[:850]
    m_hdr = re.search(
        r"(?:判定结论|合规[性]?判定|综合判定|最终结论|合规结论|核查结论|compliance[_\s]*(?:judgment|verdict)|verdict)"
        r"[^\n:：]{0,14}[:：\*#\s]*([^\n]{1,70})",
        head,
        flags=re.IGNORECASE,
    )
    if m_hdr:
        seg = m_hdr.group(1).lower()
        if any(k in seg for k in ["derating_violation", "derating violation", "降额违规", "违反降额"]):
            default["compliance_judgment"] = "Derating_Violation"
            return default
        if any(k in seg for k in ["fail", "不合格", "不满足", "不符合", "超差", "non-compliant"]):
            default["compliance_judgment"] = "Fail"
            return default
        if any(k in seg for k in ["pass", "合格", "符合标准", "满足标准", "满足要求", "compliant"]):
            default["compliance_judgment"] = "Pass"
            return default

    # Section-1 compliance statement check (first 500 chars)
    sec1 = answer_text[:500].lower()
    if any(k in sec1 for k in ["derating_violation", "**derating_violation**", "判定为降额违规", "属于降额违规", "违反降额"]):
        default["compliance_judgment"] = "Derating_Violation"
        return default
    if any(k in sec1 for k in ["**pass**", "`pass`", "结论：合格", "判定为合格", "结果合格", "均符合标准", "is compliant"]):
        default["compliance_judgment"] = "Pass"
        return default
    if any(k in sec1 for k in ["**fail**", "`fail`", "结论：不合格", "判定为不合格", "超差", "超出允许", "non-compliant"]):
        default["compliance_judgment"] = "Fail"
        return default

    # Hop-1 precheck fallback if present
    for ht in (hop_traces or []):
        cp = str(ht.get("compliance_precheck") or "").lower()
        if cp:
            if "derating_violation" in cp or "降额违规" in cp:
                default["compliance_judgment"] = "Derating_Violation"
                return default
            if ("pass" in cp and "fail" not in cp) or ("合格" in cp and "不合格" not in cp):
                default["compliance_judgment"] = "Pass"
                return default
            if "fail" in cp or "不合格" in cp or "超差" in cp:
                default["compliance_judgment"] = "Fail"
                return default

    # Conservative fallback on opening 1000 chars (avoiding '失效' from '失效机理')
    low = answer_text[:1000].lower()
    if any(w in low for w in ["derating_violation", "降额违规", "违反降额", "violates derating", "exceeds derat"]):
        default["compliance_judgment"] = "Derating_Violation"
    elif any(w in low for w in ["不合格", "超差", "不符合标准", "不满足要求", "exceeds limit", "non-compliant", "violates"]):
        default["compliance_judgment"] = "Fail"
    elif any(w in low for w in ["合格", "符合标准", "满足要求", "within specification", "meets the specification"]):
        default["compliance_judgment"] = "Pass"
    return default


class BiBridgeRAG:
    """Proposed Bi-Bridge RAG with matched 10-chunk top-K budget and configurable ablation switches."""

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
            # Pass 1: prioritize distinct (doc_id, page) pairs so top-K budget covers diverse pages
            deferred: List[Tuple[int, float]] = []
            for idx, sc in idxs_scores:
                if added >= limit_k:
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
                    )
                )
                added += 1
            # Pass 2: if distinct pages were fewer than limit_k, fill remaining slots from deferred high-scoring sub-chunks
            for idx, sc in deferred:
                if added >= limit_k:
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
                        )
                    )
                    added += 1
            return added

        # Matched 10-chunk allocation across hops so all retrieved evidence fits strictly inside @10!
        if self.max_hops <= 1:
            k_h1, k_h2, k_h3 = 10, 0, 0
        elif self.max_hops == 2:
            k_h1, k_h2, k_h3 = 6, 4, 0
        else:
            k_h1, k_h2, k_h3 = 5, 3, 2

        # ====================================================================
        # HOP 1: Normative Instance Anchoring & Deviation Quantification (S_N)
        # ====================================================================
        scoped_norm_pool, matched_series_docs, series_codes = self.bi_index.resolve_instance_scope(query)
        q_vec = (await self.hub.embed_texts([query]))[0]

        # Prioritize direct series-matched normative documents when available, falling back to full S_N
        cand_norm = self.store.hybrid_search(
            query,
            q_vec,
            top_k=28,
            allowed_indices=scoped_norm_pool if self.use_scoped_reprobing else list(self.store.norm_indices),
            use_vlm=self.use_vlm_linearization,
            dense_weight=0.55,
        )
        # Also pull global S_N fallback candidates, suppressing conflicting sibling series when exact series docs matched
        global_norm_top = self.store.hybrid_search(
            query, q_vec, top_k=22, allowed_indices=list(self.store.norm_indices), use_vlm=self.use_vlm_linearization, dense_weight=0.55
        )
        scoped_set = set(scoped_norm_pool)
        merged_h1_cands: List[int] = []
        seen_c1: Set[int] = set()
        for ci, _ in cand_norm:
            if ci not in seen_c1:
                seen_c1.add(ci)
                merged_h1_cands.append(ci)
        # Only admit unscoped global candidates if series didn't match or as top-3 title-match safety net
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
                    bonus = -0.10  # Prevent sibling-model table from displacing matched component doc
            else:
                bonus = 0.0
            hop1_picks.append((orig_idx, r_score + bonus))
        hop1_picks.sort(key=lambda x: x[1], reverse=True)
        add_selected(hop1_picks, hop_num=1, limit_k=k_h1)

        # Lock primary instance scope Omega(m) strictly to top-1 anchored normative document (+ exact filename-matched series doc)
        primary_anchored_docs: Set[str] = (
            {self.store.chunks[selected_indices[0]].doc_id} if selected_indices else set()
        )
        if len(matched_series_docs) == 1:
            primary_anchored_docs |= matched_series_docs
        elif len(selected_indices) >= 2 and (not matched_series_docs or self.store.chunks[selected_indices[1]].doc_id in matched_series_docs):
            primary_anchored_docs.add(self.store.chunks[selected_indices[1]].doc_id)

        hop1_ctx = "\n\n".join(
            f"[{self.store.chunks[i].doc_id}, Page {self.store.chunks[i].page}]\n"
            + (self.store.chunks[i].text if self.use_vlm_linearization else self.store.chunks[i].text_no_vlm)[:2100]
            for i in selected_indices[:4]
        )
        if self.store.lang == "zh":
            abs_prompt = (
                "基于用户问题与型号规范片段，执行【数值阈值定位与物理机理桥接抽象】，输出严格JSON：\n"
                '{"compliance_precheck": "提取与该具体壳体/尺寸/型号完全对应的标准精确阈值及 [doc_id, Page X]（区分 Pass=合乎规范与降额; Fail=超出规范硬极限; Derating_Violation=未超额定极限但违反温度/电压/功率降额系数或曲线）", '
                '"physical_device_class": "剥离厂家私有代号后的通用物理器件与介质类别(如 固体电解质钽电容器 / X7R多层瓷介电容器 / 金属膜固定电阻器 / 圆形密封电连接器)", '
                '"mechanistic_query": "不含厂家型号编码、专用于检索可靠性专著与失效物理论文的物理机理、应力退化与参数耦合查询语句", '
                '"candidate_coupled_params": ["规范或手册中可能强相关的其它检验项、耦合参数或降额曲线名称"]}\n\n'
                f"用户问题：{query}\n\n规范片段：\n{hop1_ctx}"
            )
        else:
            abs_prompt = (
                "Given the verification query and retrieved specification snippets, perform Threshold Extraction "
                "and Normative-to-Mechanistic Abstraction. Output strict JSON only:\n"
                '{"compliance_precheck": "Extract exact spec limit for the specific shell/style/part & [doc_id, Page X] (Note: Pass = meets spec & derating; Fail = violates hard spec/acceptance limit; Derating_Violation = within rated max limit but violates NASA/ECSS/MIL temperature, voltage, or power derating factor/curve)", '
                '"physical_device_class": "Generic physical component & dielectric class stripped of vendor codes (e.g., MnO2 Solid Tantalum Capacitor / X7R BME MLCC / Wirewound Variable Resistor / MIL-DTL-38999 Circular Connector)", '
                '"mechanistic_query": "Vendor-agnostic failure physics, stress degradation, and parameter-coupling query for reliability handbooks/papers", '
                '"candidate_coupled_params": ["potentially coupled datasheet parameters, inspection groups, or derating curves"]}\n\n'
                f"Query: {query}\n\nSpec Snippets:\n{hop1_ctx}"
            )

        abs_res = await self.hub.chat_backbone([{"role": "user", "content": abs_prompt}], max_tokens=850, enable_thinking=False)
        p_tokens += abs_res["prompt_tokens"]
        c_tokens += abs_res["completion_tokens"]
        try:
            abs_obj = extract_json_from_text(abs_res["content"])
        except Exception:
            abs_obj = {}

        compliance_precheck = str(abs_obj.get("compliance_precheck") or "")
        phys_class_str = str(abs_obj.get("physical_device_class") or "")
        mech_query = str(abs_obj.get("mechanistic_query") or query)
        llm_coupled_candidates = [str(x) for x in (abs_obj.get("candidate_coupled_params") or [])]

        bridge_tags = map_text_to_bridge_tags(query + " " + phys_class_str + " " + hop1_ctx[:800])
        active_params = set(bridge_tags["params"])
        hop_traces.append(
            {
                "hop": 1,
                "space": "S_N",
                "anchored_docs": sorted(primary_anchored_docs),
                "series_codes": series_codes,
                "bridge_tags": bridge_tags,
                "compliance_precheck": compliance_precheck,
            }
        )

        if self.max_hops <= 1:
            return await self._synthesize(sample_id, query, selected_indices, selected_records, "", 1, p_tokens, c_tokens, t_start, hop_traces)

        # ====================================================================
        # HOP 2: Upward Projection to Mechanistic Space (Pi_{N -> M})
        # ====================================================================
        if self.use_bridge_ontology:
            onto_terms = " ".join(
                bridge_tags["classes"] + bridge_tags["params"] + bridge_tags["stresses"]
            ).replace("_", " ")
            effective_mech_query = f"{phys_class_str} {mech_query} {onto_terms}".strip()
        else:
            effective_mech_query = f"{query} {compliance_precheck}".strip()

        raw_mq_vec = (await self.hub.embed_texts([effective_mech_query]))[0]
        if self.use_bridge_ontology:
            blended = 0.68 * raw_mq_vec + 0.32 * q_vec
            mq_vec = blended / (float(np.linalg.norm(blended)) + 1e-9)
        else:
            mq_vec = raw_mq_vec

        graph_mech_cands: List[int] = []
        graph_new_params: List[str] = []
        raw_he_coupled_terms: List[str] = []
        chunk_to_clue: Dict[int, str] = {}
        if self.use_hypergraph:
            graph_mech_cands, graph_new_params, raw_he_coupled_terms, chunk_to_clue = (
                self.bi_index.discover_coupled_mechanisms_and_params(
                    mq_vec, bridge_tags["classes"], bridge_tags["params"], bridge_tags["stresses"], top_hyperedges=8
                )
            )

        hybrid_mech = self.store.hybrid_search(
            effective_mech_query,
            mq_vec,
            top_k=20,
            allowed_indices=self.store.mech_indices,
            use_vlm=self.use_vlm_linearization,
            dense_weight=0.65,
        )
        # Dual-channel fusion: retain direct technical/MIL-style lexical hits in S_M alongside ontology-bridged physics hits
        direct_mech = (
            self.store.hybrid_search(
                query,
                q_vec,
                top_k=14,
                allowed_indices=self.store.mech_indices,
                use_vlm=self.use_vlm_linearization,
                dense_weight=0.55,
            )
            if self.use_bridge_ontology
            else []
        )

        sec_hit_chunks: List[int] = []
        if self.use_hypergraph and self.bi_index.section_summary_vecs:
            sec_scores = [
                (sid, float(np.dot(svec, mq_vec)))
                for sid, svec in self.bi_index.section_summary_vecs.items()
            ]
            sec_scores.sort(key=lambda x: x[1], reverse=True)
            for sid, _ in sec_scores[:6]:
                sec_hit_chunks.extend(self.store.sec_to_indices.get(sid, [])[:2])

        merged_mech_pool: List[int] = []
        seen_m: Set[int] = set()
        for ci in [i for i, _ in hybrid_mech] + [i for i, _ in direct_mech] + graph_mech_cands[:6] + sec_hit_chunks[:4]:
            if ci not in seen_m:
                seen_m.add(ci)
                merged_mech_pool.append(ci)

        mech_texts = [
            (self.store.chunks[i].text if self.use_vlm_linearization else self.store.chunks[i].text_no_vlm)
            for i in merged_mech_pool
        ]
        h2_rerank_q = f"{query}\n{effective_mech_query}" if self.use_bridge_ontology else effective_mech_query
        reranked_h2 = await self.hub.rerank(h2_rerank_q, mech_texts, top_n=min(12, len(mech_texts)))
        hop2_picks: List[Tuple[int, float]] = []
        graph_set = set(graph_mech_cands[:5])
        for r_pos, r_score in reranked_h2:
            orig_idx = merged_mech_pool[r_pos]
            g_bonus = 0.012 if (self.use_hypergraph and orig_idx in graph_set) else 0.0
            hop2_picks.append((orig_idx, r_score + g_bonus))
        hop2_picks.sort(key=lambda x: x[1], reverse=True)
        add_selected(hop2_picks, hop_num=2, limit_k=k_h2)

        hop2_records = [r for r in selected_records if r.hop == 2]
        hop2_indices = [
            self.store.chunk_by_id[r.chunk_id]
            for r in hop2_records
            if r.chunk_id in self.store.chunk_by_id
        ]
        # Keep ONLY hyperedge causal clues whose chunk actually survived reranking into hop2_records (zero unretrieved citation leakage!)
        mech_clues: List[str] = [chunk_to_clue[ci] for ci in hop2_indices if ci in chunk_to_clue]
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
                "effective_mech_query": effective_mech_query,
                "discovered_coupled_params": discovered_params,
                "hypergraph_clues": mech_clues[:3],
            }
        )

        if self.max_hops <= 2:
            h2_note = f"- Stage-I Primary Normative Threshold Pre-Check: {compliance_precheck}" if compliance_precheck else ""
            return await self._synthesize(sample_id, query, selected_indices, selected_records, h2_note, 2, p_tokens, c_tokens, t_start, hop_traces)

        # ====================================================================
        # HOP 3: Instance-Scoped Downward Re-Probing (Pi_{M -> N}^{Omega(m)})
        # ====================================================================
        # Distill Hop-2 mechanism insights cleanly from verified retrieved chunks
        if self.store.lang == "zh":
            closure_p = (
                f"原问题：{query}\n前期合规预检：{compliance_precheck}\n机理文献证据：\n{hop2_ctx[:2200]}\n\n"
                "请提炼机理文献揭示的【失效/耦合机理要点(带 [doc_id, Page X] 引用)】并生成1条用于在**该型号手册/详细规范内**二次回溯查询"
                "关联耦合参数、分组试验要求或降额曲线的精确检索词，输出严格JSON：\n"
                '{"mech_digest": "一句话物理机理与参数耦合要点 [doc_id, Page X]", '
                '"reprobe_norm_query": "针对该型号手册的关联参数/降额曲线/检验分组检索语句"}'
            )
        else:
            closure_p = (
                f"Query: {query}\nCompliance Pre-Check: {compliance_precheck}\nMechanistic Evidence:\n{hop2_ctx[:2200]}\n\n"
                "Distill the physical failure/coupling mechanism (with `[doc_id, Page X]` citation) and generate ONE targeted "
                "normative search query to re-probe the component's datasheet/specification for coupled parameters, test groups, "
                "or derating curves. Output strict JSON:\n"
                '{"mech_digest": "One-sentence failure/coupling physics summary [doc_id, Page X]", '
                '"reprobe_norm_query": "targeted datasheet/spec query for coupled parameters & derating limits"}'
            )

        cl_res = await self.hub.chat_backbone([{"role": "user", "content": closure_p}], max_tokens=600, enable_thinking=False)
        p_tokens += cl_res["prompt_tokens"]
        c_tokens += cl_res["completion_tokens"]
        try:
            cl_obj = extract_json_from_text(cl_res["content"])
        except Exception:
            cl_obj = {}

        mech_digest = str(cl_obj.get("mech_digest") or "")
        llm_reprobe_q = str(cl_obj.get("reprobe_norm_query") or "")

        coupled_kw_list: List[str] = list(llm_coupled_candidates[:3])
        for dp in (hop2_tags["params"] + graph_new_params):
            if dp in active_params:
                continue
            kws = CANONICAL_PARAMETERS.get(dp, [])
            if self.store.lang == "zh":
                coupled_kw_list.extend([k for k in kws if any("\u4e00" <= ch <= "\u9fff" for ch in k)][:1])
            else:
                coupled_kw_list.extend([k for k in kws if k.isascii()][:1])
        coupled_kw_list = list(dict.fromkeys(coupled_kw_list))[:5]

        reprobe_query = f"{' '.join(series_codes[:2])} {llm_reprobe_q} {' '.join(coupled_kw_list[:6])}".strip()
        raw_rq_vec = (await self.hub.embed_texts([reprobe_query]))[0]
        if hop2_indices:
            emb_src = self.store.embeddings if self.use_vlm_linearization else self.store.embeddings_novlm
            h2_centroid = np.mean(emb_src[hop2_indices], axis=0)
            h2_centroid = h2_centroid / (float(np.linalg.norm(h2_centroid)) + 1e-9)
            rq_blend = 0.68 * raw_rq_vec + 0.32 * h2_centroid
            rq_vec = rq_blend / (float(np.linalg.norm(rq_blend)) + 1e-9)
        else:
            rq_vec = raw_rq_vec

        if self.use_scoped_reprobing:
            # Strict Instance-Scoped Pool: locked primary component docs + universal aerospace/MIL baseline standards when applicable
            locked_docs: Set[str] = set(primary_anchored_docs)
            q_upper = query.upper()
            needs_general_std = any(
                kw in q_upper
                for kw in ["NASA", "EEE-INST", "ECSS", "MIL-STD", "MIL-DTL", "DERAT", "GROUP ", "QUALIFICATION", "GJB", "降额"]
            ) or any(
                is_universal_baseline_standard(self.store.chunks[idx].filename)
                for idx, _ in hop1_picks[:6]
            )
            locked_pool: List[int] = []
            for did in locked_docs:
                locked_pool.extend(self.store.doc_to_indices[did])
            novel_in_primary = [i for i in locked_pool if i not in seen_idx]
            if needs_general_std or len(novel_in_primary) < 4:
                general_derating_docs = {
                    self.store.chunks[i].doc_id
                    for i in self.store.norm_indices
                    if is_universal_baseline_standard(self.store.chunks[i].filename)
                }
                for did in general_derating_docs - locked_docs:
                    locked_pool.extend(self.store.doc_to_indices[did])
            if not locked_pool:
                locked_pool = scoped_norm_pool
        else:
            # Ablation w/o Scoped Re-Probing: unscoped global search across all normative documents
            locked_pool = list(self.store.norm_indices)

        cand_reprobe = self.store.hybrid_search(
            reprobe_query,
            rq_vec,
            top_k=24,
            allowed_indices=locked_pool,
            use_vlm=self.use_vlm_linearization,
            dense_weight=0.58,
        )
        # Prioritize unread pages (distinct (doc_id, page) not already selected in Hop 1) to discover coupled tables/derating curves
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
                    "space": "S_N (Scoped)" if self.use_scoped_reprobing else "S_N (Unscoped Global)",
                    "reprobe_query": reprobe_query,
                    "locked_pool_size": len(locked_pool),
                    "added_chunks": added_h3,
                }
            )

        # Optional Hop 4 (Iteration Sensitivity T_max=4): Frontier Closure Check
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
                    for i, sc in self.store.hybrid_search(h4_q, h4_vec, top_k=10, allowed_indices=self.store.mech_indices, use_vlm=self.use_vlm_linearization)
                    if i not in seen_idx
                ]
                if cand_h4:
                    rr4 = await self.hub.rerank(h4_q, [self.store.chunks[i].text for i, _ in cand_h4], top_n=2)
                    if rr4 and rr4[0][1] > 0.30:
                        add_selected([(cand_h4[rr4[0][0]][0], rr4[0][1])], hop_num=4, limit_k=1)
                        actual_hops = 4
                        hop_traces.append({"hop": 4, "space": "S_M (Closure)", "frontier_new": sorted(frontier_new)})

        closure_parts = []
        if compliance_precheck:
            closure_parts.append(f"- Stage-I Primary Normative Threshold Pre-Check (do NOT override with mechanistic failure hypotheses or secondary parameter limits): {compliance_precheck}")
        if mech_digest:
            closure_parts.append(f"- Cross-Space Mechanistic Coupling Insight: {mech_digest}")
        closure_summary = "\n".join(closure_parts).strip()
        return await self._synthesize(
            sample_id,
            query,
            selected_indices,
            selected_records,
            closure_summary,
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
        residual_note: str,
        actual_hops: int,
        p_tokens: int,
        c_tokens: int,
        t_start: float,
        hop_traces: List[Dict[str, Any]],
    ) -> RAGPredictionTrace:
        ctx_str = format_evidence_context(
            self.store,
            selected_indices,
            section_summaries=None,
            use_vlm=self.use_vlm_linearization,
        )
        msgs = build_final_synthesis_prompt(self.store.lang, query, ctx_str, residual_note=residual_note)
        gen_res = await self.hub.chat_backbone(msgs, max_tokens=2200, enable_thinking=False)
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
            retrieved_chunks=selected_records,
            num_hops=actual_hops,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            latency_s=round(time.perf_counter() - t_start, 3),
            hop_traces=hop_traces,
        )
