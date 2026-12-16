"""Unified Chunk Store + Shared-Ontology Bipartite Coupled Index (Bi-Bridge RAG).

Guarantees strict experimental fairness:
- All 9 SOTA baselines and Bi-Bridge RAG share the exact same `UnifiedChunkStore`
  (identical MinerU + VLM linearized chunks, identical BGE-M3 embeddings, identical BM25 tokenizer).
- Bi-Bridge RAG additionally constructs the Bipartite Normative-Mechanistic Coupled Index
  bridged by the shared physical tuple B = (DeviceClass C, StandardParameter P, StressCondition S).
"""

from __future__ import annotations

import asyncio
import json
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.common.llm_clients import UnifiedModelHub, extract_json_from_text


# ============================================================================
# 1. Bilingual Technical & Part-Code Preserving Tokenizer
# ============================================================================

_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[-/.+±μµΩ][A-Za-z0-9]+)*|[\u4e00-\u9fff]"
)


def tokenize_technical(text: str) -> List[str]:
    """Preserves exact military/part numbers (e.g. MIL-PRF-55365, CAK45-A-35V, RJ14) + Chinese unigrams & bigrams."""
    if not text:
        return []
    lower = text.lower()
    raw_toks = _TOKEN_RE.findall(lower)
    out: List[str] = []
    zh_buf: List[str] = []
    for t in raw_toks:
        if "\u4e00" <= t <= "\u9fff":
            out.append(t)
            zh_buf.append(t)
        else:
            if len(zh_buf) >= 2:
                out.extend(zh_buf[i] + zh_buf[i + 1] for i in range(len(zh_buf) - 1))
            zh_buf.clear()
            out.append(t)
            # Also split hyphenated codes into sub-parts so 'RJ14-0.25W' matches 'RJ14'
            if "-" in t or "/" in t:
                for sub in re.split(r"[-/]", t):
                    if len(sub) >= 2:
                        out.append(sub)
    if len(zh_buf) >= 2:
        out.extend(zh_buf[i] + zh_buf[i + 1] for i in range(len(zh_buf) - 1))
    return out


# ============================================================================
# 2. Shared Physical Bridge Ontology B = (C_type, P_param, S_stress)
# ============================================================================

CANONICAL_DEVICE_CLASSES: Dict[str, List[str]] = {
    "solid_tantalum_capacitor": [
        "固体钽", "固体电解质钽", "片式钽", "cak", "ca45", "cak45", "cwr09", "cwr11", "cwr16",
        "csr13", "csr21", "csr23", "150d", "m39003", "mil-prf-55365", "mil-prf-39003", "solid tantalum", "mno2 tantalum",
    ],
    "wet_or_polymer_tantalum_capacitor": [
        "液体钽", "气密封钽", "聚合物钽", "cak35", "cak-8", "clr65", "clr69", "clr79", "clr81",
        "m39006", "mil-prf-39006", "wet tantalum", "polymer tantalum", "ko-cap",
    ],
    "mlcc_ceramic_capacitor": [
        "瓷介电容", "多层瓷介", "陶瓷电容", "独石电容", "cc41", "ct41", "cc4", "ct4", "ct11", "c sc",
        "cdr0", "cdr3", "mil-prf-55681", "mil-prf-123", "vj hi-rel", "mlcc", "ceramic capacitor", "c0g", "np0", "x7r", "x5r", "bme", "pme",
    ],
    "film_fixed_resistor": [
        "金属膜电阻", "薄膜电阻", "膜式电阻", "氧化膜电阻", "玻璃釉膜电阻", "片式膜固定电阻",
        "rj", "rmk", "rnk", "ry", "rig", "erc", "rnc", "rnr", "ptf", "pfc", "m55342", "mil-prf-55182", "mil-prf-55342",
        "metal film resistor", "thin film", "thick film",
    ],
    "wirewound_power_resistor": [
        "线绕电阻", "功率型电阻", "电位器", "衰减器", "rxg", "rx", "wxj", "bsj", "rwr", "mil-prf-39007",
        "wirewound", "potentiometer", "attenuator",
    ],
    "electrical_circular_rf_connector": [
        "电连接器", "圆形连接器", "射频同轴", "电缆组件", "玻璃绝缘子", "gjb599", "d38999", "mil-dtl-38999",
        "sma", "ssma", "mil-prf-39012", "dk2", "jbz", "connector", "coaxial", "contact",
    ],
    "semiconductor_diode_optocoupler_crystal": [
        "二极管", "整流", "光电耦合器", "光耦", "石英晶体", "晶振", "2cz", "vo617", "tvs",
        "optocoupler", "phototransistor", "rectifier", "diode", "quartz crystal", "mil-prf-3098",
    ],
}

CANONICAL_PARAMETERS: Dict[str, List[str]] = {
    "dc_leakage_current": ["漏电流", "直流漏电流", "dcl", "dc leakage", "leakage current", "i0", "i_l"],
    "dissipation_factor_esr": ["损耗角正切", "损耗", "等效串联电阻", "tgδ", "tanδ", "dissipation factor", "df", "esr"],
    "capacitance_tolerance_drift": ["电容量", "容量变化", "Δc/c", "capacitance change", "capacitance drift", "capacitance tolerance"],
    "insulation_resistance": ["绝缘电阻", "ir", "insulation resistance", "ri"],
    "dielectric_withstand_breakdown_voltage": ["耐电压", "介质耐压", "击穿电压", "dwv", "dielectric withstanding", "breakdown voltage", "vbd"],
    "resistance_drift_tolerance": ["电阻变化", "阻值变化", "阻值允许偏差", "Δr", "resistance change", "resistance drift", "tolerance"],
    "temperature_coefficient_tcr": ["温度系数", "电阻温度系数", "tcr", "ppm/℃", "ppm/°c", "temperature coefficient"],
    "voltage_power_derating": ["降额", "降功耗", "额定电压", "额定功率", "类别温度", "derating", "rated voltage", "rated power", "stress ratio"],
    "surge_ripple_current": ["浪涌电流", "纹波电流", "过载", "脉冲功率", "surge current", "ripple current", "overload", "pulsed power"],
    "contact_resistance_vswr": ["接触电阻", "驻波比", "插入损耗", "分离力", "contact resistance", "vswr", "insertion loss", "mating"],
    "ctr_isolation_switching": ["电流传输比", "隔离电压", "反向击穿", "正向压降", "ctr", "current transfer ratio", "isolation voltage", "vrrm", "vf"],
    "mechanical_solder_integrity": ["引出端强度", "可焊性", "耐焊接热", "气密性", "密封", "terminal strength", "solderability", "resistance to soldering heat", "hermetic"],
}

CANONICAL_STRESSES: Dict[str, List[str]] = {
    "damp_heat_moisture": ["稳态湿热", "湿热", "潮湿", "耐湿", "moisture resistance", "damp heat", "humidity", "thb", "hast", "method 106", "method 103"],
    "thermal_cycling_shock": ["温度循环", "温度冲击", "热冲击", "快速温变", "高低温", "temperature cycling", "thermal shock", "extreme temperature", "method 107"],
    "high_temp_endurance_burnin": ["老炼", "耐久性", "寿命试验", "高温贮存", "70℃耐久", "85℃", "125℃", "burn-in", "life test", "endurance", "htol", "method 108"],
    "mechanical_flex_vibration_shock": ["振动", "机械冲击", "弯曲", "板弯", "随机振动", "vibration", "mechanical shock", "board flex", "cracking", "fretting"],
    "electrical_surge_overstress": ["浪涌", "步进应力", "短时过载", "耐压试验", "surge test", "step stress", "overvoltage", "overload"],
    "soldering_thermal_assembly": ["焊接", "回流焊", "耐焊接热", "返修", "soldering", "reflow", "rework"],
    "radiation_space_vacuum": ["辐照", "质子", "总剂量", "真空", "宇航", "radiation", "proton", "tid", "space flight", "vacuum"],
    "dpa_lot_screening": ["破坏性物理分析", "筛选", "鉴定检验", "质量一致性", "dpa", "destructive physical analysis", "mil-std-1580", "group a", "group b", "group c"],
}


def map_text_to_bridge_tags(text: str) -> Dict[str, List[str]]:
    """Deterministic fast ontology tagger mapping any text/query into canonical (C, P, S) bridge nodes."""
    low = (text or "").lower()
    c_hits = [k for k, kws in CANONICAL_DEVICE_CLASSES.items() if any(kw in low for kw in kws)]
    p_hits = [k for k, kws in CANONICAL_PARAMETERS.items() if any(kw in low for kw in kws)]
    s_hits = [k for k, kws in CANONICAL_STRESSES.items() if any(kw in low for kw in kws)]
    return {"classes": c_hits, "params": p_hits, "stresses": s_hits}


# ============================================================================
# 3. Unified Chunk Data Structure
# ============================================================================

@dataclass
class CorpusChunk:
    chunk_id: str
    doc_id: str
    lang: str
    space: str  # "normative_spec" | "normative_datasheet" | "mechanistic_knowledge"
    filename: str
    page: int  # Exact 1-based PDF page
    pages_spanned: List[int]
    breadcrumb: str
    section_id: str
    has_table: bool
    has_figure_vlm: bool
    text: str  # Full linearized text (with VLM figure transcription)
    text_no_vlm: str  # Raw MinerU text+tables WITHOUT VLM transcription (for w/o VLM ablation!)
    bridge_tags: Dict[str, List[str]]


def build_chunks_from_structured_docs(parsed_root: Path, target_chars: int = 2200) -> List[CorpusChunk]:
    """Build page-anchored, semantically coherent chunks from all 97 `doc_structured.json` files."""
    chunks: List[CorpusChunk] = []

    for lang in ("zh", "en"):
        lang_dir = parsed_root / lang
        if not lang_dir.exists():
            continue
        doc_dirs = sorted([d for d in lang_dir.iterdir() if d.is_dir()])
        for doc_dir in doc_dirs:
            js_path = doc_dir / "doc_structured.json"
            if not js_path.exists():
                continue
            doc = json.loads(js_path.read_text(encoding="utf-8"))
            doc_id = doc["doc_id"]
            space = doc["space"]
            fname = doc["filename"]

            buf_full: List[str] = []
            buf_novlm: List[str] = []
            buf_pages: List[int] = []
            buf_bcrumb = fname
            buf_has_table = False
            buf_has_vlm = False
            sec_counter = 0
            chunks_in_cur_sec = 0
            last_top_heading = ""

            def flush_chunk() -> None:
                nonlocal chunks_in_cur_sec, sec_counter
                if not buf_full:
                    return
                if chunks_in_cur_sec >= 4:
                    sec_counter += 1
                    chunks_in_cur_sec = 0
                cid = f"{doc_id}__c{len(chunks):05d}"
                header_prefix = f"[{fname} | Page {buf_pages[0]} | {buf_bcrumb}]\n"
                full_txt = header_prefix + "\n".join(buf_full)
                novlm_txt = header_prefix + "\n".join(buf_novlm)
                btags = map_text_to_bridge_tags(full_txt)
                chunks.append(
                    CorpusChunk(
                        chunk_id=cid,
                        doc_id=doc_id,
                        lang=lang,
                        space=space,
                        filename=fname,
                        page=buf_pages[0],
                        pages_spanned=sorted(set(buf_pages)),
                        breadcrumb=buf_bcrumb,
                        section_id=f"{doc_id}__sec{sec_counter:03d}",
                        has_table=buf_has_table,
                        has_figure_vlm=buf_has_vlm,
                        text=full_txt,
                        text_no_vlm=novlm_txt,
                        bridge_tags=btags,
                    )
                )
                chunks_in_cur_sec += 1

            for blk in doc.get("blocks", []):
                page = int(blk.get("page", 1))
                bcrumb = blk.get("breadcrumb") or fname
                top_heading = bcrumb.split(" > ")[0]
                cur_len = sum(len(x) for x in buf_full)

                # Only flush on top-level chapter change once current chunk already has meaningful content (>= 850 chars)
                if top_heading != last_top_heading and cur_len >= 850:
                    flush_chunk()
                    buf_full, buf_novlm, buf_pages = [], [], []
                    buf_has_table = False
                    buf_has_vlm = False
                    sec_counter += 1
                    chunks_in_cur_sec = 0
                last_top_heading = top_heading

                btype = blk.get("type", "text")
                content = (blk.get("content") or "").strip()
                cap = (blk.get("caption") or "").strip()
                foot = (blk.get("footnote") or "").strip()
                vlm_txt = (blk.get("vlm_transcription") or "").strip()

                piece_novlm_parts = [x for x in [cap, content, foot] if x]
                piece_full_parts = list(piece_novlm_parts)
                if vlm_txt:
                    piece_full_parts.append(f"[Figure/Curve Structured Data]: {vlm_txt}")

                piece_full = "\n".join(piece_full_parts).strip()
                piece_novlm = "\n".join(piece_novlm_parts).strip()
                if not piece_full:
                    continue

                cur_len = sum(len(x) for x in buf_full)
                page_changed_in_norm = (
                    space in ("normative_spec", "normative_datasheet")
                    and buf_pages
                    and page != buf_pages[-1]
                    and cur_len >= 800
                )
                if buf_full and (cur_len + len(piece_full) > target_chars or page_changed_in_norm):
                    flush_chunk()
                    buf_full, buf_novlm, buf_pages = [], [], []
                    buf_has_table = False
                    buf_has_vlm = False

                buf_bcrumb = bcrumb
                buf_pages.append(page)
                buf_full.append(piece_full)
                buf_novlm.append(piece_novlm if piece_novlm else "[Image]")
                if btype == "table":
                    buf_has_table = True
                if vlm_txt:
                    buf_has_vlm = True

            flush_chunk()

    return chunks


# ============================================================================
# 4. UnifiedChunkStore (Shared by ALL Baselines & Ours)
# ============================================================================

class UnifiedChunkStore:
    """Stores chunks, dense BGE-M3 matrix, and BM25 lexical index per language ('zh' / 'en')."""

    def __init__(self, lang: str, chunks: List[CorpusChunk], embeddings: np.ndarray, embeddings_novlm: Optional[np.ndarray] = None):
        self.lang = lang
        self.chunks = chunks
        self.chunk_by_id: Dict[str, int] = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.embeddings = embeddings  # [N, 1024] L2-normalized
        self.embeddings_novlm = embeddings_novlm if embeddings_novlm is not None else embeddings

        self.tokenized = [tokenize_technical(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized)

        self.norm_indices = [i for i, c in enumerate(chunks) if c.space in ("normative_spec", "normative_datasheet")]
        self.mech_indices = [i for i, c in enumerate(chunks) if c.space == "mechanistic_knowledge"]

        self.doc_to_indices: Dict[str, List[int]] = defaultdict(list)
        self.sec_to_indices: Dict[str, List[int]] = defaultdict(list)
        for i, c in enumerate(chunks):
            self.doc_to_indices[c.doc_id].append(i)
            self.sec_to_indices[c.section_id].append(i)

    def hybrid_search(
        self,
        query: str,
        q_vec: np.ndarray,
        top_k: int = 15,
        allowed_indices: Optional[List[int]] = None,
        use_vlm: bool = True,
        dense_weight: float = 0.55,
        rrf_k: int = 60,
    ) -> List[Tuple[int, float]]:
        """Reciprocal Rank Fusion (BM25 + Dense BGE-M3), optionally scoped to `allowed_indices`."""
        emb_mat = self.embeddings if use_vlm else self.embeddings_novlm
        q_toks = tokenize_technical(query)
        bm25_scores = self.bm25.get_scores(q_toks) if q_toks else np.zeros(len(self.chunks))
        dense_scores = emb_mat @ q_vec.reshape(-1)

        if allowed_indices is not None:
            cand = np.array(allowed_indices, dtype=np.int64)
            if len(cand) == 0:
                return []
            b_order = cand[np.argsort(-bm25_scores[cand])]
            d_order = cand[np.argsort(-dense_scores[cand])]
        else:
            b_order = np.argsort(-bm25_scores)
            d_order = np.argsort(-dense_scores)

        rrf_scores: Dict[int, float] = defaultdict(float)
        cap = min(len(b_order), max(top_k * 6, 80))
        for rank, idx in enumerate(b_order[:cap]):
            rrf_scores[int(idx)] += (1.0 - dense_weight) / (rrf_k + rank + 1)
        for rank, idx in enumerate(d_order[:cap]):
            rrf_scores[int(idx)] += dense_weight / (rrf_k + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


# ============================================================================
# 5. Bi-Bridge RAG Bipartite Coupled Index
# ============================================================================

_PART_SERIES_RE = re.compile(
    r"\b(?:MIL-(?:PRF|DTL|STD|HDBK)-\d+(?:/\d+)?|EEE-INST-\d+|ECSS-[A-Z0-9-]+|GJB\s*\d+[A-Z]?|"
    r"CWR\d+|CSR\d+|CLR\d+|CDR\d+|M3900\d(?:/\d+)?|M55342|RNC\d*|RNR\d*|RWR\d*|ERC\d*|PTF\d*|PFC\d*|VO617[A-Z]*|"
    r"CAK\d*(?:-[A-Z0-9]+)?|CA\d+|CC41[A-Z]*|CT41[A-Z]*|CT4[A-Z]*|CC4[A-Z]*|CT11\d*|CSC\d*|SC\d+|"
    r"RJ\d+[A-Z]*|RMK[A-Z]*|RNK[A-Z]*|RXG\d*|RIG\d*|RY\d+|WXJ\d+|BSJ\d+|SMA-[A-Z0-9]+|2CZ\d+[A-Z]*|JBZ-\d+|DK\d+)\b",
    flags=re.IGNORECASE,
)


def extract_series_codes(text: str) -> List[str]:
    """Extract normalized component series & specification codes, including multi-number Chinese titles like 'RJ13、14、15'."""
    codes: Set[str] = set()
    for m in _PART_SERIES_RE.findall(text or ""):
        codes.add(re.sub(r"\s+", "", m.upper()))

    # Expand Chinese abbreviated ranges like "RJ13、14、15" or "RJ23、24、25"
    for m in re.finditer(r"\b([A-Z]{2,4})(\d{1,3})(?:[、,，/](\d{1,3}[A-Z]?))+", text or "", flags=re.IGNORECASE):
        prefix = m.group(1).upper()
        full_span = m.group(0)
        for num in re.findall(r"\d{1,3}[A-Z]?", full_span, flags=re.IGNORECASE):
            codes.add(prefix + num.upper())
    return sorted(codes)


UNIVERSAL_STANDARD_KEYWORDS = (
    "EEE-INST-002",
    "EEE-INST-003",
    "ECSS-Q-ST-30-11",
    "MIL-STD-202",
    "MIL-STD-1580",
    "NASA-STD-8739",
    "COMMERCIAL_EEE_PARTS_QUALIFICATION",
    "SPACECRAFT_ELECTRICAL_CONNECTOR_SELECTION",
    "GJB599A",
)

VENDOR_NAME_TOKENS = (
    "四川永星",
    "振华",
    "宏科",
    "火炬",
    "艾力特",
    "七一八",
    "晨晶",
    "卫光",
    "华星",
    "苏半",
    "VISHAY",
    "GLENAIR",
    "CINCH",
    "TT_ELECTRONICS",
    "SV_MICROWAVE",
)


def is_universal_baseline_standard(filename: str) -> bool:
    fn_up = (filename or "").upper()
    return any(kw in fn_up for kw in UNIVERSAL_STANDARD_KEYWORDS)


def classify_normative_chunk_relation(
    query_series: Set[str],
    gold_norm_docs: Set[str],
    gold_filenames_joined: str,
    doc_id: str,
    filename: str,
) -> str:
    """Classify a retrieved normative chunk into:
    - 'gold': exact ground-truth specification/datasheet document
    - 'general_standard': legitimate universal military/aerospace standard or non-conflicting companion vendor catalog
    - 'wrong_sibling_model': true cross-model contamination from a conflicting component series or vendor spec
    """
    if doc_id in gold_norm_docs:
        return "gold"
    fn_up = (filename or "").upper()
    if is_universal_baseline_standard(fn_up):
        return "general_standard"
    r_codes = set(extract_series_codes(fn_up))
    if query_series and r_codes and not (query_series & r_codes):
        return "wrong_sibling_model"
    gold_up = (gold_filenames_joined or "").upper()
    same_vendor = any(v in fn_up and v in gold_up for v in VENDOR_NAME_TOKENS)
    if same_vendor and ("产品手册" in (filename or "") or "CATALOG" in fn_up or "GUIDE" in fn_up) and not r_codes:
        return "general_standard"
    return "wrong_sibling_model"


def _format_hyperedge_text(he: Dict[str, Any]) -> str:
    raw = he.get("raw") or {}
    dc = str(raw.get("device_class") or " ".join(he.get("device_classes", []))).replace("_", " ")
    st = str(raw.get("stress") or " ".join(he.get("stresses", []))).replace("_", " ")
    pp = ", ".join(str(x) for x in (raw.get("primary_params") or []))
    cp = ", ".join(str(x) for x in (raw.get("coupled_params") or []))
    fm = str(raw.get("failure_mode") or "")
    mech = str(raw.get("mechanism") or "")
    return f"[{dc} | Stress: {st}] Primary: {pp} -> Coupled: {cp} | Failure Mode: {fm} | Mechanism: {mech}".strip()


class BiBridgeCoupledIndex:
    """Shared-Ontology Bipartite Coupled Index connecting S_N (Instance Trees) <-> B <-> S_M (Causal Hypergraph + TOC Summaries)."""

    def __init__(self, store: UnifiedChunkStore):
        self.store = store
        # Left half-graph S_N: series_code -> chunk indices, doc_id -> device_classes
        self.series_to_chunks: Dict[str, List[int]] = defaultdict(list)
        self.doc_series_codes: Dict[str, Set[str]] = defaultdict(set)
        self.doc_device_classes: Dict[str, Set[str]] = defaultdict(set)

        # Right half-graph S_M: TOC section summaries + Bipartite Causal Coupling Graph
        self.section_summaries: Dict[str, str] = {}
        self.section_summary_vecs: Dict[str, np.ndarray] = {}
        self.hyperedges: List[Dict[str, Any]] = []
        self.hyperedge_vecs: Optional[np.ndarray] = None
        self.bipartite_graph = nx.Graph()

    async def build(self, hub: UnifiedModelHub, cache_path: Path) -> None:
        if cache_path.exists():
            data = pickle.loads(cache_path.read_bytes())
            self.series_to_chunks = data["series_to_chunks"]
            self.doc_series_codes = data["doc_series_codes"]
            self.doc_device_classes = data["doc_device_classes"]
            self.section_summaries = data["section_summaries"]
            self.section_summary_vecs = data["section_summary_vecs"]
            self.hyperedges = data["hyperedges"]
            self.bipartite_graph = data["bipartite_graph"]
            self.hyperedge_vecs = data.get("hyperedge_vecs")
            if self.hyperedge_vecs is None and self.hyperedges:
                print(f"[BiBridge-{self.store.lang}] Embedding {len(self.hyperedges)} causal hyperedges with BGE-M3...")
                he_texts = [_format_hyperedge_text(he) for he in self.hyperedges]
                self.hyperedge_vecs = await hub.embed_texts(he_texts)
                data["hyperedge_vecs"] = self.hyperedge_vecs
                cache_path.write_bytes(pickle.dumps(data))
            return

        # 1. Build Normative Instance-Parametric Trees (S_N)
        for idx in self.store.norm_indices:
            ch = self.store.chunks[idx]
            codes = extract_series_codes(ch.filename + " " + ch.breadcrumb + " " + ch.text[:800])
            for code in codes:
                self.series_to_chunks[code].append(idx)
                self.doc_series_codes[ch.doc_id].add(code)
            for dc in ch.bridge_tags["classes"]:
                self.doc_device_classes[ch.doc_id].add(dc)

        # 2. Build Mechanistic TOC Section Summaries + Causal-Coupling Hyperedges (S_M)
        mech_sections: Dict[str, List[int]] = defaultdict(list)
        for idx in self.store.mech_indices:
            mech_sections[self.store.chunks[idx].section_id].append(idx)

        sec_ids = sorted(mech_sections.keys())
        print(f"[BiBridge-{self.store.lang}] Extracting TOC summaries & causal hyperedges for {len(sec_ids)} mechanistic sections...")

        async def _process_section(sec_id: str) -> Tuple[str, str, List[Dict[str, Any]]]:
            c_idxs = mech_sections[sec_id]
            joined = "\n\n".join(self.store.chunks[i].text[:1200] for i in c_idxs[:4])
            union_tags = map_text_to_bridge_tags(joined)

            if self.store.lang == "zh":
                prompt = (
                    "请基于以下电子元器件可靠性文献小节，提取【章节机理摘要】与【参数-应力因果耦合超边】，严格输出JSON：\n"
                    '{"summary": "100字内概括物理机理、公式与适用条件", '
                    '"hyperedges": [{"device_class": "器件类别", "stress": "试验/环境应力", '
                    '"primary_params": ["异常参数1"], "coupled_params": ["物理强耦合的其它参数或降额量"], '
                    '"failure_mode": "失效模式", "mechanism": "物理机理或数学耦合关系"}]}\n\n'
                    f"文献内容：\n{joined[:3600]}"
                )
            else:
                prompt = (
                    "From the following electronic reliability engineering section, extract a concise section summary "
                    "and causal parameter-coupling hyperedges in strict JSON:\n"
                    '{"summary": "Concise summary (<80 words) of failure physics, equations, and stress laws", '
                    '"hyperedges": [{"device_class": "component type", "stress": "environmental/electrical stress", '
                    '"primary_params": ["param1"], "coupled_params": ["coupled param or derating factor"], '
                    '"failure_mode": "failure mode", "mechanism": "physical mechanism or mathematical coupling law"}]}\n\n'
                    f"Section Text:\n{joined[:3600]}"
                )

            try:
                res = await hub.chat_fast_index([{"role": "user", "content": prompt}], max_tokens=768)
                parsed = extract_json_from_text(res["content"])
                summary = str(parsed.get("summary") or joined[:300])
                raw_edges = parsed.get("hyperedges") or []
            except Exception:
                summary = joined[:300]
                raw_edges = []

            edges_out = []
            for e in raw_edges[:5]:
                if not isinstance(e, dict):
                    continue
                edge_txt = json.dumps(e, ensure_ascii=False)
                etags = map_text_to_bridge_tags(edge_txt + " " + summary)
                edges_out.append(
                    {
                        "section_id": sec_id,
                        "chunk_indices": c_idxs,
                        "device_classes": sorted(set(etags["classes"] + union_tags["classes"])),
                        "stresses": sorted(set(etags["stresses"] + union_tags["stresses"])),
                        "params": sorted(set(etags["params"] + union_tags["params"])),
                        "raw": e,
                    }
                )
            if not edges_out and (union_tags["params"] or union_tags["stresses"]):
                edges_out.append(
                    {
                        "section_id": sec_id,
                        "chunk_indices": c_idxs,
                        "device_classes": union_tags["classes"],
                        "stresses": union_tags["stresses"],
                        "params": union_tags["params"],
                        "raw": {"mechanism": summary},
                    }
                )
            return sec_id, summary, edges_out

        batch_sz = 48
        for b in range(0, len(sec_ids), batch_sz):
            batch_res = await asyncio.gather(*[_process_section(sid) for sid in sec_ids[b : b + batch_sz]])
            for sid, summ, edges in batch_res:
                self.section_summaries[sid] = summ
                self.hyperedges.extend(edges)
            if (b // batch_sz) % 3 == 0:
                print(f"[BiBridge-{self.store.lang}] Mechanistic sections: {min(b+batch_sz, len(sec_ids))}/{len(sec_ids)}")

        # Embed section summaries
        if self.section_summaries:
            s_keys = list(self.section_summaries.keys())
            s_vecs = await hub.embed_texts([self.section_summaries[k] for k in s_keys])
            for k, v in zip(s_keys, s_vecs):
                self.section_summary_vecs[k] = v

        # Populate NetworkX Bipartite Coupling Graph over Bridge Nodes B = (C, P, S) <-> Hyperedges
        for h_idx, he in enumerate(self.hyperedges):
            h_node = f"HE:{h_idx}"
            self.bipartite_graph.add_node(h_node, kind="hyperedge", data=he)
            for dc in he["device_classes"]:
                self.bipartite_graph.add_edge(f"C:{dc}", h_node, weight=1.5)
            for st in he["stresses"]:
                self.bipartite_graph.add_edge(f"S:{st}", h_node, weight=1.3)
            for pm in he["params"]:
                self.bipartite_graph.add_edge(f"P:{pm}", h_node, weight=1.4)
            # Direct parameter-to-parameter coupling weights
            plist = he["params"]
            for i in range(len(plist)):
                for j in range(i + 1, len(plist)):
                    u, v = f"P:{plist[i]}", f"P:{plist[j]}"
                    prev_w = self.bipartite_graph[u][v]["weight"] if self.bipartite_graph.has_edge(u, v) else 0.0
                    self.bipartite_graph.add_edge(u, v, weight=prev_w + 1.0)

        if self.hyperedges:
            he_texts = [_format_hyperedge_text(he) for he in self.hyperedges]
            self.hyperedge_vecs = await hub.embed_texts(he_texts)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(
            pickle.dumps(
                {
                    "series_to_chunks": dict(self.series_to_chunks),
                    "doc_series_codes": dict(self.doc_series_codes),
                    "doc_device_classes": dict(self.doc_device_classes),
                    "section_summaries": self.section_summaries,
                    "section_summary_vecs": self.section_summary_vecs,
                    "hyperedges": self.hyperedges,
                    "hyperedge_vecs": self.hyperedge_vecs,
                    "bipartite_graph": self.bipartite_graph,
                }
            )
        )

    def resolve_instance_scope(self, query: str) -> Tuple[List[int], Set[str], List[str]]:
        """Resolve part number m in query to locked Normative Instance Subspace Omega(m)."""
        q_codes = extract_series_codes(query)
        matched_chunks: Set[int] = set()
        fn_matched_docs: Set[str] = set()
        body_matched_docs: Set[str] = set()

        for qc in q_codes:
            # Prefer documents whose filename explicitly matches the target part series (prevents sibling comparison-mention leakage)
            for did, idxs in self.store.doc_to_indices.items():
                if not idxs or self.store.chunks[idxs[0]].space not in ("normative_spec", "normative_datasheet"):
                    continue
                fn_codes = extract_series_codes(self.store.chunks[idxs[0]].filename)
                for fc in fn_codes:
                    if qc == fc or (len(qc) >= 4 and len(fc) >= 4 and (fc.startswith(qc) or qc.startswith(fc))):
                        fn_matched_docs.add(did)

            for idx_code, c_list in self.series_to_chunks.items():
                if qc == idx_code or (len(qc) >= 4 and len(idx_code) >= 4 and (idx_code.startswith(qc) or qc.startswith(idx_code))):
                    for ci in c_list:
                        did_c = self.store.chunks[ci].doc_id
                        # Exclude chunks belonging to a doc whose filename declares a conflicting series code
                        fn_c_codes = set(extract_series_codes(self.store.chunks[ci].filename))
                        if fn_c_codes and q_codes and not (set(q_codes) & fn_c_codes) and did_c not in fn_matched_docs:
                            continue
                        matched_chunks.add(ci)
                        body_matched_docs.add(did_c)

        matched_docs = fn_matched_docs if fn_matched_docs else body_matched_docs

        # Include universal space/military baseline standards (e.g. NASA EEE-INST-002, ECSS, MIL-STD-202, GJB599A)
        general_spec_docs = {
            self.store.chunks[i].doc_id
            for i in self.store.norm_indices
            if is_universal_baseline_standard(self.store.chunks[i].filename)
        }

        scoped_indices: Set[int] = set(matched_chunks)
        for did in matched_docs | general_spec_docs:
            scoped_indices.update(self.store.doc_to_indices[did])

        if not scoped_indices:
            return list(self.store.norm_indices), set(), q_codes

        return sorted(scoped_indices), matched_docs, q_codes

    def discover_coupled_mechanisms_and_params(
        self,
        query_vec: np.ndarray,
        device_classes: List[str],
        active_params: List[str],
        active_stresses: List[str],
        top_hyperedges: int = 8,
    ) -> Tuple[List[int], List[str], List[str], Dict[int, str]]:
        """Joint Dense-Semantic x Symbolic-Ontology traversal over Bipartite Causal Hypergraph:
        - Ranks hyperedges by continuous semantic similarity + ontology synergy (zero alphabetical tie-breaking),
        - Pinpoints the single best-matching chunk per activated hyperedge (no 4-chunk section flooding),
        - Extracts explicit LLM-mined coupled parameter terms and maps verified chunk indices -> grounded causal clues.
        """
        if not self.hyperedges:
            return [], [], [], {}

        he_scores: Dict[int, float] = {}
        coupled_param_scores: Dict[str, float] = defaultdict(float)

        q_flat = query_vec.reshape(-1)
        if self.hyperedge_vecs is not None and len(self.hyperedge_vecs) == len(self.hyperedges):
            sem_sims = self.hyperedge_vecs @ q_flat
        else:
            sem_sims = np.zeros(len(self.hyperedges), dtype=np.float32)

        c_set, p_set, s_set = set(device_classes), set(active_params), set(active_stresses)
        for h_idx, he in enumerate(self.hyperedges):
            he_classes = set(he["device_classes"])
            c_overlap = len(c_set & he_classes)
            # Strict Device-Ontology Guard: never cross-contaminate across incompatible component physics (e.g. IC metallization into Tantalum/Resistor)
            if c_set and c_overlap == 0:
                continue
            p_overlap = len(p_set & set(he["params"]))
            s_overlap = len(s_set & set(he["stresses"]))
            sem_val = float(sem_sims[h_idx])
            if (p_overlap == 0 and s_overlap == 0) or sem_val < 0.56:
                continue
            synergy = 0.08 if (c_overlap > 0 and p_overlap > 0 and s_overlap > 0) else 0.04
            score = sem_val + 0.14 * min(1, c_overlap) + 0.08 * min(2, p_overlap) + 0.07 * min(2, s_overlap) + synergy
            he_scores[h_idx] = score
            if sem_val >= 0.60 and c_overlap > 0 and (p_overlap > 0 or s_overlap > 0):
                for pm in he["params"]:
                    if pm not in p_set:
                        coupled_param_scores[pm] += max(0.0, score)

        top_hes = sorted(he_scores.items(), key=lambda x: x[1], reverse=True)[:top_hyperedges]
        cand_mech_chunks: List[int] = []
        chunk_to_clue: Dict[int, str] = {}
        raw_coupled_terms: List[str] = []
        seen_c: Set[int] = set()

        for h_idx, _ in top_hes:
            he = self.hyperedges[h_idx]
            c_idxs = he.get("chunk_indices") or []
            if not c_idxs:
                continue
            # Pinpoint the single highest-similarity chunk within this hyperedge's section
            best_ci = max(c_idxs, key=lambda ci: float(self.store.embeddings[ci] @ q_flat))
            if best_ci not in seen_c:
                seen_c.add(best_ci)
                cand_mech_chunks.append(best_ci)

            ch = self.store.chunks[best_ci]
            raw_m = he.get("raw") or {}
            cp_raw = [str(x).strip() for x in (raw_m.get("coupled_params") or []) if str(x).strip()]
            for term in cp_raw[:3]:
                if term not in raw_coupled_terms:
                    raw_coupled_terms.append(term)
            fm = str(raw_m.get("failure_mode") or "").strip()
            mech = str(raw_m.get("mechanism") or "").strip()
            if (mech or fm) and best_ci not in chunk_to_clue:
                cp_str = f" | Coupled Parameters: {', '.join(cp_raw[:4])}" if cp_raw else ""
                chunk_to_clue[best_ci] = f"- [{ch.doc_id}, Page {ch.page}] {fm + ': ' if fm else ''}{mech}{cp_str}"

        new_coupled_params = [
            pm for pm, _ in sorted(coupled_param_scores.items(), key=lambda x: x[1], reverse=True)[:2]
        ]
        return cand_mech_chunks, new_coupled_params, [], chunk_to_clue
