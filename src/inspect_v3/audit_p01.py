"""P01 Data Audit, H2 Low-Cost Falsification Pre-Screen, Dedup & Source-Cluster Split.

Strictly offline, zero-GPU, zero-LLM implementation.
- Preserves all legacy `76afa3c` files and outputs untouched.
- Never uses an LLM to impersonate human experts; all human review columns stay `pending`.
- Strictly strips gold labels, reference answers, and model predictions from blind review packs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from src.indexing.bi_bridge_index import MULTI_MODEL_CATALOGS, is_universal_baseline_standard

ID_CYCLE = ["Fail", "Pass", "Fail", "Derating_Violation", "Pass"]
REVIEW_TEMPLATE_COLS = [
    "masked_id",
    "source_group",
    "language",
    "reviewer_id",
    "applicable_clause_ids",
    "required_condition",
    "op",
    "limit_value",
    "unit",
    "alternative_proof_groups",
    "procedure_status",
    "item_verdict",
    "lot_verdict",
    "missing_fields",
    "reason",
    "reviewed_at",
]
CHANGES_TEMPLATE_COLS = [
    "old_id",
    "new_masked_id",
    "query_sha256",
    "source_hash",
    "old_label",
    "new_label",
    "change_reason",
    "dispute",
    "resolution",
    "review_status",
    "version",
]
H2_QUEUE_COLS = [
    "review_id",
    "legacy_id",
    "benchmark_path",
    "line_1based",
    "query_sha256",
    "review_status",
    "cluster",
    "route",
    "unique_target",
    "target_parameter",
    "required_conditions",
    "norm_proof_sets",
    "mech_proof_sets",
    "known_shortcut",
    "reviewer_a",
    "reviewer_b",
    "adjudication",
    "notes",
]

# Deterministic regex probes for P01 audit & H2 diagnostic pre-screen (NOT model predictions)
_EXPLICIT_PARAM_LIST_RE = re.compile(
    r"(?:含|包括|如|例如|以及|及其|例如但不限于|including|such\s+as|e\.g\.|namely|specifically)\s*[^。？?.;；]{2,80}"
    r"(?:电容量|损耗角正切|tan\s*δ|tg\s*δ|ESR|漏电流|绝缘电阻|耐电压|介质耐压|击穿电压|接触电阻|阻值变化|温度系数|TCR|降额|浪涌|纹波|驻波比|插入损耗|分离力|密封|漏率|CTR|隔离电压|"
    r"capacitance|dissipation\s+factor|leakage|insulation\s+resistance|dielectric|breakdown|contact\s+resistance|derating|ripple|surge|vswr|insertion\s+loss|hermetic|thermal\s+resistance|ctr)",
    re.IGNORECASE,
)
_CLAUSE3_SPLIT_RE = re.compile(r"(?:\(3\)|（3）|3\)|第三|3\.)(.+)$", re.DOTALL)
_PARAM_KEYWORDS = [
    ("dc_leakage", r"漏电流|leakage\s+current|dcl|reverse\s+current"),
    ("df_esr", r"损耗角正切|tan\s*δ|tg\s*δ|dissipation\s+factor|\besr\b"),
    ("capacitance", r"电容量|容量变化|Δc/c|capacitance"),
    ("insulation_res", r"绝缘电阻|insulation\s+resistance|\bir\b"),
    ("dwv_breakdown", r"耐电压|介质耐压|击穿电压|耐射频高电位|dielectric\s+withstand|breakdown\s+voltage|\bdwv\b"),
    ("resistance_drift", r"阻值变化|电阻变化|阻值漂移|Δr|resistance\s+change|resistance\s+drift"),
    ("tcr_freq_temp", r"温度系数|频率温度稳定|tcr|ppm/"),
    ("derating", r"降额|降功耗|类别电压|额定功率|温升|热阻|derating|category\s+voltage|thermal\s+resistance"),
    ("surge_ripple", r"浪涌|纹波电流|短时过载|脉冲|surge|ripple\s+current|overload"),
    ("contact_vswr_seal", r"接触电阻|驻波比|插入损耗|分离力|插拔|密封|漏率|contact\s+resistance|vswr|insertion\s+loss|mating|hermetic|seal|leak\s+rate"),
    ("ctr_semi", r"电流传输比|隔离电压|正向压降|饱和压降|关断损耗|\bctr\b|isolation\s+voltage|vce|rds\(on\)"),
    ("mech_solder", r"引出端强度|可焊性|耐焊接热|气密性|外形尺寸|terminal\s+strength|solderability|resistance\s+to\s+soldering|dimension"),
]
_XREF_RE = re.compile(
    r"(?:见\s*表\s*\d+|表\s*\d+|续表\s*\d+|见\s*图\s*\d+|见\s*第?\s*\d+(?:\.\d+)+|按\s*第?\s*\d+(?:\.\d+)+|符合\s*第?\s*\d+(?:\.\d+)+|第\s*\d+(?:\.\d+)+\s*条|"
    r"see\s+Table\s+[\dA-Z-]+|Table\s+[\dA-Z-]+|Figure\s+[\dA-Z-]+|Section\s+\d+(?:\.\d+)*|paragraph\s+\d+(?:\.\d+)*|per\s+\d+(?:\.\d+)+|refer\s+to)",
    re.IGNORECASE,
)
_XREF_TARGET_NUM_RE = re.compile(
    r"(?:表|Table|图|Figure|Section|paragraph|条)\s*([IVX]+|\d+(?:\.\d+)*[A-Z]?)",
    re.IGNORECASE,
)
_UNIT_RISK_RE = re.compile(
    r"(?:μA|uA|mA|nA|pF|nF|μF|uF|mΩ|kΩ|MΩ|GΩ|mohm|kohm|Mohm|Gohm|μs|ms|ppm|dB|MHz|GHz|kHz|Vrms|Vdc|Vac|mil|inch|in\.|mm)",
    re.IGNORECASE,
)
_MULT_PCT_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*%|初始(?:极限|测量|要求)?值的?\s*\d+(?:\.\d+)?|表\s*\d+.*?\d+(?:\.\d+)?%|"
    r"\d+(?:\.\d+)?\s*倍|0\.0\d+\s*[×x*]?\s*C|125%|200%|120%|30%|50%|70%|80%|times\s+initial|percent\s+of\s+initial|multiplier)",
    re.IGNORECASE,
)
_PHASE_COND_RE = re.compile(
    r"(?:初测|复测|恢复|最终测量|试验后|试验前|海平面|低气压|常温|高温|低温|25\s*[°℃]|85\s*[°℃]|125\s*[°℃]|"
    r"耐湿|稳态湿热|寿命|耐久性|老炼|温度冲击|温度循环|正弦振动|高频振动|随机振动|短时过载|"
    r"initial|post[- ]|after\s+|before\s+|sea\s+level|low\s+pressure|barometric|room\s+temp|high\s+temp|"
    r"moisture|damp\s+heat|life\s+test|endurance|burn[- ]in|thermal\s+shock|vibration|short[- ]time\s+overload)",
    re.IGNORECASE,
)
_INSUFF_CUE_RE = re.compile(
    r"(?:无法确认|证据不足|未给出|缺失|无该型号|未明确|不可判定|avoid\s+making\s+a\s+definitive|insufficient\s+evidence|not\s+specified|missing\s+limit|cannot\s+verify|unverifiable)",
    re.IGNORECASE,
)
_STD_LABEL_RE = re.compile(r"\b(Pass|Fail|Derating_Violation|Insufficient_Evidence)\b")


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8-sig") as f:
        for idx, line in enumerate(f, 1):
            s = line.strip()
            if s:
                obj = json.loads(s)
                obj["_line_1based"] = idx
                rows.append(obj)
    return rows


def write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize_for_dedup(text: str) -> str:
    s = (text or "").lower()
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[，。！？、；：“”‘’（）()\[\]【】,.!?;:\"'`~—–\-_/]", "", s)
    return s


def char_ngrams(norm_text: str, n: int = 4) -> Set[str]:
    if len(norm_text) <= n:
        return {norm_text} if norm_text else set()
    return {norm_text[i : i + n] for i in range(len(norm_text) - n + 1)}


def jaccard_sim(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def detect_param_tags(text: str) -> Set[str]:
    hits: Set[str] = set()
    for name, pat in _PARAM_KEYWORDS:
        if re.search(pat, text or "", re.IGNORECASE):
            hits.add(name)
    return hits


def load_doc_page_text_cache(parsed_root: Path) -> Tuple[Dict[Tuple[str, int], str], Dict[str, str]]:
    """Load verbatim page text from doc_structured.json for deterministic cross-reference inspection."""
    page_text: Dict[Tuple[str, int], List[str]] = defaultdict(list)
    doc_filenames: Dict[str, str] = {}
    for lang in ("zh", "en"):
        lang_dir = parsed_root / lang
        if not lang_dir.exists():
            continue
        for doc_dir in sorted(lang_dir.iterdir()):
            sf = doc_dir / "doc_structured.json"
            if not sf.is_file():
                continue
            doc = json.loads(sf.read_text(encoding="utf-8"))
            did = str(doc.get("doc_id") or doc_dir.name)
            doc_filenames[did] = str(doc.get("filename") or did)
            for blk in doc.get("blocks") or []:
                pg = int(blk.get("page", 0))
                parts = []
                for field in ("content", "text", "caption", "footnote", "vlm_transcription"):
                    val = blk.get(field)
                    if isinstance(val, str) and val.strip():
                        parts.append(val.strip())
                if parts:
                    page_text[(did, pg)].append("\n".join(parts))
    return {k: "\n".join(v) for k, v in page_text.items()}, doc_filenames


def load_traces_map(traces_dir: Path, method_name: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for lang in ("zh", "en"):
        tf = traces_dir / f"{lang}_{method_name}.jsonl"
        if tf.is_file():
            for r in read_jsonl(tf):
                out[r["sample_id"]] = r
    return out


def chunks_cover_page(chunks: List[Dict[str, Any]], doc_id: str, page: int, tol: int = 0) -> bool:
    for r in chunks:
        if r.get("doc_id") == doc_id:
            pages = r.get("pages_spanned") or [r.get("page", -999)]
            if any(abs(int(p) - int(page)) <= tol for p in pages):
                return True
    return False


class UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb

    def groups(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = defaultdict(list)
        for x in sorted(self.parent):
            out[self.find(x)].append(x)
        return dict(out)


def run_p01_audit(
    repo_root: Path,
    pack_dir: Path,
    out_root: Path,
    seed: int = 20261217,
    lang_filter: str = "all",
    limit: int = 0,
) -> Dict[str, Any]:
    """Execute complete P01 data audit, H2 blind review & diagnostic pre-screen, dedup, and cluster split."""
    p01_dir = out_root / "p01"
    h2_dir = p01_dir / "h2_blind_review"
    f450_dir = p01_dir / "full450_audit"
    split_dir = p01_dir / "splits"
    for d in (h2_dir, f450_dir, split_dir):
        d.mkdir(parents=True, exist_ok=True)

    bench_dir = repo_root / "datasets" / "benchmark"
    v10_dir = bench_dir / "v1_0_original"
    parsed_root = repo_root / "datasets" / "parsed_corpus"
    results_dir = repo_root / "results"
    traces_dir = results_dir / "raw_traces"

    # 1. Load v1.1 (current) and v1.0 (archived) benchmarks
    langs = ("zh", "en") if lang_filter == "all" else (lang_filter,)
    items_v11: List[Dict[str, Any]] = []
    for lg in langs:
        bpath = bench_dir / f"inspect_rag_bench_{lg}.jsonl"
        for obj in read_jsonl(bpath):
            obj["_bench_rel"] = f"datasets/benchmark/inspect_rag_bench_{lg}.jsonl"
            obj["_qsha"] = sha256_text(obj["query"])
            obj["_masked_id"] = "q_" + obj["_qsha"][:12]
            src_sig = json.dumps(
                {"norm": obj.get("gold_norm_pages") or [], "mech": obj.get("gold_mech_pages") or []},
                sort_keys=True,
            )
            obj["_source_hash"] = sha256_text(src_sig)[:16]
            items_v11.append(obj)
    if limit > 0:
        items_v11 = items_v11[:limit]

    by_id: Dict[str, Dict[str, Any]] = {x["sample_id"]: x for x in items_v11}
    by_qsha: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for x in items_v11:
        by_qsha[x["_qsha"]].append(x)

    items_v10: List[Dict[str, Any]] = []
    for lg in ("zh", "en"):
        p10 = v10_dir / f"inspect_rag_bench_{lg}.jsonl"
        if p10.is_file():
            for obj in read_jsonl(p10):
                obj["_qsha"] = sha256_text(obj["query"])
                items_v10.append(obj)

    v10_by_qsha: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    v10_by_src: Dict[Tuple[str, str, str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    for o in items_v10:
        v10_by_qsha[o["_qsha"]].append(o)
        gn = o.get("gold_norm_pages") or []
        if gn:
            key = (o["lang"], o["tier"], str(o.get("part_number") or "").strip(), str(gn[0][0]), int(gn[0][1]))
            v10_by_src[key].append(o)

    # Load v1.1 changelog if present
    changelog_rows: List[Dict[str, Any]] = []
    cl_path = bench_dir / "v1_1_audit_changelog.jsonl"
    if cl_path.is_file():
        changelog_rows = read_jsonl(cl_path)

    # Load parsed doc page texts & filenames
    page_text, doc_filenames = load_doc_page_text_cache(parsed_root)

    # 2. Load external audit76 artifacts & align by query_sha256
    fp17_by_qsha: Dict[str, Dict[str, Any]] = {}
    fp17_by_id: Dict[str, Dict[str, Any]] = {}
    fp17_path = pack_dir / "audit76" / "17项误放行复核.csv"
    if fp17_path.is_file():
        with fp17_path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                sid = (r.get("题号") or "").strip()
                fp17_by_id[sid] = r
                if sid in by_id:
                    fp17_by_qsha[by_id[sid]["_qsha"]] = r

    screen87_by_qsha: Dict[str, Dict[str, Any]] = {}
    screen87_by_id: Dict[str, Dict[str, Any]] = {}
    screen87_path = pack_dir / "audit76" / "out" / "screen.csv"
    if screen87_path.is_file():
        with screen87_path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                sid = (r.get("id") or "").strip()
                screen87_by_id[sid] = r
                if sid in by_id:
                    screen87_by_qsha[by_id[sid]["_qsha"]] = r

    # Optional BM25 probe h3.csv lookup (purely diagnostic cross-reference)
    bm25_h3_by_id: Dict[str, Dict[str, Any]] = {}
    bm25_h3_path = pack_dir / "bm25_probe_out" / "h3.csv"
    if bm25_h3_path.is_file():
        with bm25_h3_path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                sid = (r.get("sample_id") or r.get("id") or "").strip()
                if sid:
                    bm25_h3_by_id[sid] = r

    # 3. Judge Anchoring Verification across all 8,550 rows of results/evaluated_samples.jsonl
    eval_path = results_dir / "evaluated_samples.jsonl"
    judge_by_method: Dict[str, Counter] = defaultdict(Counter)
    judge_by_sample: Dict[str, Counter] = defaultdict(Counter)
    total_eval_rows = 0
    if eval_path.is_file():
        for row in read_jsonl(eval_path):
            total_eval_rows += 1
            m = str(row.get("method_name") or "")
            sid = str(row.get("sample_id") or "")
            j = row.get("judge_raw_json") or {}
            judge_by_method[m]["n"] += 1
            judge_by_sample[sid]["n"] += 1
            four_match = (
                j.get("coupled_param_precision") == 0.8
                and j.get("coupled_param_recall") == 0.75
                and j.get("mechanistic_coherence_1to5") == 4
                and j.get("faithfulness_0to1") == 0.92
            )
            if four_match:
                judge_by_method[m]["four_values_equal"] += 1
                judge_by_sample[sid]["four_values_equal"] += 1
                if j.get("keypoint_hits") == [1, 0, 1, 1, 0] and j.get("threshold_exact_match") == 1:
                    judge_by_method[m]["whole_example_equal"] += 1
                    judge_by_sample[sid]["whole_example_equal"] += 1
            kph = j.get("keypoint_hits")
            if sid in by_id and isinstance(kph, list):
                expected_k = len(by_id[sid].get("atomic_keypoints") or [])
                if len(kph) != expected_k:
                    judge_by_method[m]["keypoint_count_mismatch"] += 1
                    judge_by_sample[sid]["keypoint_count_mismatch"] += 1

    judge_audit_rows = [
        {
            "method": m,
            "n": c["n"],
            "four_values_equal": c["four_values_equal"],
            "four_values_equal_pct": round(100.0 * c["four_values_equal"] / max(1, c["n"]), 2),
            "whole_example_equal": c["whole_example_equal"],
            "keypoint_count_mismatch": c["keypoint_count_mismatch"],
        }
        for m, c in sorted(judge_by_method.items())
    ]
    write_csv(
        f450_dir / "judge_anchoring_by_method.csv",
        ["method", "n", "four_values_equal", "four_values_equal_pct", "whole_example_equal", "keypoint_count_mismatch"],
        judge_audit_rows,
    )

    # 4. Near-Duplicate & Exact-Duplicate Analysis across all 450 items
    norm_texts = {x["sample_id"]: normalize_for_dedup(x["query"]) for x in items_v11}
    ngram_sets = {sid: char_ngrams(nt, 4) for sid, nt in norm_texts.items()}

    dedup_pairs: List[Dict[str, Any]] = []
    near_dup_uf = UnionFind([x["sample_id"] for x in items_v11])
    max_jacc_by_id: Dict[str, float] = defaultdict(float)

    n_items = len(items_v11)
    for i in range(n_items):
        xi = items_v11[i]
        si = xi["sample_id"]
        gni = xi.get("gold_norm_pages") or []
        p1i = (str(gni[0][0]), int(gni[0][1])) if gni else ("", -1)
        for j in range(i + 1, n_items):
            xj = items_v11[j]
            if xi["lang"] != xj["lang"]:
                continue
            sj = xj["sample_id"]
            gnj = xj.get("gold_norm_pages") or []
            p1j = (str(gnj[0][0]), int(gnj[0][1])) if gnj else ("", -1)
            sim = jaccard_sim(ngram_sets[si], ngram_sets[sj])
            same_anchor = (p1i == p1j) and (str(xi.get("part_number") or "").strip().lower() == str(xj.get("part_number") or "").strip().lower())
            exact_dup = norm_texts[si] == norm_texts[sj]
            if exact_dup or sim >= 0.55 or (same_anchor and sim >= 0.35):
                max_jacc_by_id[si] = max(max_jacc_by_id[si], sim)
                max_jacc_by_id[sj] = max(max_jacc_by_id[sj], sim)
                if exact_dup or sim >= 0.55:
                    near_dup_uf.union(si, sj)
                dedup_pairs.append(
                    {
                        "id_a": si,
                        "id_b": sj,
                        "lang": xi["lang"],
                        "exact_norm_dup": int(exact_dup),
                        "char4_jaccard": round(sim, 4),
                        "same_part_and_p1": int(same_anchor),
                        "label_a": xi.get("gold_compliance_label", ""),
                        "label_b": xj.get("gold_compliance_label", ""),
                        "opposite_labels": int(xi.get("gold_compliance_label") != xj.get("gold_compliance_label")),
                        "part_a": xi.get("part_number", ""),
                        "part_b": xj.get("part_number", ""),
                        "p1_a": f"{p1i[0]}:p{p1i[1]}",
                        "p1_b": f"{p1j[0]}:p{p1j[1]}",
                    }
                )

    dedup_pairs.sort(key=lambda r: (-r["exact_norm_dup"], -r["char4_jaccard"], r["id_a"], r["id_b"]))
    write_csv(
        f450_dir / "dedup_report.csv",
        [
            "id_a",
            "id_b",
            "lang",
            "exact_norm_dup",
            "char4_jaccard",
            "same_part_and_p1",
            "label_a",
            "label_b",
            "opposite_labels",
            "part_a",
            "part_b",
            "p1_a",
            "p1_b",
        ],
        dedup_pairs,
    )
    near_dup_groups = near_dup_uf.groups()
    sid_to_nd_group: Dict[str, str] = {}
    multi_nd_groups = 0
    for root_id, members in near_dup_groups.items():
        if len(members) > 1:
            multi_nd_groups += 1
        for m_id in members:
            sid_to_nd_group[m_id] = f"nd_{root_id}" if len(members) > 1 else ""

    dedup_summary = {
        "total_items_scanned": n_items,
        "exact_normalized_duplicate_pairs": sum(r["exact_norm_dup"] for r in dedup_pairs),
        "high_similarity_pairs_ge_0_55": sum(1 for r in dedup_pairs if r["char4_jaccard"] >= 0.55),
        "same_part_p1_pairs_ge_0_35": sum(1 for r in dedup_pairs if r["same_part_and_p1"] and r["char4_jaccard"] >= 0.35),
        "opposite_label_near_dup_pairs": sum(r["opposite_labels"] for r in dedup_pairs),
        "near_duplicate_clusters_size_gt1": multi_nd_groups,
    }
    (f450_dir / "dedup_summary.json").write_text(json.dumps(dedup_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. Source-Cluster Connected-Component Grouping & Leak-Free Split (Group FIRST, Counterfactuals LATER!)
    # Primary cluster rule: union items sharing primary normative doc OR any non-universal normative doc OR near-dup edge (>=0.55)
    uf_primary = UnionFind([x["sample_id"] for x in items_v11])
    doc_to_sids: Dict[str, List[str]] = defaultdict(list)
    non_univ_doc_to_sids: Dict[str, List[str]] = defaultdict(list)
    mech_doc_to_sids: Dict[str, List[str]] = defaultdict(list)
    univ_docs_used: Dict[str, int] = Counter()

    for x in items_v11:
        sid = x["sample_id"]
        gdocs = x.get("gold_norm_docs") or [d for d, _ in (x.get("gold_norm_pages") or [])]
        primary_doc = str(gdocs[0]) if gdocs else "UNKNOWN"
        doc_to_sids[primary_doc].append(sid)
        for gd in set(gdocs):
            fn = doc_filenames.get(str(gd), "")
            if is_universal_baseline_standard(fn):
                univ_docs_used[str(gd)] += 1
            else:
                non_univ_doc_to_sids[str(gd)].append(sid)
        for md in set(x.get("gold_mech_docs") or []):
            mech_doc_to_sids[str(md)].append(sid)

    # Link by primary_doc (always!)
    for d, sids in doc_to_sids.items():
        for k in range(1, len(sids)):
            uf_primary.union(sids[0], sids[k])
    # Link by any shared non-universal normative doc
    for d, sids in non_univ_doc_to_sids.items():
        for k in range(1, len(sids)):
            uf_primary.union(sids[0], sids[k])
    # Link near-duplicate pairs (>= 0.55) so duplicates never split across partitions
    for r in dedup_pairs:
        if r["exact_norm_dup"] or r["char4_jaccard"] >= 0.55:
            uf_primary.union(r["id_a"], r["id_b"])

    # Also build sensitivity clustering that merges universal standards too
    uf_with_univ = UnionFind([x["sample_id"] for x in items_v11])
    for x in items_v11:
        uf_with_univ.union(x["sample_id"], uf_primary.find(x["sample_id"]))
    univ_doc_to_sids: Dict[str, List[str]] = defaultdict(list)
    for x in items_v11:
        for gd in set(x.get("gold_norm_docs") or []):
            if is_universal_baseline_standard(doc_filenames.get(str(gd), "")):
                univ_doc_to_sids[str(gd)].append(x["sample_id"])
    for d, sids in univ_doc_to_sids.items():
        for k in range(1, len(sids)):
            uf_with_univ.union(sids[0], sids[k])

    primary_clusters_raw = uf_primary.groups()
    sid_to_cluster: Dict[str, str] = {}
    cluster_meta: List[Dict[str, Any]] = []
    for c_idx, (root_sid, sids) in enumerate(
        sorted(primary_clusters_raw.items(), key=lambda kv: (-len(kv[1]), kv[0])), 1
    ):
        cid = f"C{c_idx:03d}"
        for s in sids:
            sid_to_cluster[s] = cid
        langs_c = sorted({by_id[s]["lang"] for s in sids})
        docs_c = sorted({str((by_id[s].get("gold_norm_docs") or [""])[0]) for s in sids})
        fams_c = sorted({str(by_id[s].get("component_family") or "") for s in sids})
        tiers_c = Counter(by_id[s]["tier"] for s in sids)
        is_cat = any(d in MULTI_MODEL_CATALOGS for d in docs_c)
        cluster_meta.append(
            {
                "cluster_id": cid,
                "n_items": len(sids),
                "langs": "|".join(langs_c),
                "primary_docs": "|".join(docs_c),
                "is_multi_model_catalog": int(is_cat),
                "component_families": "|".join(fams_c),
                "tier1": tiers_c["Tier-1"],
                "tier2": tiers_c["Tier-2"],
                "tier3": tiers_c["Tier-3"],
                "sample_ids": sids,
            }
        )

    # Deterministic stratified cluster assignment into dev_diagnostic (~45%), calibration (~20%), internal_holdout (~35%)
    rng = random.Random(seed)
    split_buckets: Dict[str, List[Dict[str, Any]]] = {
        "dev_diagnostic": [],
        "calibration": [],
        "internal_holdout": [],
    }
    split_counts = {k: {"zh": 0, "en": 0, "total": 0} for k in split_buckets}
    target_ratios = {"dev_diagnostic": 0.45, "calibration": 0.20, "internal_holdout": 0.35}

    # Assign largest clusters first (greedy balanced bin packing per language with deterministic tie-break)
    for lg in ("zh", "en"):
        lg_clusters = [c for c in cluster_meta if c["langs"] == lg]
        lg_total = sum(c["n_items"] for c in lg_clusters)
        # Shuffle clusters of equal size deterministically before descending sort
        rng.shuffle(lg_clusters)
        lg_clusters.sort(key=lambda c: (-c["n_items"], c["cluster_id"]))
        for cm in lg_clusters:
            best_bucket = min(
                split_buckets.keys(),
                key=lambda b: (split_counts[b][lg] / max(1, lg_total)) - target_ratios[b],
            )
            cm["assigned_split"] = best_bucket
            split_buckets[best_bucket].append(cm)
            split_counts[best_bucket][lg] += cm["n_items"]
            split_counts[best_bucket]["total"] += cm["n_items"]

    # Mixed-language clusters if any
    for cm in cluster_meta:
        if "assigned_split" not in cm:
            cm["assigned_split"] = "dev_diagnostic"
            split_buckets["dev_diagnostic"].append(cm)
            split_counts["dev_diagnostic"]["total"] += cm["n_items"]

    # Strict leak assertion: zero cluster, primary doc, or near-dup overlap across splits
    split_docs: Dict[str, Set[str]] = {b: set() for b in split_buckets}
    split_sids: Dict[str, Set[str]] = {b: set() for b in split_buckets}
    for cm in cluster_meta:
        b = cm["assigned_split"]
        for d in cm["primary_docs"].split("|"):
            if d:
                split_docs[b].add(d)
        split_sids[b].update(cm["sample_ids"])

    bucket_names = list(split_buckets.keys())
    for i in range(len(bucket_names)):
        for j in range(i + 1, len(bucket_names)):
            b1, b2 = bucket_names[i], bucket_names[j]
            assert not (split_docs[b1] & split_docs[b2]), f"Primary doc leak between {b1} and {b2}"
            assert not (split_sids[b1] & split_sids[b2]), f"Sample leak between {b1} and {b2}"

    for r in dedup_pairs:
        if r["exact_norm_dup"] or r["char4_jaccard"] >= 0.55:
            ba = next(cm["assigned_split"] for cm in cluster_meta if r["id_a"] in cm["sample_ids"])
            bb = next(cm["assigned_split"] for cm in cluster_meta if r["id_b"] in cm["sample_ids"])
            assert ba == bb, f"Near-duplicate leak across splits: {r['id_a']} ({ba}) vs {r['id_b']} ({bb})"

    write_csv(
        split_dir / "cluster_inventory.csv",
        [
            "cluster_id",
            "assigned_split",
            "n_items",
            "langs",
            "primary_docs",
            "is_multi_model_catalog",
            "component_families",
            "tier1",
            "tier2",
            "tier3",
        ],
        cluster_meta,
    )

    mech_cluster_sizes = {md: len(sids) for md, sids in sorted(mech_doc_to_sids.items(), key=lambda kv: -len(kv[1]))}
    split_payload = {
        "schema": "inspectrag-v3-cluster-split/1",
        "seed": seed,
        "important_protocol_note": (
            "All 450 legacy benchmark items were inspected in earlier rounds and are designated "
            "`development_diagnostic_only` per plan.json & docs/03_protocol.md. This leak-free cluster split "
            "isolates dev_diagnostic / calibration / internal_holdout for P02-P06 engineering & calibration; "
            "true confirmatory blind testing (P07) requires unseen specifications / TechDatasheetQA (P04) "
            "and newly authored blind counterfactual pairs."
        ),
        "n_items": len(items_v11),
        "n_primary_clusters": len(cluster_meta),
        "n_clusters_if_merging_universal_standards": len(uf_with_univ.groups()),
        "universal_standard_shared_counts": dict(univ_docs_used),
        "mechanistic_doc_cluster_sizes_sensitivity": mech_cluster_sizes,
        "split_summary": {
            b: {
                "n_clusters": len(split_buckets[b]),
                "n_items_total": split_counts[b]["total"],
                "n_zh": split_counts[b]["zh"],
                "n_en": split_counts[b]["en"],
            }
            for b in split_buckets
        },
        "zero_leakage_assertions_passed": True,
        "clusters": [
            {k: v for k, v in cm.items()}
            for cm in cluster_meta
        ],
    }
    (split_dir / "split.json").write_text(json.dumps(split_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 6. Part A: H2 185-Item Blind Review Materials & Low-Cost Falsification Pre-Screen
    queue_path = pack_dir / "nextplan" / "seeds" / "bridge_review_queue.csv"
    with queue_path.open(encoding="utf-8-sig", newline="") as f:
        queue_rows = list(csv.DictReader(f))

    bi_rag_traces = load_traces_map(traces_dir, "Bi-Bridge-RAG")
    bi_h2_traces = load_traces_map(traces_dir, "Bi-Bridge-Hops-2")

    h2_blind_pack: List[Dict[str, Any]] = []
    h2_admin_map: List[Dict[str, Any]] = []
    h2_reviewer_a_rows: List[Dict[str, Any]] = []
    h2_reviewer_b_rows: List[Dict[str, Any]] = []
    h2_adj_rows: List[Dict[str, Any]] = []
    h2_prescreen_rows: List[Dict[str, Any]] = []

    h2_route_counts = Counter()
    h2_prefix_cov_tol0 = 0
    h2_prefix_cov_tol1 = 0
    h2_prefix_drift_count = 0
    h2_query_explicit_count = 0
    h2_xref_count = 0
    h2_same_adj_page_count = 0

    for qr in queue_rows:
        sid = qr["legacy_id"]
        if sid not in by_id:
            continue
        item = by_id[sid]
        assert item["_qsha"] == qr["query_sha256"], f"SHA mismatch on H2 queue {sid}"
        assert item["tier"] == "Tier-3", f"Non-Tier-3 in H2 queue {sid}"

        rid = qr["review_id"]
        cid = sid_to_cluster[sid]
        gn = item.get("gold_norm_pages") or []
        gm = item.get("gold_mech_pages") or []
        p1_doc, p1_pg = (str(gn[0][0]), int(gn[0][1])) if len(gn) >= 1 else ("", -1)
        p2_doc, p2_pg = (str(gn[1][0]), int(gn[1][1])) if len(gn) >= 2 else ("", -1)

        # Strictly blinded review entry: ZERO gold answers, ZERO gold labels, ZERO model predictions!
        candidate_doc_ids = sorted(set(item.get("gold_norm_docs") or []) | set(item.get("gold_mech_docs") or []))
        h2_blind_pack.append(
            {
                "review_id": rid,
                "cluster": cid,
                "lang": item["lang"],
                "part_number": item.get("part_number", ""),
                "query": item["query"],
                "query_sha256": item["_qsha"],
                "source_documents_to_inspect": [
                    {"doc_id": d, "filename": doc_filenames.get(d, "")} for d in candidate_doc_ids
                ],
                "review_instructions": (
                    "Inspect the query and source documents independently without looking at legacy labels or model outputs. "
                    "Classify route into: direct | explicit_reference | mechanism_required | unresolved."
                ),
            }
        )
        h2_admin_map.append(
            {
                "review_id": rid,
                "legacy_id": sid,
                "masked_id": item["_masked_id"],
                "cluster": cid,
                "benchmark_path": qr["benchmark_path"],
                "line_1based": qr["line_1based"],
                "query_sha256": qr["query_sha256"],
            }
        )

        # Empty dual-review & adjudication rows (strictly pending, zero fabricated reviewer votes!)
        base_blank = {col: "" for col in H2_QUEUE_COLS}
        base_blank.update(
            {
                "review_id": rid,
                "legacy_id": "",  # Blinded in reviewer sheets; linkable via h2_admin_id_map.csv
                "benchmark_path": "",
                "line_1based": "",
                "query_sha256": qr["query_sha256"],
                "review_status": "pending",
                "cluster": cid,
            }
        )
        ra = dict(base_blank, reviewer_a="TBD_REVIEWER_A")
        rb = dict(base_blank, reviewer_b="TBD_REVIEWER_B")
        adj = dict(
            base_blank,
            legacy_id=sid,
            benchmark_path=qr["benchmark_path"],
            line_1based=qr["line_1based"],
            adjudication="pending",
        )
        h2_reviewer_a_rows.append(ra)
        h2_reviewer_b_rows.append(rb)
        h2_adj_rows.append(adj)

        # Deterministic diagnostic pre-screen signals (NOT human review!)
        q_txt = item["query"]
        m_c3 = _CLAUSE3_SPLIT_RE.search(q_txt)
        c3_txt = m_c3.group(1) if m_c3 else q_txt[-180:]
        c3_params = detect_param_tags(c3_txt)
        gold_coupled_txt = " ".join(str(x) for x in (item.get("gold_coupled_params") or []))
        gold_coupled_tags = detect_param_tags(gold_coupled_txt)
        q_explicit_list = bool(_EXPLICIT_PARAM_LIST_RE.search(q_txt))
        q_c3_overlap_gold = bool(c3_params & gold_coupled_tags)
        query_gives_param = q_explicit_list or q_c3_overlap_gold
        if query_gives_param:
            h2_query_explicit_count += 1

        p1_txt = page_text.get((p1_doc, p1_pg), "")
        p2_txt = page_text.get((p2_doc, p2_pg), "")
        xref_hits = _XREF_RE.findall(p1_txt)
        xref_nums = {m.upper() for m in _XREF_TARGET_NUM_RE.findall(p1_txt)}
        p2_nums = {m.upper() for m in _XREF_TARGET_NUM_RE.findall(p2_txt)}
        xref_shared = sorted(xref_nums & p2_nums)
        norm_direct_xref = bool(xref_hits) and (bool(xref_shared) or (p1_doc == p2_doc and len(xref_hits) >= 2))
        if norm_direct_xref:
            h2_xref_count += 1

        same_or_adj = (p1_doc == p2_doc) and (abs(p1_pg - p2_pg) <= 1)
        if same_or_adj:
            h2_same_adj_page_count += 1

        # Common prefix check from existing Bi-Bridge-RAG (hop<=2) and Bi-Bridge-Hops-2 traces
        tr_full = bi_rag_traces.get(sid) or {}
        tr_h2 = bi_h2_traces.get(sid) or {}
        prefix_full = [c for c in (tr_full.get("retrieved_chunks") or [])[:10] if int(c.get("hop", 99)) <= 2]
        prefix_h2 = [c for c in (tr_h2.get("retrieved_chunks") or [])[:10] if int(c.get("hop", 99)) <= 2]
        prefix_identical = [c.get("chunk_id") for c in prefix_full] == [c.get("chunk_id") for c in prefix_h2]
        if not prefix_identical:
            h2_prefix_drift_count += 1

        cov_tol0 = chunks_cover_page(prefix_full, p2_doc, p2_pg, tol=0)
        cov_tol1 = chunks_cover_page(prefix_full, p2_doc, p2_pg, tol=1)
        if cov_tol0:
            h2_prefix_cov_tol0 += 1
        if cov_tol1:
            h2_prefix_cov_tol1 += 1

        # Automated 4-way pre-screen categorization (diagnostic ONLY — human review remains pending!)
        if not p2_txt.strip() or not p1_txt.strip():
            diag_route = "unresolved"
        elif query_gives_param or same_or_adj:
            diag_route = "direct"
        elif norm_direct_xref:
            diag_route = "explicit_reference"
        else:
            diag_route = "mechanism_required"
        h2_route_counts[diag_route] += 1

        bm_row = bm25_h3_by_id.get(sid) or {}
        h2_prescreen_rows.append(
            {
                "review_id": rid,
                "legacy_id": sid,
                "lang": item["lang"],
                "cluster": cid,
                "p1": f"{p1_doc}:p{p1_pg}",
                "p2": f"{p2_doc}:p{p2_pg}",
                "mech_gold": f"{gm[0][0]}:p{gm[0][1]}" if gm else "",
                "same_or_adjacent_p1_p2": int(same_or_adj),
                "query_explicit_param_list": int(q_explicit_list),
                "query_clause3_overlaps_gold_param": int(q_c3_overlap_gold),
                "query_gives_target_param": int(query_gives_param),
                "p1_has_xref_regex": int(bool(xref_hits)),
                "p1_p2_shared_ref_tokens": "|".join(xref_shared[:5]),
                "norm_direct_xref_signal": int(norm_direct_xref),
                "common_prefix_covers_p2_tol0": int(cov_tol0),
                "common_prefix_covers_p2_tol1": int(cov_tol1),
                "prefix_identical_full_vs_hops2": int(prefix_identical),
                "bm25_probe_doc_scope_hit": bm_row.get("doc_scope_bm_q", ""),
                "diagnostic_prescreen_route": diag_route,
                "human_review_status": "pending",
            }
        )

    write_jsonl(h2_dir / "h2_blind_review_pack.jsonl", h2_blind_pack)
    write_csv(
        h2_dir / "h2_admin_id_map.csv",
        ["review_id", "legacy_id", "masked_id", "cluster", "benchmark_path", "line_1based", "query_sha256"],
        h2_admin_map,
    )
    write_csv(h2_dir / "h2_review_reviewer_a.csv", H2_QUEUE_COLS, h2_reviewer_a_rows)
    write_csv(h2_dir / "h2_review_reviewer_b.csv", H2_QUEUE_COLS, h2_reviewer_b_rows)
    write_csv(h2_dir / "h2_adjudication_blank.csv", H2_QUEUE_COLS, h2_adj_rows)
    write_csv(
        h2_dir / "h2_diagnostic_prescreen.csv",
        list(h2_prescreen_rows[0].keys()) if h2_prescreen_rows else ["review_id"],
        h2_prescreen_rows,
    )

    uncovered_tol0 = [r for r in h2_prescreen_rows if not r["common_prefix_covers_p2_tol0"]]
    uncovered_tol1 = [r for r in h2_prescreen_rows if not r["common_prefix_covers_p2_tol1"]]
    uncovered_tol0_mech_cand = [r for r in uncovered_tol0 if r["diagnostic_prescreen_route"] == "mechanism_required"]
    uncovered_tol1_mech_cand = [r for r in uncovered_tol1 if r["diagnostic_prescreen_route"] == "mechanism_required"]

    h2_feasibility = {
        "status": "automated_diagnostic_prescreen_only_human_review_pending",
        "queue_total": len(h2_prescreen_rows),
        "human_reviewed": 0,
        "human_confirmed_positives": 0,
        "human_pending": len(h2_prescreen_rows),
        "diagnostic_route_counts_all_185": dict(h2_route_counts),
        "signals_all_185": {
            "query_gives_target_param": h2_query_explicit_count,
            "same_or_adjacent_p1_p2": h2_same_adj_page_count,
            "norm_direct_xref_signal": h2_xref_count,
            "common_prefix_already_covers_p2_tol0": h2_prefix_cov_tol0,
            "common_prefix_already_covers_p2_tol1": h2_prefix_cov_tol1,
            "prefix_drift_full_vs_hops2": h2_prefix_drift_count,
        },
        "prefix_uncovered_funnel": {
            "uncovered_tol0_total": len(uncovered_tol0),
            "uncovered_tol0_by_diag_route": dict(Counter(r["diagnostic_prescreen_route"] for r in uncovered_tol0)),
            "uncovered_tol0_mechanism_required_candidates": len(uncovered_tol0_mech_cand),
            "uncovered_tol0_mech_cand_distinct_clusters": len({r["cluster"] for r in uncovered_tol0_mech_cand}),
            "uncovered_tol1_total": len(uncovered_tol1),
            "uncovered_tol1_by_diag_route": dict(Counter(r["diagnostic_prescreen_route"] for r in uncovered_tol1)),
            "uncovered_tol1_mechanism_required_candidates": len(uncovered_tol1_mech_cand),
            "uncovered_tol1_mech_cand_distinct_clusters": len({r["cluster"] for r in uncovered_tol1_mech_cand}),
        },
        "interpretation": (
            "These counts are deterministic pre-screening indicators ONLY and must NOT be treated as confirmed H2 positives. "
            "Independent dual human blind review over h2_blind_review_pack.jsonl is required before locking H2 eligible items."
        ),
    }
    (h2_dir / "h2_feasibility_summary.json").write_text(
        json.dumps(h2_feasibility, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 7. Part B: Unified 450-Item Audit Ledger, Version Mapping & Blind Review Templates
    mapping_rows: List[Dict[str, Any]] = []
    changes_rows: List[Dict[str, Any]] = []
    audit_ledger_rows: List[Dict[str, Any]] = []
    full450_blind_pack: List[Dict[str, Any]] = []
    rev450_a: List[Dict[str, Any]] = []
    rev450_b: List[Dict[str, Any]] = []
    rev450_adj: List[Dict[str, Any]] = []

    v10_exact_matched = 0
    v10_src_matched = 0
    v10_unmatched_new = 0
    id_cycle_matches = 0
    gold_label_counts = Counter()
    insuff_cue_cnt = 0
    unit_risk_cnt = 0
    mult_pct_cnt = 0
    phase_cond_cnt = 0
    ref_conflict_cnt = 0
    kp_multi_cnt = 0

    for item in items_v11:
        sid = item["sample_id"]
        qsha = item["_qsha"]
        mid = item["_masked_id"]
        shash = item["_source_hash"]
        cid = sid_to_cluster[sid]
        gn = item.get("gold_norm_pages") or []
        p1_doc, p1_pg = (str(gn[0][0]), int(gn[0][1])) if gn else ("", -1)
        gold_lbl = str(item.get("gold_compliance_label") or "")
        gold_label_counts[gold_lbl] += 1

        # Match to v1.0
        old_obj: Optional[Dict[str, Any]] = None
        match_type = "synthesized_or_repaired_v1_1"
        if qsha in v10_by_qsha:
            old_obj = v10_by_qsha[qsha][0]
            match_type = "exact_query_sha256"
            v10_exact_matched += 1
        else:
            src_key = (item["lang"], item["tier"], str(item.get("part_number") or "").strip(), p1_doc, p1_pg)
            if len(v10_by_src.get(src_key) or []) == 1:
                old_obj = v10_by_src[src_key][0]
                match_type = "unique_source_part_page"
                v10_src_matched += 1
            else:
                v10_unmatched_new += 1

        old_id = old_obj["sample_id"] if old_obj else ""
        old_lbl = str(old_obj.get("gold_compliance_label") or "") if old_obj else ""
        mapping_rows.append(
            {
                "v1_1_id": sid,
                "masked_id": mid,
                "v1_0_id": old_id,
                "match_type": match_type,
                "lang": item["lang"],
                "tier": item["tier"],
                "cluster": cid,
                "query_sha256": qsha,
                "source_hash": shash,
                "v1_0_label": old_lbl,
                "v1_1_label": gold_lbl,
                "label_changed": int(bool(old_lbl) and old_lbl != gold_lbl),
            }
        )
        changes_rows.append(
            {
                "old_id": old_id or sid,
                "new_masked_id": mid,
                "query_sha256": qsha,
                "source_hash": shash,
                "old_label": old_lbl or gold_lbl,
                "new_label": gold_lbl,
                "change_reason": f"v1.0->v1.1 ({match_type})" if old_id else "v1.1_new_or_repaired",
                "dispute": "",
                "resolution": "",
                "review_status": "pending",
                "version": "v1.1_to_v3_pending_review",
            }
        )

        # Link audit76 17 false-pass & 87 screen alerts by query_sha256
        fp_rec = fp17_by_qsha.get(qsha)
        sc_rec = screen87_by_qsha.get(qsha)

        # Uniform deterministic checks across all 450 items
        num_suffix = sid.rsplit("_", 1)[-1]
        cyc_hit = num_suffix.isdigit() and gold_lbl == ID_CYCLE[(int(num_suffix) - 1) % 5]
        if cyc_hit:
            id_cycle_matches += 1

        q_and_t = f"{item['query']} {item.get('gold_threshold_value', '')}"
        has_unit = bool(_UNIT_RISK_RE.search(q_and_t))
        has_mult = bool(_MULT_PCT_RE.search(q_and_t))
        has_phase = bool(_PHASE_COND_RE.search(q_and_t))
        insuff_cue = bool(_INSUFF_CUE_RE.search(q_and_t)) and gold_lbl in ("Pass", "Fail")
        if has_unit:
            unit_risk_cnt += 1
        if has_mult:
            mult_pct_cnt += 1
        if has_phase:
            phase_cond_cnt += 1
        if insuff_cue:
            insuff_cue_cnt += 1

        ref_labels = sorted(set(_STD_LABEL_RE.findall(str(item.get("reference_answer") or ""))))
        kp_labels = sorted(set(_STD_LABEL_RE.findall("\n".join(item.get("atomic_keypoints") or []))))
        ref_conf = (len(ref_labels) == 1) and (ref_labels[0] != gold_lbl)
        kp_multi = len(kp_labels) > 1
        if ref_conf:
            ref_conflict_cnt += 1
        if kp_multi:
            kp_multi_cnt += 1

        jc = judge_by_sample.get(sid, Counter())
        assigned_split = next(cm["assigned_split"] for cm in cluster_meta if cm["cluster_id"] == cid)

        ledger_entry = {
            "masked_id": mid,
            "legacy_id": sid,
            "v1_0_id": old_id,
            "lang": item["lang"],
            "tier": item["tier"],
            "cluster": cid,
            "assigned_split": assigned_split,
            "component_family": item.get("component_family", ""),
            "part_number": item.get("part_number", ""),
            "primary_norm_doc": p1_doc,
            "primary_norm_page": p1_pg,
            "gold_label_v1_1": gold_lbl,
            "query_sha256": qsha,
            "source_hash": shash,
            "in_audit76_17_false_pass": int(fp_rec is not None),
            "audit76_17_category": (fp_rec.get("初步归类") if fp_rec else "") or "",
            "in_audit76_87_screen": int(sc_rec is not None),
            "audit76_screen_flags": (
                "|".join(
                    k
                    for k in ("reference_flag", "keypoints_flag", "threshold_check", "changelog_check")
                    if sc_rec and str(sc_rec.get(k)) == "1"
                )
                if sc_rec
                else ""
            ),
            "judge_4val_anchor_of_19": jc["four_values_equal"],
            "judge_whole_example_of_19": jc["whole_example_equal"],
            "judge_kp_mismatch_of_19": jc["keypoint_count_mismatch"],
            "has_unit_risk": int(has_unit),
            "has_multiplier_pct_risk": int(has_mult),
            "has_test_phase_condition_risk": int(has_phase),
            "id_cycle_match": int(cyc_hit),
            "insuff_cue_with_pass_fail_gold": int(insuff_cue),
            "ref_label_conflict": int(ref_conf),
            "kp_multi_label_flag": int(kp_multi),
            "near_dup_group": sid_to_nd_group.get(sid, ""),
            "near_dup_max_jaccard": round(max_jacc_by_id.get(sid, 0.0), 4),
            "human_review_status": "pending",
        }
        audit_ledger_rows.append(ledger_entry)

        # Strictly blinded 450-item review pack (NO gold_label, NO reference_answer, NO model outputs)
        cand_docs = sorted(set(item.get("gold_norm_docs") or []) | set(item.get("gold_mech_docs") or []))
        full450_blind_pack.append(
            {
                "masked_id": mid,
                "source_group": cid,
                "language": item["lang"],
                "part_number": item.get("part_number", ""),
                "query": item["query"],
                "query_sha256": qsha,
                "source_documents_to_inspect": [
                    {"doc_id": d, "filename": doc_filenames.get(d, "")} for d in cand_docs
                ],
            }
        )
        blank_rev = {c: "" for c in REVIEW_TEMPLATE_COLS}
        blank_rev.update({"masked_id": mid, "source_group": cid, "language": item["lang"]})
        rev450_a.append(dict(blank_rev, reviewer_id="TBD_REVIEWER_A"))
        rev450_b.append(dict(blank_rev, reviewer_id="TBD_REVIEWER_B"))
        rev450_adj.append(dict(blank_rev, reviewer_id="TBD_ADJUDICATOR"))

    write_csv(
        f450_dir / "question_version_mapping.csv",
        list(mapping_rows[0].keys()) if mapping_rows else ["v1_1_id"],
        mapping_rows,
    )
    write_csv(f450_dir / "changes_450_working.csv", CHANGES_TEMPLATE_COLS, changes_rows)
    write_csv(
        f450_dir / "audit450_unified_ledger.csv",
        list(audit_ledger_rows[0].keys()) if audit_ledger_rows else ["masked_id"],
        audit_ledger_rows,
    )
    write_jsonl(out_root / "audit.jsonl", audit_ledger_rows)
    write_jsonl(f450_dir / "full450_blind_review_pack.jsonl", full450_blind_pack)
    write_csv(f450_dir / "review_450_reviewer_a.csv", REVIEW_TEMPLATE_COLS, rev450_a)
    write_csv(f450_dir / "review_450_reviewer_b.csv", REVIEW_TEMPLATE_COLS, rev450_b)
    write_csv(f450_dir / "review_450_adjudication.csv", REVIEW_TEMPLATE_COLS, rev450_adj)

    # Overlap between 17 false-pass and 87 screen alerts
    fp17_qshas = set(fp17_by_qsha.keys())
    sc87_qshas = set(screen87_by_qsha.keys())

    total_4val = sum(c["four_values_equal"] for c in judge_by_method.values())
    total_whole = sum(c["whole_example_equal"] for c in judge_by_method.values())
    total_kpmis = sum(c["keypoint_count_mismatch"] for c in judge_by_method.values())

    # Write concise holdout recommendation markdown
    holdout_md = f"""# P01 来源簇隔离拆分与独立留出建议

- **种子（`plan.json`）**：`{seed}`
- **总题数**：`{len(items_v11)}`（`ZH={sum(1 for x in items_v11 if x['lang']=='zh')}`, `EN={sum(1 for x in items_v11 if x['lang']=='en')}`）
- **独立主规范来源簇数量**：`{len(cluster_meta)}` 个（按主规范文档、共享非通用规范文档及近重复边 `Jaccard >= 0.55` 取连通分量）
- **合并通用军标/宇航标准后的敏感性簇数**：`{len(uf_with_univ.groups())}` 个（共享通用标准：`{dict(univ_docs_used)}`）
- **机理来源文档集中度敏感性（Top 5）**：`{dict(list(mech_cluster_sizes.items())[:5])}`（注意 `zh_mech_001` 与 `en_mech_001` 形成高度集中机理大簇，因此按主规范文档分簇与按机理文档分簇必须分别报告敏感性）

## 1. 现有 450 题的无泄漏簇级内部拆分（仅限开发与校准诊断）

| 内部划分 | 独立簇数 | 总题数 | 中文 | 英文 | 用途边界 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `dev_diagnostic` | {len(split_buckets['dev_diagnostic'])} | {split_counts['dev_diagnostic']['total']} | {split_counts['dev_diagnostic']['zh']} | {split_counts['dev_diagnostic']['en']} | 开发调试、规则迭代、基线强弱预选 |
| `calibration` | {len(split_buckets['calibration'])} | {split_counts['calibration']['total']} | {split_counts['calibration']['zh']} | {split_counts['calibration']['en']} | H3 选择性风险校准与共同覆盖阈值冻结 |
| `internal_holdout` | {len(split_buckets['internal_holdout'])} | {split_counts['internal_holdout']['total']} | {split_counts['internal_holdout']['zh']} | {split_counts['internal_holdout']['en']} | 开发期内部留出验证（零主规范/近重复跨簇泄漏） |

> 泄漏断言校验：`zero_leakage_assertions_passed = True`（0 跨划分共享主规范文档、0 跨划分近重复题对）。

## 2. 独立确认性盲测（P07）留出建议

1. **不可将上述 450 题直接标为“全新确认性盲测集”**：按 `nextplan/docs/03_protocol.md`，现有 450 题已多轮审视，且尚缺双人独立人工盲审签核与 `Insufficient_Evidence` 金标（当前 `0/450`）。
2. **确认性盲测的正确来源**：
   - **外部迁移盲测（E3 / P04）**：使用独立下载的 24 份 `TechDatasheetQA` 数据手册（`40` 查找题 + `75` 结构题 = `115` 正式测试题，与 `20` 题开发集严格隔离）。
   - **内部新出反事实条件对与证据干预盲测（E2 / E5 / P07）**：先锁定留出文档簇（优先选择 `internal_holdout` 中未在开发期人工查验的新规范条款或新引入的未见元器件规范），**先按来源簇隔离，再在留出簇上由独立审阅者构造并封存 H1 最小条件对与 H3 五联证据干预组**，彻底避免“先造题再拆分”造成的同源模板泄漏。
   - **H2 审慎决策门禁**：先完成 `p01/h2_blind_review/h2_blind_review_pack.jsonl` 的双人独立人工盲审；如人工确认为自然 `mechanism_required` 且前缀未覆盖的正例簇过少，则按 `00_START_HERE.md` 与 `01_claims.md` 收缩 H2 主张，主攻 H1 + H3 + 外部手册迁移 E3。
"""
    (split_dir / "holdout_recommendation.md").write_text(holdout_md, encoding="utf-8")

    # 8. Build Master P01 Summary JSON
    summary = {
        "stage": "P01",
        "offline_only": True,
        "human_review_completed": False,
        "full450_audit": {
            "total_items": len(items_v11),
            "gold_label_distribution": dict(gold_label_counts),
            "insufficient_evidence_gold_count": gold_label_counts.get("Insufficient_Evidence", 0),
            "v1_0_mapping": {
                "exact_query_sha256": v10_exact_matched,
                "unique_source_part_page": v10_src_matched,
                "synthesized_or_repaired_unmatched": v10_unmatched_new,
            },
            "audit76_linked_by_query_sha256": {
                "false_pass_17_matched": len(fp17_qshas),
                "screen_87_matched": len(sc87_qshas),
                "overlap_17_and_87": len(fp17_qshas & sc87_qshas),
                "union_flagged": len(fp17_qshas | sc87_qshas),
            },
            "judge_anchoring_across_8550_eval_rows": {
                "total_eval_rows": total_eval_rows,
                "four_values_equal_example": total_4val,
                "four_values_equal_pct": round(100.0 * total_4val / max(1, total_eval_rows), 2),
                "whole_example_json_equal": total_whole,
                "keypoint_count_mismatch": total_kpmis,
            },
            "uniform_450_deterministic_risk_signals": {
                "id_cycle_matches": id_cycle_matches,
                "id_cycle_match_pct": round(100.0 * id_cycle_matches / max(1, len(items_v11)), 2),
                "has_unit_risk": unit_risk_cnt,
                "has_multiplier_pct_risk": mult_pct_cnt,
                "has_test_phase_condition_risk": phase_cond_cnt,
                "insuff_cue_with_pass_fail_gold": insuff_cue_cnt,
                "ref_label_conflict": ref_conflict_cnt,
                "kp_multi_label_flag": kp_multi_cnt,
            },
            "dedup": dedup_summary,
            "human_review_pending": len(items_v11),
        },
        "h2_feasibility": h2_feasibility,
        "splits": {
            "seed": seed,
            "n_primary_clusters": len(cluster_meta),
            "n_clusters_if_merging_universal_standards": len(uf_with_univ.groups()),
            "split_summary": split_payload["split_summary"],
            "zero_leakage_assertions_passed": True,
        },
        "outputs": {
            "h2_blind_review_dir": str(h2_dir),
            "full450_audit_dir": str(f450_dir),
            "splits_dir": str(split_dir),
            "audit_jsonl": str(out_root / "audit.jsonl"),
        },
    }
    (p01_dir / "p01_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
