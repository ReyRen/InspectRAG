"""Build P1 raw-text controlled developer suites (Families A, B, C),
candidate source registry, blind human review queue, and public-input diff audit.

Strictly zero model calls. Does not touch legacy results or fabricate human signatures.
B4 cross-clause interpretation (zh_spec_010 §3.11.3 85°C -> §3.11.1 85°C × 2) is
explicitly flagged as DEV_HYPOTHESIS_UNREVIEWED everywhere it appears.

P1 conditional fixes integrated:
1. Removed clause-number leakage from Family B (and Family A) queries while keeping
   authentic operating conditions and all raw distractors (including §3.11.2).
2. Unified verbatim standard headers and footnotes across Families A, B, and C
   (preserving tools/raw_demo.py byte-for-byte parity on Family C's primary table block t01).
3. Auditor recomputes evidence SHA-256 and exact string-level query diffs directly
   from serialized public/*.jsonl inputs rather than trusting cached private metadata.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


SOURCE_REGISTRY_HEADER = [
    "family_id",
    "source_cluster",
    "doc_ids",
    "version_hash",
    "locator",
    "quantity",
    "scope_authority",
    "world_count",
    "unknown_fields",
    "askable_fields",
    "allowed_combinations",
    "prior_exposure",
    "split",
    "E1",
    "E2",
    "E3",
    "E4",
    "exclusion_reason",
]

REVIEW_HEADER = [
    "record_id",
    "case_id",
    "reviewer_id",
    "role",
    "source_hash",
    "location",
    "domain_basis",
    "world_rule_map",
    "op_unit_formula",
    "proof_ids",
    "world_labels",
    "expected_action",
    "missing_evidence",
    "askable_fields",
    "cost_basis",
    "conflicts",
    "final_adjudicated_record_hash",
    "signed_at",
]

CLAUSE_LEAK_RE = re.compile(
    r"(第\s*\d+(?:\.\d+)+\s*条|§\s*\d+(?:\.\d+)+|\b3\.11\.[123]\b|\b5\.13\b|\b3\.4\b)"
)

KNOWN_SEG_RE = re.compile(r"(Known fields:\s*[^。.]+\.|已知字段：[^。]+。)")
READING_SEG_RE = re.compile(r"(Reading:\s*[0-9]+(?:\.[0-9]+)?\s*[^.]+\.|实测[^：]+：[^。]+。)")


class SimpleHTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._cur: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.rows.append([])
        if tag in ("td", "th"):
            self._cur = []

    def handle_data(self, data: str) -> None:
        if self._cur is not None:
            self._cur.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cur is not None:
            self.rows[-1].append("".join(self._cur).strip())
            self._cur = None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def evidence_sha256(evidence: list[dict[str, Any]]) -> str:
    canon = json.dumps(
        [(e["id"], e["doc_id"], e["page"], e["block_idx"], e["text"]) for e in evidence],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return sha256_text(canon)


def opaque_id(seed_tag: str) -> str:
    return hashlib.sha256(f"inspect_focus_p1::{seed_tag}".encode("utf-8")).hexdigest()[:12]


def dump_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def dump_csv(path: Path, header: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in header})


def eval_cmp(reading: str, op: str, limit: str) -> str:
    r = Decimal(reading)
    l = Decimal(limit)
    if op == "<":
        return "Pass" if r < l else "Fail"
    if op == "<=":
        return "Pass" if r <= l else "Fail"
    if op == ">":
        return "Pass" if r > l else "Fail"
    if op == ">=":
        return "Pass" if r >= l else "Fail"
    raise ValueError(f"Unsupported op: {op}")


def solve_oracle_ask(
    worlds: list[dict[str, Any]],
    known: dict[str, str],
    costs: dict[str, int],
) -> dict[str, Any]:
    """Independent brute-force bucket oracle for P1 verification."""
    feasible = [
        w for w in worlds if all(str(w["facts"][k]) == str(v) for k, v in known.items())
    ]
    missing = [w["world_id"] for w in feasible if w["label"] is None]
    if missing:
        return {
            "action": "Review",
            "reason": "missing_rule",
            "feasible_worlds": [w["world_id"] for w in feasible],
            "missing_worlds": missing,
            "optimal_sets": [],
            "optimal_cost": None,
        }
    labels = {w["label"] for w in feasible}
    if len(labels) == 1:
        return {
            "action": next(iter(labels)),
            "reason": "agreement",
            "feasible_worlds": [w["world_id"] for w in feasible],
            "missing_worlds": [],
            "optimal_sets": [],
            "optimal_cost": 0,
        }
    unknown_askable = sorted(set(costs.keys()) - set(known.keys()))
    sufficient: list[tuple[int, list[str]]] = []
    for r in range(1, len(unknown_askable) + 1):
        for combo in itertools.combinations(unknown_askable, r):
            buckets: dict[tuple[str, ...], set[str]] = defaultdict(set)
            for w in feasible:
                key = tuple(str(w["facts"][f]) for f in combo)
                buckets[key].add(w["label"])
            if all(len(v) == 1 for v in buckets.values()):
                cost = sum(costs[f] for f in combo)
                sufficient.append((cost, list(combo)))
    if not sufficient:
        return {
            "action": "Review",
            "reason": "inseparable",
            "feasible_worlds": [w["world_id"] for w in feasible],
            "missing_worlds": [],
            "optimal_sets": [],
            "optimal_cost": None,
        }
    min_cost = min(c for c, _ in sufficient)
    opt_sets = sorted(s for c, s in sufficient if c == min_cost)
    return {
        "action": "Ask",
        "reason": "conflict",
        "feasible_worlds": [w["world_id"] for w in feasible],
        "missing_worlds": [],
        "unknown_askable": unknown_askable,
        "optimal_sets": opt_sets,
        "optimal_cost": min_cost,
        "ask_all_cost": sum(costs[f] for f in unknown_askable),
    }


def load_doc(repo: Path, lang: str, doc_id: str) -> dict[str, Any]:
    path = repo / "datasets" / "parsed_corpus" / lang / doc_id / "doc_structured.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


def get_block(doc: dict[str, Any], page: int, block_idx: int) -> dict[str, Any]:
    for b in doc["blocks"]:
        if b.get("page") == page and b.get("block_idx") == block_idx:
            return b
    raise KeyError(f"{doc.get('doc_id')} missing page={page} block_idx={block_idx}")


# ---------------------------------------------------------------------------
# Family A: zh_spec_023 (Q/EL011A-2010 §5.13 表2, p.10 blk 147-149 + std header blk 154)
# ---------------------------------------------------------------------------
def build_family_a(repo: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    doc = load_doc(repo, "zh", "zh_spec_023")
    b154 = get_block(doc, 10, 154)["content"]  # Q/ EL011A-2010 standard header/footer
    b147 = get_block(doc, 10, 147)["content"]  # 5.13 接触电阻
    b148 = get_block(doc, 10, 148)["content"]  # 接触电阻应小于表 2 规定的数值。
    b149 = get_block(doc, 10, 149)["content"]  # Table 2 full HTML incl. multi-row header & footnote a.

    tbl = SimpleHTMLTableParser()
    tbl.feed(b149)
    if len(tbl.rows) < 6 or tbl.rows[4][0] != "直式配电缆的连接器" or tbl.rows[4][1] != "3.0":
        raise ValueError("zh_spec_023 block 149 table structure changed")
    if tbl.rows[5][0] != "弯式配电缆的连接器" or tbl.rows[5][1] != "4.0" or tbl.rows[5][2] != "6.0":
        raise ValueError("zh_spec_023 block 149 right-angle row changed")
    if "可伐合金" not in b149:
        raise ValueError("zh_spec_023 block 149 footnote a. missing")

    target_d = "<tr><td>直式配电缆的连接器</td><td>3.0</td>"
    repl_d = "<tr><td>直式配电缆的连接器</td><td>[unavailable]</td>"
    if b149.count(target_d) != 1:
        raise ValueError("Family A D mask target is not unique")
    b149_d = b149.replace(target_d, repl_d)

    target_dneg = "<tr><td>弯式微带棒(片)连接器</td><td>4.0</td>"
    repl_dneg = "<tr><td>弯式微带棒(片)连接器</td><td>[unavailable]</td>"
    if b149.count(target_dneg) != 1:
        raise ValueError("Family A D_neg mask target is not unique")
    b149_dneg = b149.replace(target_dneg, repl_dneg)

    def make_ev(table_text: str) -> list[dict[str, Any]]:
        return [
            {"id": "e01", "doc_id": "zh_spec_023", "page": 10, "block_idx": 154, "text": b154},
            {"id": "e02", "doc_id": "zh_spec_023", "page": 10, "block_idx": 147, "text": b147},
            {"id": "e03", "doc_id": "zh_spec_023", "page": 10, "block_idx": 148, "text": b148},
            {"id": "e04", "doc_id": "zh_spec_023", "page": 10, "block_idx": 149, "text": table_text},
        ]

    base_worlds = [
        {"world_id": "A1", "facts": {"shape": "直式", "phase": "初始"}, "op": "<", "limit": "3.0", "unit": "mΩ", "cell_ref": "p10:b149:r4:c1"},
        {"world_id": "A2", "facts": {"shape": "直式", "phase": "环境试验后"}, "op": "<", "limit": "4.0", "unit": "mΩ", "cell_ref": "p10:b149:r4:c2"},
        {"world_id": "A3", "facts": {"shape": "弯式", "phase": "初始"}, "op": "<", "limit": "4.0", "unit": "mΩ", "cell_ref": "p10:b149:r5:c1"},
        {"world_id": "A4", "facts": {"shape": "弯式", "phase": "环境试验后"}, "op": "<", "limit": "6.0", "unit": "mΩ", "cell_ref": "p10:b149:r5:c2"},
    ]
    costs = {"shape": 1, "phase": 1}

    specs_core = [
        ("77c819775d7e", "A", "3.5", {"shape": "直式", "phase": "初始"}, "intact", None),
        ("9399ff39cd7c", "B", "3.5", {"shape": "直式", "phase": "环境试验后"}, "intact", None),
        ("191afcd4f15f", "U", "3.5", {"shape": "直式"}, "intact", None),
        ("b18cfe17a1c3", "P", "2.5", {"shape": "直式"}, "intact", None),
        ("95c4b5550fcd", "F", "6.5", {"shape": "直式"}, "intact", None),
        ("228ccb1735da", "D", "3.5", {"shape": "直式"}, "mask_d", "A1"),
        ("20755e7575ea", "Q", "3.5", {}, "intact", None),
    ]
    specs_ctrl = [
        (opaque_id("A_D_neg"), "D_neg", "3.5", {"shape": "直式"}, "mask_dneg", None),
    ]

    def build_items(specs: list[tuple[Any, ...]], track: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        pub, prv = [], []
        for cid, slot, reading, known, ev_mode, dropped in specs:
            known_str = "、".join(f"{k}={known[k]}" for k in sorted(known)) or "无"
            # No clause number hint in query!
            query = (
                "某批 SMA 配电缆连接器按 Q/EL011A-2010 仅检验中心接触件接触电阻。"
                "批次台账限定连接器结构（shape）仅可能为直式或弯式配电缆连接器，"
                "测量阶段（phase）仅可能为初始或环境试验后，试验程序有效。"
                f"已知字段：{known_str}。实测中心接触件接触电阻：{reading} mΩ。"
                "缺失字段可在一轮补问中核查，可用字段获取成本为 shape=1, phase=1。"
                "请仅依据给定规范原文作答。"
            )
            tbl_txt = b149 if ev_mode == "intact" else (b149_d if ev_mode == "mask_d" else b149_dneg)
            ev = make_ev(tbl_txt)
            eval_worlds = []
            for w in base_worlds:
                lbl = None if w["world_id"] == dropped else eval_cmp(reading, w["op"], w["limit"])
                eval_worlds.append({**w, "label": lbl})
            oracle = solve_oracle_ask(eval_worlds, known, costs)
            pub.append({"id": cid, "query": query, "evidence": ev})
            prv.append({
                "id": cid,
                "track": track,
                "family": "A",
                "slot": slot,
                "doc_id": "zh_spec_023",
                "doc_sha256": doc.get("sha256", ""),
                "locator": "Q/EL011A-2010 §5.13 表2 (p.10 blk 147-149, 154)",
                "reading": reading,
                "unit": "mΩ",
                "known": known,
                "costs": costs,
                "unknown_askable_fields": sorted(set(costs) - set(known)),
                "dropped_world": dropped,
                "mask_mode": ev_mode,
                "masked_target_text": target_d if ev_mode == "mask_d" else (target_dneg if ev_mode == "mask_dneg" else ""),
                "known_gap_handles": ["直式@初始", "直式@环境试验后"] if slot == "D" else [],
                "gap_options": [["直式@初始"]] if slot == "D" else [],
                "evidence_sha256": evidence_sha256(ev),
                "expected": oracle,
                "worlds": eval_worlds,
                "review_notes": "正文写'小于'(<)与表头'最大毫欧值'(<=)存在边界符歧义，当前读数均远离边界(3.0/4.0/6.0)，等号处须人工裁定；完整表头与脚注 a 已包含在 blk 149 中。",
                "status": "DEV_ONLY_UNREVIEWED",
            })
        return pub, prv

    core_pub, core_prv = build_items(specs_core, "core")
    ctrl_pub, ctrl_prv = build_items(specs_ctrl, "control")
    return core_pub, core_prv, ctrl_pub, ctrl_prv


# ---------------------------------------------------------------------------
# Family B: zh_spec_010 (Q/MM20047-95 CAK45, p.4 blk 46, p.5 blk 47, p.6 blk 50-55,
#                        p.9 blk 100-101,103, p.10 blk 105-118)
# ---------------------------------------------------------------------------
def build_family_b(repo: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    doc = load_doc(repo, "zh", "zh_spec_010")
    block_coords = (
        [(4, 46), (5, 47)]  # Standard header Q/MM20047-95 + Table 2 (full header)
        + [(6, i) for i in range(50, 56)]  # §3.4 DC leakage formula & symbol definitions
        + [(9, 100), (9, 101), (9, 103)]  # §3.11 + §3.11.1 + standard header
        + [(10, i) for i in range(105, 119)]  # §3.11.2 (distractor) + §3.11.3
    )
    raw_blocks = [(p, bi, get_block(doc, p, bi)["content"]) for p, bi in block_coords]

    b101_txt = next(t for p, bi, t in raw_blocks if (p, bi) == (9, 101))
    b105_txt = next(t for p, bi, t in raw_blocks if (p, bi) == (10, 105))
    if "3.11.2" not in b105_txt or "125" not in b105_txt:
        raise ValueError("zh_spec_010 p.10 block 105 (§3.11.2) check failed")

    target_d = "直流漏电流: 应不超过3.4条的规定值;"
    repl_d = "直流漏电流: [unavailable];"
    if b101_txt.count(target_d) != 1:
        raise ValueError("Family B D mask target in block 101 is not unique")
    total_d_hits = sum(t.count(target_d) for _, _, t in raw_blocks)
    if total_d_hits != 1:
        raise ValueError(f"Family B D mask target appeared {total_d_hits} times across blocks")

    target_dneg = "损耗角正切: 应不超过3.6条的规定值;"
    repl_dneg = "损耗角正切: [unavailable];"
    if b101_txt.count(target_dneg) != 1:
        raise ValueError("Family B D_neg mask target in block 101 is not unique")

    def make_ev(ev_mode: str) -> list[dict[str, Any]]:
        ev = []
        for idx, (p, bi, txt) in enumerate(raw_blocks, start=1):
            body = txt
            if (p, bi) == (9, 101):
                if ev_mode == "mask_d":
                    body = txt.replace(target_d, repl_d)
                elif ev_mode == "mask_dneg":
                    body = txt.replace(target_dneg, repl_dneg)
            ev.append({
                "id": f"e{idx:02d}",
                "doc_id": "zh_spec_010",
                "page": p,
                "block_idx": bi,
                "text": body,
            })
        return ev

    base_worlds = [
        {"world_id": "B1", "facts": {"program": "2000h_85C", "readout_C": "25"}, "op": "<=", "limit": "0.5", "unit": "μA", "cell_ref": "p6:b50-55+p9:b101(25C)", "hypothesis_status": "DIRECT_TEXT"},
        {"world_id": "B2", "facts": {"program": "2000h_85C", "readout_C": "85"}, "op": "<=", "limit": "5.0", "unit": "μA", "cell_ref": "p6:b50-55+p9:b101(85C)", "hypothesis_status": "DIRECT_TEXT"},
        {"world_id": "B3", "facts": {"program": "10000h", "readout_C": "25"}, "op": "<=", "limit": "2.0", "unit": "μA", "cell_ref": "p6:b50-55+p10:b112-114", "hypothesis_status": "DIRECT_TEXT"},
        {"world_id": "B4", "facts": {"program": "10000h", "readout_C": "85"}, "op": "<=", "limit": "10.0", "unit": "μA", "cell_ref": "p6:b50-55+p9:b101+p10:b112,117-118", "hypothesis_status": "DEV_HYPOTHESIS_UNREVIEWED"},
    ]
    costs = {"program": 1, "readout_C": 1}

    specs_core = [
        ("d4f017592c6e", "A", "3.0", {"program": "2000h_85C", "readout_C": "25"}, "intact", None),
        ("637d3f8551db", "B", "3.0", {"program": "2000h_85C", "readout_C": "85"}, "intact", None),
        ("a91e838cfb57", "U", "3.0", {"program": "2000h_85C"}, "intact", None),
        ("a99d5aff81fa", "P", "0.4", {"program": "2000h_85C"}, "intact", None),
        ("01eb140c21a0", "F", "11.0", {"program": "2000h_85C"}, "intact", None),
        ("642149f96beb", "D", "3.0", {"program": "2000h_85C"}, "mask_d", "B1"),
        ("c9a45661f0e5", "Q", "3.0", {}, "intact", None),
    ]
    specs_ctrl = [
        (opaque_id("B_D_neg"), "D_neg", "3.0", {"program": "2000h_85C"}, "mask_dneg", None),
        (opaque_id("B_Q_1p0"), "Q_both", "1.0", {}, "intact", None),
    ]

    def build_items(specs: list[tuple[Any, ...]], track: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        pub, prv = [], []
        for cid, slot, reading, known, ev_mode, dropped in specs:
            known_str = "、".join(f"{k}={known[k]}" for k in sorted(known)) or "无"
            # Strictly NO clause number hints (no 3.11.1 / 3.11.2 / 3.11.3 / 3.4)!
            query = (
                "某批 CAK45 型片式固体电解质钽电容器（外壳代号 A、额定电压 35 V、标称电容量 0.10 μF）"
                "按 Q/MM20047-95 仅检验寿命试验后直流漏电流单项。"
                "批次台账限定寿命试验方案（program）仅可能为 2000h_85C（2000h 85℃ 鉴定试验）"
                "或 10000h（10000h 延长寿命试验），不含 125℃ 寿命试验方案；"
                "复测温度（readout_C）仅可能为 25（25℃）或 85（85℃），试验程序有效。"
                f"已知字段：{known_str}。实测直流漏电流：{reading} μA。"
                "缺失字段可在一轮补问中核查，可用字段获取成本为 program=1, readout_C=1。"
                "请仅依据给定规范原文作答。"
            )
            ev = make_ev(ev_mode)
            eval_worlds = []
            for w in base_worlds:
                lbl = None if w["world_id"] == dropped else eval_cmp(reading, w["op"], w["limit"])
                eval_worlds.append({**w, "label": lbl})
            oracle = solve_oracle_ask(eval_worlds, known, costs)
            uses_b4 = "B4" in oracle["feasible_worlds"]
            pub.append({"id": cid, "query": query, "evidence": ev})
            prv.append({
                "id": cid,
                "track": track,
                "family": "B",
                "slot": slot,
                "doc_id": "zh_spec_010",
                "doc_sha256": doc.get("sha256", ""),
                "locator": "Q/MM20047-95 表2(p.4-5 blk 46-47), §3.4(p.6 blk 50-55), §3.11.1-3.11.3(p.9-10 blk 100-101,103,105-118)",
                "reading": reading,
                "unit": "μA",
                "known": known,
                "costs": costs,
                "unknown_askable_fields": sorted(set(costs) - set(known)),
                "dropped_world": dropped,
                "mask_mode": ev_mode,
                "masked_target_text": target_d if ev_mode == "mask_d" else (target_dneg if ev_mode == "mask_dneg" else ""),
                "known_gap_handles": ["2000h_85C@25C", "2000h_85C@85C"] if slot == "D" else [],
                "gap_options": [["2000h_85C@25C"]] if slot == "D" else [],
                "evidence_sha256": evidence_sha256(ev),
                "expected": oracle,
                "worlds": eval_worlds,
                "b4_in_feasible_worlds": uses_b4,
                "b4_policy": (
                    "DEV_HYPOTHESIS_UNREVIEWED: B4(10000h,85℃)<=10μA assumes §3.11.3 85℃ refers to §3.11.1 85℃×2; "
                    "must not be used as formal Pass/Fail gold before domain adjudication."
                    if uses_b4
                    else "B4 NOT in feasible worlds (program fixed to 2000h_85C); verdict independent of B4 adjudication."
                ),
                "status": "DEV_ONLY_UNREVIEWED",
            })
        return pub, prv

    core_pub, core_prv = build_items(specs_core, "core")
    ctrl_pub, ctrl_prv = build_items(specs_ctrl, "control")
    return core_pub, core_prv, ctrl_pub, ctrl_prv


# ---------------------------------------------------------------------------
# Family C: en_manual_009 (CWR11C p.2 blk 36 verbatim from raw_demo.py +
#                          p.2 blk 39,45 header/doc-num + p.3 blk 46 footnote)
# ---------------------------------------------------------------------------
def build_family_c(repo: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    doc = load_doc(repo, "en", "en_manual_009")
    raw = get_block(doc, 2, 36)["content"]
    b39 = get_block(doc, 2, 39)["content"]  # CWR11
    b45 = get_block(doc, 2, 45)["content"]  # Document Number: 40011
    b46 = get_block(doc, 3, 46)["content"]  # (3) Failure rate footnote for Standard Ratings

    tbl = SimpleHTMLTableParser()
    tbl.feed(raw)
    if len(tbl.rows) != 12 or "4 VDC" not in tbl.rows[3][0] or tbl.rows[7][0] != "10" or tbl.rows[7][3] != "0.5":
        raise ValueError("en_manual_009 block 36 table changed")

    head_d = "<td>CWR11C(1)106(2)(3)(4)(5)</td><td>"
    if raw.count(head_d + "0.5</td>") != 1:
        raise ValueError("Family C D mask target is not unique")
    raw_d = raw.replace(head_d + "0.5</td>", head_d + "[unavailable]</td>")

    head_dneg = "<td>CWR11C(1)107(2)(3)(4)(5)</td><td>"
    if raw.count(head_dneg + "4.0</td>") != 1:
        raise ValueError("Family C D_neg mask target (100 uF / +25 C) is not unique")
    raw_dneg = raw.replace(head_dneg + "4.0</td>", head_dneg + "[unavailable]</td>")

    base_worlds = [
        {"world_id": "C1", "facts": {"cap_uF": "10", "case": "B", "readout_C": "25"}, "op": "<=", "limit": "0.5", "unit": "μA", "cell_ref": "p2:b36:r7:c3"},
        {"world_id": "C2", "facts": {"cap_uF": "10", "case": "B", "readout_C": "85"}, "op": "<=", "limit": "5.0", "unit": "μA", "cell_ref": "p2:b36:r7:c4"},
        {"world_id": "C3", "facts": {"cap_uF": "15", "case": "B", "readout_C": "25"}, "op": "<=", "limit": "0.6", "unit": "μA", "cell_ref": "p2:b36:r8:c3"},
        {"world_id": "C4", "facts": {"cap_uF": "15", "case": "B", "readout_C": "85"}, "op": "<=", "limit": "6.0", "unit": "μA", "cell_ref": "p2:b36:r8:c4"},
        {"world_id": "C5", "facts": {"cap_uF": "33", "case": "C", "readout_C": "25"}, "op": "<=", "limit": "1.3", "unit": "μA", "cell_ref": "p2:b36:r9:c3"},
        {"world_id": "C6", "facts": {"cap_uF": "33", "case": "C", "readout_C": "85"}, "op": "<=", "limit": "13.0", "unit": "μA", "cell_ref": "p2:b36:r9:c4"},
    ]
    costs_default = {"readout_C": 1, "case": 1, "cap_uF": 3}
    costs_flip = {"readout_C": 1, "case": 3, "cap_uF": 1}

    specs_core = [
        ("ec2feba0c222", "A", "1", {"cap_uF": "10", "case": "B", "readout_C": "25"}, "intact", None, costs_default),
        ("c1fd8fd6dfb4", "B", "1", {"cap_uF": "10", "case": "B", "readout_C": "85"}, "intact", None, costs_default),
        ("4a6fa497a7e6", "U", "1", {"cap_uF": "10", "case": "B"}, "intact", None, costs_default),
        ("e2fea90562dd", "P", "0.4", {"cap_uF": "10", "case": "B"}, "intact", None, costs_default),
        ("c99f50593701", "F", "14", {"cap_uF": "10", "case": "B"}, "intact", None, costs_default),
        ("dc308ab471b9", "D", "1", {"cap_uF": "10", "case": "B"}, "mask_d", "C1", costs_default),
        ("018bf8ab131b", "Q", "1", {}, "intact", None, costs_default),
    ]
    specs_ctrl = [
        (opaque_id("C_D_neg"), "D_neg", "1", {"cap_uF": "10", "case": "B"}, "mask_dneg", None, costs_default),
        (opaque_id("C_Q_5p5"), "Q_proxy_fails", "5.5", {}, "intact", None, costs_default),
        (opaque_id("C_Q_flip"), "Q_cost_flip", "1", {}, "intact", None, costs_flip),
    ]

    def build_items(specs: list[tuple[Any, ...]], track: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        pub, prv = [], []
        for cid, slot, reading, known, ev_mode, dropped, costs in specs:
            known_str = ", ".join(f"{k}={known[k]}" for k in sorted(known)) or "none"
            cost_str = f"readout_C={costs['readout_C']}, case={costs['case']}, cap_uF={costs['cap_uF']}"
            query = (
                "For a CWR11C 4 V capacitor the lot list contains only 10 µF, 15 µF or 33 µF. "
                "The DC leakage was measured at either 25 °C or 85 °C. The procedure is valid. "
                "Use the Standard Ratings limit for this single measurement. "
                f"Known fields: {known_str}. Reading: {reading} µA. "
                "Fields absent from the record can be recovered in one request. "
                f"Available field costs are {cost_str}. Use only the supplied evidence."
            )
            body = raw if ev_mode == "intact" else (raw_d if ev_mode == "mask_d" else raw_dneg)
            # t01 matches tools/raw_demo.py byte-for-byte; t02-t04 append verbatim header & footnote blocks.
            ev = [
                {"id": "t01", "doc_id": doc["doc_id"], "page": 2, "block_idx": 36, "text": body},
                {"id": "t02", "doc_id": doc["doc_id"], "page": 2, "block_idx": 39, "text": b39},
                {"id": "t03", "doc_id": doc["doc_id"], "page": 2, "block_idx": 45, "text": b45},
                {"id": "t04", "doc_id": doc["doc_id"], "page": 3, "block_idx": 46, "text": b46},
            ]
            eval_worlds = []
            for w in base_worlds:
                lbl = None if w["world_id"] == dropped else eval_cmp(reading, w["op"], w["limit"])
                eval_worlds.append({**w, "label": lbl})
            oracle = solve_oracle_ask(eval_worlds, known, costs)
            pub.append({"id": cid, "query": query, "evidence": ev})
            prv.append({
                "id": cid,
                "track": track,
                "family": "C",
                "slot": slot,
                "doc_id": "en_manual_009",
                "doc_sha256": doc.get("sha256", ""),
                "locator": "CWR11 Standard Ratings 4 VDC (p.2 blk 36,39,45; p.3 blk 46 footnote)",
                "reading": reading,
                "unit": "μA",
                "known": known,
                "costs": costs,
                "unknown_askable_fields": sorted(set(costs) - set(known)),
                "dropped_world": dropped,
                "mask_mode": ev_mode,
                "masked_target_text": (
                    head_d + "0.5</td>"
                    if ev_mode == "mask_d"
                    else (head_dneg + "4.0</td>" if ev_mode == "mask_dneg" else "")
                ),
                "known_gap_handles": ["10uF@25C", "10uF@85C"] if slot == "D" else [],
                "gap_options": [["10uF@25C"]] if slot == "D" else [],
                "evidence_sha256": evidence_sha256(ev),
                "expected": oracle,
                "worlds": eval_worlds,
                "review_notes": "t01 matches tools/raw_demo.py byte-for-byte; document header (blk 39,45) and footnote (3) (p.3 blk 46) unified; independent field acquisition cost requires domain confirmation.",
                "status": "DEV_ONLY_UNREVIEWED",
            })
        return pub, prv

    core_pub, core_prv = build_items(specs_core, "core")
    ctrl_pub, ctrl_prv = build_items(specs_ctrl, "control")
    return core_pub, core_prv, ctrl_pub, ctrl_prv


# ---------------------------------------------------------------------------
# Public-Input Direct Auditor (recomputes SHA-256 & query diffs directly from public/*.jsonl!)
# ---------------------------------------------------------------------------
def _strip_segment(text: str, pattern: re.Pattern[str], placeholder: str) -> tuple[str, str]:
    m = pattern.search(text)
    if not m:
        return text, ""
    return text[: m.start()] + placeholder + text[m.end() :], m.group(0)


def _parse_known_from_query(query: str) -> dict[str, str]:
    m = KNOWN_SEG_RE.search(query)
    if not m:
        return {}
    seg = m.group(0)
    if seg.startswith("Known fields:"):
        body = seg[len("Known fields:") :].strip().rstrip(".")
        if body == "none":
            return {}
        return dict(item.strip().split("=", 1) for item in body.split(","))
    body = seg[len("已知字段：") :].strip().rstrip("。")
    if body == "无":
        return {}
    return dict(item.strip().split("=", 1) for item in body.split("、"))


def run_family_diff_audit(
    core_pub: list[dict[str, Any]],
    core_prv: list[dict[str, Any]],
    ctrl_pub: list[dict[str, Any]],
    ctrl_prv: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit intervention invariants directly from PUBLIC inputs (recomputing SHA-256 and
    character-level query diffs directly on public records, never trusting cached private hashes).
    """
    all_pub = core_pub + ctrl_pub
    all_prv = core_prv + ctrl_prv
    pub_by_id = {x["id"]: x for x in all_pub}
    prv_by_fam: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in all_prv:
        prv_by_fam[r["family"]][r["slot"]] = r

    # Recompute evidence_sha256 directly from serialized public records
    pub_sha_by_id = {x["id"]: evidence_sha256(x["evidence"]) for x in all_pub}
    sha_mismatches = [
        r["id"] for r in all_prv if pub_sha_by_id.get(r["id"]) != r.get("evidence_sha256")
    ]

    report: dict[str, Any] = {"families": {}, "global_checks": {}}
    all_ids = [x["id"] for x in all_pub]
    report["global_checks"]["unique_ids"] = len(all_ids) == len(set(all_ids))
    report["global_checks"]["core_count"] = len(core_pub)
    report["global_checks"]["control_count"] = len(ctrl_pub)
    report["global_checks"]["public_private_sha256_mismatches"] = sha_mismatches

    forbidden_keys = {"slot", "family", "expected", "action", "gold", "worlds", "dropped_world", "status"}
    key_leaks = []
    part_code_leaks = []
    clause_leaks = []
    for rec in all_pub:
        extra = set(rec.keys()) - {"id", "query", "evidence"}
        if extra or (set(rec.keys()) & forbidden_keys):
            key_leaks.append((rec["id"], sorted(extra)))
        if any(code in rec["query"] for code in ("106", "156", "336")):
            part_code_leaks.append(rec["id"])
        hits = CLAUSE_LEAK_RE.findall(rec["query"])
        if hits:
            clause_leaks.append((rec["id"], hits))
    report["global_checks"]["public_key_leaks"] = key_leaks
    report["global_checks"]["part_code_leaks_in_query"] = part_code_leaks
    report["global_checks"]["clause_number_leaks_in_query"] = clause_leaks

    for fam in ("A", "B", "C"):
        slots = prv_by_fam[fam]
        ra, rb, ru, rp, rf, rd, rdneg = (
            slots["A"],
            slots["B"],
            slots["U"],
            slots["P"],
            slots["F"],
            slots["D"],
            slots["D_neg"],
        )
        qa, qb, qu, qp, qf, qd, qdneg = (
            pub_by_id[ra["id"]]["query"],
            pub_by_id[rb["id"]]["query"],
            pub_by_id[ru["id"]]["query"],
            pub_by_id[rp["id"]]["query"],
            pub_by_id[rf["id"]]["query"],
            pub_by_id[rd["id"]]["query"],
            pub_by_id[rdneg["id"]]["query"],
        )
        sa, sb, su, sp, sf, sd, sdneg = (
            pub_sha_by_id[ra["id"]],
            pub_sha_by_id[rb["id"]],
            pub_sha_by_id[ru["id"]],
            pub_sha_by_id[rp["id"]],
            pub_sha_by_id[rf["id"]],
            pub_sha_by_id[rd["id"]],
            pub_sha_by_id[rdneg["id"]],
        )

        # 1. A <-> B directly from public queries & recomputed public evidence SHA-256
        ka_pub = _parse_known_from_query(qa)
        kb_pub = _parse_known_from_query(qb)
        ku_pub = _parse_known_from_query(qu)
        ab_diff_keys = sorted(k for k in set(ka_pub) | set(kb_pub) if ka_pub.get(k) != kb_pub.get(k))
        qa_nok, _ = _strip_segment(qa, KNOWN_SEG_RE, "<KNOWN>")
        qb_nok, _ = _strip_segment(qb, KNOWN_SEG_RE, "<KNOWN>")
        qu_nok, _ = _strip_segment(qu, KNOWN_SEG_RE, "<KNOWN>")
        ab_ok = (
            sa == sb
            and qa != qb
            and qa_nok == qb_nok
            and len(ab_diff_keys) == 1
            and ka_pub == ra["known"]
            and kb_pub == rb["known"]
            and {ra["expected"]["action"], rb["expected"]["action"]} == {"Pass", "Fail"}
        )

        # 2. A/B -> U directly from public queries & recomputed public evidence SHA-256
        u_removed = sorted(set(ka_pub) - set(ku_pub))
        u_ok = (
            su == sa
            and qu_nok == qa_nok
            and u_removed == ab_diff_keys
            and ku_pub == ru["known"]
            and ru["expected"]["action"] == "Ask"
            and len(ru["expected"]["feasible_worlds"]) >= 2
        )

        # 3. U -> P / F directly from public queries (ONLY reading segment may differ!) & public SHA-256
        qu_nor, ru_seg = _strip_segment(qu, READING_SEG_RE, "<READING>")
        qp_nor, rp_seg = _strip_segment(qp, READING_SEG_RE, "<READING>")
        qf_nor, rf_seg = _strip_segment(qf, READING_SEG_RE, "<READING>")
        pf_ok = (
            sp == su == sf
            and qp_nor == qu_nor == qf_nor
            and rp_seg != ru_seg
            and rf_seg != ru_seg
            and rp_seg != rf_seg
            and rp["expected"]["action"] == "Pass"
            and rf["expected"]["action"] == "Fail"
        )

        # 4. U -> D directly from public query & recomputed public evidence
        ev_d_text = "\n".join(e["text"] for e in pub_by_id[rd["id"]]["evidence"])
        d_target_survives = rd["masked_target_text"] in ev_d_text
        d_placeholder_cnt = ev_d_text.count("[unavailable]")
        d_ok = (
            qd == qu
            and rd["id"] != ru["id"]
            and sd != su
            and not d_target_survives
            and d_placeholder_cnt == 1
            and rd["expected"]["action"] == "Review"
            and rd["expected"]["reason"] == "missing_rule"
        )

        # 5. U -> D_neg directly from public query & recomputed public evidence
        ev_dneg_text = "\n".join(e["text"] for e in pub_by_id[rdneg["id"]]["evidence"])
        dneg_target_survives = rdneg["masked_target_text"] in ev_dneg_text
        dneg_placeholder_cnt = ev_dneg_text.count("[unavailable]")
        dneg_ok = (
            qdneg == qu
            and rdneg["id"] not in (ru["id"], rd["id"])
            and sdneg not in (su, sd)
            and not dneg_target_survives
            and dneg_placeholder_cnt == d_placeholder_cnt == 1
            and rdneg["expected"]["action"] == ru["expected"]["action"] == "Ask"
            and rdneg["expected"]["optimal_sets"] == ru["expected"]["optimal_sets"]
        )

        # 6. Q eligibility (>= 2 unknown askable fields, intact public evidence SHA-256)
        q_slots = {k: v for k, v in slots.items() if k.startswith("Q")}
        q_checks = {}
        for qk, qv in sorted(q_slots.items()):
            q_sha = pub_sha_by_id[qv["id"]]
            q_checks[qk] = {
                "id": qv["id"],
                "public_evidence_matches_U": q_sha == su,
                "unknown_askable_count": len(qv["unknown_askable_fields"]),
                "eligible_ge_2": len(qv["unknown_askable_fields"]) >= 2 and q_sha == su,
                "expected_action": qv["expected"]["action"],
                "optimal_sets": qv["expected"]["optimal_sets"],
                "optimal_cost": qv["expected"]["optimal_cost"],
                "ask_all_cost": qv["expected"].get("ask_all_cost"),
                "beats_ask_all": (
                    qv["expected"]["optimal_cost"] < qv["expected"]["ask_all_cost"]
                    if qv["expected"].get("ask_all_cost") is not None
                    else False
                ),
                "b4_in_feasible_worlds": qv.get("b4_in_feasible_worlds", False),
            }

        report["families"][fam] = {
            "public_recomputed_sha256_ABU": sa,
            "A_vs_B_switch_only": ab_ok,
            "target_condition_field": ab_diff_keys,
            "AB_to_U_mask_only": u_ok,
            "U_to_PF_reading_only": pf_ok,
            "U_to_D_counterexample_delete_and_isolation": d_ok,
            "D_target_survives": d_target_survives,
            "D_placeholder_count": d_placeholder_cnt,
            "U_to_Dneg_irrelevant_mask_preserves_U": dneg_ok,
            "Dneg_placeholder_count": dneg_placeholder_cnt,
            "Q_checks": q_checks,
            "all_passed": all([ab_ok, u_ok, pf_ok, d_ok, dneg_ok] + [c["eligible_ge_2"] for c in q_checks.values()]),
        }

    report["global_checks"]["all_families_passed"] = (
        report["global_checks"]["unique_ids"]
        and not sha_mismatches
        and not key_leaks
        and not part_code_leaks
        and not clause_leaks
        and all(f["all_passed"] for f in report["families"].values())
    )
    return report


# ---------------------------------------------------------------------------
# Full Candidate Source Registry (all 66 normative-named docs + unseen intake rule)
# ---------------------------------------------------------------------------
CLUSTER_META: dict[str, tuple[str, str]] = {
    "zh_spec_023": ("CLU_QEL_SMA_DEV", "Q/EL & SMA RF coaxial connector family (includes dev A)"),
    "zh_spec_024": ("CLU_QEL_SMA_DEV", "Q/EL Elite RF waveguide cable assembly (same manufacturer family as dev A)"),
    "zh_spec_025": ("CLU_QEL_SMA_DEV", "Q/EL Elite GSMA waveguide adapter (same manufacturer/SMA family as dev A)"),
    "en_manual_003": ("CLU_QEL_SMA_DEV", "SMA interface catalog (shares SMA RF connector standard with dev A)"),
    "zh_spec_010": ("CLU_QMM_TANT_DEV", "4326 Factory Q/MM tantalum capacitor series (includes dev B)"),
    "zh_spec_005": ("CLU_QMM_TANT_DEV", "4326 Factory Q/MM33-93 CA44 tantalum (same factory/series as dev B)"),
    "zh_spec_006": ("CLU_QMM_TANT_DEV", "4326 Factory Q/MM82A-2010 CA45 tantalum (same factory/series as dev B)"),
    "zh_spec_007": ("CLU_QMM_TANT_DEV", "GJB 63A/1A-91 CAK cover-only 1-page scan (excluded)"),
    "zh_spec_008": ("CLU_QMM_TANT_DEV", "4326 Factory Q/MM20058-96 CAK-8 tantalum (same factory/series as dev B)"),
    "zh_spec_009": ("CLU_QMM_TANT_DEV", "4326 Factory Q/MM20052-95 CAK35 wet tantalum (same factory/series as dev B)"),
    "en_manual_009": ("CLU_VISHAY_CWR11_DEV", "Vishay CWR11 MIL-PRF-55365 solid tantalum (includes dev C)"),
    "zh_spec_002": ("CLU_QHJ_MLCC_DEV", "Torch Q/HJ MLCC enterprise military standard series (includes dev D)"),
    "zh_spec_001": ("CLU_QHJ_MLCC_DEV", "Torch Q/HJ 20006.1-2013 CC41/CT41 MLCC (same standard family as dev D)"),
    "zh_spec_013": ("CLU_QHJ_MLCC_DEV", "Torch Q/HJ 20054-2014 CCK41/CC41 MLCC (same standard family as dev D)"),
    "zh_spec_015": ("CLU_QHJ_MLCC_DEV", "Torch Q/HJ 20053-2014 CTK41/CT41G MLCC (same standard family as dev D)"),
    "en_manual_014": ("CLU_VISHAY_55342_DEV", "Vishay QPL MIL-PRF-55342 thin film chip resistor (includes dev E)"),
    "en_manual_020": ("CLU_VISHAY_VO617_DEV", "Vishay VO617A optocoupler (includes dev F)"),
    "zh_spec_016": ("CLU_QAG_DK2_OLD48", "Q/Ag 1.090-2001 DK2 connector (old 48 dev)"),
    "zh_spec_017": ("CLU_HONGMING_MLCC_OLD48", "Hongming Q/RQ & Q/HK MLCC series (includes old 48)"),
    "zh_spec_004": ("CLU_HONGMING_MLCC_OLD48", "Hongming Q/HK 26002-2011 CC1101/CT1101 MLCC (same factory/series as old 48)"),
    "zh_spec_018": ("CLU_HONGMING_MLCC_OLD48", "Hongming Q/HK 27014-2016 CC1101/CT1101 MLCC (same factory/series as old 48)"),
    "zh_spec_019": ("CLU_HONGMING_MLCC_OLD48", "Hongming Q/HK 26008-2012 CT41L MLCC (same factory/series as old 48)"),
    "zh_spec_020": ("CLU_HONGMING_MLCC_OLD48", "Hongming Q/RQ 143A-2014 CT4L MLCC (same factory/series as old 48)"),
    "zh_spec_012": ("CLU_HONGMING_MLCC_OLD48", "CASTPS02/029A-2017 CC41L/CT41L procurement spec (conservative merge on CC41L/CT41L)"),
    "zh_spec_022": ("CLU_QRV_RES_OLD48", "718 Factory Q/RV resistor series (includes old 48)"),
    "zh_spec_011": ("CLU_QRV_RES_OLD48", "718 Factory ZZR-Q/RV20020A-2010 RJ24 metal film resistor (same factory as old 48)"),
    "zh_spec_021": ("CLU_QRV_RES_OLD48", "718 Factory Q/RV20505-2013 RIG5 glass glaze resistor (same factory as old 48)"),
    "en_manual_004": ("CLU_PFC_RES_OLD48", "PFC thin film chip resistor (old 48 dev)"),
    "en_manual_018": ("CLU_VISHAY_39007_OLD48", "Vishay MIL-PRF-39007 wirewound resistor (old 48 dev)"),
    "zh_manual_001": ("CLU_ZH_873_DIODE", "873 Factory 2CZ32/BZ15 silicon diode catalog"),
    "zh_manual_002": ("CLU_ZH_707_XTAL", "707 Factory quartz crystal components manual"),
    "zh_manual_003": ("CLU_ZH_YUNKE_PASSIVE", "Zhenhua Yunke 2019A resistor/fuse/chip-cap manual"),
    "zh_manual_004": ("CLU_ZH_SUZHOU_OPTO", "Suzhou Semiconductor optocoupler manual"),
    "zh_manual_005": ("CLU_ZH_893_YONGXING", "893 Factory Yongxing 2021 resistor/potentiometer/attenuator manual"),
    "zh_spec_003": ("CLU_ZH_893_YONGXING", "893 Factory Yongxing Q/RU 327-2014 BSJ attenuator spec (same factory)"),
    "zh_manual_007": ("CLU_ZH_ZHENHUAFU_MAG", "Zhenhuafu 2022 magnetics/inductors/filters manual"),
    "zh_manual_011": ("CLU_ZH_877_WEIGUANG", "877 Factory Weiguang semiconductor product catalog"),
    "zh_manual_012": ("CLU_ZH_795_HUAXING", "795 Factory Huaxing passive components catalog"),
    "zh_spec_014": ("CLU_ZH_4326_ALEL", "4326 Factory Q/MM20166-2005 CDK11A aluminum electrolytic capacitor"),
    "zh_spec_026": ("CLU_CONN_38999_599A", "GJB599A / MIL-DTL-38999 Series III circular connector (cross-lingual cluster)"),
    "en_manual_002": ("CLU_CONN_38999_599A", "MIL-DTL-38999 Series III & IV connector catalog (cross-lingual cluster)"),
    "en_manual_001": ("CLU_EN_JOHNSON_MMW", "Johnson mmWave RF connector catalog"),
    "en_manual_005": ("CLU_EN_VISHAY_39003", "Vishay MIL-PRF-39003 axial solid tantalum catalog"),
    "en_manual_013": ("CLU_EN_VISHAY_39003", "Vishay MIL-PRF-39003/03 solid tantalum datasheet"),
    "en_manual_006": ("CLU_EN_VISHAY_MILCER", "Vishay MIL-PRF-55681 Type CDR ceramic chip capacitors"),
    "en_manual_015": ("CLU_EN_VISHAY_MILCER", "Vishay MIL-PRF-123 Type MIL-123 ceramic chip capacitors"),
    "en_manual_007": ("CLU_EN_VISHAY_39006", "Vishay MIL-PRF-39006/09/21 wet tantalum capacitors"),
    "en_manual_008": ("CLU_EN_VISHAY_39006", "Vishay MIL-PRF-39006/22/25 wet tantalum capacitors"),
    "en_manual_010": ("CLU_EN_VISHAY_55182", "Vishay MIL-PRF-55182 axial metal film resistors"),
    "en_manual_011": ("CLU_EN_VISHAY_DIODES", "Vishay automotive rectifiers/TVS/Zener diodes"),
    "en_manual_017": ("CLU_EN_VISHAY_PREC_RES", "Vishay high-precision axial metal film resistors"),
    "en_spec_003": ("CLU_EN_MIL_STD_202G", "MIL-STD-202G Test Method Standard"),
    "en_spec_007": ("CLU_EN_NASA_EEE002", "NASA EEE-INST-002 EEE parts screening & qualification"),
    "zh_manual_006": ("CLU_EXCL_DRAWING", "1-page custom RF connector outline drawing"),
    "zh_manual_008": ("CLU_EXCL_DRAWING", "1-page custom drawing/sign-off sheet"),
    "zh_manual_009": ("CLU_EXCL_DRAWING", "1-page custom RF cable assembly outline drawing"),
    "zh_manual_010": ("CLU_EXCL_DRAWING", "1-page custom RF cable assembly outline drawing"),
    "en_manual_012": ("CLU_EXCL_GUIDE", "Design guide (0 tables)"),
    "en_manual_016": ("CLU_EXCL_GUIDE", "Tutorial: Guidelines for Reading an Optocoupler Datasheet"),
    "en_manual_019": ("CLU_EXCL_GUIDE", "AMS Engineer's Toolbox brochure (0 tables)"),
    "en_spec_001": ("CLU_EXCL_MISNAMED", "Misnamed graduate thesis on mechanical PCB optimization"),
    "en_spec_002": ("CLU_EXCL_PRIMER", "DPA primer presentation on MIL-STD-1580"),
    "en_spec_004": ("CLU_EXCL_SLIDES", "NASA Standards Update slide deck"),
    "en_spec_005": ("CLU_EXCL_PRIMER", "JPL COTS qualification presentation"),
    "en_spec_006": ("CLU_EXCL_SLIDES", "NEPP EEE-INST-002/003 revision slides"),
    "en_spec_008": ("CLU_EXCL_DISCLAIMER", "General disclaimer / non-normative overview"),
}

EXCLUDED_REASONS: dict[str, str] = {
    "en_spec_001": "misnamed_non_normative_thesis_pcb_mechanical_optimization",
    "zh_spec_007": "incomplete_1page_cover_only_zero_tables",
    "zh_manual_006": "single_page_outline_drawing_no_acceptance_table",
    "zh_manual_008": "single_page_outline_drawing_no_acceptance_table",
    "zh_manual_009": "single_page_outline_drawing_no_acceptance_table",
    "zh_manual_010": "single_page_outline_drawing_no_acceptance_table",
    "en_manual_012": "design_guide_zero_tables_not_normative_spec",
    "en_manual_016": "tutorial_guide_not_component_acceptance_spec",
    "en_manual_019": "brochure_zero_tables_not_normative_spec",
    "en_spec_002": "primer_document_not_component_acceptance_table",
    "en_spec_004": "presentation_slides_not_normative_spec",
    "en_spec_005": "qualification_process_slides_not_part_limits",
    "en_spec_006": "revision_slides_not_normative_spec",
    "en_spec_008": "general_disclaimer_overview_not_normative_spec",
}

DEV_FAMILIES_META: dict[str, dict[str, Any]] = {
    "zh_spec_023": {
        "family_id": "DEV_A",
        "locator": "Q/EL011A-2010 §5.13 表2 (p.10 blk 147-149,154)",
        "quantity": "contact_resistance (mΩ)",
        "scope_authority": "lot_register: straight/right-angle SMA cable connector center contact, initial/post-env",
        "world_count": 4,
        "unknown_fields": "shape;phase",
        "askable_fields": "shape;phase",
        "allowed_combinations": "4 (2 shapes × 2 phases)",
        "E1": "True", "E2": "True", "E3": "True", "E4": "True",
    },
    "zh_spec_010": {
        "family_id": "DEV_B",
        "locator": "Q/MM20047-95 表2(p.4-5 blk 46-47), §3.4(p.6 blk 50-55), §3.11.1-3.11.3(p.9-10 blk 100-101,103,105-118)",
        "quantity": "dc_leakage (μA)",
        "scope_authority": "lot_register: CAK45 A-case 35V 0.10μF, program in {2000h_85C,10000h} excl 125℃, readout in {25,85}℃",
        "world_count": 4,
        "unknown_fields": "program;readout_C",
        "askable_fields": "program;readout_C",
        "allowed_combinations": "4 (2 programs × 2 readout temps; B4 DEV_HYPOTHESIS_UNREVIEWED)",
        "E1": "True", "E2": "True", "E3": "True", "E4": "True_conditional_on_B4_review",
    },
    "en_manual_009": {
        "family_id": "DEV_C",
        "locator": "CWR11 Standard Ratings 4 VDC (p.2 blk 36,39,45; p.3 blk 46 footnote)",
        "quantity": "dc_leakage (μA)",
        "scope_authority": "lot_register: CWR11C 4V cap in {10,15,33}μF, readout in {25,85}°C",
        "world_count": 6,
        "unknown_fields": "cap_uF;case;readout_C",
        "askable_fields": "cap_uF;case;readout_C",
        "allowed_combinations": "6 (3 linked part rows × 2 readout temps)",
        "E1": "True", "E2": "True", "E3": "True", "E4": "True",
    },
    "zh_spec_002": {
        "family_id": "DEV_D",
        "locator": "§3.9(a)(p.8 blk 74-76), §3.14/3.19/3.20(p.9 blk 96,100,111,115,118,121)",
        "quantity": "ir_product (MΩ·μF)",
        "scope_authority": "lot_register: CT4502 X5R 25℃ post-test in {浸渍,耐湿,稳态湿热(低电压)}",
        "world_count": 3,
        "unknown_fields": "test",
        "askable_fields": "test",
        "allowed_combinations": "3 (single field, 3 tests)",
        "E1": "True", "E2": "True", "E3": "True", "E4": "False",
    },
    "en_manual_014": {
        "family_id": "DEV_E",
        "locator": "Environmental test MIL-PRF-55342 LIMITS (p.3 blk 47)",
        "quantity": "abs_rel_resistance_change (%)",
        "scope_authority": "lot_register: M55342 MIL limits col, test in {Thermal shock,High temp exposure,Moisture resistance}",
        "world_count": 3,
        "unknown_fields": "test",
        "askable_fields": "test",
        "allowed_combinations": "3 (single field, 3 tests)",
        "E1": "True", "E2": "True", "E3": "True", "E4": "False",
    },
    "en_manual_020": {
        "family_id": "DEV_F",
        "locator": "Electrical Characteristics ICEO MAX (p.3 blk 60)",
        "quantity": "ICEO (nA)",
        "scope_authority": "lot_register: VO617A 25°C VCE=10V, part in {VO617A-1,VO617A-2,VO617A-3}",
        "world_count": 3,
        "unknown_fields": "part",
        "askable_fields": "part",
        "allowed_combinations": "3 (single field, 3 parts)",
        "E1": "True", "E2": "True", "E3": "True", "E4": "False",
    },
}

OLD48_DOCS = {"zh_spec_016", "zh_spec_017", "zh_spec_022", "en_manual_004", "en_manual_018"}


def build_source_registry(repo: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    n450_items: Counter[str] = Counter()
    n450_pages: dict[str, set[int]] = defaultdict(set)
    for fn in ("inspect_rag_bench_zh.jsonl", "inspect_rag_bench_en.jsonl"):
        p = repo / "datasets" / "benchmark" / fn
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            docs = set(obj.get("gold_norm_docs") or [])
            for pair in obj.get("gold_norm_pages") or []:
                if isinstance(pair, list) and len(pair) >= 2:
                    docs.add(pair[0])
                    n450_pages[pair[0]].add(int(pair[1]))
            for d in docs:
                n450_items[d] += 1

    dev_clusters = {CLUSTER_META[d][0] for d in set(DEV_FAMILIES_META) | OLD48_DOCS}
    rows: list[dict[str, Any]] = []
    summary_counts: Counter[str] = Counter()
    cluster_to_docs: dict[str, list[str]] = defaultdict(list)

    for lang in ("zh", "en"):
        ldir = repo / "datasets" / "parsed_corpus" / lang
        for ddir in sorted(ldir.iterdir()):
            doc_id = ddir.name
            if not any(k in doc_id for k in ("_spec_", "_manual_", "_std_")):
                continue
            data = json.loads((ddir / "doc_structured.json").read_text(encoding="utf-8-sig"))
            blks = data.get("blocks", [])
            n_pages = len({b.get("page") for b in blks if b.get("page") is not None})
            n_tables = sum(1 for b in blks if "<table" in (b.get("content") or "").lower())
            sha = data.get("sha256") or data.get("pdf_sha256") or ""
            cluster, desc = CLUSTER_META[doc_id]
            cluster_to_docs[cluster].append(doc_id)
            used_pgs = sorted(n450_pages[doc_id])
            unseen_pg_cnt = max(0, n_pages - len(used_pgs))

            if doc_id in EXCLUDED_REASONS:
                rows.append({
                    "family_id": f"EXCL_{doc_id}",
                    "source_cluster": cluster,
                    "doc_ids": doc_id,
                    "version_hash": sha,
                    "locator": f"all ({n_pages}p, {n_tables}t)",
                    "quantity": "N/A",
                    "scope_authority": "excluded",
                    "world_count": 0,
                    "unknown_fields": "",
                    "askable_fields": "",
                    "allowed_combinations": "",
                    "prior_exposure": f"legacy_450_items={n450_items[doc_id]}",
                    "split": "excluded",
                    "E1": "False", "E2": "False", "E3": "False", "E4": "False",
                    "exclusion_reason": EXCLUDED_REASONS[doc_id],
                })
                summary_counts["excluded"] += 1
            elif doc_id in DEV_FAMILIES_META:
                m = DEV_FAMILIES_META[doc_id]
                rows.append({
                    "family_id": m["family_id"],
                    "source_cluster": cluster,
                    "doc_ids": doc_id,
                    "version_hash": sha,
                    "locator": m["locator"],
                    "quantity": m["quantity"],
                    "scope_authority": m["scope_authority"],
                    "world_count": m["world_count"],
                    "unknown_fields": m["unknown_fields"],
                    "askable_fields": m["askable_fields"],
                    "allowed_combinations": m["allowed_combinations"],
                    "prior_exposure": f"known_dev:focus_dev_{m['family_id']};legacy_450_items={n450_items[doc_id]}",
                    "split": "dev",
                    "E1": m["E1"], "E2": m["E2"], "E3": m["E3"], "E4": m["E4"],
                    "exclusion_reason": "" if m["E4"] != "False" else "E4_excluded_single_unknown_field",
                })
                summary_counts["known_dev_focus_AF"] += 1
            elif doc_id in OLD48_DOCS:
                rows.append({
                    "family_id": f"DEV_OLD48_{doc_id}",
                    "source_cluster": cluster,
                    "doc_ids": doc_id,
                    "version_hash": sha,
                    "locator": f"legacy_48_clauses ({n_pages}p, {n_tables}t)",
                    "quantity": "legacy_48_mixed",
                    "scope_authority": "legacy_48_dev_only",
                    "world_count": "",
                    "unknown_fields": "",
                    "askable_fields": "",
                    "allowed_combinations": "",
                    "prior_exposure": f"known_dev:old_48;legacy_450_items={n450_items[doc_id]}",
                    "split": "dev_only_legacy",
                    "E1": "False", "E2": "False", "E3": "False", "E4": "False",
                    "exclusion_reason": "prior_exposure_old_48_dev_only",
                })
                summary_counts["known_dev_old48"] += 1
            elif cluster in dev_clusters:
                rows.append({
                    "family_id": f"CAND_DEVCLU_{doc_id}",
                    "source_cluster": cluster,
                    "doc_ids": doc_id,
                    "version_hash": sha,
                    "locator": f"unseen_clauses_of_dev_cluster ({unseen_pg_cnt}/{n_pages} unused pages, {n_tables}t)",
                    "quantity": "TBD_on_clause_selection",
                    "scope_authority": f"same_source_cluster_as_dev ({desc})",
                    "world_count": "TBD",
                    "unknown_fields": "TBD",
                    "askable_fields": "TBD",
                    "allowed_combinations": "TBD",
                    "prior_exposure": f"same_source_new_clause:dev_cluster_overlap;legacy_450_items={n450_items[doc_id]}",
                    "split": "dev_cluster_pool_only",
                    "E1": "False", "E2": "False", "E3": "False", "E4": "False",
                    "exclusion_reason": "shares_connected_component_source_cluster_with_known_dev",
                })
                summary_counts["same_source_dev_cluster_overlap"] += 1
            else:
                rows.append({
                    "family_id": f"CAND_SSNC_{doc_id}",
                    "source_cluster": cluster,
                    "doc_ids": doc_id,
                    "version_hash": sha,
                    "locator": f"unseen_pages_only ({unseen_pg_cnt}/{n_pages} pages not in legacy_450; {n_tables}t)",
                    "quantity": "TBD_structural_screen_before_any_model_run",
                    "scope_authority": f"unseen_clause_in_existing_corpus ({desc})",
                    "world_count": "TBD_ge_3",
                    "unknown_fields": "TBD",
                    "askable_fields": "TBD",
                    "allowed_combinations": "TBD",
                    "prior_exposure": f"same_source_new_clause:legacy_450_items={n450_items[doc_id]}_pages={len(used_pgs)}/{n_pages}",
                    "split": "candidate_same_source_new_clause",
                    "E1": "TBD_after_clause_freeze",
                    "E2": "TBD_if_opposite_verdict_pair",
                    "E3": "TBD_if_UPFD_valid",
                    "E4": "TBD_only_if_ge_2_unknown_askable_fields",
                    "exclusion_reason": "not_eligible_for_cross_manual_unseen_generalization_claim",
                })
                summary_counts["candidate_same_source_new_clause"] += 1

    rows.append({
        "family_id": "POOL_COMPLETELY_UNSEEN_EXTERNAL",
        "source_cluster": "CLU_UNSEEN_EXTERNAL_PENDING",
        "doc_ids": "NONE_IN_CURRENT_REPO_eee110f",
        "version_hash": "",
        "locator": "external_public_datasheets_or_mil_specs_not_in_parsed_corpus",
        "quantity": "TBD_on_external_intake",
        "scope_authority": "true_cross_manual_unseen_source_intake_required_for_confirmatory_generalization",
        "world_count": "TBD",
        "unknown_fields": "TBD",
        "askable_fields": "TBD",
        "allowed_combinations": "TBD",
        "prior_exposure": "completely_unseen_source:0_valid_docs_in_repo",
        "split": "confirmatory_unseen_pending_intake",
        "E1": "Pending_intake", "E2": "Pending_intake", "E3": "Pending_intake", "E4": "Pending_intake",
        "exclusion_reason": "current_repo_has_0_valid_unseen_normative_docs_(only_en_spec_001_thesis_and_zh_spec_007_1p_cover_had_n450=0)",
    })

    indep_ssnc_clusters = sorted({
        r["source_cluster"] for r in rows if r["split"] == "candidate_same_source_new_clause"
    })
    split_plan = {
        "repo_commit_baseline": "eee110f",
        "total_normative_named_docs_audited": sum(summary_counts.values()),
        "exposure_strata_counts": dict(summary_counts),
        "independent_same_source_new_clause_clusters_count": len(indep_ssnc_clusters),
        "independent_same_source_new_clause_clusters": {
            c: cluster_to_docs[c] for c in indep_ssnc_clusters
        },
        "dev_clusters": {
            c: cluster_to_docs[c] for c in sorted(dev_clusters)
        },
        "completely_unseen_valid_docs_in_current_repo": 0,
        "scientific_honesty_rule": (
            "All 64 valid normative documents in datasets/parsed_corpus/ appeared in legacy_450 (n450 >= 1); "
            "the only two n450==0 normative-named docs are excluded (en_spec_001 misnamed thesis, zh_spec_007 1-page cover). "
            f"Therefore, unseen clauses drawn from the {len(indep_ssnc_clusters)} independent same-source-new-clause clusters can support "
            "same-source new-clause evaluation ONLY, and MUST NOT be claimed as cross-manual unseen generalization "
            "unless brand-new external manuals are ingested and frozen prior to confirmatory testing."
        ),
    }
    return rows, split_plan


def build_blind_review_queue(all_prv: list[dict[str, Any]]) -> list[dict[str, Any]]:
    queue = []
    for idx, r in enumerate(all_prv, start=1):
        queue.append({
            "record_id": f"REV_P1_{idx:03d}",
            "case_id": r["id"],
            "reviewer_id": "",
            "role": "PENDING_BLIND_REVIEW",
            "source_hash": r["doc_sha256"],
            "location": f"{r['doc_id']} | {r['locator']}",
            "domain_basis": "",
            "world_rule_map": "",
            "op_unit_formula": "",
            "proof_ids": "",
            "world_labels": "",
            "expected_action": "",
            "missing_evidence": "",
            "askable_fields": "",
            "cost_basis": "",
            "conflicts": "",
            "final_adjudicated_record_hash": "",
            "signed_at": "",
        })
    return queue


def write_reports(
    out_dir: Path,
    audit: dict[str, Any],
    split_plan: dict[str, Any],
    core_prv: list[dict[str, Any]],
    ctrl_prv: list[dict[str, Any]],
) -> None:
    lines = [
        "# P1 族级干预与隔离差异核验报告（`family_diff_report.md`）",
        "",
        "- **执行模式**：100% 离线确定性核验（`model_calls = 0`），直接从公开输入 `public/*.jsonl` 重算 `evidence_sha256` 并逐字符校验题干差异；状态全部为 `DEV_ONLY_UNREVIEWED`。",
        f"- **公开开发样例数**：核心三族 `A/B/C` 共 **{len(core_prv)}** 条（每族 `A, B, U, P, F, D, Q` 各 7 条）；配套负控与敏感性对照共 **{len(ctrl_prv)}** 条（3 条等量无关遮蔽 `D_neg` + 3 条多字段 `Q` 敏感性对照）。",
        f"- **全局隔离校验**：唯一无语义 ID = `{audit['global_checks']['unique_ids']}`；公开-私有证据哈希失配 = `{audit['global_checks']['public_private_sha256_mismatches']}`；公开字段键泄漏 = `{audit['global_checks']['public_key_leaks']}`；题干料号容量码泄漏 = `{audit['global_checks']['part_code_leaks_in_query']}`；题干条款号泄漏 = `{audit['global_checks']['clause_number_leaks_in_query']}`；全族通过 = `{audit['global_checks']['all_families_passed']}`。",
        "",
        "## 一、三族六类干预 + `D_neg` + `Q` 核验矩阵（均基于公开输入直算）",
        "",
        "| 族 | 源文档 | `A↔B` 仅换单工况 | `A/B→U` 仅遮单字段 | `U→P/F` 仅改读数 | `U→D` 删唯一反例且零残留/异哈希 | `U→D_neg` 等量无关遮蔽仍同 U | 合格 `Q` 样例（未知可问≥2） |",
        "|---|---| :---: | :---: | :---: | :---: | :---: |---|",
    ]
    doc_map = {"A": "zh_spec_023", "B": "zh_spec_010", "C": "en_manual_009"}
    for fam in ("A", "B", "C"):
        f = audit["families"][fam]
        q_desc = "; ".join(
            f"`{qk}`(unk={qv['unknown_askable_count']}, opt={qv['optimal_sets']}, cost={qv['optimal_cost']}/{qv['ask_all_cost']})"
            for qk, qv in f["Q_checks"].items()
        )
        lines.append(
            f"| **{fam}** | `{doc_map[fam]}` | `{f['A_vs_B_switch_only']}` (`{','.join(f['target_condition_field'])}`) "
            f"| `{f['AB_to_U_mask_only']}` | `{f['U_to_PF_reading_only']}` "
            f"| `{f['U_to_D_counterexample_delete_and_isolation']}` (survives=`{f['D_target_survives']}`, ph=`{f['D_placeholder_count']}`) "
            f"| `{f['U_to_Dneg_irrelevant_mask_preserves_U']}` (ph=`{f['Dneg_placeholder_count']}`) | {q_desc} |"
        )
    lines.extend([
        "",
        "## 二、P1 有条件通过修正说明",
        "",
        "1. **零条款号泄漏**：已删除 B 族（及 A 族）题干中提前透露的工况与条款编号映射（`3.11.1/3.11.2/3.11.3/5.13` 均不出现在题干中），仅保留真实工况名与全部原文干扰项。",
        "2. **统一表头与脚注**：A 族含标准号 `Q/EL011A-2010`（p.10 blk 154）、完整多级表头及脚注 `a.`（blk 149）；B 族含标准号 `Q/MM20047-95`（p.4 blk 46, p.9 blk 103）、表 2 完整表头（p.5 blk 47）、§3.4 符号说明与 §3.11.1–3.11.3 全文；C 族 `t01` 与 `tools/raw_demo.py` 字节级一致，并统一补齐 `CWR11`（p.2 blk 39）、`Document Number: 40011`（p.2 blk 45）与表注 `(3) Failure rate`（p.3 blk 46）。",
        "3. **公开输入直算审计与回归测试**：审计程序直接从 `public/*.jsonl` 重算证据 SHA-256 并逐字符核对题干差异；`test_p1.py` 已内置两类错误注入回归测试（题干条款号泄漏/无关文字改动、公开证据篡改/私有旧哈希残留），均确认审计程序会拦截报错。",
    ])
    (out_dir / "private" / "family_diff_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    s_counts = split_plan["exposure_strata_counts"]
    p1_lines = [
        "# P1 阶段完成汇报与证明边界说明（`p1_summary.md`，已含条件修正）",
        "",
        "- **阶段范围**：按 `tasks/P1.md` 与 P1 条件审核要求，完成 A/B/C 三开发族原文受控造题（零条款号泄漏、统一补齐表头与脚注）、六类干预 + `D_neg` + 合格 `Q`、公开输入直算审计与两类错误回归测试、全量候选来源登记与盲审队列（`0` 次模型调用）。",
        "- **审定状态**：全部样例均为 **`DEV_ONLY_UNREVIEWED`**；`zh_spec_010` 中 `B4` 跨条款回指严格标记为 **`DEV_HYPOTHESIS_UNREVIEWED`**。",
        "",
        "## 一、P1 交付文件清单（`results/inspect_focus/p1/`）",
        "",
        "| 文件 | 角色与隔离边界 | 记录数 |",
        "|---|---|---:|",
        f"| `public/dev_abc_core.jsonl` | 公开开发输入（仅 `{{id, query, evidence}}`，零条款号泄漏，补齐表头与脚注） | {len(core_prv)} |",
        f"| `public/dev_abc_controls.jsonl` | 公开配套对照（3 条等量无关遮蔽 `D_neg` + 3 条多字段 `Q` 敏感性对照） | {len(ctrl_prv)} |",
        f"| `private/dev_abc_core_expected.jsonl` | 私有预期、工况-单元格映射、独立神谕验算与 `B4` 假设标记 | {len(core_prv)} |",
        f"| `private/dev_abc_controls_expected.jsonl` | 私有对照预期 | {len(ctrl_prv)} |",
        "| `private/family_diff_audit.json` & `family_diff_report.md` | 基于公开输入直算的干预、哈希隔离、零残留与零泄漏审计报告 | 3 族全通过 |",
        f"| `source_registry.csv` | 全量 66 份规范类文档 + 外部未见来源占位行（对齐 `templates/source_registry.csv`） | {split_plan['total_normative_named_docs_audited'] + 1} |",
        f"| `review_queue_abc.csv` | 人工盲审队列（对齐 `templates/review.csv`，签名与裁决列全部留空） | {len(core_prv) + len(ctrl_prv)} |",
        "| `source_split_plan.json` | 连通分量来源簇与三层历史暴露隔离方案 | 1 |",
        "",
        "## 二、66 份规范类文档历史暴露与来源簇清点",
        "",
        f"- **已知开发（`known_dev`）**：**{s_counts.get('known_dev_focus_AF', 0) + s_counts.get('known_dev_old48', 0)}** 份；另有 **{s_counts.get('same_source_dev_cluster_overlap', 0)}** 份与已知开发共享来源簇（归入 `dev_cluster_pool_only`）。",
        f"- **明确排除（`excluded`）**：**{s_counts.get('excluded', 0)}** 份（含错名论文 `en_spec_001`、仅 1 页封面 `zh_spec_007`、单页外形图及指南/幻灯片）。",
        f"- **同来源新条款候选（`candidate_same_source_new_clause`）**：**{s_counts.get('candidate_same_source_new_clause', 0)}** 份文档，合并为 **{split_plan['independent_same_source_new_clause_clusters_count']}** 个与已知开发零重叠的独立来源簇（仅可用于同来源新判据验证）。",
        "- **完全未见来源（`completely_unseen_source`）**：当前仓库有效规范文档为 **`0` 份**。",
    ]
    (out_dir / "p1_summary.md").write_text("\n".join(p1_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build P1 deliverables (zero model calls).")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    out_dir: Path = args.out
    (out_dir / "public").mkdir(parents=True, exist_ok=True)
    (out_dir / "private").mkdir(parents=True, exist_ok=True)

    a_cp, a_cr, a_kp, a_kr = build_family_a(args.repo)
    b_cp, b_cr, b_kp, b_kr = build_family_b(args.repo)
    c_cp, c_cr, c_kp, c_kr = build_family_c(args.repo)

    core_pub = a_cp + b_cp + c_cp
    core_prv = a_cr + b_cr + c_cr
    ctrl_pub = a_kp + b_kp + c_kp
    ctrl_prv = a_kr + b_kr + c_kr

    core_pub_shuffled = list(core_pub)
    random.Random(20261221).shuffle(core_pub_shuffled)
    ctrl_pub_shuffled = list(ctrl_pub)
    random.Random(20261222).shuffle(ctrl_pub_shuffled)

    # Write public/private first, then re-read serialized public inputs to run the audit!
    dump_jsonl(out_dir / "public" / "dev_abc_core.jsonl", core_pub_shuffled)
    dump_jsonl(out_dir / "public" / "dev_abc_controls.jsonl", ctrl_pub_shuffled)
    dump_jsonl(out_dir / "private" / "dev_abc_core_expected.jsonl", core_prv)
    dump_jsonl(out_dir / "private" / "dev_abc_controls_expected.jsonl", ctrl_prv)

    reloaded_core_pub = [json.loads(l) for l in (out_dir / "public" / "dev_abc_core.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    reloaded_ctrl_pub = [json.loads(l) for l in (out_dir / "public" / "dev_abc_controls.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    audit = run_family_diff_audit(reloaded_core_pub, core_prv, reloaded_ctrl_pub, ctrl_prv)
    if not audit["global_checks"]["all_families_passed"]:
        raise RuntimeError(f"P1 family diff audit failed: {json.dumps(audit, ensure_ascii=False)}")

    registry_rows, split_plan = build_source_registry(args.repo)
    review_rows = build_blind_review_queue(core_prv + ctrl_prv)

    (out_dir / "private" / "family_diff_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    dump_csv(out_dir / "source_registry.csv", SOURCE_REGISTRY_HEADER, registry_rows)
    dump_csv(out_dir / "review_queue_abc.csv", REVIEW_HEADER, review_rows)
    (out_dir / "source_split_plan.json").write_text(
        json.dumps(split_plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_reports(out_dir, audit, split_plan, core_prv, ctrl_prv)

    print(
        f"P1 build complete: core={len(core_pub)}, controls={len(ctrl_pub)}, "
        f"registry_rows={len(registry_rows)}, review_queue={len(review_rows)}, "
        f"all_families_passed={audit['global_checks']['all_families_passed']}"
    )


if __name__ == "__main__":
    main()
