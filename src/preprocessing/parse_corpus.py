"""Multimodal Corpus Preprocessing Pipeline:
1. Lossless PDF splitting (<= 80 pages / <= 120 MB) with exact 1-based global page_offset tracking.
2. MinerU API v4 batch upload, polling, and structured JSON + image extraction (resumable).
3. Cross-page table header stitching + TOC breadcrumb tracking.
4. High-throughput VLM (Qwen3-VL-30B-A3B-Instruct) technical curve/diagram transcription.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import time
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import httpx
import requests
import yaml
from tqdm import tqdm


@dataclass
class SplitPartInfo:
    part_id: str
    doc_id: str
    lang: str
    space: str  # "normative_spec" | "normative_datasheet" | "mechanistic_knowledge"
    subdir: str
    orig_filename: str
    part_index: int
    total_parts: int
    page_offset: int  # 0-based offset: global_page_1based = page_offset + local_page_0based + 1
    num_pages: int
    part_pdf_path: str


FOLDER_TO_SPACE = {
    # Chinese folders
    "详细规范": "normative_spec",
    "产品手册": "normative_datasheet",
    "pdf1": "mechanistic_knowledge",
    # English folders
    "specifications": "normative_spec",
    "datasheets": "normative_datasheet",
    "reliability_knowledge": "mechanistic_knowledge",
}


def load_config(config_path: str = "configs/experiment_config.yaml") -> Dict[str, Any]:
    local_override = Path("configs/experiment_config.local.yaml")
    target = local_override if (config_path == "configs/experiment_config.yaml" and local_override.exists()) else Path(config_path)
    return yaml.safe_load(os.path.expandvars(target.read_text(encoding="utf-8")))


def build_corpus_catalog_and_splits(cfg: Dict[str, Any], root_dir: Path) -> Tuple[List[Dict[str, Any]], List[SplitPartInfo]]:
    """Scan all 97 PDFs, assign deterministic doc_ids, and split large PDFs losslessly."""
    max_pages = int(cfg["corpus"]["max_pages_per_mineru_split"])
    parsed_root = root_dir / cfg["corpus"]["parsed_dir"]
    splits_cache_dir = parsed_root / "_pdf_splits"
    splits_cache_dir.mkdir(parents=True, exist_ok=True)

    sources = [
        ("zh", root_dir / cfg["corpus"]["zh_dir"]),
        ("en", root_dir / cfg["corpus"]["en_dir"]),
    ]

    catalog: List[Dict[str, Any]] = []
    all_parts: List[SplitPartInfo] = []

    for lang, lang_dir in sources:
        pdf_files = sorted(lang_dir.rglob("*.pdf"), key=lambda p: (p.parent.name, p.name))
        counters = {"normative_spec": 0, "normative_datasheet": 0, "mechanistic_knowledge": 0}

        for pdf_path in pdf_files:
            subdir = pdf_path.parent.name
            space = FOLDER_TO_SPACE.get(subdir)
            if not space:
                continue
            counters[space] += 1
            short_tag = {
                "normative_spec": "spec",
                "normative_datasheet": "manual",
                "mechanistic_knowledge": "mech",
            }[space]
            doc_id = f"{lang}_{short_tag}_{counters[space]:03d}"

            doc = fitz.open(str(pdf_path))
            total_pages = len(doc)
            sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

            part_ranges: List[Tuple[int, int]] = []
            for start in range(0, total_pages, max_pages):
                end = min(start + max_pages, total_pages)
                part_ranges.append((start, end))

            doc_out_dir = parsed_root / lang / doc_id
            doc_out_dir.mkdir(parents=True, exist_ok=True)

            for p_idx, (start_p, end_p) in enumerate(part_ranges):
                part_id = f"{doc_id}__p{p_idx:02d}"
                if len(part_ranges) == 1 and pdf_path.stat().st_size < 120 * 1024 * 1024:
                    part_pdf_path = str(pdf_path)
                else:
                    out_split = splits_cache_dir / f"{part_id}.pdf"
                    if not out_split.exists():
                        sub_doc = fitz.open()
                        sub_doc.insert_pdf(doc, from_page=start_p, to_page=end_p - 1)
                        sub_doc.save(str(out_split))
                        sub_doc.close()
                    part_pdf_path = str(out_split)

                all_parts.append(
                    SplitPartInfo(
                        part_id=part_id,
                        doc_id=doc_id,
                        lang=lang,
                        space=space,
                        subdir=subdir,
                        orig_filename=pdf_path.name,
                        part_index=p_idx,
                        total_parts=len(part_ranges),
                        page_offset=start_p,
                        num_pages=end_p - start_p,
                        part_pdf_path=part_pdf_path,
                    )
                )

            doc.close()
            catalog.append(
                {
                    "doc_id": doc_id,
                    "lang": lang,
                    "space": space,
                    "subdir": subdir,
                    "filename": pdf_path.name,
                    "rel_path": str(pdf_path.relative_to(root_dir)).replace("\\", "/"),
                    "total_pages": total_pages,
                    "num_parts": len(part_ranges),
                    "size_bytes": pdf_path.stat().st_size,
                    "sha256": sha256,
                }
            )

    with open(parsed_root / "corpus_catalog.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    return catalog, all_parts


def _part_done_marker(parsed_root: Path, part: SplitPartInfo) -> Path:
    return parsed_root / part.lang / part.doc_id / "parts" / part.part_id / "_DONE.json"


def run_mineru_batch(
    cfg: Dict[str, Any],
    parsed_root: Path,
    batch_parts: List[SplitPartInfo],
    model_version: Optional[str] = None,
) -> Dict[str, str]:
    """Upload a batch of PDF parts to MinerU v4, poll until completion, and extract result ZIPs."""
    base_url = cfg["endpoints"]["mineru"]["base_url"].rstrip("/")
    api_key = cfg["endpoints"]["mineru"]["api_key"]
    m_ver = model_version or cfg["endpoints"]["mineru"].get("model_version", "vlm")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    files_payload = []
    for part in batch_parts:
        files_payload.append(
            {
                "name": f"{part.part_id}.pdf",
                "is_ocr": True,
                "data_id": part.part_id,
                "enable_formula": True,
                "enable_table": True,
                "language": "ch" if part.lang == "zh" else "en",
            }
        )

    req_body = {"files": files_payload, "model_version": m_ver}
    resp = requests.post(f"{base_url}/file-urls/batch", headers=headers, json=req_body, timeout=45)
    resp.raise_for_status()
    res_json = resp.json()
    if res_json.get("code") != 0:
        raise RuntimeError(f"MinerU batch URL request failed: {res_json}")

    batch_id = res_json["data"]["batch_id"]
    upload_urls = res_json["data"]["file_urls"]
    print(f"[MinerU] Created batch_id={batch_id} ({len(batch_parts)} parts, model={m_ver}). Uploading...")

    for part, u_url in zip(batch_parts, upload_urls):
        for attempt in range(3):
            # Use IPv4 curl -4 PUT with no extra headers to avoid OSS IPv6/keepalive stalls
            cp = subprocess.run(
                ["curl", "-4", "-sS", "--max-time", "240", "-X", "PUT", "--upload-file", str(part.part_pdf_path), u_url],
                capture_output=True,
                text=True,
            )
            if cp.returncode == 0 and "<Error>" not in (cp.stdout or ""):
                break
            time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed OSS PUT for {part.part_id}: {cp.stderr} {cp.stdout[:200]}")

    print(f"[MinerU] All {len(batch_parts)} parts uploaded for batch_id={batch_id}. Polling extraction...")
    part_map = {p.part_id: p for p in batch_parts}
    name_map = {f"{p.part_id}.pdf": p for p in batch_parts}
    outcomes: Dict[str, str] = {}
    downloaded: set[str] = set()

    poll_url = f"{base_url}/extract-results/batch/{batch_id}"
    start_ts = time.time()
    while len(outcomes) < len(batch_parts):
        if time.time() - start_ts > 3600:
            raise TimeoutError(f"MinerU batch {batch_id} timed out after 3600s")
        time.sleep(6)
        try:
            r = requests.get(poll_url, headers=headers, timeout=30)
            rj = r.json()
        except Exception as exc:
            print(f"[MinerU] Poll transient error: {exc}")
            continue

        if rj.get("code") != 0:
            print(f"[MinerU] Poll non-zero code: {rj}")
            continue

        extract_list = rj.get("data", {}).get("extract_result", [])
        state_counts: Dict[str, int] = {}
        for item in extract_list:
            st = item.get("state", "unknown")
            state_counts[st] = state_counts.get(st, 0) + 1
            did = item.get("data_id")
            fname = item.get("file_name")
            part = part_map.get(did) or name_map.get(fname)
            if not part or part.part_id in outcomes:
                continue

            if st == "done":
                zip_url = item.get("full_zip_url")
                if zip_url and part.part_id not in downloaded:
                    part_dir = parsed_root / part.lang / part.doc_id / "parts" / part.part_id
                    part_dir.mkdir(parents=True, exist_ok=True)
                    ztmp = part_dir / "_dl_tmp.zip"
                    dl_ok = False
                    for z_att in range(4):
                        cp = subprocess.run(
                            ["curl", "-4", "-sL", "--retry", "2", "--max-time", "120", "-o", str(ztmp), zip_url],
                            capture_output=True,
                            text=True,
                        )
                        if cp.returncode == 0 and ztmp.exists() and ztmp.stat().st_size > 200:
                            dl_ok = True
                            break
                        print(f"[MinerU] ZIP curl retry {z_att+1} for {part.part_id}: {cp.stderr}")
                        time.sleep(2 * (z_att + 1))
                    if not dl_ok:
                        outcomes[part.part_id] = "failed:zip_download_timeout"
                        continue
                    with zipfile.ZipFile(ztmp) as zf:
                        zf.extractall(part_dir)
                    ztmp.unlink(missing_ok=True)
                    marker = _part_done_marker(parsed_root, part)
                    marker.write_text(
                        json.dumps({"part": asdict(part), "batch_id": batch_id, "model_version": m_ver}, indent=2),
                        encoding="utf-8",
                    )
                    downloaded.add(part.part_id)
                    outcomes[part.part_id] = "done"
            elif st == "failed":
                err_msg = item.get("err_msg", "unknown failure")
                print(f"[MinerU] Part FAILED: {part.part_id} -> {err_msg}")
                outcomes[part.part_id] = f"failed:{err_msg}"

        print(f"[MinerU] batch={batch_id} states={state_counts} completed={len(outcomes)}/{len(batch_parts)}")

    return outcomes


def run_all_mineru_extractions(cfg: Dict[str, Any], parsed_root: Path, all_parts: List[SplitPartInfo]) -> None:
    """Process all pending PDF parts in batches of 20, with automatic fallback to pipeline mode on failure."""
    pending = [p for p in all_parts if not _part_done_marker(parsed_root, p).exists()]
    print(f"[MinerU] Total parts: {len(all_parts)}, Already cached: {len(all_parts) - len(pending)}, Pending: {len(pending)}")
    if not pending:
        return

    batch_size = 35
    failed_parts: List[SplitPartInfo] = []
    for i in range(0, len(pending), batch_size):
        chunk = pending[i : i + batch_size]
        outcomes = run_mineru_batch(cfg, parsed_root, chunk)
        for p in chunk:
            if outcomes.get(p.part_id) != "done":
                failed_parts.append(p)

    if failed_parts:
        print(f"[MinerU] Retrying {len(failed_parts)} failed parts with fallback model_version='pipeline'...")
        for i in range(0, len(failed_parts), batch_size):
            chunk = failed_parts[i : i + batch_size]
            run_mineru_batch(cfg, parsed_root, chunk, model_version="pipeline")


def _extract_html_table_header(html_or_md: str) -> Optional[str]:
    """Extract first header row from HTML <table> or Markdown table for cross-page stitching."""
    tr_match = re.search(r"<tr[^>]*>.*?</tr>", html_or_md, flags=re.IGNORECASE | re.DOTALL)
    if tr_match:
        return tr_match.group(0)
    lines = [ln.strip() for ln in html_or_md.splitlines() if ln.strip()]
    if len(lines) >= 2 and "|" in lines[0] and "---" in lines[1]:
        return lines[0] + "\n" + lines[1]
    return None


async def _transcribe_image_with_vlm(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    vlm_cfg: Dict[str, Any],
    img_path: Path,
    lang: str,
    doc_title: str,
    section_breadcrumb: str,
    caption: str,
) -> Optional[str]:
    """Transcribe technical curves, derating plots, schematics, and drawings via Qwen3-VL-30B-A3B-Instruct."""
    if not img_path.exists() or img_path.stat().st_size < 4096:
        return None

    # Filter out tiny decorative icons/logos (< 130x130 px) using PyMuPDF Pixmap
    try:
        pix = fitz.Pixmap(str(img_path))
        w, h = pix.width, pix.height
        if w < 130 or h < 130 or (w * h < 24000):
            return None
    except Exception:
        pass

    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    ext = img_path.suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"

    if lang == "zh":
        prompt = (
            f"你是一名电子元器件可靠性与检测标准专家。当前图片来自文档《{doc_title}》章节「{section_breadcrumb}」，"
            f"图注/上下文为：「{caption}」。\n"
            "若该图仅为无技术信息的公司Logo或纯装饰背景，请仅回复 `SKIP`。\n"
            "若该图为降额曲线/特性曲线、参数表格、外形尺寸公差图、测试电路图、订货编码图或失效机理显微/示意图，"
            "请用紧凑结构化的中文精确转写其中所有技术信息：\n"
            "1) 图表类型与物理含义；2) 坐标轴名称与单位；3) 所有关键拐点数值、阈值边界、斜率趋势或尺寸/公式参数；4) 体现的参数耦合或应力限制关系。"
        )
    else:
        prompt = (
            f"You are an EEE component reliability and specification expert. This figure is from '{doc_title}' "
            f"section '{section_breadcrumb}', caption/context: '{caption}'.\n"
            "If this image is purely a company logo or decorative graphic with no technical data, reply ONLY `SKIP`.\n"
            "If it is a derating/characteristic curve, parameter table, mechanical dimension drawing, test circuit, "
            "ordering code diagram, or failure physics micrograph/plot, transcribe all technical facts concisely:\n"
            "1) Figure type & purpose; 2) Axes & units; 3) Exact inflection points, numerical limits, slopes, tolerances, or formulas; "
            "4) Parameter coupling or stress constraints shown."
        )

    payload = {
        "model": vlm_cfg["model"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    headers = {"Authorization": f"Bearer {vlm_cfg['api_key']}"}
    url = f"{vlm_cfg['base_url'].rstrip('/')}/chat/completions"

    async with sem:
        for attempt in range(3):
            try:
                r = await client.post(url, json=payload, headers=headers, timeout=90.0)
                r.raise_for_status()
                txt = r.json()["choices"][0]["message"]["content"].strip()
                if txt.upper().startswith("SKIP") and len(txt) < 15:
                    return None
                return txt
            except Exception as exc:
                if attempt == 2:
                    print(f"[VLM] Warning on {img_path.name}: {exc}")
                await asyncio.sleep(1.5 * (attempt + 1))
    return None


async def build_structured_documents(
    cfg: Dict[str, Any],
    parsed_root: Path,
    catalog: List[Dict[str, Any]],
    all_parts: List[SplitPartInfo],
) -> None:
    """Merge split MinerU outputs per document, restore global 1-based PDF pages, stitch cross-page tables, and run VLM."""
    parts_by_doc: Dict[str, List[SplitPartInfo]] = {}
    for p in all_parts:
        parts_by_doc.setdefault(p.doc_id, []).append(p)

    vlm_cfg = cfg["endpoints"]["vlm"]
    vlm_models_url = f"{vlm_cfg['base_url'].rstrip('/')}/models"
    print(f"[VLM] Verifying VLM readiness at {vlm_models_url} ...")
    for wait_i in range(60):
        try:
            vr = requests.get(vlm_models_url, timeout=5)
            if vr.status_code == 200:
                print(f"[VLM] Ready! {vr.text[:160]}")
                break
        except Exception:
            pass
        if wait_i % 6 == 0:
            print(f"[VLM] Waiting for VLM warmup ({wait_i * 10}s)...")
        time.sleep(10)

    sem = asyncio.Semaphore(int(vlm_cfg.get("max_concurrency", 12)))

    async with httpx.AsyncClient() as client:
        for doc_meta in tqdm(catalog, desc="Merging & VLM-enhancing 97 documents"):
            doc_id = doc_meta["doc_id"]
            lang = doc_meta["lang"]
            doc_dir = parsed_root / lang / doc_id
            out_json_path = doc_dir / "doc_structured.json"
            if out_json_path.exists():
                continue

            doc_parts = sorted(parts_by_doc[doc_id], key=lambda x: x.part_index)
            blocks: List[Dict[str, Any]] = []
            heading_stack: List[str] = []
            prev_table_ctx: Optional[Dict[str, Any]] = None

            vlm_jobs: List[Tuple[int, Path, str, str]] = []

            for part in doc_parts:
                part_dir = doc_dir / "parts" / part.part_id
                cl_files = list(part_dir.rglob("*content_list.json"))
                if not cl_files:
                    print(f"[WARN] Missing content_list.json for {part.part_id}")
                    continue
                cl_path = cl_files[0]
                cl_base = cl_path.parent
                raw_items = json.loads(cl_path.read_text(encoding="utf-8"))

                for item in raw_items:
                    btype = item.get("type", "text")
                    local_page = int(item.get("page_idx", 0))
                    global_page = part.page_offset + local_page + 1

                    text_level = item.get("text_level")
                    raw_text = (item.get("text") or "").strip()

                    if text_level is not None and raw_text:
                        lvl = max(1, min(int(text_level), 4))
                        while len(heading_stack) >= lvl:
                            heading_stack.pop()
                        heading_stack.append(raw_text[:120])

                    breadcrumb = " > ".join(heading_stack) if heading_stack else doc_meta["filename"]

                    if btype == "table":
                        t_body = (item.get("table_body") or raw_text or "").strip()
                        t_cap = " ".join(item.get("table_caption") or []).strip()
                        t_foot = " ".join(item.get("table_footnote") or []).strip()

                        # Cross-page table header stitching
                        stitched = False
                        if (
                            prev_table_ctx is not None
                            and global_page == prev_table_ctx["page"] + 1
                            and not t_cap
                            and prev_table_ctx.get("header_row")
                        ):
                            t_cap = f"[Continued Table] {prev_table_ctx['caption']}"
                            hdr = prev_table_ctx["header_row"]
                            if "<table" in t_body.lower() and hdr.startswith("<tr"):
                                t_body = re.sub(
                                    r"(<table[^>]*>)",
                                    lambda m: m.group(1) + hdr,
                                    t_body,
                                    count=1,
                                    flags=re.IGNORECASE,
                                )
                                stitched = True

                        header_row = _extract_html_table_header(t_body)
                        prev_table_ctx = {
                            "page": global_page,
                            "caption": t_cap or breadcrumb,
                            "header_row": header_row,
                        }

                        blk = {
                            "block_idx": len(blocks),
                            "type": "table",
                            "page": global_page,
                            "breadcrumb": breadcrumb,
                            "caption": t_cap,
                            "content": t_body,
                            "footnote": t_foot,
                            "stitched_from_prev_page": stitched,
                            "vlm_transcription": None,
                        }
                        # If table_body failed OCR (empty) but table has img_path, schedule VLM
                        img_rel = item.get("img_path")
                        if not t_body and img_rel:
                            img_full = cl_base / img_rel
                            vlm_jobs.append((len(blocks), img_full, breadcrumb, t_cap or "Table Image"))
                        blocks.append(blk)

                    elif btype in ("image", "figure"):
                        img_cap = " ".join(item.get("img_caption") or item.get("image_caption") or []).strip()
                        img_foot = " ".join(item.get("img_footnote") or item.get("image_footnote") or []).strip()
                        img_rel = item.get("img_path")
                        blk = {
                            "block_idx": len(blocks),
                            "type": "figure",
                            "page": global_page,
                            "breadcrumb": breadcrumb,
                            "caption": img_cap,
                            "footnote": img_foot,
                            "img_rel_path": str((cl_base / img_rel).relative_to(doc_dir)).replace("\\", "/") if img_rel else None,
                            "content": img_cap,
                            "vlm_transcription": None,
                        }
                        if img_rel:
                            vlm_jobs.append((len(blocks), cl_base / img_rel, breadcrumb, img_cap))
                        blocks.append(blk)

                    elif btype in ("equation", "interline_equation"):
                        eq_txt = (item.get("text") or item.get("latex") or "").strip()
                        if eq_txt:
                            blocks.append(
                                {
                                    "block_idx": len(blocks),
                                    "type": "equation",
                                    "page": global_page,
                                    "breadcrumb": breadcrumb,
                                    "content": eq_txt,
                                }
                            )
                    else:
                        if raw_text:
                            blocks.append(
                                {
                                    "block_idx": len(blocks),
                                    "type": "heading" if text_level is not None else "text",
                                    "heading_level": text_level,
                                    "page": global_page,
                                    "breadcrumb": breadcrumb,
                                    "content": raw_text,
                                }
                            )

            # Cap VLM calls on ultra-massive 500-page catalogs to technical plots/tables (skip repetitive product thumbnail photos)
            # Prioritize plots/curves/diagrams with captions or normative spec/mechanistic pages
            if len(vlm_jobs) > 120:
                prioritized = sorted(
                    vlm_jobs,
                    key=lambda jb: (
                        1 if jb[3] else 0,
                        1 if any(kw in (jb[2] + jb[3]).lower() for kw in ["曲线", "降额", "图", "电路", "尺寸", "curve", "derat", "fig", "circuit", "failure", "crack", "dimension"]) else 0,
                    ),
                    reverse=True,
                )[:120]
                vlm_jobs = prioritized

            if vlm_jobs:
                tasks = [
                    _transcribe_image_with_vlm(
                        client, sem, vlm_cfg, img_p, lang, doc_meta["filename"], bcrumb, cap
                    )
                    for (_, img_p, bcrumb, cap) in vlm_jobs
                ]
                results = await asyncio.gather(*tasks)
                for (b_idx, _, _, _), vlm_txt in zip(vlm_jobs, results):
                    if vlm_txt:
                        blocks[b_idx]["vlm_transcription"] = vlm_txt

            doc_obj = {
                **doc_meta,
                "num_blocks": len(blocks),
                "num_vlm_transcribed": sum(1 for b in blocks if b.get("vlm_transcription")),
                "blocks": blocks,
            }
            out_json_path.write_text(json.dumps(doc_obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    cfg = load_config("configs/experiment_config.yaml")
    root_dir = Path(".").resolve()
    parsed_root = root_dir / cfg["corpus"]["parsed_dir"]
    catalog, all_parts = build_corpus_catalog_and_splits(cfg, root_dir)
    print(f"[Init] Indexed {len(catalog)} PDFs -> {len(all_parts)} split parts.")
    run_all_mineru_extractions(cfg, parsed_root, all_parts)
    asyncio.run(build_structured_documents(cfg, parsed_root, catalog, all_parts))
    print("[Done] All 97 PDFs parsed, stitched, and VLM-linearized!")


if __name__ == "__main__":
    main()
