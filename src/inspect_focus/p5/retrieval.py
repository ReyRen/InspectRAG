"""P5 E1 Retrieval Engine: full same-language normative-page BM25 (strictly blind).

Follows docs/03_原文与对照.md §全库 E1:
- All normative pages of the same language (`*_manual_*`, `*_spec_*`, `*_std_*`), NEVER mechanism books (`*_mech_*`).
- Deterministic ordering by `(doc_id, page)`, ties broken by index.
- Reuses `bilingual_tokens` & `bm25_rank` (k1=1.5, b=0.75) from `src/inspect_v3/pilot_p02.py`.
- Archives locked top-K pages, rendered excerpts, and exact visible coordinates BEFORE any model call.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.inspect_focus.p5.common import canon, render_html_table_compact, sha256_text
from src.inspect_v3.pilot_p02 import bm25_rank

_NORM_DOC_RE = re.compile(r"^(en|zh)_(manual|spec|std)_\d+$")


def render_page_blocks(
    doc_id: str,
    page: int,
    blocks: list[dict[str, Any]],
    char_limit: int,
    page_tag: str = "",
) -> dict[str, Any]:
    """Render all blocks of one page compactly in original block_idx order, truncating at char_limit.

    Uses compact cell format (`r{i}: c0=... | c1=...`) with explicit block prefix (`{tag}b{bidx}`)
    so multi-table specification pages fit cleanly within budget without losing exact (row, col)
    or rowspan/colspan alignment. Truncated cells/lines are excluded from `visible_coords`.
    """
    ordered = sorted(blocks, key=lambda b: int(b.get("block_idx", 0)))
    prefix_tag = page_tag or f"{doc_id}:p{page}:"
    lines: list[str] = [f"=== [{prefix_tag} | doc={doc_id} | page={page}] ==="]
    line_coords: list[list[str]] = [[]]
    coord_to_canonical: dict[str, str] = {}
    raw_plain_parts: list[str] = []

    for blk in ordered:
        bidx = int(blk.get("block_idx", 0))
        short_bid = f"{prefix_tag}b{bidx}"
        canon_bid = f"{doc_id}:p{page}:b{bidx}"
        coord_to_canonical[short_bid] = canon_bid
        content = str(blk.get("content") or "")
        raw_plain_parts.append(re.sub(r"<[^>]+>", " ", content))

        if "<table" in content.lower():
            t_lines, t_coords, t_map = render_html_table_compact(content, short_bid, canon_bid)
            lines.extend(t_lines)
            line_coords.extend(t_coords)
            coord_to_canonical.update(t_map)
        else:
            stripped = content.strip()
            if not stripped:
                continue
            split_l = content.splitlines()
            if len(split_l) > 1 and not (stripped.startswith("$$") and stripped.endswith("$$")):
                for k, ln in enumerate(split_l, start=1):
                    short_c = f"{short_bid}:L{k}"
                    coord_to_canonical[short_c] = f"{canon_bid}:L{k}"
                    lines.append(f"  [{short_c}] {ln}")
                    line_coords.append([short_bid, short_c])
            else:
                lines.append(f"  [{short_bid}] {stripped}")
                line_coords.append([short_bid])

    full_text = "\n".join(lines)
    kept_lines: list[str] = []
    visible_coords: set[str] = set()
    used = 0
    truncated = False

    for ln, c_list in zip(lines, line_coords):
        add_len = len(ln) + (1 if kept_lines else 0)
        if used + add_len > char_limit:
            truncated = True
            break
        kept_lines.append(ln)
        used += add_len
        for c in c_list:
            visible_coords.add(c)

    rendered = "\n".join(kept_lines)
    if truncated:
        rendered += "\n[TRUNCATED_AT_PAGE_CHAR_BUDGET]"

    vis_sorted = sorted(visible_coords)
    return {
        "doc_id": doc_id,
        "page": page,
        "raw_plain_text": " ".join(raw_plain_parts),
        "full_rendered_chars": len(full_text),
        "rendered_text": rendered,
        "rendered_chars": len(rendered),
        "truncated": truncated,
        "visible_coords": vis_sorted,
        "coord_to_canonical": {c: coord_to_canonical[c] for c in vis_sorted if c in coord_to_canonical},
        "block_indices": [int(b.get("block_idx", 0)) for b in ordered],
        "blocks_raw": ordered,
    }


def load_same_language_normative_pages(repo: Path, lang: str, char_limit: int = 8000) -> list[dict[str, Any]]:
    """Load ALL normative pages of `lang` sorted strictly by `(doc_id, page)`."""
    lang_dir = repo / "datasets" / "parsed_corpus" / lang
    pages_out: list[dict[str, Any]] = []
    doc_dirs = sorted(p for p in lang_dir.iterdir() if p.is_dir() and _NORM_DOC_RE.match(p.name))
    for ddir in doc_dirs:
        doc_id = ddir.name
        jpath = ddir / "doc_structured.json"
        if not jpath.is_file():
            continue
        data = json.loads(jpath.read_text(encoding="utf-8-sig"))
        by_page: dict[int, list[dict[str, Any]]] = {}
        for blk in data.get("blocks") or []:
            pg = blk.get("page")
            if pg is None:
                continue
            by_page.setdefault(int(pg), []).append(blk)
        for pg in sorted(by_page):
            pages_out.append(render_page_blocks(doc_id, pg, by_page[pg], char_limit=char_limit))
    return pages_out


def retrieve_and_archive_e1(
    repo: Path,
    e1_items: list[dict[str, Any]],
    out_path: Path,
    top_pages: int = 4,
    chars_per_page: int = 8000,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Run deterministic BM25 over all same-language normative pages and lock results on disk."""
    by_lang_cache: dict[str, tuple[list[dict[str, Any]], list[str]]] = {}
    records: list[dict[str, Any]] = []

    for item in e1_items:
        lang = str(item.get("lang") or "en")
        if lang not in by_lang_cache:
            pages = load_same_language_normative_pages(repo, lang, char_limit=chars_per_page)
            docs_plain = [p["raw_plain_text"] for p in pages]
            by_lang_cache[lang] = (pages, docs_plain)
        pages, docs_plain = by_lang_cache[lang]

        query = str(item.get("query_for_retrieval") or item.get("task") or "")
        ranked = bm25_rank(query, docs_plain, k1=k1, b=b)
        top = ranked[:top_pages]

        selected_pages: list[dict[str, Any]] = []
        evidence_blocks: list[dict[str, Any]] = []
        all_visible_coords: list[str] = []
        coord_map: dict[str, str] = {}

        for rank_idx, (p_idx, score) in enumerate(top, start=1):
            p_raw = pages[p_idx]
            p = render_page_blocks(
                p_raw["doc_id"], p_raw["page"], p_raw["blocks_raw"], char_limit=chars_per_page, page_tag=f"p{rank_idx}"
            )
            selected_pages.append({
                "rank": rank_idx,
                "page_tag": f"p{rank_idx}",
                "doc_id": p["doc_id"],
                "page": p["page"],
                "score": round(float(score), 6),
                "full_rendered_chars": p["full_rendered_chars"],
                "rendered_chars": p["rendered_chars"],
                "truncated": p["truncated"],
                "block_indices": p["block_indices"],
            })
            evidence_blocks.append({
                "id": f"p{rank_idx}",
                "doc_id": p["doc_id"],
                "page": p["page"],
                "block_idx": ",".join(map(str, p["block_indices"])),
                "text": p["rendered_text"],
                "pre_rendered": True,
                "visible_coords": p["visible_coords"],
            })
            all_visible_coords.extend(p["visible_coords"])
            coord_map.update(p["coord_to_canonical"])

        rec = {
            "id": item["id"],
            "lang": lang,
            "query": query,
            "corpus_norm_pages": len(pages),
            "k1": k1,
            "b": b,
            "top_pages": top_pages,
            "chars_per_page": chars_per_page,
            "selected_pages": selected_pages,
            "evidence": evidence_blocks,
            "coord_to_canonical": coord_map,
            "visible_coords_count": len(set(all_visible_coords)),
            "retrieval_sha256": sha256_text(canon(selected_pages)),
        }
        records.append(rec)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(canon(r) for r in records) + "\n", encoding="utf-8")
    return records
