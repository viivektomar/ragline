"""Per-page profile (cheap, PyMuPDF only) -> route; doc-wide font stats -> heading levels."""
from collections import Counter

import pymupdf

from core.config import MIN_CHARS, SCAN_IMAGE_COV, TABLE_LINES, VECTOR_FIG_MIN, HEADING_MAX_MEDIAN
from .text_checks import garbage_ratio, is_junk, is_listy, nonword_ratio


def profile(page) -> dict:
    sizes, text, blocks, block_sizes = Counter(), [], [], []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        spans = [s for line in b["lines"] for s in line["spans"]]
        for s in spans:
            sizes[round(s["size"], 1)] += len(s["text"].strip())
        if any(s["text"].strip() for s in spans) and not is_listy("".join(s["text"] for s in spans)):
            block_sizes.append((block_size(spans), sum(len(s["text"].strip()) for s in spans)))
        bt = "\n".join("".join(s["text"] for s in line["spans"]) for line in b["lines"])  # "\n": don't glue "03"+"Financial"
        text.append(bt)
        if bt.strip():
            blocks.append(b["bbox"])
    text = "\n".join(text)
    area, w = abs(page.rect), page.rect.width
    img_area = sum(abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in page.get_image_info())
    paths = page.get_drawings()
    lines = sum(1 for d in paths for it in d["items"] if it[0] in ("l", "re"))
    # vector chart/diagram: a figure-sized cluster of 3+ drawn shapes. Not a page frame, not a lone bordered box.
    # PyMuPDF text extraction can't see these; the layout model can (it looks at the rendered page)
    shapes = [d for d in paths if abs(d["rect"]) < 0.6 * abs(page.rect)]  # page frames/backgrounds would swallow everything
    vector_figs = sum(1 for c in (page.cluster_drawings(drawings=shapes) if shapes else [])
                      if min(c.width, c.height) >= VECTOR_FIG_MIN and abs(c) < 0.6 * abs(page.rect)
                      and sum(1 for d in shapes if d["rect"] in c) >= 3)
    trace = page.get_texttrace()
    traced = sum(len(s["chars"]) for s in trace)
    invisible = sum(len(s["chars"]) for s in trace if s["type"] == 3)  # render mode 3 = OCR layer under a scan
    left = sum(1 for b in blocks if b[2] < w * 0.55)
    right = sum(1 for b in blocks if b[0] > w * 0.45)
    return {
        "chars": len(text.strip()),
        "image_cov": round(min(img_area / area, 1.0), 3) if area else 0.0,
        "garbage": round(garbage_ratio(text), 3),
        "nonword": round(nonword_ratio(text), 3),
        "invisible": round(invisible / traced, 3) if traced else 0.0,
        "vector_lines": lines,
        "vector_figs": vector_figs,
        "two_col": left >= 3 and right >= 3,
        "sizes": sizes,
        "block_sizes": block_sizes,
    }


def route(p: dict) -> str:
    if p["chars"] < MIN_CHARS:
        return "layout_ocr" if p["image_cov"] > SCAN_IMAGE_COV else "pymupdf"  # scanned vs genuinely blank
    if is_junk(p):
        return "layout_ocr"  # text layer exists but is junk
    # ponytail: never trusts someone else's OCR layer; to save cost on good scans, trust it when nonword is low
    if p["invisible"] > 0.5:
        return "layout_ocr"
    if p["vector_lines"] > TABLE_LINES or p["two_col"] or p.get("vector_figs"):
        return "layout"  # tables / multi-column reading order / vector-drawn charts
    return "pymupdf"


def block_size(spans) -> float:
    """The size most of a block's characters use. Not the max: one big glyph in a quote doesn't make a heading."""
    c = Counter()
    for s in spans:
        c[round(s["size"], 1)] += len(s["text"].strip())
    return c.most_common(1)[0][0]


def heading_sizes(profiles: list[dict]) -> dict[float, int]:
    """Font size -> heading level, from doc-wide font stats. Body = most common size by chars.
    A heading size is bigger than body AND its blocks are short. (An earlier 'rare size' rule failed on slide
    decks, where titles are a big share of all text.)"""
    total = sum((p["sizes"] for p in profiles), Counter())
    if not total:
        return {}
    body = total.most_common(1)[0][0]
    lens = {}
    for p in profiles:
        for size, n in p.get("block_sizes", []):
            lens.setdefault(size, []).append(n)
    # ponytail: font-size-only heading detection; misses bold-same-size headings (Docling catches those)
    big = sorted((s for s, ls in lens.items() if s > body * 1.15 and sorted(ls)[len(ls) // 2] <= HEADING_MAX_MEDIAN),
                 reverse=True)
    return {s: i + 1 for i, s in enumerate(big[:3])}
