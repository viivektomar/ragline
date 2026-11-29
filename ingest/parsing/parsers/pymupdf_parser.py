"""Simple pages: read the PDF's own text layer, block by block. Headings: PyMuPDF's layout model labels them
(also bold-at-body-size ones, which font size alone misses); font size stays as a fallback."""
import logging
import threading
from itertools import groupby
from pathlib import Path

import pymupdf

from ..assets import save_png
from core.config import MAX_FIG_DPI, MIN_CROP_PX, RENDER_DPI
from ..profile import block_size
from ..text_checks import BULLET, is_listy, undecodable

log = logging.getLogger(__name__)
LAYOUT_LOCK = threading.Lock()  # PyMuPDF's layout inference uses process-global state (/parse and /ingest can overlap)


def _head_boxes(page) -> list[tuple[pymupdf.Rect, str]]:
    """(rect, "title" | "section-header") per heading the layout model sees; [] if it fails (font size still works)."""
    try:
        with LAYOUT_LOCK:
            page.get_layout()
        return [(pymupdf.Rect(b[:4]), b[4]) for b in page.layout_information or [] if b[4] in ("title", "section-header")]
    except Exception as e:
        log.warning("page %d: layout model failed (%r), headings by font size only", page.number + 1, e)
        return []


def _cut(block, heads):
    """(lines, index of the model's heading box or None, bbox) runs of one text block. A block can hold a heading and
    the text after it, or two headings ("Appendix C. Glossary", then the first term): cut at each heading box."""
    def head(line):
        r = pymupdf.Rect(line["bbox"])
        mid = pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        return next((i for i, (h, _) in enumerate(heads) if mid in h + (0, -2, 0, 2)), None)  # box hugs glyphs: slack
    for i, run in groupby(block["lines"], head):
        run = list(run)
        boxes = [l["bbox"] for l in run]
        yield run, i, (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def parse_pymupdf(pdf, pages: list[int], levels: dict[float, int], assets: Path | None = None) -> dict[int, list[dict]]:
    out = {}
    for pno in pages:
        raws, heads = [], _head_boxes(pdf[pno - 1])
        for i, b in enumerate(pdf[pno - 1].get_text("dict", sort=True)["blocks"]):
            if b["type"] == 1:
                r = pymupdf.Rect(b["bbox"])
                big = min(r.width, r.height) * RENDER_DPI / 72 >= MIN_CROP_PX
                # render at the image's own resolution: at 150 DPI a 1500 px table shrinks to 370 px and tick labels blur
                dpi = int(min(max(RENDER_DPI, b["width"] / max(r.width, 1) * 72), MAX_FIG_DPI))
                ref = save_png(pdf[pno - 1].get_pixmap(clip=r, dpi=dpi), assets, f"p{pno}-{i}.png") if big else None
                raws.append({"type": "figure", "text": "", "bbox": b["bbox"], "meta": {"image_ref": ref} if ref else {}})
                continue
            for lines, box, bbox in _cut(b, heads):
                spans = [s for line in lines for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join("".join(s["text"] for s in line["spans"]).strip() for line in lines).strip()
                if undecodable(text):
                    continue
                short = len(text) < 200
                level = levels.get(block_size(spans)) if short and not is_listy(text) else None
                head = heads[box][1] if box is not None and short else None
                if head:  # the model beats the bullet rule ("1. Overview" is a section, not a list item)
                    # level from font size when it has one, else a placeholder; relevel() fixes levels doc-wide
                    level = 1 if head == "title" else level or 2
                kind = "title" if head == "title" else "heading" if level else "list_item" if BULLET.match(text) else "paragraph"
                prev = raws[-1] if raws else None
                if level and prev and prev.get("level") == level and bbox[1] - prev["bbox"][3] < 0.8 * block_size(spans) \
                        and (head is None or prev.get("box") == box):
                    # a heading wrapped onto a second line comes as its own block: join, don't make two headings
                    # (unless the model saw two separate headings)
                    prev.update(text=prev["text"] + " " + text, bbox=(*prev["bbox"][:3], bbox[3]))
                    continue
                raws.append({"type": kind, "text": text, "level": level, "bbox": bbox, "box": box if head else None})
        out[pno] = raws
    return out
