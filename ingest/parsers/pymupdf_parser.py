"""Simple pages: read the PDF's own text layer, block by block."""
from pathlib import Path

import pymupdf

from ..assets import save_png
from ..config import MAX_FIG_DPI, MIN_CROP_PX, RENDER_DPI
from ..profile import block_size
from ..text_checks import BULLET, is_listy, undecodable


def parse_pymupdf(pdf, pages: list[int], levels: dict[float, int], assets: Path | None = None) -> dict[int, list[dict]]:
    out = {}
    for pno in pages:
        raws = []
        for i, b in enumerate(pdf[pno - 1].get_text("dict", sort=True)["blocks"]):
            if b["type"] == 1:
                r = pymupdf.Rect(b["bbox"])
                big = min(r.width, r.height) * RENDER_DPI / 72 >= MIN_CROP_PX
                # render at the image's own resolution: at 150 DPI a 1500 px table shrinks to 370 px and tick labels blur
                dpi = int(min(max(RENDER_DPI, b["width"] / max(r.width, 1) * 72), MAX_FIG_DPI))
                ref = save_png(pdf[pno - 1].get_pixmap(clip=r, dpi=dpi), assets, f"p{pno}-{i}.png") if big else None
                raws.append({"type": "figure", "text": "", "bbox": b["bbox"], "meta": {"image_ref": ref} if ref else {}})
                continue
            spans = [s for line in b["lines"] for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = " ".join("".join(s["text"] for s in line["spans"]).strip() for line in b["lines"]).strip()
            if undecodable(text):
                continue
            level = levels.get(block_size(spans)) if len(text) < 200 and not is_listy(text) else None
            kind = "heading" if level else "list_item" if BULLET.match(text) else "paragraph"
            prev = raws[-1] if raws else None
            if level and prev and prev.get("level") == level and b["bbox"][1] - prev["bbox"][3] < 0.8 * block_size(spans):
                # a heading wrapped onto a second line comes as its own block: join, don't make two headings
                prev.update(text=prev["text"] + " " + text, bbox=(*prev["bbox"][:3], b["bbox"][3]))
                continue
            raws.append({"type": kind, "text": text, "level": level, "bbox": b["bbox"]})
        out[pno] = raws
    return out
