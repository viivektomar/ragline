"""Complex pages: a layout model finds regions in reading order; each region goes to the cheapest tool
that can read it (text layer or OCR for prose, Docling for tables, a PNG crop for figures)."""
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from PIL import Image

from ..assets import save_png
from core.config import (LAYOUT_MIN_SCORE, LAYOUT_MODEL, MIN_CHARS, MIN_CROP_PX, MIN_OCR_CONF, MIN_WORD_RATE, PROSE,
                      RENDER_DPI, VLM_MIN_WORDS, VLM_PAGE_SHARE, WORKERS)
from ..text_checks import undecodable, word_rate
from .docling_parser import parse_docling

REGION_TYPES = {
    "doc_title": "title", "paragraph_title": "heading", "text": "paragraph", "abstract": "paragraph",
    "content": "paragraph", "aside_text": "paragraph", "reference": "paragraph", "reference_content": "paragraph",
    "footnote": "paragraph", "figure_title": "caption", "vision_footnote": "caption", "table": "table",
    "image": "figure", "chart": "figure", "seal": "figure", "formula": "formula", "algorithm": "code",
}
DROP_REGIONS = {"number", "formula_number"}  # page numbers: never content
# kept but tagged: drop_repeating counts them with the other pages' copies (a pymupdf page has no header detector),
# then drops what's left. Dropping them here hid copies, so a header on 7 pages looked like it was on 2
FURNITURE = {"header", "footer"}
_layout_lock, _docling_lock = threading.Lock(), threading.Lock()  # one model instance each; OCR runs unlocked


@cache
def layout_model():
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    torch.set_num_threads(WORKERS)  # torch also spawns threads; cap so the total stays near WORKERS cores
    return AutoModelForObjectDetection.from_pretrained(LAYOUT_MODEL).eval(), AutoImageProcessor.from_pretrained(LAYOUT_MODEL)


def detect_regions(img: Image.Image) -> list[tuple[str, tuple]]:
    """[(label, (x0, y0, x1, y1) in pixels)], already in reading order (PP-DocLayoutV3 predicts it)."""
    import torch
    with _layout_lock, torch.inference_mode():
        model, proc = layout_model()
        out = model(**proc(images=img, return_tensors="pt"))
        res = proc.post_process_object_detection(out, target_sizes=[img.size[::-1]], threshold=LAYOUT_MIN_SCORE)[0]
    return [(model.config.id2label[l.item()], tuple(b.tolist())) for l, b in zip(res["labels"], res["boxes"])]


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inside_share(a, b) -> float:
    """How much of box a lies inside box b (0..1)."""
    inter = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return area(inter) / area(a) if area(a) else 0.0


def assign(items: list[tuple], boxes: list[tuple]) -> tuple[dict[int, list], list]:
    """Give each word/line (x0, y0, x1, y1, text) to the smallest region holding its centre.
    Unclaimed items are returned as orphans so no text is ever lost to a missed region."""
    got, orphans = {}, []
    for it in items:
        cx, cy = (it[0] + it[2]) / 2, (it[1] + it[3]) / 2
        hits = [i for i, b in enumerate(boxes) if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
        if hits:
            got.setdefault(min(hits, key=lambda i: area(boxes[i])), []).append(it)
        else:
            orphans.append(it)
    return got, orphans


def page_inputs(page, ocr: bool) -> tuple:
    """Everything PyMuPDF must produce for a page. Runs on the main thread: PyMuPDF isn't thread-safe."""
    pix = page.get_pixmap(dpi=RENDER_DPI)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if ocr:
        return img, None, []
    words = [w[:5] for w in page.get_text("words", sort=True)]
    spans = [(s["bbox"], round(s["size"], 1)) for b in page.get_text("dict")["blocks"] if b["type"] == 0
             for line in b["lines"] for s in line["spans"] if s["text"].strip()]
    return img, words, spans


def heading_level(box, spans, levels: dict[float, int]) -> int:
    sizes = [sz for b, sz in spans if inside_share(b, box) > 0.5]
    lv = levels.get(Counter(sizes).most_common(1)[0][0]) if sizes else None  # most common, as block_size()
    # no font info (scan) or a bold body-size heading: lowest heading level, so it nests under real headings
    return lv or (max(levels.values()) + 1 if levels else 2)


def layout_page(path: Path, pno: int, img, words, spans, levels, assets) -> tuple[list[dict], dict]:
    """One complex page -> raws + report info. Thread-safe: no PyMuPDF in here."""
    s = 72 / RENDER_DPI  # pixels -> PDF points
    regions = [(lab, tuple(v * s for v in b)) for lab, b in detect_regions(img)]
    ocr = words is None
    if ocr:
        from ocrmac.ocrmac import OCR  # Apple Vision; elsewhere this ImportError escalates the page to docling_ocr
        words = [(x0 * s, y0 * s, x1 * s, y1 * s, t, conf) for t, conf, (x0, y0, x1, y1)
                 in OCR(img, recognition_level="accurate").recognize(px=True)]
    got, orphans = assign(words, [b for _, b in regions])

    def crop(box, name, min_px=MIN_CROP_PX):
        x0, y0, x1, y1 = (v / s for v in box)
        if min(x1 - x0, y1 - y0) < min_px:
            return None
        return save_png(img.crop((max(0, x0 - 6), max(0, y0 - 6), x1 + 6, y1 + 6)), assets, name)

    raws, docling_page = [], None
    for i, (lab, box) in enumerate(regions):
        if lab in DROP_REGIONS:
            continue
        kind = REGION_TYPES.get(lab, "paragraph")
        text = " ".join(w[4] for w in got.get(i, []))
        if undecodable(text, kind):
            text = ""  # undecodable glyphs (chart labels in a broken font)
        raw = {"type": kind, "text": text, "bbox": box, "meta": {"region": lab, "source": "ocr" if ocr else "text_layer"}}
        # a scan's header band can hold the only copy of a fact (certificate number): not furniture, so it stays
        # unless it repeats across pages
        if lab in FURNITURE and not (ocr and lab == "header"):
            raw["meta"]["furniture"] = True
        if ocr and text:
            raw["meta"]["ocr_conf"] = round(sum(w[5] * len(w[4]) for w in got[i]) / sum(len(w[4]) for w in got[i]), 3)
        if kind == "table":
            if docling_page is None:  # one Docling call per page, however many tables it has
                with _docling_lock:
                    docling_page = parse_docling(path, [pno], ocr)[pno]
            inside = [d for d in docling_page if d.get("bbox") and inside_share(d["bbox"], box) > 0.5]
            found = [d for d in inside if d["type"] == "table"] or inside  # no table found: a form the model called a table
            if found:
                raws += [{**d, "meta": {"region": lab, "source": "docling"}} for d in found]
                continue
            raw["type"] = "paragraph"  # Docling found nothing either: keep the words
        elif kind in ("title", "heading"):
            raw["level"] = 1 if kind == "title" else heading_level(box, spans, levels)
        elif kind == "figure":
            ref = crop(box, f"p{pno}-{i}.png")
            if ref:
                raw["meta"]["image_ref"] = ref
            near = [regions[j] for j in (i + 1, i - 1) if 0 <= j < len(regions) and regions[j][0] == "figure_title"]
            if near:
                cap = " ".join(w[4] for w in got.get(regions.index(near[0]), []))
                raw["meta"]["caption"] = cap
        raws.append(raw)

    info = {"regions": len(regions), "orphan_chars": sum(len(w[4]) for w in orphans)}
    if orphans:  # ponytail: orphans go at the end of the page, not in reading order; fine while they're rare
        raws.append({"type": "paragraph", "text": " ".join(w[4] for w in orphans),
                     "bbox": tuple(f(w[k] for w in orphans) for f, k in ((min, 0), (min, 1), (max, 2), (max, 3))),
                     "meta": {"region": "orphan", "source": "ocr" if ocr else "text_layer"}})

    if ocr:  # region gate: OCR'd prose that isn't words -> needs a VLM (done later by ingest/vlm/, not here)
        prose = [r for r in raws if r["type"] in PROSE and r["text"] and not r["meta"].get("furniture")]
        bad = [r for r in prose if (len(r["text"]) >= MIN_CHARS and r["meta"].get("ocr_conf", 1) < MIN_OCR_CONF)
               or (len(r["text"].split()) >= VLM_MIN_WORDS and word_rate(r["text"]) < MIN_WORD_RATE)]
        total = sum(len(r["text"]) for r in prose)
        unread = not total and any(r["type"] in PROSE for r in raws)  # layout sees text, OCR read none (dense cursive)
        if unread or (total and sum(len(r["text"]) for r in bad) / total > VLM_PAGE_SHARE):
            info.update(needs_vlm="page", vlm_crop=save_png(img, assets, f"p{pno}.png"))
        elif bad:
            info["needs_vlm"] = "regions"
            for j, r in enumerate(bad):
                r["meta"].update(needs_vlm=True, vlm_crop=crop(r["bbox"], f"p{pno}-r{j}.png", min_px=0))
    return raws, info


def parse_layout(pdf, path: Path, pages: list[int], ocr: bool, levels, assets) -> tuple[dict, dict]:
    inputs = {p: page_inputs(pdf[p - 1], ocr) for p in pages}  # main thread
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {p: ex.submit(layout_page, path, p, *inputs[p], levels, assets) for p in pages}
        done = {p: f.result() for p, f in futs.items()}
    return {p: d[0] for p, d in done.items()}, {p: d[1] for p, d in done.items()}
