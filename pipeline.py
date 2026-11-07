"""Document -> ParsedDocument + canonical markdown.

Flow: sniff bytes -> profile every page (cheap, PyMuPDF) -> route each page ->
parse contiguous same-route pages in small batches (retry transient errors, escalate on failure) ->
quality gate per page (failures go to OCR) -> assemble elements with heading paths -> markdown.

Usage: python pipeline.py corpus out [--max-pages N]
"""
import argparse
import hashlib
import re
import string
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

import pymupdf

from models import BBox, Element, ParsedDocument

PIPELINE_VERSION = "0.1.0"
BATCH = 8  # max pages per Docling call: bounds memory and how much one failure has to redo
MAX_RETRY = 3
TRANSIENT = (TimeoutError, MemoryError, ConnectionError)  # worth retrying; anything else escalates at once
CHAIN = ["pymupdf", "docling", "ocr"]  # cheap -> expensive
ARTIFACTS = Path.home() / ".cache/docling/models"

# Routing / gate thresholds. Tune on the corpus; these are starting points, not truths.
MIN_CHARS = 30  # below this a page has "no text layer"
SCAN_IMAGE_COV = 0.3  # image covers >30% of a text-less page -> scanned
MAX_GARBAGE = 0.05  # >5% unprintable/replacement/private-use chars -> broken font encoding
MAX_NONWORD = 0.45  # >45% tokens not words/numbers -> junk text layer (e.g. bad embedded OCR)
NONWORD_MIN_CHARS = 200  # ratio on less text is noise (e.g. a blank page with only printer codes)
TABLE_LINES = 20  # vector lines/rects on a page that suggest ruled tables


# ---------- 1. sniff: trust bytes, not extensions ----------
MAGIC = [
    (b"%PDF-", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
]
OOXML = {
    "word/": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "ppt/": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xl/": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def sniff(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(2048)
    for sig, mime in MAGIC:
        if head.startswith(sig):
            return mime
    if b"%PDF-" in head[:1024]:  # spec allows junk before the header
        return "application/pdf"
    if head.startswith(b"PK\x03\x04"):  # docx/pptx/xlsx are all zips; look inside
        names = zipfile.ZipFile(path).namelist()
        return next((m for p, m in OOXML.items() if any(n.startswith(p) for n in names)), "application/zip")
    if b"\x00" in head:
        return "application/octet-stream"
    if head.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
        return "text/html"
    # bytes can't tell markdown from plain text: the one place the extension decides
    return "text/markdown" if path.suffix.lower() in (".md", ".markdown") else "text/plain"


# ---------- 2. profile + route (per page, no parsing yet) ----------
def garbage_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    bad = sum(c == "�" or not c.isprintable() or "" <= c <= "" for c in chars)
    return bad / len(chars)


PUNCT = string.punctuation + "“”‘’—–•■▪"


def nonword_ratio(text: str) -> float:
    """Share of tokens that aren't words or numbers. Catches 'plausible garbage': printable but meaningless,
    e.g. a bad OCR layer over handwriting ("!4;-1i^4/ 4lA /t"). Real text on this corpus: <=0.32, junk: >=0.64."""
    toks = [t.strip(PUNCT) for t in text.split()]
    toks = [t for t in toks if t]
    if not toks:
        return 0.0
    ok = sum(t.isalpha() or t.replace(",", "").replace(".", "").isdigit() for t in toks)
    return 1 - ok / len(toks)


def profile(page) -> dict:
    sizes, text, blocks = Counter(), [], []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for s in (s for line in b["lines"] for s in line["spans"]):
            sizes[round(s["size"], 1)] += len(s["text"].strip())
        bt = "\n".join("".join(s["text"] for s in line["spans"]) for line in b["lines"])  # "\n": don't glue "03"+"Financial"
        text.append(bt)
        if bt.strip():
            blocks.append(b["bbox"])
    text = "\n".join(text)
    area, w = abs(page.rect), page.rect.width
    img_area = sum(abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in page.get_image_info())
    lines = sum(1 for d in page.get_cdrawings() for it in d["items"] if it[0] in ("l", "re"))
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
        "two_col": left >= 3 and right >= 3,
        "sizes": sizes,
    }


def is_junk(p: dict) -> bool:
    return p["garbage"] > MAX_GARBAGE or (p["chars"] >= NONWORD_MIN_CHARS and p["nonword"] > MAX_NONWORD)


def route(p: dict) -> str:
    if p["chars"] < MIN_CHARS:
        return "ocr" if p["image_cov"] > SCAN_IMAGE_COV else "pymupdf"  # scanned vs genuinely blank
    if is_junk(p):
        return "ocr"  # text layer exists but is junk
    # ponytail: never trusts someone else's OCR layer; to save cost on good scans, trust it when nonword is low
    if p["invisible"] > 0.5:
        return "ocr"
    if p["vector_lines"] > TABLE_LINES or p["two_col"]:
        return "docling"  # tables / multi-column reading order
    return "pymupdf"


def heading_sizes(profiles: list[dict]) -> dict[float, int]:
    """Font size -> heading level, from doc-wide font stats. Body = most common size by chars."""
    total = sum((p["sizes"] for p in profiles), Counter())
    if not total:
        return {}
    body, n = total.most_common(1)[0][0], sum(total.values())
    # ponytail: font-size-only heading detection; misses bold-same-size headings (Docling catches those)
    big = sorted((s for s, c in total.items() if s > body * 1.15 and c / n < 0.05), reverse=True)
    return {s: i + 1 for i, s in enumerate(big[:3])}


# ---------- 3. parsers: each returns {page_no: [raw element dict]} ----------
BULLET = re.compile(r"^\s*([•▪◦\-–*]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s+")


def parse_pymupdf(pdf, pages: list[int], levels: dict[float, int]) -> dict[int, list[dict]]:
    out = {}
    for pno in pages:
        raws = []
        for b in pdf[pno - 1].get_text("dict", sort=True)["blocks"]:
            if b["type"] == 1:
                raws.append({"type": "figure", "text": "", "bbox": b["bbox"]})
                continue
            spans = [s for line in b["lines"] for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = " ".join("".join(s["text"] for s in line["spans"]).strip() for line in b["lines"]).strip()
            level = levels.get(round(max(s["size"] for s in spans), 1)) if len(text) < 200 else None
            kind = "heading" if level else "list_item" if BULLET.match(text) else "paragraph"
            raws.append({"type": kind, "text": text, "level": level, "bbox": b["bbox"]})
        out[pno] = raws
    return out


DOCLING_LABELS = {
    "title": "title", "section_header": "heading", "text": "paragraph", "paragraph": "paragraph",
    "list_item": "list_item", "table": "table", "picture": "figure", "chart": "figure", "caption": "caption",
    "code": "code", "formula": "formula", "footnote": "paragraph", "checkbox_selected": "list_item",
    "checkbox_unselected": "list_item",
}
_converters = {}


def converter(ocr: bool):
    """One converter per mode, built once: Docling model load is seconds, reuse is free."""
    if ocr not in _converters:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption

        # pre-downloaded models (`docling-tools models download`); None = download on first use
        artifacts = ARTIFACTS if ARTIFACTS.is_dir() else None
        opts = PdfPipelineOptions(do_ocr=ocr, do_table_structure=True, artifacts_path=artifacts)
        if ocr:
            if sys.platform == "darwin":  # Apple Vision: no model download, runs on the Neural Engine
                from docling.datamodel.pipeline_options import OcrMacOptions
                opts.ocr_options = OcrMacOptions(force_full_page_ocr=True)
            else:
                opts.ocr_options.force_full_page_ocr = True
        _converters[ocr] = DocumentConverter(format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=opts),
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts),
        })
    return _converters[ocr]


def docling_raws(doc) -> dict[int, list[dict]]:
    out = {}
    # traverse_pictures: Docling sometimes calls a whole form page a "picture"; its text must not vanish
    for item, _ in doc.iterate_items(traverse_pictures=True):
        label = item.label.value
        if label in ("page_header", "page_footer"):  # running headers/footers repeat on every page and pollute chunks
            continue
        prov = item.prov[0] if getattr(item, "prov", None) else None
        pno = prov.page_no if prov else 1
        raw = {"type": DOCLING_LABELS.get(label, "other"), "text": getattr(item, "text", "") or ""}
        if garbage_ratio(raw["text"]) > MAX_GARBAGE:
            continue  # undecodable glyphs (e.g. chart labels in a broken font); if the whole page is like this it ends up empty -> gate -> OCR

        if prov and pno in doc.pages:
            bb = prov.bbox.to_top_left_origin(doc.pages[pno].size.height)
            raw["bbox"] = (bb.l, bb.t, bb.r, bb.b)
        if label == "title":
            raw["level"] = 1
        elif label == "section_header":
            raw["level"] = getattr(item, "level", 1) + 1
        elif label == "table":
            raw["text"] = item.export_to_markdown(doc=doc)
            raw["html"] = item.export_to_html(doc=doc)
        out.setdefault(pno, []).append(raw)
    return out


def parse_docling(path: Path, pages: list[int], ocr: bool) -> dict[int, list[dict]]:
    doc = converter(ocr).convert(path, page_range=(pages[0], pages[-1])).document
    got = docling_raws(doc)
    return {p: got.get(p, []) for p in pages}


# ---------- 4. retry + escalate + quality gate ----------
def with_retry(fn, *args):
    for attempt in range(1, MAX_RETRY + 1):
        try:
            return fn(*args)
        except TRANSIENT:
            if attempt == MAX_RETRY:
                raise
            time.sleep(0.5 * 2**attempt)


def gate(raws: list[dict], prof: dict) -> list[str]:
    """Empty list = page passed. Table count is recorded, not gated: OCR can't create a missing table."""
    text = " ".join(r["text"] for r in raws).strip()
    has_content = prof["chars"] >= MIN_CHARS or prof["image_cov"] > SCAN_IMAGE_COV
    fails = []
    if not text and has_content:
        fails.append("empty")
    elif len(text) < MIN_CHARS and prof["image_cov"] > SCAN_IMAGE_COV:
        fails.append("low_text")
    prose = " ".join(r["text"] for r in raws if r["type"] != "table")  # table markdown pipes aren't "words"
    if is_junk({"garbage": garbage_ratio(prose), "nonword": nonword_ratio(prose), "chars": len(prose)}):
        fails.append("garbage")
    return fails


def contiguous(pages: list[int], size: int = BATCH):
    """[1,2,3,7,8] -> [[1,2,3],[7,8]], each run capped at `size`."""
    for _, run in groupby(enumerate(pages), lambda t: t[1] - t[0]):
        run = [p for _, p in run]
        yield from (run[i:i + size] for i in range(0, len(run), size))


def parse_pdf(path: Path, max_pages: int | None):
    pdf = pymupdf.open(path)
    n = min(len(pdf), max_pages or len(pdf))
    profiles = [profile(pdf[i]) for i in range(n)]
    levels = heading_sizes(profiles)
    report = {p: {"page": p, "planned": route(profiles[p - 1]), **{k: v for k, v in profiles[p - 1].items() if k != "sizes"}}
              for p in range(1, n + 1)}
    results = {}

    def run(pages, r):
        try:
            out = with_retry(parse_pymupdf, pdf, pages, levels) if r == "pymupdf" else \
                with_retry(parse_docling, path, pages, r == "ocr")
        except Exception as e:  # parse failed after retries: escalate the batch
            nxt = CHAIN.index(r) + 1
            for p in pages:
                report[p].setdefault("errors", []).append(f"{r}: {e!r}"[:300])
            if nxt < len(CHAIN):
                run(pages, CHAIN[nxt])
            else:
                for p in pages:
                    results[p] = []
                    report[p].update(used=None, quality=["parse_failed"])
            return
        redo = []
        for p in pages:
            fails, used = gate(out[p], profiles[p - 1]), r
            if fails and r != "ocr":
                report[p].setdefault("gate_failed", []).append(f"{r}: {','.join(fails)}")
                redo.append(p)
                continue
            prof = profiles[p - 1]
            if fails and r != "pymupdf" and route(prof) != "ocr":
                # last resort: the router trusted this page's own text layer, so it beats an empty result
                report[p].setdefault("gate_failed", []).append(f"{r}: {','.join(fails)}")
                out[p] = parse_pymupdf(pdf, [p], levels)[p]
                fails, used = gate(out[p], prof), "pymupdf"
            results[p] = out[p]
            report[p].update(used=used, quality=fails or ["ok"], tables=sum(x["type"] == "table" for x in out[p]))
        for batch in contiguous(redo):
            run(batch, "ocr")

    planned = [report[p]["planned"] for p in range(1, n + 1)]
    for r in CHAIN:
        for batch in contiguous([p for p in range(1, n + 1) if planned[p - 1] == r]):
            run(batch, r)

    meta = {k: v for k, v in pdf.metadata.items() if v}
    meta.update(page_count=len(pdf), pages_parsed=n, pages=[report[p] for p in range(1, n + 1)])
    return [(p, results[p]) for p in range(1, n + 1)], meta, meta.get("title")


# ---------- 5. non-PDF inputs ----------
MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)")


def parse_text(path: Path, markdown: bool):
    raws = []
    for block in re.split(r"\n\s*\n", path.read_text(errors="replace")):
        block = block.strip()
        if not block:
            continue
        m = MD_HEADING.match(block) if markdown else None
        if m and "\n" not in block:
            raws.append({"type": "heading", "text": m[2], "level": len(m[1])})
        elif block.startswith("```"):
            raws.append({"type": "code", "text": block.strip("`").split("\n", 1)[-1]})
        else:
            raws.append({"type": "list_item" if BULLET.match(block) else "paragraph", "text": block})
    return [(1, raws)], {"pages": [{"page": 1, "used": "text"}]}, None


def parse_other(path: Path, mime: str):
    ocr = mime.startswith("image/")
    out = with_retry(lambda: docling_raws(converter(ocr).convert(path).document))
    return sorted(out.items()), {"pages": [{"page": 1, "used": "ocr" if ocr else "docling"}]}, None


# ---------- 6. assemble ----------
def build_elements(doc_id: str, pages: list[tuple[int, list[dict]]], parser_by_page: dict[int, str]) -> list[Element]:
    elements, stack = [], []  # stack of (level, heading text) carried ACROSS pages
    for pno, raws in pages:
        for i, r in enumerate(raws):
            level = r.get("level")
            if r["type"] in ("title", "heading"):
                level = level or 1
                stack = [h for h in stack if h[0] < level]
                path = [h[1] for h in stack]
                stack.append((level, r["text"]))
            else:
                path = [h[1] for h in stack]
            bbox = None
            if r.get("bbox"):
                bbox = BBox(page_no=pno, coordinates=dict(zip(("x0", "y0", "x1", "y1"), map(float, r["bbox"]))))
            elements.append(Element(
                id=f"{doc_id[:12]}-p{pno}-{i}", element_type=r["type"], text=r["text"], level=level,
                heading_path=path, bbox=bbox, html=r.get("html"), meta={"parser": parser_by_page.get(pno), "page": pno},
            ))
    return elements


def to_markdown(elements: list[Element]) -> str:
    out, page = [], None
    for e in elements:
        if e.meta.get("page") != page:
            page = e.meta.get("page")
            out.append(f"<!-- page {page} -->")
        t = e.element_type
        if t in ("title", "heading"):
            out.append("#" * min(e.level or 1, 6) + " " + e.text)
        elif t == "list_item":
            out.append("- " + BULLET.sub("", e.text, count=1))
        elif t == "figure":
            out.append(f"![{e.text or 'figure'}]({e.meta.get('image_ref', '')})")
        elif t == "code":
            out.append(f"```\n{e.text}\n```")
        elif t == "formula":
            out.append(f"$${e.text}$$")
        elif e.text:
            out.append(e.text)
    return "\n\n".join(out) + "\n"


def parse(path: Path, max_pages: int | None = None) -> ParsedDocument:
    data = path.read_bytes()
    doc_id = hashlib.sha256(data).hexdigest()
    mime = sniff(path)
    if mime == "application/pdf":
        pages, meta, title = parse_pdf(path, max_pages)
    elif mime.startswith("text/") and mime != "text/html":
        pages, meta, title = parse_text(path, mime == "text/markdown")
    else:
        pages, meta, title = parse_other(path, mime)
    used = {p["page"]: p.get("used") for p in meta["pages"]}
    elements = build_elements(doc_id, pages, used)
    parsers = {"pymupdf": version("pymupdf")}
    if {"docling", "ocr"} & set(used.values()):
        parsers["docling"] = version("docling")
    meta.update(parsers=parsers, pipeline_version=PIPELINE_VERSION, parsed_at=datetime.now(timezone.utc).isoformat(),
                size_bytes=len(data))
    # first heading beats PDF metadata, which is often tool junk ("printmgr file", "Microsoft Word - draft3.docx")
    title = next((e.text for e in elements if e.element_type in ("title", "heading")), None) or title or path.stem
    return ParsedDocument(doc_id=doc_id, elements=elements, mime_type=mime, source=str(path), title=title,
                          metadata=meta, markdown=to_markdown(elements))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-pages", type=int)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in (a.src.iterdir() if a.src.is_dir() else [a.src]) if f.is_file() and not f.name.startswith("."))
    for f in files:
        t = time.perf_counter()
        try:
            doc = parse(f, a.max_pages)
        except Exception as e:  # one bad file must not stop the batch
            print(f"FAIL {f.name}: {e!r}", flush=True)
            continue
        (a.out / f"{f.stem}.json").write_text(doc.model_dump_json(indent=2, exclude={"markdown"}))
        (a.out / f"{f.stem}.md").write_text(doc.markdown)
        used = Counter(p.get("used") for p in doc.metadata["pages"])
        flagged = sum(p.get("quality", ["ok"]) != ["ok"] for p in doc.metadata["pages"])
        print(f"{f.name:52} {time.perf_counter() - t:6.1f}s  {len(doc.elements):5} el  {dict(used)}  flagged={flagged}", flush=True)


if __name__ == "__main__":
    main()
