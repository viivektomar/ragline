"""Docling: tables on layout pages, docx/pptx/html/images, and the fallback when other routes fail."""
import sys
from pathlib import Path

from core.config import ARTIFACTS
from ..text_checks import undecodable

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


def _in_table(item, doc) -> bool:
    """Rich DOCX cells come back twice: inside the table's markdown, and again as text items under the table."""
    while (ref := item.parent) is not None:
        item = ref.resolve(doc)
        if item.label.value == "table":
            return True
    return False


def _bold_heading(item, text: str) -> bool:
    """DOCX headings styled by hand (bold, no Word heading style) come back as plain text: a short, all-bold line
    that doesn't end like a sentence is a heading. 80 chars = HEADING_MAX_MEDIAN."""
    fmt = getattr(item, "formatting", None)
    return bool(fmt and fmt.bold and text) and len(text) <= 80 and not text.rstrip().endswith((".", ":", ";", ","))


def docling_raws(doc) -> dict[int, list[dict]]:
    out = {}
    # traverse_pictures: Docling sometimes calls a whole form page a "picture"; its text must not vanish
    for item, _ in doc.iterate_items(traverse_pictures=True):
        label = item.label.value
        if label in ("page_header", "page_footer"):  # running headers/footers repeat on every page and pollute chunks
            continue
        if label != "table" and _in_table(item, doc):
            continue
        if label in ("text", "paragraph") and _bold_heading(item, getattr(item, "text", "")):
            label = "section_header"
        prov = item.prov[0] if getattr(item, "prov", None) else None
        pno = prov.page_no if prov else 1
        raw = {"type": DOCLING_LABELS.get(label, "other"), "text": getattr(item, "text", "") or ""}
        if undecodable(raw["text"], raw["type"]):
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
