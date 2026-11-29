"""Entry point: any file -> ParsedDocument."""
import hashlib
import logging
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from langsmith import traceable

from .assemble import build_elements, to_markdown
from core.config import LAYOUT_MODEL, PIPELINE_VERSION
from core.models import ParsedDocument
from .parsers.text_parser import parse_other, parse_text
from .pdf import parse_pdf
from .sniff import sniff

log = logging.getLogger(__name__)


@traceable(name="parse", process_outputs=lambda d: {"doc_id": d.doc_id, "elements": len(d.elements),
                                                   "pages": [p.get("used") for p in d.metadata.get("pages", [])]})
def parse(path: Path, max_pages: int | None = None, assets: Path | None = None) -> ParsedDocument:
    """assets: folder for figure / VLM crops (PNG, lossless); None = don't save images."""
    data = path.read_bytes()
    doc_id = hashlib.sha256(data).hexdigest()
    mime = sniff(path)
    t = time.perf_counter()
    log.info("parse %s: %s, %.1f KB, doc_id=%s", path.name, mime, len(data) / 1024, doc_id[:12])
    if mime == "application/pdf":
        pages, meta, title = parse_pdf(path, max_pages, assets)
    elif mime.startswith("text/") and mime != "text/html":
        pages, meta, title = parse_text(path, mime == "text/markdown")
    else:
        pages, meta, title = parse_other(path, mime)
    used = {p["page"]: p.get("used") for p in meta["pages"]}
    elements = build_elements(doc_id, pages, used)
    parsers = {"pymupdf": version("pymupdf")}
    if set(used.values()) - {"pymupdf", "text", None}:
        parsers["docling"] = version("docling")  # docling routes, and tables on layout pages
    if {"layout", "layout_ocr"} & set(used.values()):
        parsers.update(layout=LAYOUT_MODEL, transformers=version("transformers"))
    meta.update(parsers=parsers, pipeline_version=PIPELINE_VERSION, parsed_at=datetime.now(timezone.utc).isoformat(),
                size_bytes=len(data))
    # a detected title, else the first multi-word heading ("THE" isn't a title), beats PDF metadata,
    # which is often tool junk ("printmgr file", "Microsoft Word - draft3.docx")
    title = next((e.text for e in elements if e.element_type == "title" and e.text), None) or \
        next((e.text for e in elements if e.element_type == "heading" and len(e.text.split()) > 1), None) or title or path.stem
    log.info("parsed %s in %.1fs: %d elements, title=%r", path.name, time.perf_counter() - t, len(elements), title[:80])
    return ParsedDocument(doc_id=doc_id, elements=elements, mime_type=mime, source=str(path), title=title,
                          metadata=meta, markdown=to_markdown(elements))
