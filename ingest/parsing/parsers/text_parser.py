"""Non-PDF inputs: plain text / markdown by hand, everything else through Docling."""
import re
from pathlib import Path

from ..assemble import relevel
from ..retry import with_retry
from ..text_checks import BULLET
from .docling_parser import converter, docling_raws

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
    pages = sorted(out.items())
    levels = relevel(pages, [])  # numbered bold headings ("2.1 ...") nest under their section
    return pages, {"pages": [{"page": 1, "used": "docling_ocr" if ocr else "docling"}], "heading_levels": levels}, None
