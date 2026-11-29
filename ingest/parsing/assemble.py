"""Raw page dicts -> Elements (with heading paths across pages) -> markdown."""
import re

from core.models import BBox, Element
from .text_checks import BULLET


# "3", "3.1.", "A.2", "Appendix B." -> depth from the dots. 1-2 digits: "2023 Annual Report" isn't section 2023.
NUMBERED = re.compile(r"(?:appendix\s+)?(?:\d{1,2}|[A-Z])((?:\.\d{1,2})*)\.?\s+\S", re.I)


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("*", "").split()).rstrip(".:")


def relevel(pages: list[tuple[int, list[dict]]], toc: list[list]) -> str | None:
    """Heading levels doc-wide, in place; parsers only see one page at a time. Returns the source used.
    1. the PDF's bookmarks, when they name the headings (exact levels, page-checked)
    2. section numbering, when the doc is numbered: "3.1" sits under "3", unnumbered headings at the top level
    3. else keep the parser's levels (font size / layout model)
    Levels start below the title (level 1) when the doc has one."""
    heads = [(p, r) for p, raws in pages for r in raws if r["type"] == "heading"]
    base = 1 if any(r["type"] == "title" for _, raws in pages for r in raws) else 0
    marks = {(p, _norm(t)): lvl for lvl, t, p in toc}
    hits = {id(r): marks[(p, _norm(r["text"]))] for p, r in heads if (p, _norm(r["text"])) in marks}
    if len(hits) >= 2:
        # not bookmarked: front matter before the first bookmark (Abstract, Preface) is top level,
        # later ones (glossary terms) sit under the last bookmark
        below, seen = max(lvl for lvl, _, _ in toc) + 1, False
        for _, r in heads:
            seen = seen or id(r) in hits
            r["level"] = base + hits.get(id(r), below if seen else 1)
        return "toc"
    nums = {id(r): m.group(1).count(".") + 1 for _, r in heads if (m := NUMBERED.match(r["text"]))}
    if len(nums) >= 3:
        # ponytail: an unnumbered heading inside a section ("Task #2: NSP" in 3.1) goes to the top level too
        for _, r in heads:
            r["level"] = base + nums.get(id(r), 1)
        return "numbering"
    return None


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
                heading_path=path, bbox=bbox, html=r.get("html"),
                meta={"parser": parser_by_page.get(pno), "page": pno, **r.get("meta", {})},
            ))
    return elements


def render(e: Element) -> str:
    """One element as markdown, "" when there is nothing to show. Shared by to_markdown and chunking."""
    t = e.element_type
    if t in ("title", "heading"):
        return "#" * min(e.level or 1, 6) + " " + e.text
    if t == "list_item":
        return "- " + BULLET.sub("", e.text, count=1)
    if t == "figure":
        if not (e.meta.get("image_ref") or e.text):
            return ""  # tiny image strip with nothing to show or say: no empty ![figure]() noise
        md = f"![{e.meta.get('caption') or 'figure'}]({e.meta.get('image_ref', '')})"
        # what is printed inside the figure: the VLM pass's transcription (table as markdown) or OCR words
        return f"{md}\n\n{e.text}" if e.text else md
    if t == "code":
        return f"```\n{e.text}\n```"
    if t == "formula":
        return f"$${e.text}$$"
    return e.text


def to_markdown(elements: list[Element]) -> str:
    out, page = [], None
    for e in elements:
        if e.meta.get("page") != page:
            page = e.meta.get("page")
            out.append(f"<!-- page {page} -->")
        if md := render(e):
            out.append(md)
    return "\n\n".join(out) + "\n"
