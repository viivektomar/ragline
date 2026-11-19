"""Raw page dicts -> Elements (with heading paths across pages) -> markdown."""
from .models import BBox, Element
from .text_checks import BULLET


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
        # what is printed inside the figure: vlm.py's transcription (table as markdown) or OCR words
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
