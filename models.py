from typing import Literal

from pydantic import BaseModel, Field

ElementType = Literal["title", "heading", "paragraph", "list_item", "table", "figure", "caption", "code", "formula", "other"]


class BBox(BaseModel):
    page_no: int  # 1-based
    coordinates: dict[str, float]  # x0, y0, x1, y1 in PDF points, origin top-left


class Element(BaseModel):
    id: str
    element_type: ElementType
    text: str  # tables: markdown table
    level: int | None = None  # heading level, 1 = top
    heading_path: list[str] = Field(default_factory=list)  # parent headings, e.g. ["2 Method", "2.1 Data"]
    bbox: BBox | None = None
    html: str | None = None  # tables only
    meta: dict = Field(default_factory=dict)  # parser, image_ref, speaker, time, ...


class ParsedDocument(BaseModel):
    doc_id: str  # sha256 of file bytes, so re-ingesting the same file is idempotent
    elements: list[Element]
    mime_type: str
    source: str
    title: str | None = None
    metadata: dict = Field(default_factory=dict)  # author, dates, parsers + versions, per-page routes, quality report
    markdown: str = ""  # canonical output
