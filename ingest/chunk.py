"""Third pass: ParsedDocument -> parent + child chunks (LangChain Documents), structure first, no LLM.

Sections start at every heading. A section is packed into parents (PARENT_TOKENS), each parent's elements into
children (CHILD_TOKENS). Only an element bigger than the limit is split: tables on row boundaries with the header
repeated, everything else with RecursiveCharacterTextSplitter. Children are embedded (embed_text), parents go to the LLM.
"""
import hashlib
import json
import logging
import os
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import tiktoken
from langchain_core.documents import Document
from langsmith import traceable
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .parsing.assemble import render
from core.config import (CHILD_OVERLAP, CHILD_TOKENS, CHUNK_MIN_TOKENS, CHUNKER_VERSION, PARENT_TOKENS, PIPELINE_VERSION,
                     TOKENIZER)
from core.models import Element, ParsedDocument

log = logging.getLogger(__name__)
HEADINGS = ("title", "heading")
SEP = "\n\n"


@cache
def _enc():
    return tiktoken.get_encoding(TOKENIZER)


def ntok(text: str) -> int:
    return len(_enc().encode(text, disallowed_special=()))


@cache
def _splitter(size: int):
    # 5% margin: the splitter sums token counts of pieces, re-joined text can come out a token or two longer
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=TOKENIZER, chunk_size=size * 95 // 100, chunk_overlap=min(CHILD_OVERLAP, size // 4))


def _split_table(text: str, size: int) -> list[str] | None:
    """Markdown table -> pieces of whole rows, each starting with the header. None if a single row doesn't fit.
    Header = everything up to the |---| line, so a caption above the table (75 of 358 tables here) is repeated too."""
    lines = text.splitlines()
    sep = next((i for i, l in enumerate(lines) if "-" in l and l.lstrip().startswith("|") and set(l) <= set("|-: ")), 0)
    head = lines[:sep + 1]
    pieces, cur = [], []
    for row in lines[len(head):]:
        if cur and ntok("\n".join(head + cur + [row])) > size:
            pieces.append("\n".join(head + cur))
            cur = []
        cur.append(row)
        if ntok("\n".join(head + cur)) > size:
            return None
    return pieces + ["\n".join(head + cur)] if cur else pieces


def _split(unit, size):
    """unit = (text, elements, strategy). Fits -> unchanged; else pieces of one element, each <= size."""
    text, els, strategy = unit
    if ntok(text) <= size:
        return [unit]
    if els[0].element_type == "table" and (rows := _split_table(text, size)):
        return [(t, els, "table_rows") for t in rows]
    return [(t, els, "recursive") for t in _splitter(size).split_text(text)]


def _pack(units, size):
    """Greedy: whole elements share a chunk up to size; a piece of a split element always stands alone."""
    groups, cur = [], []
    for u in units:
        if cur and (u[2] != "structural" or cur[-1][2] != "structural" or ntok(SEP.join(x[0] for x in cur + [u])) > size):
            groups.append(cur)
            cur = []
        cur.append(u)
    return groups + [cur] if cur else groups


def _sections(units):
    """Units -> sections, a new one at every heading; a section under CHUNK_MIN_TOKENS merges into the next."""
    sections = []
    for u in units:
        if not sections or u[1][0].element_type in HEADINGS:
            sections.append([])
        sections[-1].append(u)
    merged, carry = [], []
    for s in sections:
        s = carry + s
        if ntok(SEP.join(u[0] for u in s)) < CHUNK_MIN_TOKENS:
            carry = s
            continue
        merged.append(s)
        carry = []
    if carry:  # small last section: onto the previous one, or on its own if it's the whole doc
        merged[-1:] = [merged[-1] + carry] if merged else [carry]
    return merged


def _path(els: list[Element]) -> list[str]:
    e = els[-1]
    return e.heading_path + [e.text] if e.element_type in HEADINGS else e.heading_path


def _boxes(els: list[Element]) -> list[dict]:
    """Union of the element boxes, one per page."""
    by_page = {}
    for e in els:
        if e.bbox:
            c, b = e.bbox.coordinates, by_page.get(e.bbox.page_no)
            by_page[e.bbox.page_no] = c if not b else {"x0": min(b["x0"], c["x0"]), "y0": min(b["y0"], c["y0"]),
                                                       "x1": max(b["x1"], c["x1"]), "y1": max(b["y1"], c["y1"])}
    return [{"page_no": p, **c} for p, c in sorted(by_page.items())]


@traceable(name="chunk", process_inputs=lambda i: {"doc_id": i["doc"].doc_id, "source": i["doc"].source},
           process_outputs=lambda docs: {"chunks": len(docs)})
def chunk(doc: ParsedDocument, ingested_at: str | None = None) -> list[Document]:
    """Parents first, then children, both in reading order. Ids are deterministic per file version (doc_id)."""
    ingested_at = ingested_at or datetime.now(UTC).isoformat(timespec="seconds")
    base = {
        "doc_id": doc.doc_id, "source_id": doc.metadata.get("source_id") or doc.source, "source": doc.source,
        "title": doc.title, "mime_type": doc.mime_type, "acl": doc.metadata.get("acl", []),
        "source_modified_at": doc.metadata.get("source_modified_at"), "ingested_at": ingested_at,
        "pipeline_version": PIPELINE_VERSION, "chunker_version": CHUNKER_VERSION,
    }

    def make(group, chunk_id, parent_id, level, index):
        els = list({id(e): e for u in group for e in u[1]}.values())  # dedupe, keep order
        path = _path(els)
        # heading path in the text itself: a split table / a section's 2nd parent still says where it belongs
        text = SEP.join(([" > ".join(path)] if path else []) + [u[0] for u in group])
        pages = [p for e in els if (p := e.meta.get("page") or (e.bbox and e.bbox.page_no))]
        return Document(id=chunk_id, page_content=text, metadata={
            **base, "chunk_id": chunk_id, "parent_id": parent_id, "level": level, "chunk_index": index,
            "chunk_strategy": group[0][2],  # _pack never mixes: a split piece is always alone in its group
            "embed_text": text, "content_hash": hashlib.sha256(text.encode()).hexdigest(),
            "token_count": ntok(text), "heading_path": path, "heading_level": len(path) or None,
            "page": min(pages, default=None), "page_end": max(pages, default=None), "bbox": _boxes(els),
            "element_ids": [e.id for e in els], "element_types": list(dict.fromkeys(e.element_type for e in els)),
        })

    units = [(t, [e], "structural") for e in doc.elements if (t := render(e).strip())]
    parents, children = [], []
    for section in _sections(units):
        # leave room for the heading-path line make() puts on top (longest path in the section)
        # ponytail: capped at a quarter of a child; a deeper path would push a child over CHILD_TOKENS
        head = min(max(ntok(" > ".join(_path([e])) + SEP) for u in section for e in u[1]), CHILD_TOKENS // 4)
        psize, csize = PARENT_TOKENS - head, CHILD_TOKENS - head
        for pgroup in _pack([p for u in section for p in _split(u, psize)], psize):
            pid = f"{doc.doc_id[:12]}-s{len(parents)}"
            parents.append(make(pgroup, pid, None, "parent", len(parents)))
            cgroups = _pack([c for u in pgroup for c in _split(u, csize)], csize)
            # a heading left alone before a split element is no use as a child: it's already in the parent
            # text and in the next children's embed_text (heading path)
            cgroups = [g for g in cgroups if len(cgroups) == 1 or any(u[1][0].element_type not in HEADINGS for u in g)]
            for m, cgroup in enumerate(cgroups):
                children.append(make(cgroup, f"{pid}-c{m}", pid, "child", len(children)))
    return parents + children


def chunk_dir(out: Path, keep=lambda stem: True):
    """out/<doc>.json -> out/<doc>.chunks.jsonl (not .json: run_vlm reads every *.json as a ParsedDocument)."""
    for f in sorted(out.glob("*.json")):
        if not keep(f.stem):
            continue
        docs = chunk(ParsedDocument.model_validate_json(f.read_text()))
        dst, tmp = out / f"{f.stem}.chunks.jsonl", out / f".{f.stem}.chunks.jsonl.tmp"
        tmp.write_text("".join(json.dumps({"id": d.id, "page_content": d.page_content, "metadata": d.metadata},
                                          ensure_ascii=False) + "\n" for d in docs))
        os.replace(tmp, dst)  # atomic: a reader never sees a half-written file
        n_par = sum(d.metadata["level"] == "parent" for d in docs)
        log.info("chunked %s: %d parents, %d children", f.stem, n_par, len(docs) - n_par)
