"""PDF orchestration: profile -> route each page -> parse in batches -> gate -> retry / escalate -> merge."""
import logging
import re
from collections import Counter
from itertools import groupby
from pathlib import Path

import pymupdf

from .assemble import relevel
from core.config import BATCH, MIN_CHARS, OCR_ROUTES, ON_ERROR, ON_GATE_FAIL, PLANNED, SCAN_IMAGE_COV
from .parsers.docling_parser import parse_docling
from .parsers.layout_parser import parse_layout
from .parsers.pymupdf_parser import parse_pymupdf
from .profile import heading_sizes, profile, route
from .retry import with_retry
from .sniff import BadFile
from .text_checks import garbage_ratio, is_junk, nonword_ratio

log = logging.getLogger(__name__)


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


def drop_repeating(pages: list[tuple[int, list[dict]]], heights: dict[int, float], band=0.1, share=0.3):
    """Running headers/footers: the same text (digits ignored, so 'Page 7' == 'Page 8') near the top or bottom
    edge of many pages. Done once per document, for every parser: no single page can see the repetition.
    Regions the layout model tagged as furniture count towards the repetition, then go whether they repeat or not."""
    def key(r, h):
        b = r.get("bbox")
        if not b or not r["text"] or band * h < (b[1] + b[3]) / 2 < (1 - band) * h:
            return None
        return re.sub(r"\d+", "#", r["text"].lower()).strip()

    seen = Counter(k for p, raws in pages for k in {key(r, heights[p]) for r in raws} - {None})
    rep = {k for k, c in seen.items() if c >= max(3, share * len(pages))}
    return [(p, [r for r in raws if key(r, heights[p]) not in rep and not (r.get("meta") or {}).get("furniture")])
            for p, raws in pages], sorted(rep)


def parse_pdf(path: Path, max_pages: int | None, assets: Path | None = None):
    try:
        pdf = pymupdf.open(path)
    except Exception:  # FileDataError and friends: no readable xref, nothing MuPDF could repair
        raise BadFile("corrupted PDF: it can't be opened") from None
    if pdf.needs_pass:  # owner-only passwords (print/copy locks) open without one and parse normally
        raise BadFile("password-protected PDF: remove the password and upload it again")
    if not len(pdf):
        raise BadFile("PDF has no pages")
    if pdf.is_repaired:  # damaged but opened: pages may be missing, the metadata says so
        log.warning("%s: damaged PDF, repaired on open", path.name)
    n = min(len(pdf), max_pages or len(pdf))
    profiles = [profile(pdf[i]) for i in range(n)]
    levels = heading_sizes(profiles)
    report = {p: {"page": p, "planned": route(profiles[p - 1]), **{k: v for k, v in profiles[p - 1].items() if k not in ("sizes", "block_sizes")}}
              for p in range(1, n + 1)}
    results = {}
    for p, rep in report.items():
        log.debug("page %d -> %s  %s", p, rep["planned"], {k: v for k, v in rep.items() if k not in ("page", "planned")})
    log.info("%s: %d/%d pages, planned routes %s", path.name, n, len(pdf), dict(Counter(r["planned"] for r in report.values())))

    def parse_route(pages, r):
        if r == "pymupdf":
            return with_retry(parse_pymupdf, pdf, pages, levels, assets), {}
        if r in ("layout", "layout_ocr"):
            return with_retry(parse_layout, pdf, path, pages, r == "layout_ocr", levels, assets)
        return with_retry(parse_docling, path, pages, r == "docling_ocr"), {}

    def run(pages, r):
        try:
            out, infos = parse_route(pages, r)
        except Exception as e:  # parse failed after retries: escalate the batch
            log.warning("pages %s: %s failed (%r) -> %s", pages, r, e, ON_ERROR.get(r, "give up"), exc_info=log.isEnabledFor(logging.DEBUG))
            for p in pages:
                report[p].setdefault("errors", []).append(f"{r}: {e!r}"[:300])
            if r in ON_ERROR:
                run(pages, ON_ERROR[r])
            else:
                for p in pages:
                    results[p] = []
                    report[p].update(used=None, quality=["parse_failed"])
                log.error("pages %s: every parser failed, left empty", pages)
            return
        redo = []
        for p in pages:
            fails, used, prof = gate(out[p], profiles[p - 1]), r, profiles[p - 1]
            if fails and r in ON_GATE_FAIL:
                report[p].setdefault("gate_failed", []).append(f"{r}: {','.join(fails)}")
                log.info("page %d: %s failed gate %s -> %s", p, r, fails, ON_GATE_FAIL[r])
                redo.append(p)
                continue
            if fails and r != "pymupdf" and route(prof) not in OCR_ROUTES:
                # last resort: the router trusted this page's own text layer, so it beats an empty result
                report[p].setdefault("gate_failed", []).append(f"{r}: {','.join(fails)}")
                out[p] = parse_pymupdf(pdf, [p], levels, assets)[p]
                fails, used = gate(out[p], prof), "pymupdf"
                log.info("page %d: %s empty, fell back to text layer (quality %s)", p, r, fails or "ok")
            results[p] = out[p]
            report[p].update(used=used, quality=fails or ["ok"], tables=sum(x["type"] == "table" for x in out[p]),
                             **infos.get(p, {}))
            log.debug("page %d done: used=%s quality=%s, %d blocks, needs_vlm=%s", p, used, report[p]["quality"],
                      len(out[p]), report[p].get("needs_vlm"))
        for batch in contiguous(redo):
            run(batch, ON_GATE_FAIL[r])

    planned = [report[p]["planned"] for p in range(1, n + 1)]
    for r in PLANNED:
        for batch in contiguous([p for p in range(1, n + 1) if planned[p - 1] == r]):
            run(batch, r)

    pages, repeated = drop_repeating([(p, results[p]) for p in range(1, n + 1)],
                                     {p: pdf[p - 1].rect.height for p in range(1, n + 1)})
    levels_from = relevel(pages, pdf.get_toc())
    if repeated:
        log.debug("dropped running headers/footers: %s", repeated)
    meta = {k: v for k, v in pdf.metadata.items() if v}
    meta.update(page_count=len(pdf), pages_parsed=n, repaired=pdf.is_repaired, dropped_repeating=repeated, heading_levels=levels_from, pages=[report[p] for p in range(1, n + 1)])
    return pages, meta, meta.get("title")
