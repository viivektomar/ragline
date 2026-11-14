"""Document -> ParsedDocument + canonical markdown.

Flow: sniff bytes -> profile every page (cheap, PyMuPDF) -> route each page:
  simple page  -> PyMuPDF -> page gate (fail -> layout_ocr)
  complex page -> layout model (regions in reading order) -> per-region work on WORKERS threads
                  (text layer or OCR, tables via Docling, figure crops) -> region gate (marks needs_vlm)
-> merge: drop running headers/footers, heading paths across pages -> markdown.
Errors retry (transient) then escalate to the old Docling parsers. Then the VLM pass (ingest/vlm) runs on figures + flagged text.

Code: ingest/ (sniff -> profile -> parsers/ -> pdf -> assemble -> document).

Usage: python pipeline.py corpus out [--max-pages N]
After parsing, figures and flagged text go to Gemini automatically when GEMINI_API_KEY is set.
"""
import argparse
import logging
import os
import time
from collections import Counter
from pathlib import Path

from ingest import parse
from ingest.log import setup_logging
from ingest.sniff import BadFile
from ingest.vlm.run import run_vlm

log = logging.getLogger("pipeline")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-pages", type=int)
    a = ap.parse_args()
    setup_logging()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        log.warning("GEMINI_API_KEY not set: parsing only, figures and flagged text won't go to the VLM")
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in (a.src.iterdir() if a.src.is_dir() else [a.src]) if f.is_file() and not f.name.startswith("."))
    log.info("%d files from %s -> %s", len(files), a.src, a.out)
    parsed = set()
    for f in files:
        t = time.perf_counter()
        try:
            doc = parse(f, a.max_pages, a.out / f"{f.stem}_assets")
        except BadFile as e:  # expected, no traceback needed
            log.error("SKIP %s: %s", f.name, e)
            continue
        except Exception as e:  # one bad file must not stop the batch
            log.exception("FAIL %s: %r", f.name, e)  # with traceback, in the log file
            continue
        (a.out / f"{f.stem}.json").write_text(doc.model_dump_json(indent=2, exclude={"markdown"}))
        (a.out / f"{f.stem}.md").write_text(doc.markdown)
        parsed.add(f.stem)
        used = Counter(p.get("used") for p in doc.metadata["pages"])
        flagged = sum(p.get("quality", ["ok"]) != ["ok"] for p in doc.metadata["pages"])
        vlm = Counter(p["needs_vlm"] for p in doc.metadata["pages"] if p.get("needs_vlm"))
        log.info("%s %.1fs  %d el  %s  flagged=%d  needs_vlm=%s", f.name, time.perf_counter() - t, len(doc.elements),
                 dict(used), flagged, dict(vlm))
    log.info("parsed %d/%d files", len(parsed), len(files))
    if key and parsed:
        run_vlm(a.out, key, parsed.__contains__)


if __name__ == "__main__":
    main()
