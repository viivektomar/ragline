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
import os
import time
from collections import Counter
from pathlib import Path

from ingest import parse
from ingest.vlm.run import run_vlm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-pages", type=int)
    a = ap.parse_args()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        print("GEMINI_API_KEY not set: parsing only, figures and flagged text won't go to the VLM", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in (a.src.iterdir() if a.src.is_dir() else [a.src]) if f.is_file() and not f.name.startswith("."))
    parsed = set()
    for f in files:
        t = time.perf_counter()
        try:
            doc = parse(f, a.max_pages, a.out / f"{f.stem}_assets")
        except Exception as e:  # one bad file must not stop the batch
            print(f"FAIL {f.name}: {e!r}", flush=True)
            continue
        (a.out / f"{f.stem}.json").write_text(doc.model_dump_json(indent=2, exclude={"markdown"}))
        (a.out / f"{f.stem}.md").write_text(doc.markdown)
        parsed.add(f.stem)
        used = Counter(p.get("used") for p in doc.metadata["pages"])
        flagged = sum(p.get("quality", ["ok"]) != ["ok"] for p in doc.metadata["pages"])
        vlm = Counter(p["needs_vlm"] for p in doc.metadata["pages"] if p.get("needs_vlm"))
        print(f"{f.name:52} {time.perf_counter() - t:6.1f}s  {len(doc.elements):5} el  {dict(used)}  flagged={flagged}"
              f"  needs_vlm={dict(vlm)}", flush=True)
    if key and parsed:
        run_vlm(a.out, key, parsed.__contains__)


if __name__ == "__main__":
    main()
