"""Document -> ParsedDocument + canonical markdown.

Flow: sniff bytes -> profile every page (cheap, PyMuPDF) -> route each page:
  simple page  -> PyMuPDF -> page gate (fail -> layout_ocr)
  complex page -> layout model (regions in reading order) -> per-region work on WORKERS threads
                  (text layer or OCR, tables via Docling, figure crops) -> region gate (marks needs_vlm)
-> merge: drop running headers/footers, heading paths across pages -> markdown.
Errors retry (transient) then escalate to the old Docling parsers. VLM transcription is a separate pass: vlm.py.

Code: ingest/ (sniff -> profile -> parsers/ -> pdf -> assemble -> document).

Usage: python pipeline.py corpus out [--max-pages N]
"""
import argparse
import time
from collections import Counter
from pathlib import Path

from ingest import parse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-pages", type=int)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in (a.src.iterdir() if a.src.is_dir() else [a.src]) if f.is_file() and not f.name.startswith("."))
    for f in files:
        t = time.perf_counter()
        try:
            doc = parse(f, a.max_pages, a.out / f"{f.stem}_assets")
        except Exception as e:  # one bad file must not stop the batch
            print(f"FAIL {f.name}: {e!r}", flush=True)
            continue
        (a.out / f"{f.stem}.json").write_text(doc.model_dump_json(indent=2, exclude={"markdown"}))
        (a.out / f"{f.stem}.md").write_text(doc.markdown)
        used = Counter(p.get("used") for p in doc.metadata["pages"])
        flagged = sum(p.get("quality", ["ok"]) != ["ok"] for p in doc.metadata["pages"])
        vlm = Counter(p["needs_vlm"] for p in doc.metadata["pages"] if p.get("needs_vlm"))
        print(f"{f.name:52} {time.perf_counter() - t:6.1f}s  {len(doc.elements):5} el  {dict(used)}  flagged={flagged}"
              f"  needs_vlm={dict(vlm)}", flush=True)


if __name__ == "__main__":
    main()
