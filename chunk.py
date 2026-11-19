"""Third pass: split parsed docs into parent + child chunks for retrieval (no LLM, no re-parse).

Re-runs only the chunking step (e.g. after changing sizes in ingest/config.py); `python pipeline.py` already runs it.
Usage: python chunk.py out [--only NAME]
Reads out/<doc>.json, writes out/<doc>.chunks.jsonl (one {"id", "page_content", "metadata"} per line, parents first).
"""
import argparse
from pathlib import Path

from ingest.chunk import chunk_dir
from ingest.log import setup_logging


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", help="process only docs whose name contains this")
    a = ap.parse_args()
    setup_logging()
    chunk_dir(a.out, lambda stem: not a.only or a.only in stem)


if __name__ == "__main__":
    main()
