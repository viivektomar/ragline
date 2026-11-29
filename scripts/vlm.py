"""Second pass: send what the region gate flagged (needs_vlm) to a VLM and write the text back.

Re-runs only the VLM step (e.g. after a prompt change); `python -m scripts.pipeline` already runs it after parsing.
Usage: GEMINI_API_KEY=... python -m scripts.vlm out [--only NAME] [--limit N]
Reads out/<doc>.json + out/<doc>_assets/*.png, updates the .json and .md in place.
Every saved figure crop is extracted too (with doc title, section and caption as context):
tables -> markdown table, charts -> labels + a data table (~ for values read off the plot),
diagrams -> nodes and arrows, anything else -> a short description.
Re-runs are free: answers are cached by (image, model, prompt version) in out/.vlm_cache/.
"""
import argparse
import os
from pathlib import Path

from core.log import setup_logging
from ingest.vlm.run import run_vlm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", help="process only docs whose name contains this")
    ap.add_argument("--limit", type=int, help="max VLM calls this run (cost guard)")
    a = ap.parse_args()
    setup_logging()
    key = os.environ.get("GEMINI_API_KEY") or ap.error("set GEMINI_API_KEY")
    run_vlm(a.out, key, lambda stem: not a.only or a.only in stem, a.limit)


if __name__ == "__main__":
    main()
