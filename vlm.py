"""Second pass: send what the region gate flagged (needs_vlm) to a VLM and write the text back.

Usage: GEMINI_API_KEY=... python vlm.py out [--only NAME] [--limit N]
Reads out/<doc>.json + out/<doc>_assets/*.png, updates the .json and .md in place.
Every saved figure crop is extracted too (with doc title, section and caption as context):
tables -> markdown table, charts -> labels + a data table (~ for values read off the plot),
diagrams -> nodes and arrows, anything else -> a short description.
Re-runs are free: answers are cached by (image, model, prompt version) in out/.vlm_cache/.
"""
import argparse
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ingest.assemble import to_markdown
from ingest.config import WORKERS
from ingest.models import ParsedDocument
from ingest.vlm.apply import apply_figure, apply_page, apply_region
from ingest.vlm.gemini import MODEL, RPM, cached_transcribe
from ingest.vlm.prompts import FIGURE_PROMPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", help="process only docs whose name contains this")
    ap.add_argument("--limit", type=int, help="max VLM calls this run (cost guard)")
    a = ap.parse_args()
    key = os.environ.get("GEMINI_API_KEY") or ap.error("set GEMINI_API_KEY")
    cache_dir = a.out / ".vlm_cache"
    cache_dir.mkdir(exist_ok=True)

    docs, jobs = {}, []  # job = (json path, "page" | element index, png path)
    for f in sorted(a.out.glob("*.json")):
        if a.only and a.only not in f.stem:
            continue
        doc = docs[f] = ParsedDocument.model_validate_json(f.read_text())
        jobs += [(f, ("page", p["page"]), a.out / p["vlm_crop"]) for p in doc.metadata["pages"]
                 if p.get("needs_vlm") == "page" and p.get("vlm_crop")]
        jobs += [(f, ("el", e.id), a.out / e.meta["vlm_crop"]) for e in doc.elements
                 if e.meta.get("needs_vlm") and e.meta.get("vlm_crop")]
        jobs += [(f, ("fig", e.id), a.out / e.meta["image_ref"]) for e in doc.elements
                 if e.element_type == "figure" and e.meta.get("image_ref") and not e.meta.get("vlm_check")]
    jobs = jobs[:a.limit] if a.limit else jobs
    print(f"{len(jobs)} VLM jobs, model={MODEL}, {RPM}/min, {WORKERS} threads", flush=True)

    def work(job):
        try:
            if job[1][0] == "fig":
                doc = docs[job[0]]
                el = next(e for e in doc.elements if e.id == job[1][1])
                prompt = FIGURE_PROMPT.format(title=doc.title or "", section=" > ".join(el.heading_path),
                                              caption=el.meta.get("caption") or "none")
                return job, cached_transcribe(job[2], key, cache_dir, prompt), None
            return job, cached_transcribe(job[2], key, cache_dir), None
        except Exception as e:  # one failed call must not lose the others' (paid) results
            return job, None, repr(e)[:200]

    stats, tokens = Counter(), Counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        for (f, (kind, ref), _), got, err in ex.map(work, jobs):
            if err:
                stats["failed"] += 1
                print(f"  FAIL {f.stem} {kind} {ref}: {err}", flush=True)
                continue
            stats["cached" if got.get("cached") else "called"] += 1
            tokens.update({k: v for k, v in got.get("usage", {}).items() if isinstance(v, int)} if not got.get("cached") else {})
            doc = docs[f]
            if kind == "page":
                apply_page(doc, ref, got["text"], got.get("finish"))
            elif kind == "fig":
                apply_figure(next(e for e in doc.elements if e.id == ref), got["text"], got.get("finish"))
            else:
                apply_region(next(e for e in doc.elements if e.id == ref), got["text"], got.get("finish"))

    for f in {j[0] for j in jobs}:
        doc = docs[f]
        doc.markdown = to_markdown(doc.elements)
        f.write_text(doc.model_dump_json(indent=2, exclude={"markdown"}))
        f.with_suffix(".md").write_text(doc.markdown)
    print(f"done: {dict(stats)}  tokens in={tokens['promptTokenCount']} out={tokens['candidatesTokenCount']}")


if __name__ == "__main__":
    main()
