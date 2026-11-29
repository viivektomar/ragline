"""Second pass over a parse output folder: every flagged page/region and every figure crop -> Gemini -> written back."""
import logging
import time
from collections import Counter
from pathlib import Path

from langchain_core.runnables.config import ContextThreadPoolExecutor
from langsmith import traceable

from ..parsing.assemble import to_markdown
from core.config import WORKERS
from core.models import ParsedDocument
from .apply import apply_figure, apply_page, apply_region
from .gemini import MODEL, RPM, cached_transcribe
from .prompts import FIGURE_PROMPT

log = logging.getLogger(__name__)


@traceable(name="vlm")
def run_vlm(out: Path, key: str, keep=lambda stem: True, limit: int | None = None):
    """Updates out/<doc>.json and .md in place for docs whose name passes keep(). Already-done figures are skipped."""
    cache_dir = out / ".vlm_cache"
    cache_dir.mkdir(exist_ok=True)

    docs, jobs = {}, []  # job = (json path, "page" | element index, png path)
    for f in sorted(out.glob("*.json")):
        if not keep(f.stem):
            continue
        doc = docs[f] = ParsedDocument.model_validate_json(f.read_text())
        jobs += [(f, ("page", p["page"]), out / p["vlm_crop"]) for p in doc.metadata["pages"]
                 if p.get("needs_vlm") == "page" and p.get("vlm_crop")]
        jobs += [(f, ("el", e.id), out / e.meta["vlm_crop"]) for e in doc.elements
                 if e.meta.get("needs_vlm") and e.meta.get("vlm_crop")]
        jobs += [(f, ("fig", e.id), out / e.meta["image_ref"]) for e in doc.elements
                 if e.element_type == "figure" and e.meta.get("image_ref") and not e.meta.get("vlm_check")]
    jobs = jobs[:limit] if limit else jobs
    log.info("VLM: %d jobs (%s), model=%s, %d/min, %d threads", len(jobs), dict(Counter(j[1][0] for j in jobs)),
             MODEL, RPM, WORKERS)
    t0 = time.perf_counter()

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
    with ContextThreadPoolExecutor(WORKERS) as ex:
        for (f, (kind, ref), _), got, err in ex.map(work, jobs):
            if err:
                stats["failed"] += 1
                log.error("VLM failed %s %s %s: %s", f.stem, kind, ref, err)
                continue
            stats["cached" if got.get("cached") else "called"] += 1
            log.info("VLM %s %s %s: %s, finish=%s, %d chars", f.stem, kind, ref, "cached" if got.get("cached") else "called",
                     got.get("finish"), len(got["text"]))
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
        log.debug("wrote %s and .md", f)
    log.info("VLM done in %.1fs: %s, tokens in=%d out=%d", time.perf_counter() - t0, dict(stats),
             tokens["input_tokens"], tokens["output_tokens"])

