"""HTTP entry point.

Run:  .venv/bin/uvicorn api:app --port 8000      (docs at http://localhost:8000/docs)

POST /parse   upload -> parsed document, synchronously (parse, VLM, chunk; no indexing).
POST /ingest  upload -> 202 + job id; a background job parses, enriches (VLM text + chunk metadata) and indexes into
              Qdrant/SQLite. GET /ingest/{job_id} for its status. Needs Qdrant; embeddings are local.

Images and text the OCR couldn't read go to the VLM when GEMINI_API_KEY is set; without it /parse skips that step.
Outputs are also written to INGEST_OUT (default out/), same layout as `python pipeline.py`.
"""
import logging
import os
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile

from ingest import ParsedDocument, parse, store
from ingest.chunk import chunk_dir
from ingest.log import setup_logging
from ingest.sniff import BadFile, sniff
from ingest.vlm.run import run_vlm

OUT = Path(os.environ.get("INGEST_OUT", "out"))
MAX_UPLOAD_MB = 100
# ponytail: jobs live in memory and run one at a time in this process: a restart loses queued/running jobs and their
# status. Durable jobs = a jobs table + a worker process (arq/Celery on Redis, or a SQLite queue) when that matters.
JOBS: dict[str, dict] = {}
WORKER = ThreadPoolExecutor(1)  # one at a time: parsing loads big models, VLM + embeddings share one rate limit

setup_logging()
log = logging.getLogger("api")
app = FastAPI(title="Document ingestion")

ACL = Form("", description="comma-separated groups allowed to see this doc; empty = nobody")
SOURCE_ID = Form(None, description="stable id across versions; default: filename")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _receive(file: UploadFile) -> tuple[str, bytes]:
    name = Path(file.filename or "").name  # .name drops any "../" path in the client's filename
    log.info("upload %r", file.filename)
    if not name or name.startswith("."):
        raise HTTPException(400, "upload needs a filename")
    data = file.file.read(MAX_UPLOAD_MB * 2**20 + 1)
    if len(data) > MAX_UPLOAD_MB * 2**20:
        log.warning("rejected %s: over %d MB", name, MAX_UPLOAD_MB)
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
    return name, data


def _parse(src: Path, max_pages, acl: str, source_id: str | None) -> ParsedDocument:
    """Parse + document metadata, written to OUT/<stem>.json/.md (the input of the VLM and chunk passes)."""
    doc = parse(src, max_pages, OUT / f"{src.stem}_assets")
    doc.source = src.name  # not the temp path, which is gone after this request
    # ponytail: the client sets its own ACL and source_id; in production take them from the caller's auth / source system
    # (filename default collides for two different files with the same name)
    doc.metadata.update(acl=[g.strip() for g in acl.split(",") if g.strip()], source_id=source_id or src.name)
    # ponytail: same filename overwrites the previous upload's outputs, as in the CLI; key by doc_id if that matters
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{src.stem}.json").write_text(doc.model_dump_json(indent=2, exclude={"markdown"}))
    (OUT / f"{src.stem}.md").write_text(doc.markdown)
    return doc


def _enrich(stem: str) -> ParsedDocument:
    """VLM text for figures / unreadable regions, then chunks with their metadata -> OUT/<stem>.chunks.jsonl."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        run_vlm(OUT, key, lambda s: s == stem)  # no figures / nothing flagged -> no calls
    chunk_dir(OUT, lambda s: s == stem)
    doc = ParsedDocument.model_validate_json((OUT / f"{stem}.json").read_text())  # what run_vlm wrote back
    doc.markdown = (OUT / f"{stem}.md").read_text()
    if not key:
        doc.metadata["vlm"] = "skipped: GEMINI_API_KEY not set"
        log.warning("%s: VLM skipped, GEMINI_API_KEY not set", stem)
    return doc


@app.post("/parse", response_model=ParsedDocument)
def parse_upload(file: UploadFile, max_pages: int | None = None, acl: str = ACL, source_id: str | None = SOURCE_ID):
    """Sync def on purpose: parsing is CPU-bound, FastAPI runs it in a worker thread so the server stays responsive."""
    name, data = _receive(file)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / name  # keep the real name: title fallback and .md/.txt detection use it
        src.write_bytes(data)
        try:
            _parse(src, max_pages, acl, source_id)
        except BadFile as e:
            log.warning("rejected %s: %s", name, e)
            raise HTTPException(422, str(e))
        except Exception as e:
            log.exception("could not parse %s", name)
            raise HTTPException(422, f"could not parse: {e!r}"[:300])
    return _enrich(src.stem)


def _run(job: dict, src: Path, max_pages, acl: str, source_id: str | None):
    """parse -> enrich -> index; the job dict is the status GET /ingest/{id} returns."""
    job.update(status="running", started_at=_now(), seconds={})
    t = time.perf_counter()

    def stage(name):  # closes the previous stage's timer, opens this one
        nonlocal t
        if job["stage"]:
            job["seconds"][job["stage"]] = round(time.perf_counter() - t, 2)
        job["stage"], t = name, time.perf_counter()

    try:
        stage("parse")
        doc = _parse(src, max_pages, acl, source_id)
        job.update(doc_id=doc.doc_id, source_id=doc.metadata["source_id"], elements=len(doc.elements))
        stage("enrich")
        _enrich(src.stem)
        stage("index")
        job.update(store.index(store.load(OUT / f"{src.stem}.chunks.jsonl")))
        stage(None)
        job["status"] = "done"
    except Exception as e:  # the job reports it; outputs already on disk stay (retry: store.py index out --only)
        log.exception("job %s failed in %s", job["id"], job["stage"])
        job.update(status="failed", error=f"{e!r}"[:300])
    finally:
        job["seconds"]["total"] = round(sum(job["seconds"].values()), 2)
        job["finished_at"] = _now()
        shutil.rmtree(src.parent, ignore_errors=True)


@app.post("/ingest", status_code=202)
def ingest_upload(file: UploadFile, max_pages: int | None = None, acl: str = ACL, source_id: str | None = SOURCE_ID):
    """Checks the cheap things now (filename, size, file type), queues the slow ones, returns the job."""
    name, data = _receive(file)
    src = Path(tempfile.mkdtemp()) / name  # the job owns it and deletes it when it ends
    src.write_bytes(data)
    try:
        sniff(src)  # empty / corrupted / password-protected: reject now, not as a failed job later
    except BadFile as e:
        shutil.rmtree(src.parent)
        log.warning("rejected %s: %s", name, e)
        raise HTTPException(422, str(e))
    job = {"id": uuid.uuid4().hex, "file": name, "status": "queued", "stage": None, "error": None,
           "created_at": _now()}
    JOBS[job["id"]] = job
    queued = dict(job)  # snapshot: the worker may already be changing job while the response is serialized
    WORKER.submit(_run, job, src, max_pages, acl, source_id)
    log.info("job %s queued: %s", job["id"], name)
    return queued


@app.get("/ingest/{job_id}")
def ingest_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "no such job (jobs are kept in memory until the server restarts)")
    return dict(JOBS[job_id])  # snapshot, see above
