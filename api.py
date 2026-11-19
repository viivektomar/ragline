"""HTTP entry point: upload a document, get the parsed document back.

Run:  .venv/bin/uvicorn api:app --port 8000      (docs at http://localhost:8000/docs)
Call: curl -F file=@report.pdf http://localhost:8000/parse
Images and text the OCR couldn't read go to the VLM automatically when GEMINI_API_KEY is set; without it that step is skipped.
Outputs are also written to INGEST_OUT (default out/), same layout as `python pipeline.py`.
"""
import logging
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile

from ingest import ParsedDocument, parse
from ingest.chunk import chunk_dir
from ingest.log import setup_logging
from ingest.sniff import BadFile
from ingest.vlm.run import run_vlm

OUT = Path(os.environ.get("INGEST_OUT", "out"))
MAX_UPLOAD_MB = 100

setup_logging()
log = logging.getLogger("api")
app = FastAPI(title="Document ingestion")


@app.post("/parse", response_model=ParsedDocument)
def parse_upload(file: UploadFile, max_pages: int | None = None,
                 acl: str = Form("", description="comma-separated groups allowed to see this doc; empty = nobody"),
                 source_id: str | None = Form(None, description="stable id across versions; default: filename")):
    """Sync def on purpose: parsing is CPU-bound, FastAPI runs it in a worker thread so the server stays responsive."""
    name = Path(file.filename or "").name  # .name drops any "../" path in the client's filename
    log.info("upload %r, max_pages=%s", file.filename, max_pages)
    if not name or name.startswith("."):
        raise HTTPException(400, "upload needs a filename")
    data = file.file.read(MAX_UPLOAD_MB * 2**20 + 1)
    if len(data) > MAX_UPLOAD_MB * 2**20:
        log.warning("rejected %s: over %d MB", name, MAX_UPLOAD_MB)
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")

    stem = Path(name).stem
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / name  # keep the real name: title fallback and .md/.txt detection use it
        src.write_bytes(data)
        try:
            doc = parse(src, max_pages, OUT / f"{stem}_assets")
        except BadFile as e:
            log.warning("rejected %s: %s", name, e)
            raise HTTPException(422, str(e))
        except Exception as e:
            log.exception("could not parse %s", name)
            raise HTTPException(422, f"could not parse: {e!r}"[:300])
    doc.source = name  # not the temp path, which is gone after this request
    # ponytail: the client sets its own ACL and source_id; in production take them from the caller's auth / source system
    # (filename default collides for two different files with the same name)
    doc.metadata.update(acl=[g.strip() for g in acl.split(",") if g.strip()], source_id=source_id or name)
    # ponytail: same filename overwrites the previous upload's outputs, as in the CLI; key by doc_id if that matters
    (OUT / f"{stem}.json").write_text(doc.model_dump_json(indent=2, exclude={"markdown"}))
    (OUT / f"{stem}.md").write_text(doc.markdown)

    key = os.environ.get("GEMINI_API_KEY")
    if key:
        run_vlm(OUT, key, lambda s: s == stem)  # no figures / nothing flagged -> no calls
        doc = ParsedDocument.model_validate_json((OUT / f"{stem}.json").read_text())  # re-read what run_vlm wrote back
        doc.markdown = (OUT / f"{stem}.md").read_text()
    else:
        doc.metadata["vlm"] = "skipped: GEMINI_API_KEY not set"
        log.warning("%s: VLM skipped, GEMINI_API_KEY not set", name)
    chunk_dir(OUT, lambda s: s == stem)  # writes out/<stem>.chunks.jsonl
    return doc
