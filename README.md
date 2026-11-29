# Document Ingestion Pipeline

Any document (PDF, scan, DOCX, PPTX, image, Markdown) → structured elements + Markdown.
Each PDF page goes to the cheapest parser that can read it; figures and unreadable text go to a VLM.

## Architecture

```mermaid
flowchart TD
    A[Upload / file] --> B{sniff<br/>file type from bytes}
    B -->|PDF| C[profile every page<br/>chars, images, vector lines, columns]
    B -->|txt / md| T[text_parser]
    B -->|docx / pptx / html / image| D[Docling]

    C --> R{route}
    R -->|simple text page| P[PyMuPDF<br/>text layer]
    R -->|tables / 2 columns / vector charts| L[Layout model<br/>PP-DocLayoutV3]
    R -->|scanned / junk text layer| LO[Layout model + OCR<br/>Apple Vision]

    L & LO --> RG[per region:<br/>text → text layer or OCR<br/>table → Docling<br/>figure → PNG crop]
    P & RG --> G{quality gate}
    G -->|fail| LO
    G -->|parse error| D
    G -->|ok| M

    D & T --> M[assemble<br/>drop headers/footers, heading paths]
    M --> V{figures or flagged OCR?<br/>GEMINI_API_KEY set?}
    V -->|yes| VLM[Gemini VLM<br/>tables → Markdown, charts → data table,<br/>bad OCR → re-read]
    V -->|no| O
    VLM --> O[out/name.json + name.md + name_assets/]
```

## Code layout

Top-level packages split by job: `ingest/` turns files into chunks, `storage/` indexes them, `rag/` answers questions over them. `core/` is shared by all three.

```
api.py                  FastAPI: /parse, /ingest (job), /retrieve, /chat
core/                   shared
├── config.py           every threshold and route table
├── models.py           ParsedDocument, Element, BBox
└── log.py              logging setup for the entry points
ingest/                 file -> chunks, stages in run order
├── parsing/            1. file -> ParsedDocument
│   ├── document.py     parse() entry point
│   ├── sniff.py        file type from bytes; rejects bad files
│   ├── profile.py      per-page profile -> route
│   ├── pdf.py          PDF flow: batches, quality gate, retry, escalation
│   ├── assemble.py     elements, heading levels, Markdown
│   ├── parsers/        pymupdf, layout (PP-DocLayoutV3 + OCR), docling, text
│   └── assets.py, retry.py, text_checks.py
├── vlm/                2. Gemini: figures, unreadable OCR
└── chunk.py            3. parent + child chunks
storage/                chunks -> Qdrant (children, hybrid search) + SQLite (parents)
rag/                    LangGraph retriever + chat: analyze, search, rerank, generate
scripts/                CLIs, run as `python -m scripts.<name>`: pipeline, vlm, chunk, store, ask
tests/test_pipeline.py  all tests
evals/                  R6 eval script and report
docs/                   design guides (HTML/PDF)
corpus/                 sample documents
```

## Run

```bash
pip install -r requirements.txt
echo "GEMINI_API_KEY=..." > .env    # optional, git-ignored: without it the VLM step is skipped

python -m scripts.pipeline corpus/ out/    # CLI
uvicorn api:app --port 8000        # API, docs at http://localhost:8000/docs
curl -F file=@report.pdf http://localhost:8000/parse

python -m tests.test_pipeline            # tests
```

Logs: console at `LOG_LEVEL` (default INFO); `logs/ingest.log` always gets DEBUG (per-page route, gate failures, retries, every VLM call with tokens).

## Future improvements

### 1. Move the embedding model out of the API into its own service

**Now:** the dense embedding model (Qwen3-Embedding-0.6B, about 1.2 GB) is loaded inside the API process (`storage/embed.py`, `_dense()`).

**Problem when we scale:**
- Every API instance loads its own copy of the model, so 5 instances means 5 copies and 5 times the GPU memory.
- Each new instance starts slowly, because it has to load the model first.
- The API and the model can't be scaled separately. Search traffic needs more API copies, while embedding needs more GPU.
- One request at a time per process wastes the GPU, which is fastest when it gets many texts together.

**Plan:** run the model as a separate embedding service, and have the API (and the ingestion workers) call it over HTTP.

```
API × N (no model, CPU only) ──HTTP──► Embedding service (GPU, model loaded once) ◄── ingestion workers
```

Options to learn and compare:
- **TEI** (Hugging Face Text Embeddings Inference): built only for embedding and reranker models, simple to run in Docker.
- **vLLM**: general model server with an OpenAI-compatible `/v1/embeddings` API. Can also serve the reranker and LLMs.
- **Ollama**: easiest for local use (GGUF quantized models), less suited to high traffic.

What these servers give us:
- **Dynamic batching:** requests that arrive a few milliseconds apart are grouped into one GPU call, so throughput is much higher.
- **Scaling by GPU load,** separately from the API.

What changes in this repo:
- `embed.dense()` and `embed.dense_query()` call the service instead of the local model. LangChain has client classes for this, so the rest of `storage/` stays the same.
- The query still needs Qwen3's `query` prompt, and documents still get none.
- Add the service to `docker-compose.yml`.
- Keep the in-process model as the default for local development and tests.
- Add a timeout. If the service is down, search can fall back to BM25 only.

The same applies later to a reranker model.

### 2. Take access groups from a JWT token, not from the client

**Now:** the caller says who may see a document and which groups it belongs to:
- Upload: the `acl` form field on `POST /parse` and `POST /ingest` sets the document's allowed groups.
- Search: `scripts/store.py search --groups hr` passes the caller's groups.

The server trusts these values as sent (`# ponytail` comment in `api.py`). Anyone can claim any group and read any document.

**Plan:** the user logs in through an identity provider (Okta, Azure AD, Google Workspace, Keycloak, ...) and sends a signed **JWT** with every request. The server checks the signature and reads the user's groups from the token. A group in the request body is ignored.

```
User ──login──► Identity provider ──signed JWT (user id, groups, tenant)──► User
User ──request + "Authorization: Bearer <JWT>"──► API: verify signature + expiry
                                                  └─► groups from token ──► Qdrant ACL filter + parent re-check
```

What changes in this repo:
- A FastAPI dependency (`Depends`) that verifies the token, using PyJWT and the provider's public keys (JWKS), and returns `user` and `groups`. Requests without a valid token get `401`.
- Search: groups come only from the token. The existing ACL filter in Qdrant and the second check on parents stay as they are.
- Upload: the document's ACL comes from where the file came from, such as SharePoint or Drive permissions, or a rule like "only admins of group X may upload to X". The client shouldn't be able to set it freely.
- Permission changes, like someone leaving HR: update the `acl` payload in Qdrant (`set_payload`) and on the parents in SQLite or Postgres, with no re-embedding.
- A future search cache must include the groups in its key, or one user's results leak to another.
- Tests: tokens signed with a test key.
