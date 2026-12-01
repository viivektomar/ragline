# ragline

Document ingestion and retrieval-augmented generation (RAG), end to end:

- **Ingestion:** any file (PDF, scan, DOCX, PPTX, image, HTML, Markdown) becomes typed elements with page, bounding box and heading path, plus Markdown. Each PDF page goes to the cheapest parser that can read it. Figures and unreadable text go to a vision model (Gemini).
- **Indexing:** parent/child chunks. Children go to Qdrant with dense and BM25 vectors (hybrid search). Parents go to SQLite. Every chunk carries an access list.
- **Retrieval and chat:** a LangGraph graph rewrites the question, runs hybrid search, reranks locally, expands to parent sections and answers with citations. It says "not found" instead of guessing.

```mermaid
flowchart LR
    F[file] --> P[parse<br/>per-page routing] --> V[VLM pass<br/>figures, bad OCR] --> C[chunk<br/>parents + children]
    C --> Q[(Qdrant<br/>children: dense + BM25)]
    C --> S[(SQLite<br/>parents)]
    U[question] --> G[rag graph<br/>analyze → search → rerank → expand → generate]
    Q & S --> G --> A[answer + citations]
```

| Part | Folder | Details |
|---|---|---|
| Parsing, VLM, chunking | `ingest/` | [ingest/README.md](ingest/README.md) |
| Vector store, retriever, chat | `storage/`, `rag/` | [rag/README.md](rag/README.md) |

## Quick start

Requirements: Python 3.14, Docker (for Qdrant). Developed on macOS, where OCR uses Apple Vision. On Linux, install `docling` without the `[ocrmac]` extra in `requirements.txt`; Docling then falls back to EasyOCR.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY; without it the VLM step is skipped and chat is unavailable
docker compose up -d        # Qdrant on :6333

# CLI: parse -> VLM -> chunk, then index, then ask
.venv/bin/python -m scripts.pipeline corpus/ out/ --acl hr   # --acl: groups allowed to see these docs
.venv/bin/python -m scripts.store index out
.venv/bin/python -m scripts.ask --groups hr

# or the API (docs at http://localhost:8000/docs)
.venv/bin/uvicorn api:app --port 8000
```

`corpus/` is empty in the repo. [corpus/README.md](corpus/README.md) lists the sample documents and where to download them, or you can use your own files.

The first run downloads the local models: PP-DocLayoutV3, the Docling models, Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B and BM25.

## API

| Endpoint | What it does |
|---|---|
| `POST /parse` | Upload a file, get the `ParsedDocument` back (sync; not indexed) |
| `POST /ingest` → `GET /ingest/{job_id}` | Upload a file; a background job parses, runs the VLM pass, chunks and indexes it |
| `POST /retrieve` | Hybrid search, rerank and parent expansion, no LLM |
| `POST /chat` | One conversation turn with citations; pass `thread_id` to continue |

```bash
curl -F file=@report.pdf -F acl=hr http://localhost:8000/ingest
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"message": "What was revenue in 2023?", "groups": ["hr"]}'
```

Bad files (empty, corrupted, password-protected, plain zip) are rejected up front with `422` and a reason.

## Code layout

```
api.py                  FastAPI: /parse, /ingest (job), /retrieve, /chat
core/                   shared: config.py (every threshold and route table), models.py, log.py
ingest/                 file -> chunks: parsing/, vlm/, chunk.py          (see ingest/README.md)
storage/                chunks -> Qdrant (children) + SQLite (parents)    (see rag/README.md)
rag/                    LangGraph retriever + chat                        (see rag/README.md)
scripts/                CLIs, run as `python -m scripts.<name>`: pipeline, vlm, chunk, store, ask
tests/test_pipeline.py  all tests: `python -m tests.test_pipeline` (no models or Docker needed)
evals/                  R6 eval: script and report
docs/                   early design guides (HTML/PDF); they predate the package layout
corpus/                 sample documents (not committed, see corpus/README.md)
```

## Configuration

Secrets and model names come from `.env` (see `.env.example`); a variable set in the shell wins. Every threshold, route table and size is in `core/config.py`, with a comment on how it was measured.

Logs: console at `LOG_LEVEL` (default INFO); `logs/ingest.log` always gets DEBUG (per-page route, gate failures, retries, every VLM call with tokens). Set `LANGSMITH_TRACING=true` to trace parsing, the VLM pass, indexing and the RAG graph in LangSmith.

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

## License

MIT, see [LICENSE](LICENSE).
