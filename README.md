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
corpus/                 sample documents (not committed, see corpus/README.md)
```

## Configuration

Secrets and model names come from `.env` (see `.env.example`); a variable set in the shell wins. Every threshold, route table and size is in `core/config.py`, with a comment on how it was measured.

Logs: console at `LOG_LEVEL` (default INFO); `logs/ingest.log` always gets DEBUG (per-page route, gate failures, retries, every VLM call with tokens). Set `LANGSMITH_TRACING=true` to trace parsing, the VLM pass, indexing and the RAG graph in LangSmith.

## Future improvements

### 1. Embedding and reranker models as their own service

**Now:** both models (~1.2 GB each) load inside the API process (`storage/embed.py`, `rag/rerank.py`). Every API instance holds its own copy, starts slowly, and can't be scaled apart from the GPU work.

**Plan:** serve them once with **TEI** (Hugging Face Text Embeddings Inference) or **vLLM**, and have the API and workers call it over HTTP. These servers batch requests that arrive together, so the GPU is used well. Keep the in-process model for local development and tests, and fall back to BM25-only search if the service is down.

### 2. Access groups from a JWT, not from the client

**Now:** the client sends its own `acl` on upload and `groups` on search, and the server trusts them. Anyone can claim any group.

**Plan:** users log in through an identity provider (Okta, Azure AD, Keycloak, ...). A FastAPI dependency verifies the signed JWT (PyJWT + JWKS), returns `401` without one, and takes the groups only from the token. The document's ACL comes from its source system (SharePoint/Drive permissions), and permission changes update the `acl` payload without re-embedding.

### 3. Ingestion jobs on workers with a durable queue

**Now:** `POST /ingest` keeps jobs in an in-memory dict and runs them one at a time on a thread inside the API. A restart loses every job, a big PDF slows down chat, and failed jobs aren't retried.

**Plan:** the API saves the upload to shared storage, writes a job row and queues it (**arq**/**RQ** on Redis, **Celery**, or a Postgres table with `SKIP LOCKED`). N worker processes run `_run()` (already self-contained) with automatic retries. The VLM and embedding rate limits move to Redis so they're shared across workers. Re-running a job is safe, because `doc_id` is the file hash.

### 4. Real multi-hop retrieval

**Now:** `analyze` already labels a question `multihop` when one answer is needed to ask the next ("Who wrote the policy on X, and what else did they approve?"). The graph treats it as `complex`: all sub-queries are searched at once, so the second one can't use what the first found.

**Plan:** a loop in the LangGraph graph: search the first hop, extract the fact it needs (for example the person's name), rewrite the next sub-query with it, search again, then answer from all hops together. Limit it to `MAX_SUBQUERIES` hops, and stop early with "not found" when a hop finds nothing above `RERANK_MIN`.

## License

MIT, see [LICENSE](LICENSE).
