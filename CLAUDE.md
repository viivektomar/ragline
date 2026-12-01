# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Document ingestion pipeline: any file (PDF, scan, DOCX, PPTX, image, HTML, Markdown) → `ParsedDocument` (typed elements with bbox, heading path, metadata) + Markdown. Then chunking, a Qdrant + SQLite index and a LangGraph RAG chat over it. Python 3.14, macOS (Apple Vision OCR via `docling[ocrmac]`). Part READMEs: `ingest/README.md`, `rag/README.md`. `corpus/` PDFs are not committed (sources in `corpus/README.md`).

## Commands

Always use the venv interpreter: `.venv/bin/python`.

```bash
.venv/bin/python -m tests.test_pipeline                 # all tests: one assert-based test(), prints "all checks passed"
.venv/bin/python -m scripts.pipeline corpus/ out/ [--max-pages N]   # parse a file or folder, then the VLM pass
.venv/bin/python -m scripts.vlm out [--only NAME] [--limit N]       # re-run only the VLM pass on existing out/*.json
.venv/bin/python -m scripts.chunk out [--only NAME]                 # re-chunk existing out/*.json (free, no re-parse)
.venv/bin/python -m scripts.store index out [--only NAME]        # chunks -> Qdrant + SQLite (needs `docker compose up -d`)
.venv/bin/python -m scripts.store search "q" --groups hr [--k 5] [--source-id ID]
.venv/bin/python -m scripts.ask --groups hr [--thread ID]        # chat REPL over the index (Gemini + local reranker)
.venv/bin/uvicorn api:app --port 8000             # POST /parse (sync, no index); POST /ingest -> job, GET /ingest/{id}; POST /retrieve (no LLM); POST /chat
```

There is no linter config and no test runner; `tests/test_pipeline.py` is a single function that runs top to bottom (no Docling models needed). To check one area, run the relevant asserts in a `python -c` snippet against the packages.

Config: `GEMINI_API_KEY` in `.env` (git-ignored, loaded by `core/config.py`; shell env wins). Without it the VLM step is skipped. Other env vars: `VLM_MODEL`, `VLM_RPM`, `LOG_LEVEL`, `LOG_FILE`, `INGEST_OUT`. Tracing: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` in `.env` (LangChain/LangGraph runs trace automatically; parse, vlm, chunk, index, hybrid_search, rerank, retrieve, ingest_job are `@traceable`; off = no-op).

## Architecture

Entry: `ingest.parse(path)` in `ingest/parsing/document.py` → `sniff()` decides type from bytes (not extension) → PDF goes to `ingest/parsing/pdf.py`, text/markdown to `text_parser`, everything else to Docling.

**PDF flow (`ingest/parsing/pdf.py`)** is per page, not per document:
1. `parsing/profile.py` profiles every page cheaply with PyMuPDF (chars, image coverage, vector lines, columns, junk ratios) and `route()` picks `pymupdf` / `layout` / `layout_ocr`.
2. Pages are parsed in contiguous batches of `BATCH` per route, through `with_retry` (only `TRANSIENT` errors retry, `MAX_RETRY` times).
3. A parser exception escalates the batch along `ON_ERROR` (… → `docling` → `docling_ocr` → give up, page left empty). A page that parses but fails the quality `gate()` is redone along `ON_GATE_FAIL` (→ `layout_ocr`, once). Both tables live in `core/config.py`.
4. `drop_repeating` removes running headers/footers across the whole document; `relevel()` (`parsing/assemble.py`) sets heading levels doc-wide from the PDF bookmarks, else section numbering, else keeps the parser's (recorded as `metadata.heading_levels`); `parsing/assemble.py` builds elements, heading paths and Markdown (`<!-- page N -->` markers).

The `pymupdf` route finds headings with PyMuPDF's layout model (`page.get_layout()`, about 0.05 s/page, behind a lock) plus font size as a fallback, and cuts a text block where a heading box ends.

**Layout route (`ingest/parsing/parsers/layout_parser.py`)**: renders the page at `RENDER_DPI`, PP-DocLayoutV3 (transformers) finds regions in reading order, then each region goes to the cheapest reader on `WORKERS` threads: text layer or Apple Vision OCR for prose, Docling on the full original page for tables (only items inside the PP table box are kept; calls serialized by a lock), PNG crops for figures. A region gate marks unreadable text `needs_vlm` and saves a crop.

**VLM pass (`ingest/vlm/`)** runs after parsing over the output folder, not inside `parse()`: `run.py` collects `needs_vlm` pages/regions and figure crops from `out/*.json`, calls Gemini through LangChain `ChatGoogleGenerativeAI` (`gemini.py`, shared `InMemoryRateLimiter`), and writes answers back into the `.json`/`.md` (`apply.py`, with a length-check hallucination tripwire). Answers are cached in `out/.vlm_cache/` keyed by image + model + `PROMPT_VERSION`; bump `PROMPT_VERSION` in `prompts.py` whenever a prompt changes.

**Chunking (`ingest/chunk.py`)** runs last, after the VLM pass, over `out/*.json` → `out/<stem>.chunks.jsonl` (LangChain `Document`s, parents first). Structure first: a section starts at every heading (sections under `CHUNK_MIN_TOKENS` merge forward), packed into parents (`PARENT_TOKENS`) and children (`CHILD_TOKENS`, tiktoken). Only an oversized element is split: tables on row boundaries with caption + header repeated (`table_rows`), else `RecursiveCharacterTextSplitter` (`recursive`). Children carry `embed_text` (heading path + text) and `parent_id`. For update and delete: `source_id` names the document, `doc_id` (file byte hash) names the version, and `content_hash` lets unchanged chunks keep their vectors. `acl` and `source_id` come from `--acl` / `--source-id` (CLI) or form fields (API) via `doc.metadata`. `python -m scripts.chunk out [--only NAME]` re-chunks without re-parsing; bump `CHUNKER_VERSION` when the logic or sizes change.

**Store (`storage/`: `__init__.py` order of operations, `embed.py` vectors, `vectorstore.py` Qdrant, `docstore.py` SQLite)** runs on `out/*.chunks.jsonl`, by hand (`scripts/store.py index`) or from the `POST /ingest` background job (in-memory job table, one worker thread), not from `scripts/pipeline.py`. Children go to Qdrant: one collection `chunks_v{EMBED_VERSION}` behind the alias `chunks`, with two named vectors, `dense` (local `EMBED_MODEL` Qwen3-Embedding-0.6B via sentence-transformers / LangChain `HuggingFaceEmbeddings`, MPS; queries get the model's `query` prompt, documents none) and `bm25` (FastEmbed term frequencies, `Modifier.IDF` so Qdrant computes IDF). Parents go to SQLite (`PARENT_DB`). Point id = uuid5(chunk_id). Index order: parents, then children, then delete this `source_id`'s chunks that aren't in the new set. A child whose `content_hash` is already stored reuses its vectors. Search: the same filter (`acl` MatchAny the caller's groups, plus optional fields, all payload-indexed) on both prefetches, RRF fusion, then parents from SQLite (ACL checked again). Empty groups means no results. Changing the embedding model: bump `EMBED_VERSION`, re-index, then `scripts/store.py switch`. Tests use `":memory:"` Qdrant and a fake dense embedder (patch `embed.dense` and `embed.dense_query`).

**Retriever (`rag/`)**: LangGraph graph in `graph.py`, one `thread_id` per conversation (`InMemorySaver`). `analyze` (Flash-Lite, structured `Route` in `prompts.py`) -> chitchat | ask one follow-up for a vague question (next turn comes back with `clarified=True`, then best guess) | search: `store.search_children` (all sub-queries in one batched embed + one `query_batch_points`, hybrid RRF) -> `rerank.cap` (2 children/parent) -> Qwen3-Reranker, each child against the query that found it -> gate (`RERANK_MIN`; retry once with `fallback_query`, then fixed "not found", no LLM) -> `rerank.group`/`select` (every sub-query gets a parent) -> expand (parents from SQLite, ACL again; a parent over `PARENT_MAX_TOKENS` becomes its matched children + neighbours) -> generate (Flash-Lite simple, `ANSWER_MODEL` complex/multihop; invalid `[n]` removed). Callers pass `filters` (indexed fields; list = any of, `page` = range) and `citations` (off: no `[n]`, no sources). `graph.search()` is the same retrieval without LLM calls (`/retrieve`). Multihop runs as complex for now. Tests fake `graph.llm` and `rerank.score`.

**Bad input** is rejected up front with `sniff.BadFile` (empty, corrupted, password-protected, plain zip); `api.py` maps it to 422 and `scripts/pipeline.py` logs a `SKIP` line.

Outputs: `out/<stem>.json` (no markdown), `out/<stem>.md`, `out/<stem>_assets/*.png`, `out/<stem>.chunks.jsonl`, `store/parents.db`, `qdrant_storage/` (Docker volume). Logs: console at `LOG_LEVEL`, `logs/ingest.log` always DEBUG (set up only by the entry points via `core/log.py`; modules use `logging.getLogger(__name__)`).

## Conventions

- Every threshold and route table is in `core/config.py`, with a comment on how it was measured on the corpus. Tune there; OCR thresholds are engine-specific.
- Deliberate shortcuts are marked `# ponytail: <ceiling>, <upgrade path>`.
- Gemini calls go through LangChain only (project tech stack); don't add a raw REST client.
- Parsing the corpus and VLM calls are slow and the VLM costs money: don't re-parse or re-run the VLM unless asked.
- Commit messages and PRs: no Claude / Co-Authored-By attribution lines.
- `docs/*.html` predates the `ingest/` package and still references functions from the old single-file `pipeline.py`.
