# Ingestion: parsing, VLM pass, chunking

File in, chunks out. There are three passes, each re-runnable on its own without redoing the ones before it:

```
file ──parse()──► out/<stem>.json + .md + _assets/*.png ──VLM pass──► same files, filled in ──chunk──► out/<stem>.chunks.jsonl
       parsing/                                           vlm/                                    chunk.py
```

```bash
python -m scripts.pipeline corpus/ out/ [--max-pages N] [--acl g1,g2] [--source-id ID]   # all three passes
python -m scripts.vlm out [--only NAME] [--limit N]   # VLM pass only (e.g. after a prompt change)
python -m scripts.chunk out [--only NAME]             # chunking only (free, no re-parse)
```

```python
from ingest import parse
doc = parse("report.pdf")          # ParsedDocument: elements, markdown, metadata
```

## 1. Parsing (`parsing/`)

```mermaid
flowchart TD
    A[file] --> B{sniff<br/>type from bytes, not extension}
    B -->|empty / corrupted / password / zip| X[BadFile: rejected]
    B -->|PDF| C[profile every page<br/>chars, images, vector lines, columns, junk ratios]
    B -->|txt / md| T[text_parser]
    B -->|docx / pptx / html / image| D[Docling]

    C --> R{route per page}
    R -->|simple text page| P[pymupdf<br/>text layer + layout headings]
    R -->|tables / columns / charts| L[layout<br/>PP-DocLayoutV3 regions]
    R -->|scan / junk text layer| LO[layout_ocr<br/>regions + Apple Vision OCR]

    L & LO --> RG[per region:<br/>text → text layer or OCR<br/>table → Docling<br/>figure → PNG crop]
    P & RG --> G{quality gate}
    G -->|fail| LO
    G -->|parser error| D
    G -->|ok| M
    D & T --> M[assemble<br/>drop running headers/footers,<br/>heading levels + paths, Markdown]
```

**Routing is per page, not per document.** A 200-page report that is mostly plain text, with a few table pages and one scanned appendix, takes the cheap path for most pages. `profile.py` measures every page with PyMuPDF (fast, no models) and `route()` picks:

| Route | When | How |
|---|---|---|
| `pymupdf` | clean text layer, simple layout | text layer; headings from PyMuPDF's layout model, with font size as a fallback |
| `layout` | tables, two columns, vector charts | PP-DocLayoutV3 finds regions in reading order; each region goes to the cheapest reader |
| `layout_ocr` | scanned page or junk text layer | same, but text is read from pixels (Apple Vision OCR) |
| `docling`, `docling_ocr` | fallback only | used when the routes above raise an error |

**Failures escalate instead of failing the document** (`pdf.py`):
- Pages are parsed in batches of `BATCH`.
- Transient errors (timeout, memory, connection) are retried up to `MAX_RETRY` times.
- Any other error moves the batch to the next parser in `ON_ERROR`.
- A page that parses but fails the quality gate (garbage characters, too few real words) is redone once along `ON_GATE_FAIL`.
- If every parser fails, the page is left empty and the metadata says so.

Both tables are in `core/config.py`.

**Layout route regions** (`parsers/layout_parser.py`):
- **Text** comes from the text layer when it is good, otherwise from OCR.
- **Tables** go to Docling on the full page, keeping only the items inside the table box.
- **Figures** are saved as PNG crops.
- **Unreadable text:** a region gate marks it `needs_vlm` and saves a crop for the VLM pass.

**Assemble** (`assemble.py`):
- removes running headers and footers that repeat across pages;
- sets heading levels for the whole document, from the PDF bookmarks, else section numbering, else the parser's own levels;
- builds each element's `heading_path` and the Markdown, with `<!-- page N -->` markers.

**Bad input** is rejected before any parsing by `sniff.BadFile`, with a message for the user: empty file, corrupted PDF or zip, password-protected PDF or Office file, plain zip archive. A PDF with an owner-only password (print or copy lock) still parses.

### Output: `ParsedDocument` (`core/models.py`)

```
doc_id      sha256 of the file bytes (same file = same id)
elements[]  element_type (title, heading, paragraph, list_item, table, figure, caption, code, formula, other),
            text (tables as Markdown, plus html), level, heading_path, bbox (page + coordinates), meta
markdown    the whole document
metadata    per-page routes, parsers and versions, quality report, repaired, heading_levels, vlm status
```

## 2. VLM pass (`vlm/`)

Runs after parsing, over the output folder, not inside `parse()`. This way it can be re-run alone after a prompt change, and a parse never waits on an API.

- `run.py` collects the work from `out/*.json`: figure crops, and pages or regions marked `needs_vlm`.
- A page where most regions failed gets one whole-page call instead of many crop calls.
- `gemini.py` calls Gemini through LangChain `ChatGoogleGenerativeAI`, on 3 threads that share one rate limiter (`VLM_RPM`).
- What the VLM returns depends on the image:
  - charts become a data table;
  - tables become Markdown;
  - diagrams become a list of nodes and connections;
  - bad OCR is re-read.
- `apply.py` writes the answers back into the `.json` and `.md`. A length check rejects answers that are suspiciously longer than the region could hold (a hallucination tripwire).
- Answers are cached in `out/.vlm_cache/`, keyed by image, model and `PROMPT_VERSION`. A re-run costs nothing, and the same logo on 40 pages is described once. Bump `PROMPT_VERSION` in `prompts.py` whenever a prompt changes.

Without `GEMINI_API_KEY` the pass is skipped and `metadata.vlm` says so.

## 3. Chunking (`chunk.py`)

Structure first, no LLM:

- A section starts at every heading. Sections under `CHUNK_MIN_TOKENS` merge into the next one.
- **Parents** (up to `PARENT_TOKENS`) are what the LLM reads.
- **Children** (up to `CHILD_TOKENS`) are what gets embedded and searched. Each child carries `embed_text` (heading path + text) and its `parent_id`.
- Only an element bigger than the limit is split:
  - tables on row boundaries, with the caption and header row repeated;
  - everything else with LangChain's `RecursiveCharacterTextSplitter`.
- Ids are built for updates:
  - `source_id` names the document across versions;
  - `doc_id` (the file hash) names one version;
  - `content_hash` lets unchanged chunks keep their vectors when a new version is indexed.
- `acl` and `source_id` come from `--acl` / `--source-id` on the CLI, or from form fields on the API.

Bump `CHUNKER_VERSION` in `core/config.py` when the logic or sizes change.

Indexing and search over these chunks: [../rag/README.md](../rag/README.md).

## Tuning

Every threshold lives in `core/config.py`, with a note on how it was measured on the sample corpus. Examples: the OCR confidence that separates typed scans from handwriting, the junk-text ratios, and the render DPI. OCR thresholds are engine-specific: re-measure them if the OCR engine changes.
