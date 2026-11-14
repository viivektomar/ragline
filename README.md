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

| Path | Role |
|---|---|
| `api.py` | FastAPI: `POST /parse` (upload → parsed document) |
| `pipeline.py` | CLI: parse a file or folder, then VLM |
| `vlm.py` | CLI: re-run only the VLM step (e.g. after a prompt change) |
| `ingest/config.py` | all thresholds and route tables |
| `ingest/sniff.py`, `profile.py` | file type; per-page profile → route |
| `ingest/parsers/` | `pymupdf_parser`, `layout_parser`, `docling_parser`, `text_parser` |
| `ingest/pdf.py` | PDF flow: batches, quality gate, retry, escalation |
| `ingest/assemble.py`, `document.py` | elements + Markdown; `parse()` entry point |
| `ingest/vlm/` | `prompts.py`, `gemini.py` (LangChain `ChatGoogleGenerativeAI` + cache), `apply.py`, `run.py` |

## Run

```bash
pip install -r requirements.txt
echo "GEMINI_API_KEY=..." > .env    # optional, git-ignored: without it the VLM step is skipped

python pipeline.py corpus/ out/    # CLI
uvicorn api:app --port 8000        # API, docs at http://localhost:8000/docs
curl -F file=@report.pdf http://localhost:8000/parse

python test_pipeline.py            # tests
```

Logs: console at `LOG_LEVEL` (default INFO); `logs/ingest.log` always gets DEBUG (per-page route, gate failures, retries, every VLM call with tokens).
