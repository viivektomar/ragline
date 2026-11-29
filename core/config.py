"""Every tunable number and route table in one place. Tune on the corpus; these are starting points, not truths."""
import os
from pathlib import Path

# secrets from Project-2/.env (git-ignored); a variable already set in the shell wins
_env = Path(__file__).parent.parent / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        k, sep, v = line.partition("=")
        if sep and not k.strip().startswith("#"):
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))

PIPELINE_VERSION = "0.2.0"

# ---------- routing + escalation ----------
BATCH = 8  # max pages per parse call: bounds memory (rendered pages) and how much one failure has to redo
MAX_RETRY = 3
TRANSIENT = (TimeoutError, MemoryError, ConnectionError)  # worth retrying; anything else escalates at once
PLANNED = ["pymupdf", "layout", "layout_ocr"]  # what route() can choose, cheap -> expensive
ON_ERROR = {"pymupdf": "layout", "layout": "docling", "docling": "docling_ocr", "layout_ocr": "docling_ocr"}
ON_GATE_FAIL = {"pymupdf": "layout_ocr", "layout": "layout_ocr"}  # text layer looked fine but wasn't: read the pixels
OCR_ROUTES = {"layout_ocr", "docling_ocr"}
ARTIFACTS = Path.home() / ".cache/docling/models"

# ---------- layout path ----------
WORKERS = 3  # threads for per-page region work
LAYOUT_MODEL = "PaddlePaddle/PP-DocLayoutV3_safetensors"
LAYOUT_MIN_SCORE = 0.5
RENDER_DPI = 150  # one render per page feeds layout, OCR and crops
MIN_CROP_PX = 64  # smaller figures (icons, bullets) get no saved crop
MAX_FIG_DPI = 600  # figure crops keep the embedded image's resolution up to this (a 2000+ DPI logo would be a huge PNG)

# ---------- quality gates ----------
VLM_MIN_WORDS = 5  # don't judge a region on fewer words: "hose" scores 1.0 on a junk page
MIN_WORD_RATE = 0.7  # typed text ~0.85+, OCR'd handwriting 0.2-0.6 on this corpus
MIN_OCR_CONF = 0.95  # Apple Vision line confidence, char-weighted: typed scans >=0.99, handwriting <=0.91 here.
#                      Engine-specific: re-measure if the OCR engine changes (Docling's page score was useless)
VLM_PAGE_SHARE = 0.5  # most of the page failed -> one whole-page VLM call beats many crop calls
MIN_CHARS = 30  # below this a page has "no text layer"
SCAN_IMAGE_COV = 0.3  # image covers >30% of a text-less page -> scanned
MAX_GARBAGE = 0.05  # >5% unprintable/replacement/private-use chars -> broken font encoding
MAX_NONWORD = 0.45  # >45% tokens not words/numbers -> junk text layer (e.g. bad embedded OCR)
NONWORD_MIN_CHARS = 200  # ratio on less text is noise (e.g. a blank page with only printer codes)
TABLE_LINES = 20  # vector lines/rects on a page that suggest ruled tables
VECTOR_FIG_MIN = 50  # pt; smaller drawing clusters are icons, bullets, underlines
MAX_SYMBOLS = 0.3  # broken-font chart labels: 0.32-0.41; formulas/code <=0.25; prose and URLs <=0.16 (measured on corpus)
HEADING_MAX_MEDIAN = 80  # chars: a heading size's blocks are short lines; body-like text in a big font isn't
PROSE = {"title", "heading", "paragraph", "list_item", "caption"}  # element types that hold running text

# ---------- chunking (ingest/chunk.py) ----------
# starting values, not yet measured on the corpus: tune with `python -m scripts.chunk out` (re-chunks, no re-parse)
TOKENIZER = "cl100k_base"  # tiktoken encoding used to count every size below
PARENT_TOKENS = 2000  # parent = heading section, packed up to this; what the LLM gets
CHILD_TOKENS = 300  # child = what gets embedded and searched
CHILD_OVERLAP = 40  # only inside an element that is recursively split
CHUNK_MIN_TOKENS = 50  # a smaller section (e.g. a heading right before a subheading) merges into the next one
CHUNKER_VERSION = "2"  # bump when chunking logic or sizes change

# ---------- vector store (storage/) ----------
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")  # ":memory:" = in-process, for tests
COLLECTION = os.environ.get("COLLECTION", "chunks")  # an alias: search reads it, writes go to f"{COLLECTION}_v{EMBED_VERSION}"
# local: no quota, no cost, documents stay on the machine. Gemini embedding-001 (v1) hit its free tier's 100 texts/min.
# Upgrade path if the eval set shows misses: Qwen/Qwen3-Embedding-4B (EMBED_DIM 2560), same code.
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBED_DIM = 1024  # the model's native size
EMBED_VERSION = "2"  # bump when EMBED_MODEL / EMBED_DIM change -> new collection, re-index, `scripts/store.py switch`
EMBED_BATCH = 32  # texts per forward pass; children are <= CHILD_TOKENS, so memory stays small
SPARSE_MODEL = "Qdrant/bm25"  # term frequencies only; Qdrant applies IDF itself (Modifier.IDF), so it stays current
FETCH_K = 40  # candidates per vector (dense, bm25) before RRF fusion
PARENT_DB = Path(os.environ.get("PARENT_DB", "store/parents.db"))

# ---------- retriever (rag/) ----------
# starting values, not yet measured: tune on an eval set of real questions (recall@k of the right parent, refusals)
ROUTER_MODEL = os.environ.get("ROUTER_MODEL", "gemini-3.5-flash-lite")  # analyze, chit-chat, simple answers
ANSWER_MODEL = os.environ.get("ANSWER_MODEL", "gemini-3.8-flash")  # complex / multihop answers
CHAT_RPM = int(os.environ.get("CHAT_RPM", "15"))  # own limiter: a VLM run must not starve chat (free tier = 15)
HISTORY_TURNS = 4  # past messages analyze sees to rewrite a follow-up into a standalone query
MAX_SUBQUERIES = 3
RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"  # local cross-encoder; scores 0..1
CAP_PER_PARENT = 2  # children per parent kept before reranking: one long section can't fill every slot
RERANK_SIMPLE = 20  # children reranked for a simple query
RERANK_PER_SUB = 8  # children reranked per sub-query (complex): 3 subs = 24 pairs, about the same cost
RERANK_MIN = 0.3  # below this a child isn't evidence; if nothing passes: retry once with fallback_query, then "not found"
TOP_SIMPLE = 4  # parents sent to the LLM
TOP_COMPLEX = 5
PARENT_MAX_TOKENS = 1500  # bigger parent -> send the matched children and their neighbours instead
