"""Text -> vectors. Dense: Gemini through LangChain (paid, rate limited). Sparse: BM25 term frequencies, local and free."""
import os
from functools import cache

from fastembed import SparseTextEmbedding
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from qdrant_client import models as m

from ..config import EMBED_DIM, EMBED_MODEL, EMBED_RPM, SPARSE_MODEL

BATCH = 100  # texts per Gemini embedding request (the API max)
LIMITER = InMemoryRateLimiter(requests_per_second=EMBED_RPM / 60, max_bucket_size=1)


@cache
def _gemini():
    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=os.environ["GEMINI_API_KEY"],
                                        output_dimensionality=EMBED_DIM)


@cache
def _bm25():
    return SparseTextEmbedding(SPARSE_MODEL)


def dense(texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """task: RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for the question (Gemini embeds them differently)."""
    out = []
    for i in range(0, len(texts), BATCH):
        LIMITER.acquire()
        out += _gemini().embed_documents(texts[i:i + BATCH], task_type=task)
    return out


def _to_qdrant(v) -> m.SparseVector:
    return m.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())


def sparse(texts: list[str]) -> list[m.SparseVector]:
    return [_to_qdrant(v) for v in _bm25().embed(texts)]


def sparse_query(text: str) -> m.SparseVector:
    return _to_qdrant(next(_bm25().query_embed(text)))
