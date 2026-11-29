"""Text -> vectors, both local and free. Dense: Qwen3-Embedding via sentence-transformers (LangChain wrapper),
on the Mac GPU (MPS) when there is one. Sparse: BM25 term frequencies (FastEmbed)."""
from functools import cache

from fastembed import SparseTextEmbedding
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import models as m

from core.config import EMBED_BATCH, EMBED_MODEL, SPARSE_MODEL


@cache
def _dense():
    # Qwen3 is instruction-aware: queries get the model's "query" prompt (shipped in its config), documents get none.
    # ponytail: loaded into the API process (bf16, ~1.2 GB, ~1 min first load); a separate embedding service (TEI/Ollama) once there are several workers
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL,
                                 encode_kwargs={"normalize_embeddings": True, "batch_size": EMBED_BATCH},
                                 query_encode_kwargs={"normalize_embeddings": True, "prompt_name": "query"})


@cache
def _bm25():
    return SparseTextEmbedding(SPARSE_MODEL)


def dense(texts: list[str]) -> list[list[float]]:
    return _dense().embed_documents(texts) if texts else []


def dense_query(text: str) -> list[float]:
    return _dense().embed_query(text)


def dense_queries(texts: list[str]) -> list[list[float]]:
    """Many queries in one forward pass, with the query prompt."""
    # ponytail: HuggingFaceEmbeddings has no batched embed_query; _embed is private (langchain-huggingface 1.2.3), re-check on upgrade
    return _dense()._embed(texts, _dense().query_encode_kwargs) if texts else []


def _to_qdrant(v) -> m.SparseVector:
    return m.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())


def sparse(texts: list[str]) -> list[m.SparseVector]:
    return [_to_qdrant(v) for v in _bm25().embed(texts)]


def sparse_query(text: str) -> m.SparseVector:
    return _to_qdrant(next(_bm25().query_embed(text)))


def sparse_queries(texts: list[str]) -> list[m.SparseVector]:
    return [_to_qdrant(v) for v in _bm25().query_embed(texts)]
