"""Fourth pass: chunks -> Qdrant (children, dense + bm25 vectors) and SQLite (parents). Then hybrid search.

This file is only the order of operations; each store lives in its own module:
    embed.py        text -> dense (local Qwen3-Embedding) and sparse (BM25) vectors
    vectorstore.py  Qdrant: children, filters, hybrid query
    docstore.py     SQLite: parents

Update = put the new chunks in, then prune the ones the new version doesn't have, so search never sees a gap.
A child whose content_hash is already stored keeps its vectors instead of being embedded again.
"""
import json
import logging

from langchain_core.documents import Document
from langsmith import traceable

from . import docstore, embed, vectorstore

log = logging.getLogger(__name__)
switch = vectorstore.switch


@traceable(name="index", process_inputs=lambda i: {"source_id": i["chunks"][0].metadata["source_id"] if i["chunks"] else None,
                                                 "chunks": len(i["chunks"])})
def index(chunks: list[Document]) -> dict:
    """All chunks of one document version (output of chunk()). Re-indexing replaces that source_id's old chunks."""
    if not chunks:
        return {"parents": 0, "children": 0, "embedded": 0}  # nothing readable in the doc
    vectorstore.ensure()
    source_id = chunks[0].metadata["source_id"]
    parents = [d for d in chunks if d.metadata["level"] == "parent"]
    children = [d for d in chunks if d.metadata["level"] == "child"]

    vectors = vectorstore.stored_vectors(source_id)
    new = [d for d in children if d.metadata["content_hash"] not in vectors]
    texts = [d.metadata["embed_text"] for d in new]
    for d, dense, sparse in zip(new, embed.dense(texts), embed.sparse(texts)):
        vectors[d.metadata["content_hash"]] = {"dense": dense, "bm25": sparse}

    docstore.put(parents)  # parents first: a child that's searchable must always find its parent
    vectorstore.upsert(children, vectors)
    vectorstore.prune(source_id, [d.id for d in children])  # children before parents, the reverse of insert
    docstore.prune(source_id, [d.id for d in parents])
    log.info("indexed %s: %d parents, %d children (%d embedded, %d reused)", source_id, len(parents), len(children),
             len(new), len(children) - len(new))
    return {"parents": len(parents), "children": len(children), "embedded": len(new)}


def delete(source_id: str):
    """The source document is gone: children leave the index first, then parents."""
    vectorstore.delete(source_id)
    docstore.delete(source_id)
    log.info("deleted %s", source_id)


def search(query: str, groups: list[str], k: int = 5, where: dict | None = None) -> list[Document]:
    """Top k parents for query, only from docs whose acl shares a group with `groups`. where: see access_filter()."""
    if not groups:
        return []  # deny by default: no groups, no documents
    parent_ids = vectorstore.hybrid(embed.dense_query(query), embed.sparse_query(query),
                                    vectorstore.access_filter(groups, where))[:k]
    return parents(parent_ids, groups)


def parents(ids: list[str], groups: list[str]) -> list[Document]:
    """Parents by id, in the order given, that the caller may read."""
    found = docstore.get(ids)
    # second ACL check on the parent itself: cheap, and this is the security boundary
    return [found[i] for i in ids if i in found and set(found[i].metadata["acl"]) & set(groups)]


def _child(payload: dict) -> Document:
    meta = dict(payload)
    return Document(id=meta["chunk_id"], page_content=meta.pop("page_content"), metadata=meta)


@traceable(name="hybrid_search", run_type="retriever")
def search_children(queries: list[str], groups: list[str], where: dict | None = None) -> list[list[Document]]:
    """One ranked list of children per query (hybrid, RRF, best first), all in one batched embed + one Qdrant call.
    where: see access_filter()."""
    if not groups:
        return [[] for _ in queries]
    lists = vectorstore.hybrid_children(embed.dense_queries(queries), embed.sparse_queries(queries),
                                        vectorstore.access_filter(groups, where))
    return [[_child(p.payload) for p in points] for points in lists]


def children(chunk_ids: list[str], groups: list[str]) -> dict[str, Document]:
    """Children by id that exist and that the caller may read."""
    return {d.id: d for d in map(_child, vectorstore.get(chunk_ids)) if set(d.metadata["acl"]) & set(groups)}


def load(f) -> list[Document]:
    """out/<doc>.chunks.jsonl -> the chunks chunk_dir() wrote."""
    return [Document(**json.loads(line)) for line in f.read_text().splitlines()]


def index_dir(out, keep=lambda stem: True):
    """out/<doc>.chunks.jsonl -> index(), one document at a time."""
    for f in sorted(out.glob("*.chunks.jsonl")):
        if keep(f.name.removesuffix(".chunks.jsonl")):
            index(load(f))
