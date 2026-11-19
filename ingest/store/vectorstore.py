"""Qdrant: child chunks, one point each, with two named vectors ("dense", "bm25") in one collection behind an alias.

Writes go to the versioned collection (TARGET), reads go through the alias (COLLECTION), so a new embedding model is
built next to the old one and swapped in with switch().
"""
import logging
import uuid
from functools import cache

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models as m

from ..config import COLLECTION, EMBED_DIM, EMBED_VERSION, FETCH_K, QDRANT_URL

log = logging.getLogger(__name__)
TARGET = f"{COLLECTION}_v{EMBED_VERSION}"
# fields search can filter on; without a payload index a filtered search falls back to a slow scan
INDEXES = {"acl": m.PayloadSchemaType.KEYWORD, "source_id": m.PayloadSchemaType.KEYWORD,
           "doc_id": m.PayloadSchemaType.KEYWORD, "mime_type": m.PayloadSchemaType.KEYWORD,
           "element_types": m.PayloadSchemaType.KEYWORD, "page": m.PayloadSchemaType.INTEGER}


@cache
def client() -> QdrantClient:
    return QdrantClient(location=QDRANT_URL)


def ensure():
    """Create TARGET with its vectors and payload indexes if missing; the first collection ever also gets the alias."""
    c = client()
    if not c.collection_exists(TARGET):
        c.create_collection(TARGET, vectors_config={"dense": m.VectorParams(size=EMBED_DIM, distance=m.Distance.COSINE)},
                            sparse_vectors_config={"bm25": m.SparseVectorParams(modifier=m.Modifier.IDF)})
        for field, kind in INDEXES.items():
            c.create_payload_index(TARGET, field, kind)
        log.info("created collection %s", TARGET)
    if not any(a.alias_name == COLLECTION for a in c.get_aliases().aliases):
        switch()  # later versions switch only when told to, after they're fully indexed


def switch():
    """Point the alias at TARGET, atomically. Run after a full re-index into a new EMBED_VERSION."""
    client().update_collection_aliases(change_aliases_operations=[
        m.CreateAliasOperation(create_alias=m.CreateAlias(collection_name=TARGET, alias_name=COLLECTION))])
    log.info("alias %s -> %s", COLLECTION, TARGET)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))  # Qdrant ids must be UUID or int; deterministic = upsert


def _by_source(source_id: str) -> m.Filter:
    return m.Filter(must=[m.FieldCondition(key="source_id", match=m.MatchValue(value=source_id))])


def stored_vectors(source_id: str) -> dict[str, dict]:
    """content_hash -> vectors of this document's points already in the store, so unchanged chunks aren't re-embedded."""
    found, offset = {}, None
    while True:
        points, offset = client().scroll(TARGET, scroll_filter=_by_source(source_id), limit=256, offset=offset,
                                         with_payload=["content_hash"], with_vectors=True)
        found |= {p.payload["content_hash"]: p.vector for p in points}
        if offset is None:
            return found


def upsert(children: list[Document], vectors: dict[str, dict]):
    """vectors: content_hash -> {"dense": [...], "bm25": SparseVector}. Payload = chunk metadata + the child's text."""
    client().upsert(TARGET, [m.PointStruct(id=_point_id(d.id), vector=vectors[d.metadata["content_hash"]],
                                           payload={**d.metadata, "page_content": d.page_content}) for d in children])


def prune(source_id: str, keep: list[str]):
    """Delete this document's points whose chunk id isn't in keep (older version, or chunks a re-chunk removed)."""
    client().delete(TARGET, m.Filter(must=_by_source(source_id).must,
                                     must_not=[m.HasIdCondition(has_id=[_point_id(i) for i in keep])]))


def delete(source_id: str):
    client().delete(TARGET, _by_source(source_id))


def access_filter(groups: list[str], where: dict | None = None) -> m.Filter:
    """acl shares a group with the caller, plus where: {"source_id": "x"} or {"mime_type": ["a", "b"]} (list = any of)."""
    conds = [m.FieldCondition(key="acl", match=m.MatchAny(any=groups))]
    for key, v in (where or {}).items():
        conds.append(m.FieldCondition(key=key, match=m.MatchAny(any=v) if isinstance(v, list) else m.MatchValue(value=v)))
    return m.Filter(must=conds)


def hybrid(dense: list[float], sparse: m.SparseVector, f: m.Filter) -> list[str]:
    """Parent ids, best first. Both searches get the filter (applied inside the index walk, not after), then RRF."""
    hits = client().query_points(COLLECTION, prefetch=[
        m.Prefetch(query=dense, using="dense", filter=f, limit=FETCH_K),
        m.Prefetch(query=sparse, using="bm25", filter=f, limit=FETCH_K),
    ], query=m.FusionQuery(fusion=m.Fusion.RRF), query_filter=f, limit=FETCH_K, with_payload=["parent_id"]).points
    return list(dict.fromkeys(h.payload["parent_id"] for h in hits))  # a parent ranks by its best child
