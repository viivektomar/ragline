"""SQLite: parent chunks by chunk_id. Search finds children in Qdrant, then hands their parents from here to the LLM."""
import json
import sqlite3
from functools import cache

from langchain_core.documents import Document

from core.config import PARENT_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS parents (
    chunk_id     TEXT PRIMARY KEY,
    source_id    TEXT NOT NULL,
    doc_id       TEXT NOT NULL,
    page_content TEXT NOT NULL,
    metadata     TEXT NOT NULL  -- JSON, the chunk's full metadata
);
CREATE INDEX IF NOT EXISTS parents_source ON parents(source_id);
"""


@cache
def db() -> sqlite3.Connection:
    PARENT_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(PARENT_DB, check_same_thread=False)  # FastAPI worker threads; writes are per request
    con.execute("PRAGMA journal_mode=WAL")  # readers don't block the writer
    con.executescript(SCHEMA)
    return con


def _marks(n: int) -> str:
    return ",".join("?" * n)


def put(parents: list[Document]):
    with db() as con:  # one transaction
        con.executemany("INSERT OR REPLACE INTO parents VALUES (?, ?, ?, ?, ?)", [
            (d.id, d.metadata["source_id"], d.metadata["doc_id"], d.page_content, json.dumps(d.metadata))
            for d in parents])


def get(ids: list[str]) -> dict[str, Document]:
    rows = db().execute(f"SELECT chunk_id, page_content, metadata FROM parents WHERE chunk_id IN ({_marks(len(ids))})", ids)
    return {i: Document(id=i, page_content=text, metadata=json.loads(meta)) for i, text, meta in rows}


def prune(source_id: str, keep: list[str]):
    """Delete this document's parents whose id isn't in keep."""
    with db() as con:
        con.execute(f"DELETE FROM parents WHERE source_id = ? AND chunk_id NOT IN ({_marks(len(keep))})",
                    [source_id, *keep])


def delete(source_id: str):
    with db() as con:
        con.execute("DELETE FROM parents WHERE source_id = ?", [source_id])


def count() -> int:
    return db().execute("SELECT count(*) FROM parents").fetchone()[0]
