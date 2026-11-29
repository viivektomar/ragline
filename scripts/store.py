"""Fourth pass: index chunks into Qdrant (children) + SQLite (parents), and search them. Needs Qdrant running:
    docker compose up -d        (http://localhost:6333/dashboard)

Usage:
    python -m scripts.store index out [--only NAME]            # out/*.chunks.jsonl -> Qdrant + SQLite (unchanged chunks reuse vectors)
    python -m scripts.store search "question" --groups hr,finance [--k 5] [--source-id ID]
    python -m scripts.store delete SOURCE_ID                   # the source document is gone
    python -m scripts.store switch                             # alias -> current EMBED_VERSION, after a full re-index
"""
import argparse
from pathlib import Path

import storage as store
from core.log import setup_logging


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("out", type=Path)
    p.add_argument("--only", help="index only docs whose name contains this")
    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--groups", required=True, help="comma-separated groups of the person asking")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--source-id")
    sub.add_parser("delete").add_argument("source_id")
    sub.add_parser("switch")
    a = ap.parse_args()
    setup_logging()
    if a.cmd == "index":
        store.index_dir(a.out, lambda stem: not a.only or a.only in stem)
    elif a.cmd == "search":
        where = {"source_id": a.source_id} if a.source_id else None
        for d in store.search(a.query, [g.strip() for g in a.groups.split(",")], a.k, where):
            print(f"\n=== {d.id}  {d.metadata['source']}  p.{d.metadata['page']}  {' > '.join(d.metadata['heading_path'])}")
            print(d.page_content[:500])
    elif a.cmd == "delete":
        store.delete(a.source_id)
    else:
        store.switch()


if __name__ == "__main__":
    main()
