"""Chat with the indexed documents: one thread per session, answers streamed, sources printed. Needs Qdrant running
(docker compose up -d) and GEMINI_API_KEY. The reranker (~1.2 GB) downloads on the first question.

Usage:
    python ask.py --groups hr,finance [--thread ID]
"""
import argparse
import uuid

from langchain_core.messages import HumanMessage

from ingest.log import setup_logging
from ingest.rag import graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True, help="comma-separated groups of the person asking")
    ap.add_argument("--thread", default=str(uuid.uuid4()), help="conversation id (history + follow-ups live here)")
    a = ap.parse_args()
    setup_logging()
    app, groups = graph.build(), [g.strip() for g in a.groups.split(",")]
    config = {"configurable": {"thread_id": a.thread}}
    while (q := input("\nyou> ").strip()) not in ("", "exit", "quit"):
        print("bot> ", end="", flush=True)
        streamed = False
        for mode, chunk in app.stream({"messages": [HumanMessage(q)], "groups": groups}, config,
                                      stream_mode=["messages", "values"]):
            if mode == "messages" and chunk[1].get("langgraph_node") in ("generate", "chitchat"):
                # ponytail: tokens print before generate drops bad [n] citations; the stored answer is the checked one
                print(chunk[0].text, end="", flush=True)
                streamed = True
            elif mode == "values":
                final = chunk
        if not streamed:
            print(final["answer"], end="")  # follow-up question / not found: fixed text, no tokens to stream
        for src in final.get("sources", []):
            print(f"\n  [{src['n']}] {src['source']}  p.{src['page']}  {' > '.join(src['heading_path'])}")
        print()


if __name__ == "__main__":
    main()
