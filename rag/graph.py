"""The retriever graph. One thread_id = one conversation (history and the clarified flag live in the checkpointer).

START -> analyze -> chitchat                                    -> END
                 -> ask (vague, not yet clarified)              -> END   (the reply comes back as the next turn)
                 -> retrieve -> rerank -> group_select -> expand -> generate -> END
                                       -> retry (fallback_query, once) -> retrieve
                                       -> not_found                     -> END
"""
import logging
import re
from functools import cache
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

import storage as store
from core.config import (ANSWER_MODEL, CHAT_RPM, HISTORY_TURNS, MAX_SUBQUERIES, PARENT_MAX_TOKENS, RERANK_MIN,
                      RERANK_PER_SUB, RERANK_SIMPLE, ROUTER_MODEL, TOP_COMPLEX, TOP_SIMPLE)
from . import prompts, rerank

log = logging.getLogger(__name__)
NOT_FOUND = "I couldn't find this in the documents you have access to."
LIMITER = InMemoryRateLimiter(requests_per_second=CHAT_RPM / 60, max_bucket_size=1)  # not the VLM's: own quota


@cache
def llm(model: str) -> ChatGoogleGenerativeAI:
    # GEMINI_API_KEY / GOOGLE_API_KEY from the environment (.env via config)
    return ChatGoogleGenerativeAI(model=model, temperature=0, max_retries=3, timeout=60, rate_limiter=LIMITER)


class RAGState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # the conversation, kept across turns
    groups: list[str]  # caller's ACL groups
    where: dict | None  # caller's filters on indexed fields, see vectorstore.access_filter()
    citations: bool  # False: no [n] in the answer, no sources list
    clarified: bool  # we already asked a follow-up for this question
    # set by analyze, every turn
    route: str
    standalone_query: str
    complexity: str
    queries: list[str]  # what retrieve searches: [standalone] or the sub-queries, then [fallback] on retry
    fallback_query: str
    follow_up: str | None
    retried: bool
    # retrieval
    cands: dict[str, list[Document]]  # query -> children, capped per parent
    scored: dict[str, list[tuple[Document, float]]]  # query -> (child, rerank score), best first
    parent_hits: dict[str, dict]  # parent id -> rerank.group() entry
    picked: list[str]  # parent ids
    docs: list[Document]  # what generate gets: parents, or matched children + neighbours of a big parent
    sources: list[dict]  # the cited ones only
    answer: str


def analyze(s: RAGState) -> dict:
    history, latest = s["messages"][-HISTORY_TURNS - 1:-1], s["messages"][-1]
    clarified = s.get("clarified", False)
    sys = prompts.ANALYZE.format(clarified=prompts.CLARIFIED if clarified else "")
    r = llm(ROUTER_MODEL).with_structured_output(prompts.Route).invoke(
        [SystemMessage(sys), *history, HumanMessage(latest.content)])
    route = "search" if r.route == "vague" and clarified else r.route  # one follow-up per question, then best guess
    subs = r.sub_queries[:MAX_SUBQUERIES] if r.complexity != "simple" else []
    log.info("route=%s complexity=%s query=%r subs=%s", route, r.complexity, r.standalone_query, subs)
    return {"route": route, "standalone_query": r.standalone_query, "complexity": r.complexity,
            "queries": subs or [r.standalone_query], "fallback_query": r.fallback_query, "retried": False,
            "clarified": False, "follow_up": r.follow_up, "answer": "", "sources": [], "docs": []}


def chitchat(s: RAGState) -> dict:
    msg = llm(ROUTER_MODEL).invoke([SystemMessage(prompts.CHITCHAT), *s["messages"][-HISTORY_TURNS - 1:]])
    return {"answer": msg.text, "messages": [AIMessage(msg.text)]}


def ask(s: RAGState) -> dict:
    q = s.get("follow_up") or "Could you say a bit more about what you're looking for?"
    return {"clarified": True, "answer": q, "messages": [AIMessage(q)]}


def retrieve(s: RAGState) -> dict:
    lists = store.search_children(s["queries"], s["groups"], s.get("where"))  # one batched embed + one Qdrant round trip
    return {"cands": {q: rerank.cap(kids) for q, kids in zip(s["queries"], lists)}}


def rerank_node(s: RAGState) -> dict:
    n = RERANK_SIMPLE if len(s["queries"]) == 1 else RERANK_PER_SUB
    # each child is scored against the query that found it, not the whole question
    pairs = [(q, d) for q, kids in s["cands"].items() for d in kids[:n]]
    scores = rerank.score([(q, d.page_content) for q, d in pairs])
    scored = {q: [] for q in s["cands"]}
    for (q, d), sc in zip(pairs, scores):
        scored[q].append((d, sc))
    return {"scored": {q: sorted(v, key=lambda x: -x[1]) for q, v in scored.items()}}


def gate(s: RAGState) -> str:
    best = max((sc for v in s["scored"].values() for _, sc in v), default=0.0)
    if best >= RERANK_MIN:
        return "group_select"
    return "not_found" if s["retried"] or not s.get("fallback_query") else "retry"


def retry(s: RAGState) -> dict:
    log.info("nothing above %.2f, retrying with %r", RERANK_MIN, s["fallback_query"])
    return {"queries": [s["fallback_query"]], "retried": True}


def not_found(s: RAGState) -> dict:
    return {"answer": NOT_FOUND, "messages": [AIMessage(NOT_FOUND)]}


def group_select(s: RAGState) -> dict:
    parents = rerank.group(s["scored"])
    k = TOP_SIMPLE if s["complexity"] == "simple" else TOP_COMPLEX
    return {"picked": rerank.select(parents, s["queries"], k), "parent_hits": parents}


def _excerpt(pid: str, matched: list[str], groups: list[str]) -> Document | None:
    """A big parent -> its matched children plus each one's neighbours (ids are <parent>-c<n>), in reading order."""
    nums = {int(cid.rsplit("-c", 1)[1]) for cid in matched}
    want = [f"{pid}-c{n}" for n in sorted({m for n in nums for m in (n - 1, n, n + 1) if m >= 0})]
    kids = store.children(want, groups)
    kids = [kids[i] for i in want if i in kids]
    if not kids:
        return None
    parts, last = [], None
    for d in kids:
        n = int(d.id.rsplit("-c", 1)[1])
        if last is not None and n != last + 1:
            parts.append("[...]")
        parts.append(d.page_content)
        last = n
    return Document(id=pid, page_content="\n\n".join(parts), metadata=kids[0].metadata)


def expand(s: RAGState) -> dict:
    hits = s["parent_hits"]
    docs = []
    for p in store.parents(s["picked"], s["groups"]):  # one SQLite query, ACL checked again
        if p.metadata["token_count"] > PARENT_MAX_TOKENS:
            p = _excerpt(p.id, list(hits[p.id]["children"]), s["groups"]) or p
        docs.append(p)
    return {"docs": docs}


def _cite(d: Document) -> dict:
    md = d.metadata
    return {"source": md["source"], "page": md.get("page"), "heading_path": md.get("heading_path", [])}


def generate(s: RAGState) -> dict:
    if not s["docs"]:
        return not_found(s)
    hits = s["parent_hits"]
    docs = rerank.u_order(s["docs"], key=lambda d: hits[d.id]["score"])  # numbering [n] follows this order
    blocks = "\n\n".join(f'<source n="{i}" file="{d.metadata["source"]}" page="{d.metadata.get("page")}">\n'
                         f'{d.page_content}\n</source>' for i, d in enumerate(docs, 1))
    model = ROUTER_MODEL if s["complexity"] == "simple" else ANSWER_MODEL
    cite = s.get("citations", True)
    sys = prompts.GENERATE.format(cite=prompts.CITE if cite else prompts.NO_CITE, not_found=NOT_FOUND, sources=blocks)
    msg = llm(model).invoke([SystemMessage(sys), *s["messages"][-HISTORY_TURNS - 1:-1], HumanMessage(s["standalone_query"])])
    if NOT_FOUND.rstrip(".") in msg.text:  # a refusal cites nothing, even if the model tacked on a [n]
        return {**not_found(s), "docs": docs}
    # every [n] must point at a source we sent; drop the ones that don't (all of them when citations are off)
    text = re.sub(r"\[(\d+)\]", lambda m: m[0] if cite and 1 <= int(m[1]) <= len(docs) else "", msg.text)
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    return {"answer": text, "docs": docs, "sources": [{"n": n, **_cite(docs[n - 1])} for n in cited],
            "messages": [AIMessage(text)]}


def build(checkpointer=None):
    g = StateGraph(RAGState)
    for name, fn in [("analyze", analyze), ("chitchat", chitchat), ("ask", ask), ("retrieve", retrieve),
                     ("rerank", rerank_node), ("retry", retry), ("not_found", not_found),
                     ("group_select", group_select), ("expand", expand), ("generate", generate)]:
        g.add_node(name, fn)
    g.add_edge(START, "analyze")
    g.add_conditional_edges("analyze", lambda s: {"chitchat": "chitchat", "vague": "ask"}.get(s["route"], "retrieve"))
    g.add_edge("retrieve", "rerank")
    g.add_conditional_edges("rerank", gate)
    g.add_edge("retry", "retrieve")
    g.add_edge("group_select", "expand")
    g.add_edge("expand", "generate")
    for name in ("chitchat", "ask", "not_found", "generate"):
        g.add_edge(name, END)
    # ponytail: in-memory threads (lost on restart); SqliteSaver/PostgresSaver when the API serves chat
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def turn(app, thread_id: str, message: str, groups: list[str], where: dict | None = None, citations: bool = True) -> dict:
    """One user message on a thread -> final state (answer, sources, docs)."""
    return app.invoke({"messages": [HumanMessage(message)], "groups": groups, "where": where, "citations": citations},
                      # LangSmith: one "chat" trace per turn; thread_id metadata groups a conversation's turns into a thread
                      {"configurable": {"thread_id": thread_id}, "run_name": "chat",
                       "metadata": {"thread_id": thread_id, "groups": groups}})


@traceable(name="retrieve")
def search(query: str, groups: list[str], where: dict | None = None, k: int = TOP_SIMPLE) -> list[tuple[Document, float]]:
    """Retrieval only, no LLM call: hybrid -> cap -> rerank -> top k parents (expanded), each with its best score."""
    s = {"queries": [query], "groups": groups, "where": where}
    s |= retrieve(s)
    s |= rerank_node(s)
    hits = rerank.group(s["scored"])
    s |= {"parent_hits": hits, "picked": rerank.select(hits, [query], k)}
    return [(d, hits[d.id]["score"]) for d in expand(s)["docs"]]
