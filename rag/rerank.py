"""Cross-encoder rerank plus the pure steps around it: cap before, group and select after."""
from functools import cache

from langchain_core.documents import Document
from langsmith import traceable

from core.config import CAP_PER_PARENT, RERANK_MIN, RERANK_MODEL


@cache
def _model():
    import torch
    from sentence_transformers import CrossEncoder
    # ponytail: loaded into the process (~1.2 GB, MPS when available); a separate rerank service once there are several workers
    # Qwen3-Reranker ships no activation (raw logits, about -9..+8): sigmoid -> 0..1, so RERANK_MIN is a probability
    return CrossEncoder(RERANK_MODEL, activation_fn=torch.nn.Sigmoid())


@traceable(name="rerank")
def score(pairs: list[tuple[str, str]]) -> list[float]:
    """(query, text) -> relevance 0..1, all pairs in one batch."""
    return _model().predict(pairs).tolist() if pairs else []


def cap(children: list[Document], n: int = CAP_PER_PARENT) -> list[Document]:
    """Keep at most n children per parent, in rank order."""
    seen = {}
    out = []
    for d in children:
        pid = d.metadata["parent_id"]
        if seen.get(pid, 0) < n:
            seen[pid] = seen.get(pid, 0) + 1
            out.append(d)
    return out


def group(scored: dict[str, list[tuple[Document, float]]]) -> dict[str, dict]:
    """query -> [(child, score)]  =>  parent_id -> {score: best child's, queries: which sub-queries found it, children}.
    Children under RERANK_MIN are dropped; a parent found by two sub-queries covers both."""
    parents = {}
    for q, pairs in scored.items():
        for d, s in pairs:
            if s < RERANK_MIN:
                continue
            p = parents.setdefault(d.metadata["parent_id"], {"score": s, "queries": set(), "children": {}})
            p["score"] = max(p["score"], s)
            p["queries"].add(q)
            p["children"][d.id] = d
    return parents


def select(parents: dict[str, dict], queries: list[str], k: int) -> list[str]:
    """Up to k parent ids: first the best parent for each query (so every sub-query is answered), then by score."""
    ranked = sorted(parents, key=lambda pid: -parents[pid]["score"])
    picked = []
    for q in queries:
        best = next((pid for pid in ranked if q in parents[pid]["queries"]), None)
        if best and best not in picked:
            picked.append(best)
    picked += [pid for pid in ranked if pid not in picked]
    return picked[:k]


def u_order(items: list, key) -> list:
    """Best at both edges, weakest in the middle: 1 3 5 4 2. LLMs use the start and end of a long prompt best and
    skim the middle ("lost in the middle", Liu et al. 2023)."""
    ranked = sorted(items, key=key, reverse=True)
    return ranked[0::2] + ranked[1::2][::-1]
