# Retrieval and RAG: indexing, search, chat

This half takes the chunks from [ingestion](../ingest/README.md) (`out/*.chunks.jsonl`) and turns them into answers with citations. It has two parts:
- **`storage/`** indexes the chunks and runs hybrid search.
- **`rag/`** is the LangGraph conversation graph on top of that search.

```bash
docker compose up -d                                        # Qdrant on :6333 (dashboard at /dashboard)
python -m scripts.store index out [--only NAME]             # chunks -> Qdrant + SQLite
python -m scripts.store search "question" --groups hr [--k 5] [--source-id ID]
python -m scripts.store delete SOURCE_ID                    # the source document is gone
python -m scripts.ask --groups hr [--thread ID]             # chat REPL
```

Over HTTP the same features are `POST /ingest` (parse + index as a background job), `POST /retrieve` (search, no LLM) and `POST /chat`.

## Storage (`storage/`)

```
children ──► Qdrant collection chunks_v{EMBED_VERSION} (alias "chunks")
             named vectors: dense (Qwen3-Embedding-0.6B, local) + bm25 (FastEmbed, Qdrant applies IDF)
parents  ──► SQLite (store/parents.db)
```

- **Hybrid search:** one dense and one BM25 prefetch (`FETCH_K` each), fused with RRF. Dense finds paraphrases ("paid time off" ↔ "annual leave"); BM25 finds exact terms such as codes, ids and names.
- **Access control:**
  - Every chunk carries an `acl` list of groups.
  - Both prefetches filter on "acl shares one of the caller's groups", so a hidden chunk is never a candidate.
  - Parents are checked again when they are read from SQLite.
  - No groups means no results.
- **Filters:** `source_id`, `doc_id`, `mime_type`, `element_types` (any of) and a `page` range. All of these fields are payload-indexed.
- **Updates without gaps:**
  - Indexing writes parents, then children, then deletes this `source_id`'s chunks that are not in the new set.
  - A child whose `content_hash` is already stored keeps its vectors instead of being embedded again.
  - Point id = `uuid5(chunk_id)`.
- **Changing the embedding model:**
  1. Bump `EMBED_VERSION`; writes go to a new collection.
  2. Re-index.
  3. Run `python -m scripts.store switch` to move the alias.

  Search keeps reading the old collection until the switch.

## RAG graph (`rag/graph.py`)

One `thread_id` per conversation. History lives in a LangGraph checkpointer (`InMemorySaver`).

```mermaid
flowchart TD
    S([question]) --> A[analyze<br/>Flash-Lite, structured output]
    A -->|chit-chat| C[chitchat] --> E([answer])
    A -->|vague, not yet clarified| Q[ask one follow-up] --> E
    A -->|search| R[retrieve<br/>hybrid search, all sub-queries in one batch]
    R --> K[rerank<br/>local Qwen3-Reranker]
    K -->|nothing above RERANK_MIN| RT{retried?}
    RT -->|no| F[retry with fallback_query] --> R
    RT -->|yes| N[fixed 'not found', no LLM] --> E
    K -->|evidence| G[group_select<br/>best parents, every sub-query covered]
    G --> X[expand<br/>parents from SQLite, ACL re-checked]
    X --> GEN[generate<br/>simple: Flash-Lite, complex: ANSWER_MODEL] --> E
```

The steps:

- **analyze** rewrites a follow-up into a standalone question, using the last `HISTORY_TURNS` messages. It also classifies the turn (chit-chat, vague, simple, complex), splits a complex question into up to `MAX_SUBQUERIES` sub-queries, and writes a `fallback_query`.
- **A vague question** gets one follow-up question back. The next turn is answered with the best guess.
- **rerank:**
  1. At most `CAP_PER_PARENT` children per parent go in, so one long section can't fill every slot.
  2. Each child is scored against the sub-query that found it.
  3. The gate is `RERANK_MIN`: below it a child doesn't count as evidence.
- **expand:** a parent over `PARENT_MAX_TOKENS` is replaced by its matched children and their neighbours.
- **generate:**
  - answers only from the passages, with `[n]` citations;
  - removes any `[n]` that doesn't point to a passage;
  - a refusal carries no citations;
  - `citations: false` turns markers and sources off.

`graph.search()` is the same retrieval without any LLM call; `POST /retrieve` uses it.

## Models

| Job | Model | Where |
|---|---|---|
| Dense embeddings | Qwen3-Embedding-0.6B (queries get its `query` prompt) | local (sentence-transformers, MPS/CUDA/CPU) |
| Sparse | Qdrant/bm25 (FastEmbed) | local |
| Rerank | Qwen3-Reranker-0.6B, sigmoid → 0..1 | local |
| Analyze, simple answers | `ROUTER_MODEL` (default Gemini Flash-Lite) | API, own rate limiter (`CHAT_RPM`) |
| Complex answers | `ANSWER_MODEL` | API |

## Evaluation

`evals/r6_eval.py` builds its own index for a fixed slice of documents, then runs test cases for ingestion, retrieval, grounded generation and citations. [evals/R6_report.md](../evals/R6_report.md) has the results: 12/12 after fixes, with before and after for each case.

## Tests

`python -m tests.test_pipeline` covers storage and the graph with no Docker and no downloads:
- Qdrant runs as `":memory:"`;
- the dense embedder, the reranker and the LLM are faked (`embed.dense`, `rerank.score`, `graph.llm`).

Tuning values (`FETCH_K`, `RERANK_MIN`, `TOP_SIMPLE`, `PARENT_MAX_TOKENS`, ...) are in `core/config.py`.
