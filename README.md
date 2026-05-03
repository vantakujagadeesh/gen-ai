# Helix SROP — Stateful RAG Orchestration Pipeline

## Setup

```bash
git clone <your-repo>
cd helix-srop-assignment
uv sync
cp .env.example .env  # fill in GOOGLE_API_KEY
uv run python -m app.rag.ingest --path docs/
uv run uvicorn app.main:app --reload
```

## Quick Test

```bash
SESSION=$(curl -s -X POST localhost:8000/v1/sessions \
  -H "Content-Type: application/json" \
  -d '{"user_id": "u_demo", "plan_tier": "pro"}' | jq -r .session_id)

curl -s -X POST localhost:8000/v1/chat/$SESSION \
  -H "Content-Type: application/json" \
  -d '{"content": "How do I rotate a deploy key?"}' | jq .
```

## Architecture

```
POST /v1/chat/{session_id}
         │
         ▼
┌─────────────────────────┐
│  SROP Pipeline          │
│  1. Load session state  │
│  2. Run ADK orchestrator│
│  3. Save updated state  │
│  4. Write trace to DB   │
└────────────┬────────────┘
             │ routes via ADK AgentTool
       ┌─────┴──────┐
       ▼            ▼
 KnowledgeAgent  AccountAgent
 (RAG + search)  (DB tools)
       │
  Vector store    App DB
  (doc chunks)  (sessions, traces)
```

## Design Decisions

### State persistence (which pattern and why)
I used Pattern 3 from the ADK guide: storing only SessionState in the DB and injecting it as system context. This approach is simple, lightweight, and avoids persisting the entire ADK session or message history, making it efficient and easy to maintain.

### Chunking strategy
I used heading‑aware chunking. First, it splits on ##/### headings to preserve document structure, then sub‑chunks long sections by sentence for better retrieval quality. This keeps sections coherent while maintaining reasonable chunk sizes.

### Vector store choice
I chose ChromaDB because it's easy to set up, has built‑in persistence, and supports cosine similarity, which is ideal for this use case.

## Known Limitations

- The retrieved_chunk_ids in the trace aren't being populated yet (needs to extract from search_docs tool calls).
- No extensions have been implemented.

## What I'd Do With More Time

- Implement extensions (E1‑E7).
- Add more comprehensive tests.
- Improve error handling and retries.
- Add streaming support (E3).

## Time Spent

| Phase | Time |
|-------|------|
| Setup + DB + FastAPI boilerplate | 30 min |
| RAG ingest + search_docs | 30 min |
| ADK agents | 40 min |
| pipeline.py + state persistence | 40 min |
| Tests | 20 min |
| README | 20 min |
| **Total** | 3h |

## Extensions Completed

- [ ] E1: Idempotency
- [ ] E2: Escalation agent
- [ ] E3: Streaming SSE
- [ ] E4: Reranking
- [ ] E5: Guardrails
- [ ] E6: Docker
- [ ] E7: Eval harness
