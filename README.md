# neuroly

A personal knowledge base that AI agents query over MCP.

- Notes are Markdown in a **separate private vault repo** (never in this repo).
- Ingest: chunk, embed, store in Postgres + pgvector.
- Search: hybrid BM25 + vector, merged with RRF, returned with citations.
- Writes from agents land in an inbox and need human approval.

Status: under construction (v1: search, add_note, update_note, list_recent, get_context, get_related, get_graph + `/graph` web UI).
