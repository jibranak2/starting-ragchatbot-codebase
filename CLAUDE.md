# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Application

```bash
# Quick start (from repo root)
bash run.sh

# Manual start (from backend/)
cd backend
uv run uvicorn app:app --reload --port 8000
```

- Web UI: http://localhost:8000
- API docs: http://localhost:8000/docs
- Requires `ANTHROPIC_API_KEY` set in `.env` at the **repo root** (copy from `.env.example`)
- `uv run` installs dependencies automatically on first run via `pyproject.toml` — no separate install step needed
- Windows users must use Git Bash

## Architecture

The app is a RAG chatbot that answers questions about course documents placed in `docs/`.

**Request flow:**
1. `frontend/script.js` — `sendMessage()` POSTs `{query, session_id}` to `/api/query`
2. `backend/app.py` — FastAPI route creates/reuses a session, delegates to `RAGSystem.query()`
3. `backend/rag_system.py` — fetches conversation history, calls `AIGenerator.generate_response()` with tools attached
4. `backend/ai_generator.py` — makes a first Claude API call; if `stop_reason == "tool_use"`, executes the tool and makes a second call to synthesize the final answer
5. `backend/search_tools.py` — `CourseSearchTool.execute()` calls `VectorStore.search()`, which resolves a fuzzy course name via the `course_catalog` collection, then semantic-searches `course_content`
6. `backend/vector_store.py` — wraps two ChromaDB collections: `course_catalog` (titles/instructors) and `course_content` (800-char chunks with 100-char overlap)
7. Sources from the last search are stored on `CourseSearchTool.last_sources` and must be explicitly reset after each query

**Session memory:** `backend/session_manager.py` keeps the last `MAX_HISTORY=2` exchanges (4 messages) per session, formatted as plain text prepended to the system prompt. Sessions are stored in-memory only — they are lost on server restart.

**Document ingestion:** on startup, `app.py` calls `RAGSystem.add_course_folder("../docs/")`. Only `.txt` files are reliably supported — `.pdf` and `.docx` are in the accepted-extensions list but `document_processor.py` has no PDF/DOCX parsing library, so those formats will fail silently. Existing courses (matched by title) are skipped. Embeddings persist in `backend/chroma_db/`.

## Key Configuration (`backend/config.py`)

| Setting | Value |
|---------|-------|
| `ANTHROPIC_MODEL` | `claude-sonnet-4-20250514` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` |
| `CHUNK_SIZE` | 800 chars |
| `CHUNK_OVERLAP` | 100 chars |
| `MAX_RESULTS` | 5 (semantic search hits) |
| `MAX_HISTORY` | 2 exchanges |
| `CHROMA_PATH` | `./chroma_db` |

`temperature=0` and `max_tokens=800` for Claude calls are hardcoded in `AIGenerator.__init__` (`backend/ai_generator.py:37-41`), not in `config.py`.

## Course Document Format

Files in `docs/` must use these exact header prefixes for `document_processor.py` to parse them:

```
Course Title: <title>
Course Link: <url>
Course Instructor: <name>

Lesson 1: <lesson title>
Lesson Link: <url>
<lesson content...>

Lesson 2: <lesson title>
...
```

- `Course Title:` is used as the unique course identifier in ChromaDB — changing it creates a duplicate
- If the first line does not match `Course Title:`, the raw first line is used as the title (no prefix stripping)
- `Lesson Link:` must be on the line immediately after the `Lesson N:` header to be parsed
- If no `Lesson N:` markers are found, the entire document body is stored as a single unchunked document
- Chunking is sentence-aware: `chunk_text()` splits on sentence boundaries and builds chunks up to `CHUNK_SIZE` chars, with overlap measured in whole sentences

## Data Models (`backend/models.py`)

Three Pydantic `BaseModel` classes flow through the system:
- `Course` — title (unique ID), optional `course_link` and `instructor`, list of `Lesson`s
- `Lesson` — `lesson_number`, `title`, optional `lesson_link`
- `CourseChunk` — `content` text, `course_title`, optional `lesson_number`, `chunk_index`

## ChromaDB Collections

Two persistent collections stored in `backend/chroma_db/` (gitignored):
- `course_catalog` — one document per course; metadata fields: `title`, `instructor`, `course_link`, `lesson_count`, `lessons_json` (serialized JSON string of lesson list). Document ID equals the course title.
- `course_content` — one document per chunk; metadata fields: `course_title`, `lesson_number`, `chunk_index`. Document IDs are `{course_title}_{chunk_index}`.

To force a full re-index (e.g. after changing chunk settings), delete `backend/chroma_db/` and restart the server.

## Adding New Search Tools

Subclass `Tool` in `backend/search_tools.py`, implement `get_tool_definition()` (returns an Anthropic tool schema dict) and `execute(**kwargs)`, then register with `tool_manager.register_tool(your_tool)` in `RAGSystem.__init__`. If the tool tracks sources for the UI, add a `last_sources: list` attribute — `ToolManager.get_last_sources()` and `reset_sources()` iterate all registered tools looking for that attribute.

## Unrelated Root Files

`test_ai.py` and `deal_analyzer.py` in the repo root are standalone OpenAI scripts for a real-estate deal analyzer — they are unrelated to the RAG chatbot and require a separate `OPENAI_API_KEY`. `main.py` is an unused placeholder.
