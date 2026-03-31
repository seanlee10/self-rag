# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A self-improving RAG system for legal questions against a Victorian bench book. The repo is a monorepo with two main applications and supporting automation scripts.

## Repository Structure

- **`agent/`** — Python LangGraph RAG agent (OpenSearch retriever + GPT-4o-mini). Has its own venv, pyproject.toml, and CLAUDE.md with detailed agent-specific guidance.
- **`index/`** — OpenSearch indexing pipeline. `index.py` loads the legal-rag-bench corpus, chunks, embeds with `text-embedding-3-large` (1024 dims), and bulk-indexes into OpenSearch with kNN vector search.
- **`scripts/ralph/`** — Autonomous coding agent scripts (ralph.sh + PRD-driven workflow).
- **`skills/`** — Skill definitions for the Ralph autonomous agent (PRD generation, story execution).

## Commands

### Agent (Python) — run from `agent/`

```bash
uv sync --dev                          # install dependencies
uv run langgraph dev --no-browser                   # start LangGraph server + Studio UI (must use venv)
make test                              # unit tests
make test TEST_FILE=tests/unit_tests/test_configuration.py  # single file
make integration_tests                 # requires running server
make lint                              # ruff check + ruff format --diff + mypy --strict
make format                            # auto-fix
```

### Index Pipeline — run from `index/`

```bash
uv sync --dev                          # install dependencies
python index.py                        # full indexing pipeline (recreates index)
```

## Architecture

### Agent Pipeline

`langgraph.json` → `src/agent/__init__.py:graph` (imports instrumentation as side-effect first, then the graph).

The graph (`src/agent/graph.py`) is a `StateGraph(State)` with two nodes in sequence:
1. **retrieve** — `OpenSearchRetriever` does async kNN search against OpenSearch using `text-embedding-3-large` (1024 dims), returns top-k documents
2. **call_model** — Feeds retrieved context into a RAG prompt, answered by GPT-4o-mini

State is a dataclass with `messages` (conversation), `docs` (retrieved documents).

Tracing: `src/agent/instrumentation.py` registers Arize OTel tracing via `arize.otel.register` + `LangChainInstrumentor`.

### Index Pipeline

`index/index.py` is the main entry point — loads the legal-rag-bench corpus, chunks, embeds, and bulk-indexes into OpenSearch. Additional scripts live in `scripts/`: `reindex.py` (additive re-indexing) and `run_experiment.py` (Arize experiment runner).

## Environment Variables

### Agent (`agent/.env`)
Required: `OPENAI_API_KEY`, `HOST`, `USERNAME`, `PASSWORD`, `INDEX`
Optional: `ARIZE_SPACE_ID`, `ARIZE_API_KEY`, `ARIZE_PROJECT_NAME`

### Index Pipeline (`index/.env`)
Required: `OPENSEARCH_HOST`, `OPENSEARCH_USER`, `OPENSEARCH_PASS`, `OPENAI_API_KEY`

## Code Style

### Agent (Python)
- Ruff: pycodestyle, pyflakes, isort, pydocstyle (Google convention), no-print
- mypy `--strict` on all source code
- Google-style docstrings on public functions
- Tests exempt from docstring and upgrade rules


## Scripts

- **`scripts/run_experiment.py`** — Runs an Arize experiment against the LangGraph agent (recall@1, @5, @10)
- **`scripts/reindex.py`** — Additive re-indexing (missing passages only)
- **`scripts/smoke_test.py`** — End-to-end smoke test

## Ralph Autonomous Agent

The `scripts/ralph/` workflow drives PRD-based iterative development: reads a `prd.json`, picks the highest-priority failing user story, implements it, runs quality checks, commits, and updates progress. See `scripts/ralph/CLAUDE.md` for the full protocol.

When asked to "run ralph", start both processes in background shells:

1. Start the LangGraph agent in a background shell:
```bash
cd agent && uv run langgraph dev --no-browser
```

2. Then start Ralph in a separate background shell:
```bash
./scripts/ralph/ralph.sh --tool claude
```

Both should run in the background so the user can continue working. Check progress via `scripts/ralph/progress.txt`.
