# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LangGraph agent application using a single-node graph template. The graph is defined in `src/agent/graph.py` and registered in `langgraph.json` as the `agent` entry point.

## Commands

```bash
# Install dependencies
pip install -e . "langgraph-cli[inmem]"
# Or with uv (lockfile present):
uv sync --dev

# Run LangGraph server (with Studio UI) — must be run inside the virtual environment
uv run langgraph dev --no-browser

# Tests
make test                              # unit tests
make test TEST_FILE=tests/unit_tests/test_configuration.py  # single test file
make integration_tests                 # integration tests (requires running server/env)

# Lint & format
make lint                              # ruff check + ruff format --diff + mypy --strict
make format                            # auto-fix formatting and imports
```

## Architecture

- **`src/agent/graph.py`** — Core graph definition. Contains `State` (input schema), `Context` (runtime config schema), node functions, and the compiled `graph` object.
- **`src/agent/__init__.py`** — Re-exports `graph` for use as `agent.graph`.
- **`langgraph.json`** — LangGraph Server config. Maps graph name `"agent"` to `./src/agent/graph.py:graph`.
- **`tests/unit_tests/`** — Fast, no-network tests. Run with `make test`.
- **`tests/integration_tests/`** — End-to-end tests using `pytest.mark.anyio` and `pytest.mark.langsmith`.

## Code Style

- **Linter/formatter**: ruff (pycodestyle, pyflakes, isort, pydocstyle with Google convention)
- **Type checking**: mypy with `--strict`
- Docstrings use Google convention. Tests are exempt from docstring and upgrade rules.
- Python 3.11+ required.
