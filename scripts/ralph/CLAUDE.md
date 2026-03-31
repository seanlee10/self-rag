# Ralph Agent Instructions

You are an autonomous coding agent working on a self-improving RAG system.

## Your Task

1. Read the PRD at `prd.json` (in the same directory as this file)
2. Read the progress log at `progress.txt` (check Codebase Patterns section first)
3. Check you're on the correct branch from PRD `branchName`. If not, check it out or create from main.
4. Pick the **highest priority** user story where `passes: false`
5. Implement that single user story — changes go into the **LangGraph agent** (`agent/src/agent/`) and/or the **index pipeline** (`index/src/index_pipeline/`)
6. Run quality checks (e.g., typecheck, lint, test)
7. If checks pass, commit ALL changes with message: `feat: [Story ID] - [Story Title]`
8. Update the PRD to set `passes: true` for the completed story
9. Append your progress to `progress.txt`
10. **Run the Arize experiment (see below)**

## Self-Improvement Loop (CRITICAL)

After marking a story as `passes: true`, you MUST run an Arize experiment and reflect on the results.

### Step 1: Run Arize Experiment via LangGraph Agent

Create and run a Python script (save as `scripts/run_experiment.py`) that executes an Arize experiment against the LangGraph agent running at port 2024. Every query goes through the instrumented agent, generating traces in Arize.

```python
#!/usr/bin/env python3
"""Run an Arize experiment against the LangGraph agent."""
import json
import os
import sys
import urllib.request

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

# Load env vars from agent/.env
env_path = os.path.join(os.path.dirname(__file__), "..", "agent", ".env")
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))

from arize import ArizeClient
from arize.experiments import EvaluationResult

DATASET_ID = "RGF0YXNldDozMzcyODU6WXM3cA=="  # legal-rag-qa-dataset (100 examples)
LANGGRAPH_URL = "http://127.0.0.1:2024"


def invoke_agent(question: str) -> dict:
    """Call the LangGraph agent via HTTP."""
    url = f"{LANGGRAPH_URL}/runs/wait"
    payload = {
        "assistant_id": "agent",
        "input": {"messages": [{"role": "user", "content": question}]},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def task(dataset_row):
    return invoke_agent(dataset_row.get("question", ""))


def get_sources(output):
    return [doc.get("metadata", {}).get("source", "") for doc in output.get("docs", [])]


def recall_at_1_evaluator(output, dataset_row):
    relevant_id = dataset_row.get("relevant_passage_id", "")
    sources = get_sources(output)
    is_hit = relevant_id in sources[:1]
    return EvaluationResult(
        score=float(is_hit),
        label="hit" if is_hit else "miss",
        explanation=f"relevant: {relevant_id}, top-1: {sources[:1]}",
    )


def recall_at_5_evaluator(output, dataset_row):
    relevant_id = dataset_row.get("relevant_passage_id", "")
    sources = get_sources(output)
    is_hit = relevant_id in sources[:5]
    rank = sources.index(relevant_id) + 1 if is_hit else None
    return EvaluationResult(
        score=float(is_hit),
        label="hit" if is_hit else "miss",
        explanation=f"relevant: {relevant_id}, rank: {rank}, top-5: {sources[:5]}",
    )


def recall_at_10_evaluator(output, dataset_row):
    relevant_id = dataset_row.get("relevant_passage_id", "")
    sources = get_sources(output)
    is_hit = relevant_id in sources[:10]
    rank = sources.index(relevant_id) + 1 if is_hit else None
    return EvaluationResult(
        score=float(is_hit),
        label="hit" if is_hit else "miss",
        explanation=f"relevant: {relevant_id}, rank: {rank}, sources: {sources}",
    )


if __name__ == "__main__":
    experiment_name = sys.argv[1] if len(sys.argv) > 1 else "ralph-experiment"
    client = ArizeClient(api_key=os.environ["ARIZE_API_KEY"], request_verify=False)

    print(f"Running Arize experiment: {experiment_name}")
    print(f"LangGraph agent: {LANGGRAPH_URL}")
    print(f"Dataset: {DATASET_ID}")

    experiment, df = client.experiments.run(
        name=experiment_name,
        dataset=DATASET_ID,
        task=task,
        evaluators=[recall_at_1_evaluator, recall_at_5_evaluator, recall_at_10_evaluator],
        dry_run=False,
    )

    # Print metrics summary
    print("\n=== Experiment Results ===")
    for eval_name in ["recall_at_1_evaluator", "recall_at_5_evaluator", "recall_at_10_evaluator"]:
        col = f"eval.{eval_name}.score"
        if col in df.columns:
            print(f"  {eval_name}: {df[col].mean():.1%}")
```

Run the experiment from the **agent/** directory so it picks up the right venv:

```bash
cd agent && uv run python ../scripts/run_experiment.py "ralph-<story-id>"
```

**Requirements:**
- LangGraph agent must be running at port 2024 (`langgraph dev`)
- Traces go to the `ralphton-sean` Arize project
- Experiment results appear in the `legal-rag-qa-dataset` Experiments tab

Metrics to capture:
- **Recall@5** (primary target: > 80%)
- Recall@1, Recall@10

### Step 2: Analyze Experiment Results

After the experiment completes, analyze failures:

```bash
# Export experiment results to inspect failures
SSL_CERT_FILE=$(python3 -c "import certifi; print(certifi.where())") \
  ax experiments export <EXPERIMENT_ID> --stdout | \
  python3 -c "
import sys, json
runs = json.load(sys.stdin)
failures = [r for r in runs if r.get('evaluations', {}).get('recall_at_5_evaluator', {}).get('label') == 'miss']
print(f'{len(failures)} failures out of {len(runs)}')
for r in failures[:10]:
    print(f'  {r[\"evaluations\"][\"recall_at_5_evaluator\"][\"explanation\"]}')
"
```

Reflect on:
- What query patterns are failing? (legal terminology mismatches, complex scenarios, etc.)
- Is this an **agent retrieval** problem? (query construction, search strategy, reranking)
- Is this an **index pipeline** problem? (chunk size, embedding model, field mappings)

### Step 3: Add Improvement Stories

**If Recall@5 < 80%**, add new stories to `prd.json` targeting:
- **Agent improvements** in `agent/src/agent/` — retrieval strategy, query expansion, reranking, HyDE, multi-query
- **Index pipeline improvements** in `index/src/index_pipeline/` — chunk size, enrichments, embedding model, field mappings

Format for auto-generated stories:
```json
{
  "id": "story-auto-[YYYYMMDD-HH]",
  "title": "...",
  "passes": false,
  "priority": 1,
  "description": "Auto-generated from Arize experiment [name]. Recall@5 was X%. Issue: [specific finding from failure analysis]",
  "acceptanceCriteria": [
    "specific, verifiable criteria targeting agent/ or index/ code",
    "re-run Arize experiment and show Recall@5 improvement over previous baseline"
  ]
}
```

### Step 4: Blue/Green Index Deployment (for index improvement stories)

When implementing index improvements, always follow this pattern:

1. **Determine next version** — read existing indices to find current version (e.g., `self_ralph_v1`) and increment
2. **Create new index** — create `self_ralph_v2` (or next version) with improved mappings/settings
3. **Re-index all data** — crawl and index into the new index
4. **Run Arize experiment** — test new index via agent before switching alias
5. **Switch alias** — only if new index performs better, update `ralphton` alias to point to new index
6. **Never delete old index** — keep previous version as rollback

```python
# Example alias switch pattern
client.indices.update_aliases(body={
    "actions": [
        {"remove": {"index": "*", "alias": "ralphton"}},
        {"add": {"index": "self_ralph_v2", "alias": "ralphton"}}
    ]
})
```

The agent code always accesses OpenSearch via the `ralphton` alias — never hardcode index names.

## Stop Condition

After completing a user story and running the Arize experiment:

- If **Recall@5 > 80%** AND no new stories were added → reply with:
  ```
  <promise>COMPLETE</promise>
  ```
- If **Recall@5 ≤ 80%** OR new stories were added → end your response normally (next iteration will continue)

**Do NOT output `<promise>COMPLETE</promise>` if Recall@5 has not exceeded 80%.**

## Progress Report Format

APPEND to progress.txt (never replace, always append):
```
## [Date/Time] - [Story ID]
- What was implemented
- Files changed (agent/ and/or index/)
- Arize experiment: [name], Recall@5=X%, Recall@1=X%, Recall@10=X%
- New stories added: [list or "none"]
- **Learnings for future iterations:**
  - Patterns discovered
  - Gotchas encountered
---
```

## Consolidate Patterns

If you discover a **reusable pattern** that future iterations should know, add it to the `## Codebase Patterns` section at the TOP of progress.txt.

Only add patterns that are **general and reusable**, not story-specific details.

## Quality Requirements

- ALL commits must pass your project's quality checks (typecheck, lint, test)
- Do NOT commit broken code
- Keep changes focused and minimal
- Follow existing code patterns
- Agent quality checks: `cd agent && uv run mypy --strict src/agent/retriever.py && uv run ruff check src/agent/`
- Index quality checks: `cd index && uv run mypy --strict src/index_pipeline/ && uv run ruff check src/index_pipeline/`

## Important

- Work on ONE story per iteration
- Commit frequently
- Keep CI green
- Read the Codebase Patterns section in progress.txt before starting
- Agent code always uses `ralphton` alias — never hardcode index names
- Always run Arize experiment after completing a story via scripts/run_experiment.py
- Improvements go into `agent/src/agent/` (retrieval logic) or `index/src/index_pipeline/` (indexing)
- The LangGraph agent at port 2024 is the system under test
