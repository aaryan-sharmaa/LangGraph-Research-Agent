# LangGraph Research Agent — V0.1 Sequential Workflow

## Objective
Learn the core LangGraph execution lifecycle: **State → Nodes → Edges → Compile → Invoke**. The first milestone accepts a research question and produces a Markdown *demonstration report* without an API key.

> **Important:** This no-API version uses hard-coded, clearly labeled placeholder findings. It does **not** perform research or generate factual answers. Later, the `analyze_question`, `generate_findings`, and `write_report` functions can be replaced with LLM-powered implementations while preserving the graph structure.

## Workflow

```mermaid
flowchart TD
    START([START]) --> A[analyze_question]
    A --> B[generate_findings]
    B --> C[write_report]
    C --> D[format_output]
    D --> END([END])
```

## State

| Key | Type | Writer | Responsibility |
|---|---|---|---|
| `question` | `str` | Caller | Original question |
| `sub_questions` | `list[str]` | `analyze_question` | Three placeholder research prompts |
| `findings` | `str` | `generate_findings` | Clearly labeled mock findings |
| `report` | `str` | `write_report` | Markdown report sections |
| `final_report` | `str` | `format_output` | Header, disclaimer, timestamp |

## Files

- `state.py` — shared TypedDict state.
- `nodes.py` — four functions, each returning *only its own updated state field*.
- `graph.py` — node registration, sequential edges, and compilation.
- `run.py` — invoke the compiled graph and print its Mermaid diagram.

## Setup and run

In your existing shared `LangGraph/.venv`, ensure `langgraph` is installed. From this folder, run:

```bash
python run.py
```

No API key is required. To inspect individual node outputs:

```python
from graph import build_graph

graph = build_graph()
for update in graph.stream({"question": "What is RAG?"}, stream_mode="updates"):
    print(update)
```

## What to verify

1. Every node returns a partial state update (not a whole new state object).
2. `question` remains unchanged.
3. Nodes execute in the intended order.
4. `final_report` contains Markdown sections and a clear placeholder-data disclaimer.
5. `graph.get_graph().draw_mermaid()` shows a linear graph.

## Next milestones

- **LG#7 — Parallel:** work on sub-questions concurrently and learn reducers.
- **LG#8 — Conditional:** route according to input quality.
- **LG#9 — Iterative:** loop back with a bounded retry counter.
- **Later — Tools/RAG:** retrieve real evidence; only then add grounded findings and citations.
