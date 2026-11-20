# LangGraph Research Agent

A research agent built with **LangGraph** and **Groq**, designed to break down questions, execute parallel research tasks, evaluate generated findings, and produce structured Markdown reports.

The project implements stateful workflows, conditional routing, bounded retries, checkpointing, time travel, and LLM streaming.

## Features

- **Question Decomposition** — Breaks research questions into three focused sub-questions using an LLM.
- **Parallel Research** — Executes independent research branches concurrently.
- **Quality Checks** — Validates findings for completeness, minimum length, and refusal patterns.
- **Selective Retries** — Retries only failed research branches with a configurable retry limit.
- **State Management** — Uses shared graph state and a custom reducer to update findings without duplicates.
- **Checkpointing** — Saves execution states using `InMemorySaver` and unique thread IDs.
- **Time Travel** — Supports checkpoint inspection, replay, and state forking.
- **Streaming** — Supports `updates`, `values`, and `messages` modes, including LLM token streaming.
- **Report Generation** — Produces structured Markdown reports from generated findings.

## Architecture

```mermaid
flowchart TD
    START([START]) --> A[Analyze Question]

    A --> R1[Research 1]
    A --> R2[Research 2]
    A --> R3[Research 3]

    R1 --> M[Merge Findings]
    R2 --> M
    R3 --> M

    M --> Q{Quality Check}

    Q -->|Pass| W[Write Report]
    W --> F[Format Output]
    F --> END([END])

    Q -->|Fail - Retries Available| P[Prepare Retry]
    P --> R1
    P --> R2
    P --> R3

    Q -->|Retries Exhausted| H[Handle Failure]
    H --> END
```

The research branches execute in parallel. During retries, branches with valid findings skip additional LLM calls, while failed branches generate new responses.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Application logic |
| LangGraph | Workflow orchestration and state management |
| LangChain | LLM integration |
| Groq API | LLM inference |
| GPT-OSS 20B | Question analysis and research generation |
| Python dotenv | Environment variable management |

## Project Structure

```text
research_agent/
├── graph.py
├── nodes.py
├── state.py
├── main.py
├── streaming.py
├── time_travel.py
├── tests/
│   ├── test_research.py
│   ├── test_quality.py
│   └── test_checkpoints.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/aaryan-sharmaa/LangGraph-Research-Agent.git
cd LangGraph-Research-Agent
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

### 5. Run the agent

```bash
python main.py
```

### 6. Run streaming

```bash
python streaming.py
```

### 7. Explore time travel

```bash
python time_travel.py
```

## How It Works

1. **Analyze:** Generate three focused sub-questions from the original research question.
2. **Research:** Process sub-questions concurrently using Groq-powered research nodes.
3. **Merge:** Combine findings into a shared state using a custom reducer.
4. **Validate:** Check generated responses for basic quality requirements.
5. **Retry:** Re-run failed branches when necessary, up to the configured limit.
6. **Report:** Generate a structured Markdown report or return a failure summary.
7. **Track:** Use checkpoints and streaming to inspect execution progress and saved states.

**Note:** Research findings currently rely on LLM-generated knowledge rather than external retrieval or independently verified sources.