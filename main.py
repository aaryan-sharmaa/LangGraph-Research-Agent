from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from graph import build_graph


with SqliteSaver.from_conn_string("research.db") as checkpointer:

    graph = build_graph(checkpointer=checkpointer)

    thread_id = str(uuid4())

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 30
    }

    print("Research Agent — Streaming Updates\n")

    for chunk in graph.stream(
        {"question": "What is RAG?"},
        config,
        stream_mode="updates"
    ):
        for node_name, update in chunk.items():
            print(f"\nNode completed: {node_name}")
            print("Updated fields:", list(update.keys()) if update else [])

    result = graph.get_state(config).values
    history = list(graph.get_state_history(config))

    print("Thread ID:", thread_id)
    print("Status:", result["status"])
    print("Retries:", result.get("retry_count", 0))
    print("Checkpoints:", len(history))
    print(result["final_report"])