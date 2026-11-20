from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from graph import build_graph, MAX_RETRIES


def show_history(graph, config):
    history = list(graph.get_state_history(config))
    for snapshot in history:
        print(
            "Step:", snapshot.metadata.get("step"),
            "| Source:", snapshot.metadata.get("source"),
            "| Next:", snapshot.next,
            "| Retries:", snapshot.values.get("retry_count", 0)
        )
    return history


def find_checkpoint(history, next_node):
    return next(s for s in history if s.next == (next_node,))


def short_finding(finding):
    return {**finding, "answer": "Too short"}


def main():
    graph = build_graph(checkpointer=InMemorySaver())
    thread_id = str(uuid4())
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}

    result = graph.invoke({"question": "What is RAG?"}, config)
    print("Thread:", thread_id, "| Initial status:", result["status"])

    history = show_history(graph, config)
    final_snapshot = graph.get_state(config)
    print("\nLatest next:", final_snapshot.next)
    print("Final checkpoint ID:", final_snapshot.config["configurable"]["checkpoint_id"])

    # Replay the formatter: research nodes won't run again.
    before_format = find_checkpoint(history, "format_output")
    replay = graph.invoke(None, before_format.config)
    print("\nReplay status:", replay["status"], "(0 Groq calls)")

    # Fork before quality_check, setting all answers short and exhausting retries.
    before_quality = find_checkpoint(history, "quality_check")
    short_answers = [short_finding(item) for item in before_quality.values["findings"]]
    fork_config = graph.update_state(
        before_quality.config,
        {"findings": short_answers, "retry_count": MAX_RETRIES},
        as_node="merge_findings"
    )
    fork = graph.invoke(None, fork_config)
    print("Fork status:", fork["status"], "(0 Groq calls)")
    print("Original checkpoint still has",
          len(before_quality.values["findings"]), "findings")


if __name__ == "__main__":
    main()
