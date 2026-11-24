from langgraph.checkpoint.sqlite import SqliteSaver
from graph import build_graph

config = {
    "configurable": {
        "thread_id": "cba12010-a382-4b43-a5c7-2828efdc1172"
    }
}

with SqliteSaver.from_conn_string("research.db") as checkpointer:
    graph = build_graph(checkpointer=checkpointer)

    state = graph.get_state(config)
    history = list(graph.get_state_history(config))

    print("Question:", state.values["question"])
    print("Status:", state.values["status"])
    print("Checkpoints:", len(history))
    print("Pending nodes:", state.next)

    print("\nSaved Report:\n")
    print(state.values["final_report"])