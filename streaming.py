from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from graph import build_graph

checkpointer = InMemorySaver()
graph = build_graph(checkpointer=checkpointer)

config = {
    "configurable": {"thread_id": str(uuid4())},
    "recursion_limit": 30
}

answers = {
    "research_1": "",
    "research_2": "",
    "research_3": ""
}

for event in graph.stream(
    {"question": "What is RAG?"},
    config,
    stream_mode=["updates", "messages"],
    version="v2"
):
    if event["type"] == "updates":
        for node_name in event["data"]:
            print(f"\nCompleted: {node_name}")

    elif event["type"] == "messages":
        message, metadata = event["data"]
        node_name = metadata.get("langgraph_node")

        if node_name in answers and isinstance(message.content, str):
            answers[node_name] += message.content
        
for node_name, answer in answers.items():
    print(f"\n--- {node_name} ---")
    print(answer)

final_state = graph.get_state(config).values

print("\nFinal status:", final_state["status"])
print("Checkpoint saved:", graph.get_state(config).next == ())