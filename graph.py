from langgraph.graph import StateGraph, START, END
from state import ResearchState
from nodes import (
    analyze_question,
    make_research_node,
    merge_findings,
    quality_check,
    prepare_retry,
    handle_failure,
    write_report,
    format_output
)

MAX_RETRIES = 1


def route_quality(state: ResearchState):
    if state["quality_ok"]:
        return "pass"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "retry"
    return "fail"


def build_graph(checkpointer=None):
    builder = StateGraph(ResearchState)

    builder.add_node("analyze_question", analyze_question)
    builder.add_node("research_1", make_research_node(0))
    builder.add_node("research_2", make_research_node(1))
    builder.add_node("research_3", make_research_node(2))
    builder.add_node("merge_findings", merge_findings)
    builder.add_node("quality_check", quality_check)
    builder.add_node("prepare_retry", prepare_retry)
    builder.add_node("handle_failure", handle_failure)
    builder.add_node("write_report", write_report)
    builder.add_node("format_output", format_output)

    builder.add_edge(START, "analyze_question")
    builder.add_edge("analyze_question", "research_1")
    builder.add_edge("analyze_question", "research_2")
    builder.add_edge("analyze_question", "research_3")

    builder.add_edge(
        ["research_1", "research_2", "research_3"],
        "merge_findings"
    )
    builder.add_edge("merge_findings", "quality_check")
    builder.add_conditional_edges(
        "quality_check",
        route_quality,
        {"pass": "write_report", "retry": "prepare_retry", "fail": "handle_failure"}
    )

    builder.add_edge("prepare_retry", "research_1")
    builder.add_edge("prepare_retry", "research_2")
    builder.add_edge("prepare_retry", "research_3")

    builder.add_edge("write_report", "format_output")
    builder.add_edge("format_output", END)
    builder.add_edge("handle_failure", END)

    return builder.compile(checkpointer=checkpointer)
