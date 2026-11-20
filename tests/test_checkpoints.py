from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from graph import build_graph, MAX_RETRIES


class FakeLLM:
    def __init__(self, fail_first=False):
        self.fail_first = fail_first
        self.calls = Counter()

    def bind(self, **kwargs):
        return self

    def invoke(self, prompt):
        if "Break this research question" in prompt:
            return SimpleNamespace(content='{"sub_questions": ["Q1", "Q2", "Q3"]}')

        question = prompt.split("Research sub-question: ")[1].splitlines()[0]
        self.calls[question] += 1
        if self.fail_first and question == "Q2" and self.calls[question] == 1:
            answer = "Short"
        else:
            answer = (f"Useful answer for {question}. " * 12).strip()
        return SimpleNamespace(content=answer)


def setup():
    fake = FakeLLM(fail_first=True)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": str(uuid4())}, "recursion_limit": 30}
    return graph, fake, config


def checkpoint(history, name):
    return next(s for s in history if s.next == (name,))


def test_checkpoint_and_replay():
    graph, fake, config = setup()
    with patch("nodes.llm", fake):
        try:
            graph.invoke({"question": "What is RAG?"})
        except (ValueError, KeyError):
            pass
        else:
            raise AssertionError("Expected missing thread_id to fail")

        result = graph.invoke({"question": "What is RAG?"}, config)
        assert result["status"] == "success" and result["retry_count"] == 1
        assert fake.calls == Counter({"Q1": 1, "Q2": 2, "Q3": 1})

        latest = graph.get_state(config)
        assert latest.next == () and latest.values == result
        history = list(graph.get_state_history(config))
        assert len(history) >= 7
        steps = [s.metadata["step"] for s in history]
        assert steps == sorted(steps, reverse=True)

        calls_before = fake.calls.copy()
        formatted = graph.invoke(None, checkpoint(history, "format_output").config)
        assert formatted["status"] == "success"
        assert fake.calls == calls_before
        graph.invoke(None, latest.config)
        assert fake.calls == calls_before
    print("checkpoints + replay: OK (no extra LLM calls)")


def test_fork():
    graph, fake, config = setup()
    with patch("nodes.llm", fake):
        graph.invoke({"question": "What is RAG?"}, config)
        history = list(graph.get_state_history(config))
        # Select the FIRST quality check, before the original retry.
        before_quality = next(
            s for s in reversed(history)
            if s.next == ("quality_check",) and s.values.get("retry_count", 0) == 0
        )
        original = [dict(f) for f in before_quality.values["findings"]]

        # Upsert a corrected answer for index 1 to bypass the original retry.
        corrected = {**original[1], "answer": "Corrected answer. " * 12}
        new_config = graph.update_state(
            before_quality.config, {"findings": [corrected]}, as_node="merge_findings"
        )
        calls_before = fake.calls.copy()
        result = graph.invoke(None, new_config)
        assert result["status"] == "success" and result.get("retry_count", 0) == 0
        assert fake.calls == calls_before
        assert before_quality.values["findings"] == original

        # Fork instead into the failure route without making research calls.
        short = [{**finding, "answer": "Short"} for finding in original]
        fail_config = graph.update_state(
            before_quality.config,
            {"findings": short, "retry_count": MAX_RETRIES},
            as_node="merge_findings"
        )
        failure = graph.invoke(None, fail_config)
        assert failure["status"] == "failed"
        assert fake.calls == calls_before
    print("corrected fork + failed fork: OK (no extra LLM calls)")


def test_isolated_threads():
    graph, fake, config1 = setup()
    config2 = {"configurable": {"thread_id": str(uuid4())}, "recursion_limit": 30}
    with patch("nodes.llm", fake):
        a = graph.invoke({"question": "Question A"}, config1)
        b = graph.invoke({"question": "Question B"}, config2)
    assert graph.get_state(config1).values["question"] == "Question A"
    assert graph.get_state(config2).values["question"] == "Question B"
    assert a["question"] != b["question"]
    print("thread isolation: OK")


if __name__ == "__main__":
    test_checkpoint_and_replay()
    test_fork()
    test_isolated_threads()
    print("All V0.5 tests passed. No API calls used.")
