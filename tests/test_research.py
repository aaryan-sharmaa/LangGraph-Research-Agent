from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from graph import build_graph
from state import update_findings


class FakeLLM:
    def __init__(self, mode):
        self.mode = mode
        self.calls = Counter()

    def bind(self, **kwargs):
        return self

    def invoke(self, prompt):
        if "Break this research question" in prompt:
            return SimpleNamespace(content='{"sub_questions": ["Q1", "Q2", "Q3"]}')

        question = prompt.split("Research sub-question: ")[1].splitlines()[0]
        self.calls[question] += 1

        if self.mode == "always_fail" or (
            self.mode == "retry_once" and question == "Q2" and self.calls[question] == 1
        ):
            answer = "Too short"
        else:
            answer = f"Answer for {question}. " * 12

        return SimpleNamespace(content=answer)


def test_graph(mode, expected_status, expected_retries, expected_calls):
    fake = FakeLLM(mode)
    with patch("nodes.llm", fake):
        result = build_graph().invoke({"question": "What is RAG?"}, {"recursion_limit": 30})

    assert result["status"] == expected_status
    assert result.get("retry_count", 0) == expected_retries
    assert dict(fake.calls) == expected_calls
    assert len(result["findings"]) == 3
    assert [f["index"] for f in result["findings"]] == [0, 1, 2]
    print(f"{mode}: OK ({expected_status}, {expected_retries} retries)")


def test_reducer():
    first = [{"index": 0, "sub_question": "Q1", "answer": "old"}]
    updated = [{"index": 0, "sub_question": "Q1", "answer": "new"}]
    assert update_findings(first, updated)[0]["answer"] == "new"
    assert update_findings(first, []) == first
    print("reducer: OK")


if __name__ == "__main__":
    test_reducer()
    test_graph("all_pass", "success", 0, {"Q1": 1, "Q2": 1, "Q3": 1})
    test_graph("retry_once", "success", 1, {"Q1": 1, "Q2": 2, "Q3": 1})
    test_graph("always_fail", "failed", 1, {"Q1": 2, "Q2": 2, "Q3": 2})
    print("All V0.4 tests passed. No API calls used.")
