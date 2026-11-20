from typing import Annotated, TypedDict, Literal


class Finding(TypedDict):
    index: int
    sub_question: str
    answer: str


def update_findings(old: list[Finding], new: list[Finding]) -> list[Finding]:
    results = {item["index"]: item for item in (old or [])}
    for item in new:
        results[item["index"]] = item
    return [results[i] for i in sorted(results)]


class ResearchState(TypedDict):
    question: str
    sub_questions: list[str]
    findings: Annotated[list[Finding], update_findings]
    findings_text: str
    report: str
    final_report: str
    quality_ok: bool
    quality_issues: list[str]
    failed_indices: list[int]
    retry_count: int
    status: Literal["success", "failed"]
