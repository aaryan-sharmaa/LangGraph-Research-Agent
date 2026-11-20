import json
from datetime import datetime, timezone

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from state import ResearchState

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=300,
    reasoning_effort="low",
    reasoning_format="hidden"
)

MIN_ANSWER_LENGTH = 100
REFUSAL_PHRASES = (
    "i don't know", "i cannot", "i can't", "i'm unable", "sorry", "as an ai"
)


def analyze_question(state: ResearchState) -> dict:
    question = state["question"].strip()

    prompt = f"""
    Break this research question into exactly 3 distinct, useful sub-questions.
    Question: {question}

    Return only a JSON object in this format:
    {{"sub_questions": ["question 1", "question 2", "question 3"]}}
    Keep each sub-question short.
    """

    response = llm.bind(response_format={"type": "json_object"}).invoke(prompt)
    questions = json.loads(response.content)["sub_questions"]

    if len(questions) != 3:
        raise ValueError("Expected exactly 3 sub-questions.")

    return {"sub_questions": questions}


def make_research_node(index: int):
    def research(state: ResearchState) -> dict:
        retry = state.get("retry_count", 0)
        if retry > 0 and index not in state.get("failed_indices", []):
            return {}

        sub_question = state["sub_questions"][index]
        feedback = ""
        if retry > 0:
            feedback = "Your previous answer was too short or unhelpful. Answer directly and specifically."

        prompt = f"""
        You are an AI and machine learning research assistant.

        Original question: {state['question']}
        Research sub-question: {sub_question}

        Answer in 50-70 words. {feedback}
        Interpret the sub-question in the context of the original question.
        If an acronym is ambiguous, state the intended meaning.
        Do not invent facts, sources, or citations.
        """

        response = llm.invoke(prompt)
        finding = {
            "index": index,
            "sub_question": sub_question,
            "answer": response.content.strip()
        }
        return {"findings": [finding]}

    return research


def merge_findings(state: ResearchState) -> dict:
    findings = sorted(state["findings"], key=lambda finding: finding["index"])
    if not findings:
        raise ValueError("No research findings available.")

    findings_text = "\n\n".join(
        f"### {finding['sub_question']}\n{finding['answer']}"
        for finding in findings
    )
    return {"findings_text": findings_text}


def quality_check(state: ResearchState) -> dict:
    issues = []
    failed = []
    findings = {item["index"]: item for item in state["findings"]}

    for index in range(3):
        finding = findings.get(index)
        if finding is None:
            issues.append(f"Question {index + 1}: missing finding")
            failed.append(index)
            continue

        answer = finding["answer"].strip()
        problem = None
        if not answer:
            problem = "empty answer"
        elif answer.lower().startswith(REFUSAL_PHRASES):
            problem = "possible refusal"
        elif len(answer) < MIN_ANSWER_LENGTH:
            problem = "answer too short"

        if problem:
            issues.append(f"Question {index + 1}: {problem}")
            failed.append(index)

    return {
        "quality_ok": not issues,
        "quality_issues": issues,
        "failed_indices": failed
    }


def prepare_retry(state: ResearchState) -> dict:
    return {"retry_count": state.get("retry_count", 0) + 1}


def handle_failure(state: ResearchState) -> dict:
    issues = "\n".join(f"- {issue}" for issue in state["quality_issues"])
    return {
        "status": "failed",
        "final_report": (
            "# Research Agent — V0.4\n\n"
            "**Status:** Failed quality check\n\n"
            f"**Question:** {state['question']}\n\n"
            f"**Retries:** {state.get('retry_count', 0)}\n\n"
            f"## Issues\n{issues}\n\n"
            "Report generation stopped."
        )
    }


def write_report(state: ResearchState) -> dict:
    return {"report": (
        "## Summary\n"
        "Research findings generated using Groq LLM.\n\n"
        "## Key Findings\n"
        f"{state['findings_text']}\n\n"
        "## Limitations\n"
        "Findings are based on model knowledge and have not been "
        "verified against external sources."
    )}


def format_output(state: ResearchState) -> dict:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return {
        "status": "success",
        "final_report": (
            "# Research Agent — V0.4\n\n"
            f"**Question:** {state['question']}\n\n"
            f"**Retries:** {state.get('retry_count', 0)}\n\n"
            f"{state['report']}\n\n"
            "**Disclaimer:** AI-generated findings are unverified.\n\n"
            f"*Generated: {timestamp}*"
        )
    }
