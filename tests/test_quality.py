from nodes import quality_check
from graph import route_quality

state = {
    "findings": [
        {"index": 0, "sub_question": "Q1", "answer": "Short"},
        {"index": 1, "sub_question": "Q2", "answer": ""},
        {"index": 2, "sub_question": "Q3", "answer": "I don't know"}
    ]
}

result = quality_check(state)

print(result)
print("Route:", route_quality(result))
