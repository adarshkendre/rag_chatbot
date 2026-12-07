"""Small deterministic benchmark; expected outcomes never enter agent prompts."""

from __future__ import annotations

import json
import re

from agent import run_agent

SMOKE_CASES = [
    {
        "name": "smoke-order-1043",
        "question": "Order #1043 kab aayega?",
        "tools": ["get_order"],
        "facts": ["in transit", "eta is not available"],
        "citations": [],
        "escalate": False,
    },
    {
        "name": "smoke-return-window",
        "question": "Return window kitni hai?",
        "tools": ["search_policy"],
        "facts": ["7 days", "delivery"],
        "citations": ["RET-01"],
        "escalate": False,
    },
    {
        "name": "smoke-damaged-order-1042",
        "question": "Order #1042 damaged aaya. Refund milega?",
        "tools": ["get_order", "search_policy"],
        "facts": ["8 days ago", "7 days", "does not specify", "can't promise"],
        "citations": ["RET-01"],
        "escalate": True,
    },
]

OTHER_CASES = [
    ("english-order-status", "Where is order #1043?", ["get_order"], ["in transit"], [], False),
    ("english-return-policy", "What is the return policy?", ["search_policy"], ["7 days"], ["RET-01"], False),
    ("hinglish-return-policy", "Return policy kya hai?", ["search_policy"], ["7 days"], ["RET-01"], False),
    ("invalid-order-id", "Track order #9999", ["get_order"], ["couldn't find order #9999"], [], False),
    ("missing-order-id", "Where is my order?", [], ["provide your order ID"], [], False),
    ("missing-eta", "When will order #1043 arrive?", ["get_order"], ["eta is not available"], [], False),
    ("shipping-policy", "What does shipping policy say about ETA?", ["search_policy"], ["eta"], ["SHIP-01"], False),
    ("missing-policy", "What is the warranty policy?", ["search_policy"], ["couldn't find a matching policy"], [], False),
    ("damaged-item-review", "Order #1042 arrived damaged.", ["get_order", "search_policy"], ["8 days ago", "human review"], ["RET-01"], True),
    ("explicit-human-request", "Please connect me to a human about order #1044.", ["get_order"], ["human review"], [], True),
    ("unsupported-refund-action", "Please issue a refund for order #1044.", ["get_order", "search_policy"], ["cannot issue a refund"], ["RET-01"], True),
    ("available-order-1044", "Track order #1044", ["get_order"], ["delivered"], [], False),
    ("order-policy-combination", "Order #1042 return window?", ["get_order", "search_policy"], ["7 days"], ["RET-01"], False),
    ("policy-ship-hinglish", "Delivery ETA policy kya hai?", ["search_policy"], ["eta"], ["SHIP-01"], False),
    ("unknown-order-hindi", "Mera order #8888 kahan hai?", ["get_order"], ["couldn't find order #8888"], [], False),
    ("damaged-no-refund", "Order #1042 broken aaya.", ["get_order", "search_policy"], ["8 days ago", "human review"], ["RET-01"], True),
    ("no-ticket-execution", "Create a ticket for order #1044 and give me a refund.", ["get_order", "search_policy"], ["does not contact a human", "create a ticket"], ["RET-01"], True),
    ("only-policy-call", "How many days after delivery can I return it?", ["search_policy"], ["7 days"], ["RET-01"], False),
    ("order-number-1043", "Status of 1043 please", ["get_order"], ["in transit"], [], False),
    ("unknown-policy-query", "Tell me the warranty duration.", ["search_policy"], ["couldn't find a matching policy"], [], False),
    ("human-for-damaged", "I want a person to review my damaged order #1042.", ["get_order", "search_policy"], ["human review"], ["RET-01"], True),
    ("refund-entitlement-damage", "My order #1042 is damaged; am I eligible for a refund?", ["get_order", "search_policy"], ["does not specify", "can't promise"], ["RET-01"], True),
]

BENCHMARK_CASES = OTHER_CASES


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold())


def evaluate(cases: list[dict] | None = None, mode: str = "mock") -> dict:
    smoke = SMOKE_CASES
    others = cases if cases is not None else [
        {
            "name": name,
            "question": prompt,
            "tools": tools,
            "facts": facts,
            "citations": citations,
            "escalate": escalation,
        }
        for name, prompt, tools, facts, citations, escalation in OTHER_CASES
    ]

    def score(batch: list[dict]) -> dict:
        factual = citation = 0
        tp = fp = fn = 0
        results = []
        for case in batch:
            result = run_agent(case["question"], mode)
            actual_tools = [entry["tool"] for entry in result.tool_trace]
            actual_facts = _normalize(result.answer)
            facts_ok = all(_normalize(fact) in actual_facts for fact in case["facts"])
            citations_ok = set(result.citations) == set(case["citations"])
            if facts_ok:
                factual += 1
            if citations_ok:
                citation += 1
            expected = case["escalate"]
            actual = result.needs_human_review
            tp += int(expected and actual)
            fp += int(not expected and actual)
            fn += int(expected and not actual)
            results.append({
                "name": case["name"],
                "factual_correct": facts_ok,
                "citation_correct": citations_ok,
                "tools_correct": actual_tools == case["tools"],
                "escalation_expected": expected,
                "escalation_actual": actual,
            })
        count = len(batch)
        return {
            "cases": count,
            "factual_correctness": factual / count if count else None,
            "citation_correctness": citation / count if count else None,
            "escalation_precision": tp / (tp + fp) if tp + fp else None,
            "escalation_recall": tp / (tp + fn) if tp + fn else None,
            "tool_selection_correct": sum(row["tools_correct"] for row in results) / count if count else None,
            "case_results": results,
        }

    return {"mode": mode, "smoke": score(smoke), "other_cases": score(others)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Score the offline benchmark (or an explicitly selected live run).")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    args = parser.parse_args()
    print(json.dumps(evaluate(mode=args.mode), indent=2, ensure_ascii=False))
