"""Held-out end-to-end evaluation for the CartCare return workflow."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from agent import run_agent
from database import (
    connect,
    create_customer,
    get_escalation_context,
    get_return_request,
    initialize_database,
)
from fixtures import POLICIES
from heldout_cases import HELDOUT_CASES, POLICY_RETRIEVAL_CASES
from return_workflow import confirm_return, process_return_message
from tools import search_policy_candidates


def _create_evaluation_customer(db_path: Path, index: int) -> int:
    return create_customer(
        f"heldout-{index:03}",
        b"evaluation-salt",
        b"evaluation-password-hash",
        db_path,
    )


def _metric_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"samples": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    ordered = sorted(values)
    return {
        "samples": len(ordered),
        "mean_ms": round(sum(ordered) / len(ordered), 3),
        "p50_ms": round(median(ordered), 3),
        "p95_ms": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _confirm_twice(
    customer_id: int,
    pending: dict[str, Any],
    db_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    first = confirm_return(customer_id, pending, True, db_path)
    retry = confirm_return(customer_id, pending, True, db_path)
    return first, retry


def _evaluate_case(
    case: dict[str, str],
    customer_id: int,
    db_path: Path,
    mode: str,
) -> dict[str, Any]:
    scenario = case["scenario"]
    question = case["prompt"]
    started = perf_counter()
    result = process_return_message(
        customer_id,
        question,
        mode=mode,
        db_path=db_path,
    )
    first_state = result.state
    expected_escalation = scenario == "expired"
    initial_clarification_ok = True
    action: dict[str, Any] | None = None
    retry: dict[str, Any] | None = None
    context: dict[str, Any] | None = None
    success = False

    if scenario == "authorization":
        success = result.state == "not_found"
    elif scenario == "expired":
        success = result.state == "escalated" and result.action is not None
        exact_clause = (
            f"{result.policy_clause['text']} [{result.policy_clause['id']}]"
            if result.policy_clause else ""
        )
        success = success and bool(exact_clause and exact_clause in result.answer)
        if result.action:
            context = get_escalation_context(customer_id, result.action["id"], db_path)
            success = success and bool(
                context
                and context.get("policy_clause")
                and context.get("escalation_reason")
                and context.get("action_taken")
                and not result.action.get("return_created")
            )
    else:
        if scenario == "ambiguous":
            initial_clarification_ok = (
                result.state == "need_item" and len(result.clarification_items) > 1
            )
            result = process_return_message(
                customer_id,
                "Everyday T-shirt",
                mode=mode,
                conversation_context=question,
                db_path=db_path,
            )
        elif scenario == "missing_order":
            initial_clarification_ok = result.state == "need_order"
            result = process_return_message(
                customer_id,
                "Order #1842",
                mode=mode,
                conversation_context=question,
                db_path=db_path,
            )
        elif scenario == "missing_reason":
            initial_clarification_ok = result.state == "need_reason"
            result = process_return_message(
                customer_id,
                "The size is wrong; I want a return.",
                mode=mode,
                conversation_context=question,
                db_path=db_path,
            )

        if result.state == "awaiting_confirmation" and result.pending_return:
            exact_clause = (
                f"{result.policy_clause['text']} [{result.policy_clause['id']}]"
                if result.policy_clause else ""
            )
            action, retry = _confirm_twice(
                customer_id,
                result.pending_return,
                db_path,
            )
            stored = get_return_request(customer_id, action["id"], db_path)
            success = bool(
                initial_clarification_ok
                and exact_clause
                and exact_clause in result.answer
                and result.policy_clause["id"] == "RET-01"
                and action["created"]
                and not retry["created"]
                and action["id"] == retry["id"]
                and stored is not None
            )

    latency_ms = (perf_counter() - started) * 1000
    return {
        "name": case["name"],
        "scenario": scenario,
        "expected_escalation": expected_escalation,
        "escalation_actual": result.state == "escalated",
        "first_state": first_state,
        "final_state": result.state,
        "policy_id": result.policy_clause["id"] if result.policy_clause else None,
        "exact_policy_clause_in_answer": bool(
            result.policy_clause
            and f"{result.policy_clause['text']} [{result.policy_clause['id']}]"
            in result.answer
        ),
        "initial_clarification_correct": initial_clarification_ok,
        "return_id": action["id"] if action else None,
        "retry_same_id": bool(action and retry and action["id"] == retry["id"]),
        "escalation_context_complete": bool(context),
        "success": success,
        "latency_ms": latency_ms,
    }


def _evaluate_authorization_cases(db_path: Path, mode: str) -> list[dict[str, Any]]:
    results = []
    for index, case in enumerate(
        (case for case in HELDOUT_CASES if case["scenario"] == "authorization"),
        start=1,
    ):
        owner_id = _create_evaluation_customer(db_path, 200 + index * 2)
        other_id = _create_evaluation_customer(db_path, 201 + index * 2)
        item_id = f"private-{index}"
        with closing(connect(db_path)) as connection, connection:
            connection.execute(
                "INSERT INTO orders (customer_id, order_id, status, delivery_date) "
                "VALUES (?, ?, ?, ?)",
                (owner_id, "7777", "delivered", (date.today() - timedelta(days=1)).isoformat()),
            )
            connection.execute(
                "INSERT INTO order_items (id, customer_id, order_id, name, variant) "
                "VALUES (?, ?, ?, ?, ?)",
                (item_id, owner_id, "7777", "Private Shirt", "Size M"),
            )
        started = perf_counter()
        result = process_return_message(
            other_id,
            case["prompt"],
            mode=mode,
            db_path=db_path,
        )
        results.append(
            {
                "name": case["name"],
                "scenario": "authorization",
                "expected_escalation": False,
                "escalation_actual": result.state == "escalated",
                "first_state": result.state,
                "final_state": result.state,
                "policy_id": None,
                "exact_policy_clause_in_answer": False,
                "initial_clarification_correct": True,
                "return_id": None,
                "retry_same_id": False,
                "escalation_context_complete": False,
                "success": result.state == "not_found",
                "latency_ms": (perf_counter() - started) * 1000,
            }
        )
    return results


def _retrieval_metrics() -> dict[str, Any]:
    methods = {}
    for method in ("keyword", "bm25"):
        hits = 0
        reciprocal_ranks = []
        results = []
        for query, expected_id in POLICY_RETRIEVAL_CASES:
            ranked = search_policy_candidates(query, limit=3, method=method)
            rank = next(
                (position for position, clause in enumerate(ranked, start=1)
                 if clause["id"] == expected_id),
                None,
            )
            hits += int(rank is not None)
            reciprocal_ranks.append(1 / rank if rank else 0)
            results.append(
                {
                    "query": query,
                    "expected_id": expected_id,
                    "rank": rank,
                }
            )
        count = len(POLICY_RETRIEVAL_CASES)
        methods[method] = {
            "queries": count,
            "top1_accuracy": (
                sum(rank == 1 for rank in (row["rank"] for row in results)) / count
                if count else None
            ),
            "recall_at_3": hits / count if count else None,
            "mean_reciprocal_rank": (
                sum(reciprocal_ranks) / count if count else None
            ),
            "query_results": results,
        }
    return {
        "policy_count": len(POLICIES),
        "methods": methods,
        "hybrid_added": False,
        "interpretation": (
            "The policy corpus is too small to justify embeddings unless held-out "
            "retrieval misses demonstrate a real gap."
        ),
    }


def _live_latency_samples(sample_count: int) -> dict[str, Any]:
    categories = {
        "policy_only": "What is the standard return window?",
        "tool_using": "Where is order #1043?",
    }
    results = {}
    for category, question in categories.items():
        latencies = []
        errors = 0
        for _ in range(sample_count):
            started = perf_counter()
            result = run_agent(question, mode="live")
            latencies.append((perf_counter() - started) * 1000)
            errors += int(
                result.answer.startswith(
                    (
                        "Live provider request failed",
                        "Groq rejected",
                        "Groq returned HTTP",
                        "Live mode is unavailable",
                    )
                )
            )
        results[category] = {
            **_metric_summary(latencies),
            "api_errors": errors,
            "api_error_rate": errors / sample_count if sample_count else None,
        }
    return results


def evaluate(
    mode: str = "mock",
    limit: int | None = None,
    live_latency_samples: int = 5,
) -> dict[str, Any]:
    if mode not in ("mock", "live"):
        raise ValueError("mode must be 'mock' or 'live'")
    cases = list(HELDOUT_CASES[:limit])
    results = []
    with tempfile.TemporaryDirectory(prefix="cartcare-eval-") as directory:
        db_path = Path(directory) / "evaluation.sqlite3"
        initialize_database(db_path)
        for index, case in enumerate(cases, start=1):
            if case["scenario"] == "authorization":
                continue
            customer_id = _create_evaluation_customer(db_path, index)
            results.append(_evaluate_case(case, customer_id, db_path, mode))
        if len(cases) == len(HELDOUT_CASES):
            results.extend(_evaluate_authorization_cases(db_path, mode))

    tp = sum(row["expected_escalation"] and row["escalation_actual"] for row in results)
    fp = sum(not row["expected_escalation"] and row["escalation_actual"] for row in results)
    fn = sum(row["expected_escalation"] and not row["escalation_actual"] for row in results)
    latencies = [row["latency_ms"] for row in results]
    policy_checks = sum(row["policy_id"] is not None for row in results)
    report = {
        "mode": mode,
        "heldout_cases": len(results),
        "end_to_end_task_success": (
            sum(row["success"] for row in results) / len(results) if results else None
        ),
        "escalation": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        },
        "action_safeguards": {
            "confirmed_return_cases": sum(row["return_id"] is not None for row in results),
            "idempotent_retry_cases": sum(row["retry_same_id"] for row in results),
            "complete_escalation_context_cases": sum(
                row["escalation_context_complete"] for row in results
            ),
            "authorization_denials": sum(
                row["scenario"] == "authorization" and row["success"] for row in results
            ),
        },
        "answer_grounding": {
            "cases_with_policy": policy_checks,
            "exact_clause_and_citation": sum(
                row["exact_policy_clause_in_answer"] for row in results
            ),
            "exact_clause_accuracy": (
                sum(row["exact_policy_clause_in_answer"] for row in results) / policy_checks
                if policy_checks else None
            ),
        },
        "latency": _metric_summary(latencies),
        "retrieval": _retrieval_metrics(),
        "case_results": results,
    }
    if mode == "live":
        workflow_errors = sum(row["final_state"] == "error" for row in results)
        report["live_provider"] = {
            "workflow_api_errors": workflow_errors,
            "workflow_api_error_rate": (
                workflow_errors / len(results) if results else None
            ),
            "latency_by_request_type": _live_latency_samples(live_latency_samples),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--limit", type=int, help="Run the first N held-out cases.")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print aggregate metrics and failures instead of every case.",
    )
    parser.add_argument(
        "--live-latency-samples",
        type=int,
        default=5,
        help="Live repetitions per policy-only/tool-using category (default: 5).",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required acknowledgement before sending live Groq requests.",
    )
    args = parser.parse_args()
    if args.mode == "live" and not args.confirm_live:
        parser.error("Live runs send provider requests and may incur charges; add --confirm-live.")
    if args.live_latency_samples < 1:
        parser.error("--live-latency-samples must be positive.")
    report = evaluate(
        mode=args.mode,
        limit=args.limit,
        live_latency_samples=args.live_latency_samples,
    )
    if args.summary_only:
        cases = report.pop("case_results")
        report["failed_cases"] = [case for case in cases if not case["success"]]
    print(json.dumps(report, indent=2, ensure_ascii=False))
