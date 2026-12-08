from datetime import date
import math
import re
from typing import Literal, TypedDict

from fixtures import ORDERS, POLICIES

_STOPWORDS = {
    "a", "an", "and", "are", "about", "can", "for", "from", "in", "is", "it",
    "me", "my", "of", "on", "order", "please", "say", "the", "this", "to",
    "what", "when", "where", "which", "with", "you",
}
_POLICY_SYNONYMS = {
    "broken": {"return"},
    "damage": {"return"},
    "damaged": {"return"},
    "refund": {"return"},
    "reimburse": {"return"},
    "ship": {"eta"},
    "shipping": {"eta"},
}


class OrderRecord(TypedDict):
    status: str
    delivery_date: date | None
    eta: date | None


class PolicyMatch(TypedDict):
    id: str
    text: str


def _terms(text: str) -> list[str]:
    terms = re.findall(r"[a-z0-9]+", text.casefold())
    return [term[:-1] if len(term) > 3 and term.endswith("s") else term for term in terms]


def _keywords(text: str) -> set[str]:
    return set(_terms(text))


def get_order(order_id: str) -> OrderRecord | Literal["not_found"]:
    """Return a copy of the recorded order, or "not_found"."""
    order = ORDERS.get(order_id)
    if order is None:
        return "not_found"
    return {
        "status": order["status"],
        "delivery_date": order["delivery_date"],
        "eta": order["eta"],
    }


def search_policy(query: str) -> PolicyMatch | Literal["no_match"]:
    """Return the best keyword-matching policy, or "no_match"."""
    query_terms = _keywords(query) - _STOPWORDS
    query_terms.update(
        synonym
        for term in tuple(query_terms)
        for synonym in _POLICY_SYNONYMS.get(term, set())
    )
    if not query_terms:
        return "no_match"

    best_policy = None
    best_score = 0
    for policy in POLICIES:
        policy_terms = _keywords(policy["text"])
        matches = query_terms & policy_terms
        score = len(matches) + (2 if "eta" in matches else 0)
        if score > best_score:
            best_policy = policy
            best_score = score

    if best_policy is None:
        return "no_match"
    return {"id": best_policy["id"], "text": best_policy["text"]}


def search_policy_candidates(
    query: str,
    limit: int = 3,
    method: Literal["keyword", "bm25"] = "keyword",
) -> list[dict[str, str | float]]:
    """Rank policy clauses for offline retrieval evaluation."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if method not in ("keyword", "bm25"):
        raise ValueError("method must be 'keyword' or 'bm25'")

    query_terms = _keywords(query) - _STOPWORDS
    query_terms.update(
        synonym
        for term in tuple(query_terms)
        for synonym in _POLICY_SYNONYMS.get(term, set())
    )
    if not query_terms:
        return []

    documents = [_keywords(policy["text"]) for policy in POLICIES]
    if method == "keyword":
        scored = [
            (
                len(query_terms & document)
                + (2 if "eta" in (query_terms & document) else 0),
                index,
            )
            for index, document in enumerate(documents)
        ]
    else:
        tokenized_documents = [_terms(policy["text"]) for policy in POLICIES]
        average_length = sum(len(document) for document in tokenized_documents) / len(tokenized_documents)
        document_count = len(documents)
        scores: list[tuple[float, int]] = []
        for index, document in enumerate(tokenized_documents):
            score = 0.0
            for term in query_terms:
                frequency = document.count(term)
                if not frequency:
                    continue
                document_frequency = sum(
                    term in candidate for candidate in tokenized_documents
                )
                inverse_frequency = math.log(
                    1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
                )
                length_norm = 1 - 0.75 + 0.75 * len(document) / average_length
                score += inverse_frequency * (frequency * 2.2) / (frequency + 1.2 * length_norm)
            scores.append((score, index))
        scored = scores

    ranked = sorted(scored, key=lambda entry: (-entry[0], entry[1]))
    return [
        {
            "id": POLICIES[index]["id"],
            "text": POLICIES[index]["text"],
            "score": float(score),
        }
        for score, index in ranked[:limit]
        if score > 0
    ]
