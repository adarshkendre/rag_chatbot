from datetime import date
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


def _keywords(text: str) -> set[str]:
    terms = re.findall(r"[a-z0-9]+", text.casefold())
    return {term[:-1] if len(term) > 3 and term.endswith("s") else term for term in terms}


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
