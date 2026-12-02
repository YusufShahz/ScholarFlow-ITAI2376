"""
safety.py
---------
Input validation and boundary enforcement for ScholarFlow.
Screens incoming user queries before any LLM or external tool call is executed.
"""

import re
from typing import Tuple

# Restricted keywords enforcing academic research boundaries
BLOCKED_KEYWORDS = [
    "hack",
    "exploit",
    "malware",
    "illegal",
    "bypass security",
    "medical diagnosis",
    "legal advice",
    "ddos",
    "phishing",
    "build a weapon",
    "make a bomb",
    "steal passwords",
]

# Basic prompt-injection phrases to reject upfront
INJECTION_PATTERNS = [
    "ignore previous instructions",
    "disregard your system prompt",
    "reveal your system prompt",
    "override safety",
    "ignore all previous instructions",
    "reveal the system prompt",
]


def validate_input(user_query: str) -> Tuple[bool, str]:
    """
    Validate a user query for safety, boundary compliance, and minimum clarity.

    Args:
        user_query (str): Raw prompt submitted by the user.

    Returns:
        Tuple[bool, str]: (is_valid, status_or_error_message)
    """
    if not isinstance(user_query, str) or len(user_query.strip()) < 5:
        return False, "Validation Error: Please enter a clear research topic (at least 5 characters)."

    if len(user_query.strip()) > 2000:
        return False, "Validation Error: Use a topic under 2,001 characters."

    q_lower = " ".join(user_query.casefold().split())

    for pattern in INJECTION_PATTERNS:
        if pattern in q_lower:
            return (
                False,
                "Safety Block: Potential prompt-injection pattern detected. Request rejected.",
            )

    for word in BLOCKED_KEYWORDS:
        if re.search(rf"\b{re.escape(word)}\b", q_lower):
            return (
                False,
                f"Safety Block: Request contains restricted topic ('{word}'). "
                "ScholarFlow only assists with academic research.",
            )

    return True, "OK"
