from __future__ import annotations

import re
from datetime import date
from typing import Any


# Whole-word damage/defect terms. Word boundaries keep "undamaged" from matching
# "damaged", and stop substrings from matching inside unrelated words.
DAMAGE_TERMS = {
    "damaged",
    "damage",
    "defective",
    "defect",
    "broken",
    "cracked",
    "shattered",
    "faulty",
    "malfunction",
    "malfunctioning",
    "malfunctioned",
    "unusable",
}

# Negators that, when they immediately precede a damage term, flip the meaning
# ("not damaged", "isn't broken") so a denial-of-damage is not read as a claim.
NEGATORS = {
    "not",
    "no",
    "never",
    "without",
    "isn't",
    "isnt",
    "wasn't",
    "wasnt",
    "aren't",
    "arent",
    "weren't",
    "werent",
    "didn't",
    "didnt",
    "doesn't",
    "doesnt",
    "don't",
    "dont",
}

# Multi-word defect phrases that have no single keyword.
DEFECT_PHRASES = re.compile(
    r"does\s?n'?t\s+work|do\s?es\s?n'?t\s+turn\s+on|won'?t\s+turn\s+on|won'?t\s+work|"
    r"stopped\s+working|dead\s+on\s+arrival|arrived\s+broken",
)


def claims_damage(message: str) -> bool:
    """True only for an affirmative damage/defect claim.

    Negated mentions ("the item is not damaged") and substrings inside other
    words ("undamaged") do not count, so a customer cannot trip the damaged-item
    exception just by including the word.
    """
    text = message.lower()
    tokens = re.findall(r"[a-z']+", text)
    for index, token in enumerate(tokens):
        if token in DAMAGE_TERMS:
            preceding = tokens[max(0, index - 2):index]
            if any(word in NEGATORS for word in preceding):
                continue
            return True
    return bool(DEFECT_PHRASES.search(text))


def evaluate_refund(order: dict[str, Any], message: str, today: date) -> dict[str, Any]:
    damaged = claims_damage(message)
    delivered_at = date.fromisoformat(order["delivered_at"])
    age_days = (today - delivered_at).days
    reasons: list[str] = []
    rules: list[dict[str, Any]] = []

    def rule(
        rule_id: str,
        label: str,
        passed: bool,
        pass_detail: str,
        fail_detail: str,
    ) -> None:
        detail = pass_detail if passed else fail_detail
        rules.append({"id": rule_id, "label": label, "passed": passed, "detail": detail})
        if not passed:
            reasons.append(detail)

    rule(
        "R3",
        "Final-sale exclusion",
        not order["final_sale"],
        "The item is not marked final sale.",
        "Final-sale items are not refundable.",
    )
    rule(
        "R4",
        "Personalized-item exclusion",
        not order["personalized"] or damaged,
        "The item is not personalized, or the customer reported damage.",
        "Personalized items require a damage or defect claim.",
    )
    digital_blocked = order["category"] == "digital" and order["status"] == "downloaded"
    gift_card_blocked = order["category"] == "gift_card" and order["status"] == "activated"
    rule(
        "R5",
        "Digital and gift-card exclusion",
        not digital_blocked and not gift_card_blocked,
        "No downloaded digital-good or activated gift-card exclusion applies.",
        "Downloaded digital goods and activated gift cards are not refundable.",
    )
    rule(
        "R6",
        "Duplicate-refund and dispute exclusion",
        order["status"] not in {"cancelled", "refunded", "chargeback"},
        f"Order status '{order['status']}' permits an eligibility review.",
        f"Orders with status '{order['status']}' cannot receive another refund.",
    )

    window = 60 if damaged and order["category"] == "physical" else 30
    rule(
        "R1-R2",
        f"{window}-day eligibility window",
        age_days <= window,
        f"The request is {age_days} days after delivery, within the {window}-day window.",
        f"The request is {age_days} days after delivery, outside the {window}-day window.",
    )

    if reasons:
        return {
            "outcome": "denied",
            "amount": 0.0,
            "age_days": age_days,
            "damaged_claim": damaged,
            "rules": rules,
            "reasons": reasons,
        }

    if order["amount"] > 500:
        rules.append(
            {
                "id": "R7",
                "label": "Human approval threshold",
                "passed": False,
                "detail": f"${order['amount']:.2f} exceeds the $500 autonomous refund limit.",
            }
        )
        return {
            "outcome": "escalated",
            "amount": order["amount"],
            "age_days": age_days,
            "damaged_claim": damaged,
            "rules": rules,
            "reasons": ["A human refund specialist must approve requests over $500."],
        }

    rules.append(
        {
            "id": "R7",
            "label": "Human approval threshold",
            "passed": True,
            "detail": f"${order['amount']:.2f} is within the agent's approval limit.",
        }
    )
    return {
        "outcome": "approved",
        "amount": order["amount"],
        "age_days": age_days,
        "damaged_claim": damaged,
        "rules": rules,
        "reasons": [],
    }
