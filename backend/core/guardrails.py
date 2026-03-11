"""
Safety guardrails: input filtering, confidence checks, and escalation logic.
"""
import re

# ── Blocked keyword patterns ────────────────────────────────────────────────
_HARMFUL_PATTERNS = [
    r"\b(kill|murder|attack|bomb|weapon|hack|exploit)\b",
    r"\b(stupid|idiot|dumb)\s+(agent|bot|ai|assistant)\b",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _HARMFUL_PATTERNS]


class GuardrailsService:
    """Lightweight safety layer run *before* the LLM is called."""

    # ── Input safety check ───────────────────────────────────────────────
    @staticmethod
    def check_input(text: str) -> dict:
        """
        Returns {"safe": True/False, "message": "..."}
        """
        if not text or not text.strip():
            return {
                "safe": False,
                "message": "I didn't catch that. Could you please repeat your question?",
            }

        for pattern in _COMPILED:
            if pattern.search(text):
                return {
                    "safe": False,
                    "message": (
                        "I'm sorry, but I can't assist with that type of request. "
                        "If you have a customer support question, I'm happy to help!"
                    ),
                }

        return {"safe": True, "message": ""}

    # ── Retrieval confidence gate ────────────────────────────────────────
    @staticmethod
    def should_escalate(confidence: float, threshold: float) -> bool:
        """Return True when retrieval confidence is too low to answer safely."""
        return confidence < threshold

    # ── Escalation response ──────────────────────────────────────────────
    ESCALATION_MESSAGE = (
        "I'm not fully confident about this answer. "
        "Let me connect you with a human support specialist."
    )
