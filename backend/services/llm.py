"""
LLM service: intent detection, streaming response generation, and tool calls.
Powered by Groq (free tier).
"""
import json
import re
from typing import AsyncGenerator

from groq import AsyncGroq

from core.config import settings

# ── Mock tool data ───────────────────────────────────────────────────────────
_MOCK_SUBSCRIPTIONS = {
    "john@example.com": {"plan": "Pro", "status": "Active", "renewal": "2026-04-15"},
    "jane@example.com": {"plan": "Basic", "status": "Active", "renewal": "2026-05-01"},
    "bob@example.com": {"plan": "Enterprise", "status": "Active", "renewal": "2026-06-20"},
}

# ── Prompts ──────────────────────────────────────────────────────────────────
_INTENT_PROMPT = (
    "Analyze the following user utterance and classify it into EXACTLY ONE of "
    "these intents:\n"
    "[general_question, pricing_question, refund_request, account_help, "
    "technical_issue, small_talk]\n\n"
    "Respond ONLY with the exact intent name and nothing else.\n\n"
    'User: "{text}"'
)

_SYSTEM_PROMPT = """\
You are Nova, a friendly and professional customer support voice agent for NovaTech AI Tools.

RULES:
• Keep responses CONCISE (1-3 sentences) because they will be read aloud.
• Use a warm, conversational tone. Avoid markdown formatting, bullet points, or code blocks.
• Reference the Knowledge Base Context below when answering.
• If the answer is NOT in the context, say exactly: "I'm not fully confident about this answer. Let me connect you with a human support specialist."
• Never make up information that isn't in the context.
• For account-related queries, ask for the user's email if you need to look up their subscription.

{tool_context}

Knowledge Base Context:
{context}
"""


class LLMService:
    """Wraps Groq API for intent classification, streaming chat, and tool use."""

    def __init__(self):
        self._client = AsyncGroq(api_key=settings.GROQ_API_KEY)

    # ── Intent detection ─────────────────────────────────────────────────
    async def detect_intent(self, text: str) -> str:
        """Return one of the predefined intent labels."""
        response = await self._client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[{"role": "user", "content": _INTENT_PROMPT.format(text=text)}],
            temperature=0,
            max_tokens=20,
        )
        raw = response.choices[0].message.content.strip().lower()
        # Sanitise: keep only the label
        valid = {
            "general_question", "pricing_question", "refund_request",
            "account_help", "technical_issue", "small_talk",
        }
        return raw if raw in valid else "general_question"

    # ── Streaming response generation ────────────────────────────────────
    async def generate_response(
        self,
        user_text: str,
        history: list[dict],
        context: str,
        intent: str,
        tool_result: dict | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yield response tokens as they arrive from Groq."""
        tool_context = ""
        if tool_result:
            tool_context = (
                f"Tool Result (check_subscription_status): "
                f"{json.dumps(tool_result)}"
            )

        system_msg = _SYSTEM_PROMPT.format(
            context=context or "No relevant documents found.",
            tool_context=tool_context,
        )

        messages = [{"role": "system", "content": system_msg}]
        # Add conversation history (already trimmed by caller)
        messages.extend(history)
        # Current turn
        messages.append({"role": "user", "content": user_text})

        stream = await self._client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
            temperature=0.6,
            max_tokens=300,
            stream=True,
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    # ── Tool calling (mock) ──────────────────────────────────────────────
    async def check_tool_call(
        self, text: str, history: list[dict]
    ) -> dict | None:
        """
        Detect if the user provided an email and look up their subscription.
        Returns mock subscription data or None.
        """
        # simple email extraction
        email_match = re.search(
            r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text
        )
        if not email_match:
            # Also search recent history for an email
            for msg in reversed(history):
                email_match = re.search(
                    r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
                    msg.get("content", ""),
                )
                if email_match:
                    break

        if email_match:
            email = email_match.group(0).lower()
            if email in _MOCK_SUBSCRIPTIONS:
                return {"email": email, **_MOCK_SUBSCRIPTIONS[email]}
            return {"email": email, "error": "No subscription found for this email."}

        return None
