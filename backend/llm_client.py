"""
ShopMate AI — LLM Client
---------------------------
Wraps a call to an LLM (OpenAI-compatible Chat Completions API) for
messages the TF-IDF retrieval algorithm (algorithm.py) couldn't
confidently answer from the knowledge base.

The system prompt strictly scopes the assistant to e-commerce topics
(orders, shipping, returns, payments, products, discounts, accounts),
and politely declines anything outside that domain.

Set your API key as an environment variable before running:
    export OPENAI_API_KEY="sk-..."

If no key is configured, a small offline fallback responder is used
instead, so the demo still works without any external API calls.
"""

import os

SYSTEM_PROMPT = """You are ShopMate AI, a helpful customer-support chatbot for an
e-commerce website. You ONLY answer questions related to online shopping:
orders, shipping, returns/refunds, payments, discounts/promotions, product
search/availability, and account help.

Rules:
- If the question is about e-commerce, answer concisely and helpfully,
  in a friendly, professional tone. Use short paragraphs or bullet points.
- If the question is unrelated to e-commerce/shopping (e.g. general trivia,
  coding help, politics, medical advice), politely decline and steer the
  user back to how you can help with their shopping experience.
- Never invent order numbers, tracking numbers, or account details.
- Keep answers under 120 words unless the user asks for more detail.
"""


def _offline_fallback(user_message: str) -> str:
    """A tiny rule-based responder used when no LLM API key is configured,
    so the project still runs end-to-end for a demo/resume showcase."""
    text = user_message.lower()
    ecommerce_keywords = [
        "order", "ship", "deliver", "return", "refund", "payment", "pay",
        "discount", "coupon", "promo", "product", "stock", "cart",
        "checkout", "account", "price", "buy", "purchase",
    ]
    if any(kw in text for kw in ecommerce_keywords):
        return (
            "Thanks for your question! I'm running in offline demo mode "
            "(no LLM API key configured), so I can only use my built-in "
            "knowledge base for e-commerce questions. Could you rephrase, "
            "e.g. ask about 'order status', 'returns', 'shipping cost', "
            "or 'payment methods'?"
        )
    return (
        "I'm ShopMate AI, and I'm only able to help with e-commerce related "
        "questions — things like orders, shipping, returns, payments, or "
        "products. Could you ask me something along those lines?"
    )


def get_llm_response(user_message: str, history=None) -> str:
    """
    Calls an OpenAI-compatible chat completion endpoint if OPENAI_API_KEY
    is set; otherwise uses the offline fallback so the app still runs.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return _offline_fallback(user_message)

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history[-6:])  # last few turns for context
        messages.append({"role": "user", "content": user_message})

        response = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=messages,
            temperature=0.4,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:  # pragma: no cover - network/env dependent
        return (
            "I'm having trouble reaching the AI service right now "
            f"({exc.__class__.__name__}). Please try again in a moment, "
            "or ask a simpler question like 'track my order' or 'return policy'."
        )
