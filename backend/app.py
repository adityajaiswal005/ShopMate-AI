"""
ShopMate AI — Backend Server
--------------------------------
FastAPI backend exposing a /chat endpoint used by the web frontend.

Pipeline for every incoming message:
 1. Try the TF-IDF retrieval algorithm (algorithm.py) against the
    curated e-commerce knowledge base (knowledge_base.py).
 2. If confidence >= threshold -> return the KB answer instantly (fast, free).
 3. Otherwise -> escalate to the LLM (llm_client.py), which is scoped to
    e-commerce topics only.

Run locally:
    pip install fastapi uvicorn openai --break-system-packages
    export OPENAI_API_KEY="sk-..."      # optional — offline mode works too
    uvicorn app:app --reload --port 8000

Then open frontend/index.html in a browser (it calls http://localhost:8000/chat).
"""

from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from algorithm import IntentMatcher
from llm_client import get_llm_response

app = FastAPI(title="ShopMate AI", version="1.0.0")

# Allow the static frontend (opened as a local file or from any origin) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

matcher = IntentMatcher()


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Message]] = None


class ChatResponse(BaseModel):
    reply: str
    source: str          # "knowledge_base" or "llm"
    intent: Optional[str] = None
    confidence: float


@app.get("/")
def root():
    return {"status": "ShopMate AI backend is running", "docs": "/docs"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    record, score = matcher.match(req.message)

    if record is not None:
        return ChatResponse(
            reply=record["answer"],
            source="knowledge_base",
            intent=record["intent"],
            confidence=round(score, 3),
        )

    history = [m.dict() for m in req.history] if req.history else None
    reply = get_llm_response(req.message, history=history)
    return ChatResponse(
        reply=reply,
        source="llm",
        intent=None,
        confidence=round(score, 3),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
