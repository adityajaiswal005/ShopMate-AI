# ShopMate AI

An AI-powered e-commerce support chatbot that answers questions about orders, shipping, returns, payments, discounts, and product availability. It uses a TF-IDF + cosine similarity algorithm to match questions against a knowledge base, and falls back to an LLM (scoped only to e-commerce topics) for anything it doesn't confidently recognize.

## How to Run

```bash
cd shopmate-ai/backend
pip install -r requirements.txt --break-system-packages

# Optional — enables real LLM responses. Without it, an offline fallback is used.
export OPENAI_API_KEY="sk-..."

uvicorn app:app --reload --port 8000
```

Then open `frontend/index.html` in your browser. It connects to the backend at `http://localhost:8000/chat`.