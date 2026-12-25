"""
ShopMate AI — Retrieval Algorithm
------------------------------------
Implements a lightweight TF-IDF + cosine-similarity retrieval engine
(no external ML dependencies needed) used to match a user's message
to the closest intent in the knowledge base.

This is the "algorithm" layer: it runs BEFORE any call to an LLM.
If a confident match is found (similarity above a threshold), we answer
instantly and cheaply from the knowledge base. Only low-confidence /
out-of-scope messages are escalated to the LLM, which is instructed
to stay strictly within the e-commerce domain.

Why TF-IDF + cosine similarity?
- Fast, deterministic, fully explainable (good for a resume project —
  you can describe exactly how a match is scored).
- No API cost for the ~80% of chatbot traffic that is FAQ-style.
- Easy to extend: add more examples to knowledge_base.py and the
  vocabulary/IDF weights update automatically.
"""

import math
import re
from collections import Counter
from typing import List, Tuple

from knowledge_base import KNOWLEDGE_BASE

TOKEN_RE = re.compile(r"[a-zA-Z']+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "i", "you", "do", "does", "my",
    "me", "to", "for", "of", "it", "this", "that", "can", "could", "will",
    "would", "please", "on", "in", "at", "with", "and", "or", "your",
}


def tokenize(text: str) -> List[str]:
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class IntentMatcher:
    """TF-IDF vector space model over the knowledge base's example phrases."""

    def __init__(self, knowledge_base=KNOWLEDGE_BASE):
        self.kb = knowledge_base
        # Flatten: one document per example phrase, tagged with its intent index
        self.documents: List[Tuple[int, List[str]]] = []
        for idx, record in enumerate(self.kb):
            for example in record["examples"]:
                self.documents.append((idx, tokenize(example)))

        self._build_index()

    def _build_index(self):
        n_docs = len(self.documents)
        df = Counter()
        for _, tokens in self.documents:
            for term in set(tokens):
                df[term] += 1

        self.idf = {
            term: math.log((n_docs + 1) / (freq + 1)) + 1
            for term, freq in df.items()
        }

        self.doc_vectors = []
        for kb_idx, tokens in self.documents:
            vec = self._vectorize(tokens)
            self.doc_vectors.append((kb_idx, vec))

    def _vectorize(self, tokens: List[str]) -> dict:
        tf = Counter(tokens)
        vec = {}
        for term, count in tf.items():
            idf = self.idf.get(term, math.log(len(self.documents) + 1) + 1)
            vec[term] = (1 + math.log(count)) * idf
        return vec

    @staticmethod
    def _cosine(vec_a: dict, vec_b: dict) -> float:
        common = set(vec_a) & set(vec_b)
        if not common:
            return 0.0
        dot = sum(vec_a[t] * vec_b[t] for t in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def match(self, message: str, threshold: float = 0.35):
        """
        Returns (record, confidence) for the best-matching KB entry,
        or (None, best_score) if nothing clears the threshold.
        """
        tokens = tokenize(message)
        if not tokens:
            return None, 0.0

        query_vec = self._vectorize(tokens)

        best_score = 0.0
        best_idx = None
        for kb_idx, doc_vec in self.doc_vectors:
            score = self._cosine(query_vec, doc_vec)
            if score > best_score:
                best_score = score
                best_idx = kb_idx

        if best_idx is not None and best_score >= threshold:
            return self.kb[best_idx], best_score
        return None, best_score
