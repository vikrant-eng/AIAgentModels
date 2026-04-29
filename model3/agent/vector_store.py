"""
agent/vector_store.py
---------------------
Pure-Python TF-IDF vector store with cosine similarity search.

Design
------
- No external dependencies (no numpy, no sklearn, no APIs)
- Sparse vectors stored as dicts {token: weight}
- Low-RAM: configurable max entries, vocabulary cap, rare-token pruning
- Persistent: save/load as JSON

API
---
    vs = VectorStore(max_entries=500, max_vocab=2000)
    vs.add("add five and ten", metadata={"tool": "math"})
    results = vs.search("sum of numbers", top_k=3)
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Tokeniser
# ─────────────────────────────────────────────────────────────────────────────

_STOP_WORDS = {
    "a","an","the","is","it","in","of","and","or","to","me","you","i",
    "am","be","this","that","my","for","on","with","do","does","what",
    "how","tell","give","show","find","can","could","please","make",
    "get","let","will","its","was","are","were","has","have","had",
}

def tokenize(text: str, remove_stops: bool = True) -> List[str]:
    """Lowercase, split on non-alphanumeric, optionally remove stop words."""
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    if remove_stops:
        tokens = [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]
    return tokens


# ─────────────────────────────────────────────────────────────────────────────
# TF helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_tf(tokens: List[str]) -> Dict[str, float]:
    """Term frequency: count / total."""
    if not tokens:
        return {}
    counts = Counter(tokens)
    n = len(tokens)
    return {t: c / n for t, c in counts.items()}


def compute_idf(corpus_token_sets: List[List[str]], vocab: List[str]) -> Dict[str, float]:
    """IDF: log((1 + N) / (1 + df)) + 1  (sklearn-style smooth IDF)."""
    N = len(corpus_token_sets)
    idf: Dict[str, float] = {}
    for term in vocab:
        df = sum(1 for doc in corpus_token_sets if term in doc)
        idf[term] = math.log((1 + N) / (1 + df)) + 1.0
    return idf


def compute_tfidf(
    tokens: List[str],
    idf: Dict[str, float],
) -> Dict[str, float]:
    """Sparse TF-IDF vector (only non-zero entries stored)."""
    tf = compute_tf(tokens)
    vec: Dict[str, float] = {}
    for term, tf_val in tf.items():
        if term in idf:
            vec[term] = tf_val * idf[term]
    return vec


# ─────────────────────────────────────────────────────────────────────────────
# Similarity
# ─────────────────────────────────────────────────────────────────────────────

def cosine_similarity(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    """Cosine similarity between two sparse vectors."""
    if not v1 or not v2:
        return 0.0
    # dot product over shared keys
    dot = sum(v1[k] * v2[k] for k in v1 if k in v2)
    if dot == 0.0:
        return 0.0
    norm1 = math.sqrt(sum(x * x for x in v1.values()))
    norm2 = math.sqrt(sum(x * x for x in v2.values()))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


# ─────────────────────────────────────────────────────────────────────────────
# VectorStore
# ─────────────────────────────────────────────────────────────────────────────

class VectorStore:
    """
    Low-RAM TF-IDF vector store with cosine search.

    Parameters
    ----------
    max_entries  : hard cap on stored documents (oldest pruned first)
    max_vocab    : cap on IDF vocabulary size (most-common kept)
    min_doc_freq : tokens appearing in fewer docs are pruned from vocab
    """

    def __init__(
        self,
        max_entries:  int = 500,
        max_vocab:    int = 2000,
        min_doc_freq: int = 2,
    ):
        self.max_entries  = max_entries
        self.max_vocab    = max_vocab
        self.min_doc_freq = min_doc_freq

        # Storage
        self._docs:    List[Dict[str, Any]] = []   # {text_snippet, vector, metadata, ts}
        self._tok_sets: List[List[str]]     = []   # parallel token lists for IDF
        self._idf:     Dict[str, float]     = {}   # current IDF table
        self._dirty:   bool                 = False  # IDF needs rebuild

    # ── Write ─────────────────────────────────────────────────────────────

    def add(
        self,
        text:     str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Vectorise and store a text entry."""
        tokens = tokenize(text)
        if not tokens:
            return

        # Rebuild IDF if needed
        self._tok_sets.append(tokens)
        self._dirty = True
        if self._dirty:
            self._rebuild_idf()

        vec = compute_tfidf(tokens, self._idf)

        entry = {
            "text":     text[:200],   # store snippet, not full text (RAM)
            "vector":   vec,
            "metadata": metadata or {},
            "ts":       time.time(),
        }
        self._docs.append(entry)

        # Prune oldest if over cap
        if len(self._docs) > self.max_entries:
            self._docs.pop(0)
            self._tok_sets.pop(0)
            self._dirty = True

    # ── Read ──────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Return the top_k most similar entries to the query.

        Each result: {text, metadata, score}
        """
        if not self._docs:
            return []

        if self._dirty:
            self._rebuild_idf()

        q_tokens = tokenize(query)
        q_vec    = compute_tfidf(q_tokens, self._idf)
        if not q_vec:
            return []

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for doc in self._docs:
            score = cosine_similarity(q_vec, doc["vector"])
            if score > 0.0:
                scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "text":     d["text"],
                "metadata": d["metadata"],
                "score":    round(s, 4),
            }
            for s, d in scored[:top_k]
        ]

    def get_last(self, n: int = 5) -> List[Dict[str, Any]]:
        """Return the n most recently added entries."""
        return [
            {"text": d["text"], "metadata": d["metadata"]}
            for d in self._docs[-n:]
        ]

    # ── IDF rebuild ───────────────────────────────────────────────────────

    def _rebuild_idf(self) -> None:
        """Recompute IDF over all stored token sets (with vocab pruning)."""
        if not self._tok_sets:
            self._idf = {}
            self._dirty = False
            return

        # Count document frequencies
        df: Counter = Counter()
        for tset in self._tok_sets:
            df.update(set(tset))

        # Prune rare tokens
        vocab = [t for t, cnt in df.items() if cnt >= self.min_doc_freq]

        # Cap vocabulary by most common
        if len(vocab) > self.max_vocab:
            vocab = [t for t, _ in df.most_common(self.max_vocab)]

        self._idf   = compute_idf(self._tok_sets, vocab)
        self._dirty = False

        # Re-vectorise all docs with new IDF
        for doc, tset in zip(self._docs, self._tok_sets):
            doc["vector"] = compute_tfidf(tset, self._idf)

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Serialize store to JSON (vectors stored as-is, already sparse)."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "max_entries":  self.max_entries,
            "max_vocab":    self.max_vocab,
            "min_doc_freq": self.min_doc_freq,
            "docs":         self._docs,
            "tok_sets":     self._tok_sets,
            "idf":          self._idf,
        }
        with open(path, "w") as f:
            json.dump(data, f, default=str)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        """Load a previously saved store. Returns empty store if file missing."""
        vs = cls()
        if not os.path.exists(path):
            return vs
        try:
            with open(path) as f:
                data = json.load(f)
            vs.max_entries  = data.get("max_entries",  vs.max_entries)
            vs.max_vocab    = data.get("max_vocab",    vs.max_vocab)
            vs.min_doc_freq = data.get("min_doc_freq", vs.min_doc_freq)
            vs._docs        = data.get("docs",     [])
            vs._tok_sets    = data.get("tok_sets", [])
            vs._idf         = data.get("idf",      {})
        except (json.JSONDecodeError, KeyError):
            pass   # corrupt file → start fresh
        return vs

    def __len__(self) -> int:
        return len(self._docs)

    def stats(self) -> Dict[str, int]:
        return {
            "entries":   len(self._docs),
            "vocab_size": len(self._idf),
            "max_entries": self.max_entries,
        }
