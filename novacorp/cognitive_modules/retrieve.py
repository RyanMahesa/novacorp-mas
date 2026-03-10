"""
NovaCorp Cognitive Module — retrieve.py

Adapted from Stanford Generative Agents (Park et al., 2023).
ZERO spatial/maze dependencies — operates purely on JSON text history.

Scores past memory entries along three axes:
  1. Recency    — exponential decay by age (rounds elapsed)
  2. Importance — stored per-entry importance score (1–10)
  3. Relevance  — cosine similarity between TF-IDF vectors of query and entry

Final score = α·recency + β·importance + γ·relevance
Weights (α, β, γ) are configurable via config.py.
"""

import sys
import os
import math
from typing import List, Dict, Any, Optional

import numpy as np


def _tfidf_vectors(query: str, documents: List[str]) -> tuple[np.ndarray, List[np.ndarray]]:
    """
    Build simple TF-IDF vectors for a query and a list of documents.
    Uses character-level 1-grams of words (bag-of-words with IDF weighting).

    Returns:
        query_vec   : numpy array for the query
        doc_vecs    : list of numpy arrays, one per document
    """
    import re
    def tokenize(text: str) -> List[str]:
        return re.findall(r"\b\w+\b", text.lower())

    all_docs   = [query] + documents
    all_tokens = [tokenize(d) for d in all_docs]

    # Build vocabulary
    vocab = sorted(set(tok for tokens in all_tokens for tok in tokens))
    if not vocab:
        dim = 1
        zero = np.zeros(dim)
        return zero, [zero] * len(documents)

    word_to_idx = {w: i for i, w in enumerate(vocab)}
    N = len(all_docs)

    # IDF: log((N + 1) / (df + 1)) + 1  — smoothed
    df = np.zeros(len(vocab))
    for tokens in all_tokens:
        for w in set(tokens):
            if w in word_to_idx:
                df[word_to_idx[w]] += 1
    idf = np.log((N + 1) / (df + 1)) + 1.0

    def tf_idf(tokens: List[str]) -> np.ndarray:
        tf = np.zeros(len(vocab))
        for w in tokens:
            if w in word_to_idx:
                tf[word_to_idx[w]] += 1
        if tf.sum() > 0:
            tf = tf / tf.sum()
        return tf * idf

    vectors = [tf_idf(tokens) for tokens in all_tokens]
    return vectors[0], vectors[1:]


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two vectors a and b.
    Returns 0.0 if either vector is all-zeros.
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _normalize(scores: Dict[int, float]) -> Dict[int, float]:
    """
    Min-max normalize a dict of {index: score} to [0, 1].
    If all values are the same, returns 0.5 for each.
    """
    if not scores:
        return scores
    min_v = min(scores.values())
    max_v = max(scores.values())
    rng = max_v - min_v
    if rng == 0:
        return {k: 0.5 for k in scores}
    return {k: (v - min_v) / rng for k, v in scores.items()}


def score_recency(
    history: List[dict],
    current_round: int,
    decay: float = 0.95,
) -> Dict[int, float]:
    """
    Assign recency scores using exponential decay:
        score[i] = decay ^ (current_round - entry['round'])

    Older entries decay toward 0; the most recent entry scores highest.

    Args:
        history       : List of memory history dicts (with 'round' key)
        current_round : The current simulation round number
        decay         : Decay factor per round (0 < decay < 1)

    Returns:
        Dict mapping list index → recency score
    """
    scores = {}
    for i, entry in enumerate(history):
        age = max(0, current_round - entry.get("round", current_round))
        scores[i] = decay ** age
    return scores


def score_importance(history: List[dict]) -> Dict[int, float]:
    """
    Extract importance scores from each memory entry.
    Scores are stored as 'importance' in the entry (1–10 scale).
    Normalised to [0, 1] over the full history.

    Args:
        history : List of memory history dicts (with 'importance' key)

    Returns:
        Dict mapping list index → normalised importance score
    """
    scores = {i: float(entry.get("importance", 5)) for i, entry in enumerate(history)}
    return scores


def score_relevance(
    history: List[dict],
    query: str,
) -> Dict[int, float]:
    """
    Calculate cosine similarity between the query and each memory entry's content.
    Uses TF-IDF vectors computed on the fly (no external model required).

    Args:
        history : List of memory history dicts (with 'content' key)
        query   : The focal point string for retrieval

    Returns:
        Dict mapping list index → cosine similarity score
    """
    if not history:
        return {}

    documents = [entry.get("content", "") for entry in history]
    query_vec, doc_vecs = _tfidf_vectors(query, documents)
    return {i: cos_sim(query_vec, dv) for i, dv in enumerate(doc_vecs)}


def retrieve(
    history: List[dict],
    query: str,
    current_round: int,
    top_k: int = 5,
    recency_w: float = 0.3,
    importance_w: float = 0.3,
    relevance_w: float = 0.4,
    decay: float = 0.95,
) -> List[dict]:
    """
    Retrieve the top-K most relevant memory entries given a query.

    Algorithm (inspired by Park et al., 2023):
      1. Compute recency, importance, and relevance scores for each entry
      2. Normalise each score set to [0, 1]
      3. Compute weighted combination: α·recency + β·importance + γ·relevance
      4. Return top-K entries sorted by final score (highest first)

    Args:
        history       : Full memory history list
        query         : Focal point / current context to retrieve for
        current_round : Current simulation round
        top_k         : Maximum number of entries to return
        recency_w     : Weight α for recency component
        importance_w  : Weight β for importance component
        relevance_w   : Weight γ for relevance component
        decay         : Recency decay rate per round

    Returns:
        List of up to top_k history dicts, most relevant first.
    """
    if not history:
        return []

    rec  = _normalize(score_recency(history, current_round, decay))
    imp  = _normalize(score_importance(history))
    rel  = _normalize(score_relevance(history, query))

    combined: Dict[int, float] = {}
    for i in range(len(history)):
        combined[i] = (
            recency_w    * rec.get(i, 0.0)
            + importance_w * imp.get(i, 0.0)
            + relevance_w  * rel.get(i, 0.0)
        )

    # Sort descending by combined score, take top_k
    top_indices = sorted(combined, key=lambda i: combined[i], reverse=True)[:top_k]
    # Return in chronological order for context coherence
    top_indices_sorted = sorted(top_indices)
    return [history[i] for i in top_indices_sorted]


def format_retrieved_context(entries: List[dict]) -> str:
    """
    Format retrieved memory entries into a human-readable context block
    suitable for injection into an LLM prompt.
    """
    if not entries:
        return "--- RETRIEVED MEMORY: (none) ---\n"

    lines = ["--- RETRIEVED MEMORY (most relevant past interactions) ---"]
    for entry in entries:
        role_label = "USER INPUT" if entry.get("role") == "user" else "AGENT REPLY"
        lines.append(
            f"[Round {entry.get('round', '?')} | {role_label}] "
            f"{entry.get('content', '')}"
        )
    lines.append("---------------------------------------------------------")
    return "\n".join(lines)
