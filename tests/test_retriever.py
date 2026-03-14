"""
test_retriever.py

Tests for src/retriever.py — FAISSRetriever.build_index() and FAISSRetriever.search().
Uses randomly generated unit-normalized embeddings (seeded for reproducibility).
No real model loading required.
"""

import numpy as np
import pytest

from src.retriever import FAISSRetriever


# ---------- Helpers ----------

def make_embeddings(n=10, dim=768, seed=42):
    """
    Generate n random L2-normalized float32 embeddings of the given dimension.

    Parameters:
        n (int): Number of embedding vectors to generate.
        dim (int): Embedding dimension. Default matches the sentence-transformer model.
        seed (int): Random seed for reproducibility.

    Returns:
        np.ndarray: Array of shape (n, dim) with L2-normalized rows.
    """
    rng = np.random.default_rng(seed)
    embeddings = rng.random((n, dim)).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms
    return embeddings


# ---------- build_index ----------

def test_build_index_creates_index():
    """After build_index, self.index should not be None."""
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=5)
    retriever.build_index(embeddings)
    assert retriever.index is not None


def test_build_index_correct_count():
    """The FAISS index should contain exactly as many vectors as were added."""
    retriever = FAISSRetriever()
    n = 15
    embeddings = make_embeddings(n=n)
    retriever.build_index(embeddings)
    assert retriever.index.ntotal == n


def test_build_index_sets_embedding_dim():
    """build_index should set embedding_dim to match the input."""
    retriever = FAISSRetriever()
    dim = 128
    embeddings = make_embeddings(n=5, dim=dim)
    retriever.build_index(embeddings)
    assert retriever.embedding_dim == dim


def test_build_index_accepts_float32():
    """build_index should work correctly with float32 input."""
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=3).astype(np.float32)
    retriever.build_index(embeddings)
    assert retriever.index.ntotal == 3


def test_build_index_accepts_float64_casts_correctly():
    """build_index should cast float64 input to float32 without error."""
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=3).astype(np.float64)
    retriever.build_index(embeddings)
    assert retriever.index.ntotal == 3


# ---------- search ----------

def test_search_raises_if_index_not_built():
    """search() before build_index() should raise RuntimeError."""
    retriever = FAISSRetriever()
    query = make_embeddings(n=1)[0]
    with pytest.raises(RuntimeError):
        retriever.search(query, top_k=5)


def test_search_returns_list():
    """search() should return a list."""
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=10)
    retriever.build_index(embeddings)
    results = retriever.search(embeddings[0], top_k=5)
    assert isinstance(results, list)


def test_search_returns_correct_top_k():
    """search() should return exactly top_k results when the index is large enough."""
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=20)
    retriever.build_index(embeddings)
    results = retriever.search(embeddings[0], top_k=7)
    assert len(results) == 7


def test_search_result_has_required_keys():
    """Each result dict must have 'index' and 'score' keys."""
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=10)
    retriever.build_index(embeddings)
    results = retriever.search(embeddings[0], top_k=3)
    for result in results:
        assert "index" in result
        assert "score" in result


def test_search_result_index_is_int():
    """The 'index' field in each result must be a Python int."""
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=10)
    retriever.build_index(embeddings)
    results = retriever.search(embeddings[0], top_k=3)
    for result in results:
        assert isinstance(result["index"], int)


def test_search_result_score_is_float():
    """The 'score' field in each result must be a Python float."""
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=10)
    retriever.build_index(embeddings)
    results = retriever.search(embeddings[0], top_k=3)
    for result in results:
        assert isinstance(result["score"], float)


def test_search_self_is_top_result():
    """
    A query that exactly matches an indexed vector should be the top result.
    Uses embedding index 4 as the query to avoid boundary effects.
    """
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=10)
    retriever.build_index(embeddings)
    query = embeddings[4]
    results = retriever.search(query, top_k=1)
    assert results[0]["index"] == 4


def test_search_scores_not_above_one():
    """
    Cosine similarity scores (inner product of normalized vectors) should be <= 1.0.
    We allow a small floating-point margin.
    """
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=10)
    retriever.build_index(embeddings)
    results = retriever.search(embeddings[0], top_k=10)
    for result in results:
        assert result["score"] <= 1.0 + 1e-5


def test_search_top_k_capped_by_index_size():
    """
    Requesting more results than the index size should not raise an error
    (FAISS handles this gracefully by returning as many as it has).
    """
    retriever = FAISSRetriever()
    embeddings = make_embeddings(n=3)
    retriever.build_index(embeddings)
    results = retriever.search(embeddings[0], top_k=100)
    assert len(results) <= 3
