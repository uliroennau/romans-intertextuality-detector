"""
test_matcher.py

Tests for src/matcher.py — lexical_overlap_score() and find_lexical_matches().
All tests use in-memory data; no file I/O required.
"""

import pytest

from src.matcher import lexical_overlap_score, find_lexical_matches


# ---------- lexical_overlap_score ----------

def test_overlap_identical_texts():
    """Identical non-trivial texts should yield a score of 1.0."""
    text = "the righteous shall live by faith"
    score = lexical_overlap_score(text, text)
    assert score == 1.0


def test_overlap_completely_different_texts():
    """Texts sharing no content words should yield 0.0."""
    text1 = "righteousness faith justified grace"
    text2 = "mountains rivers flowing blue ocean"
    score = lexical_overlap_score(text1, text2)
    assert score == 0.0


def test_overlap_partial_overlap():
    """Texts with partial overlap should yield a score between 0 and 1."""
    text1 = "the righteous shall live by faith"
    text2 = "the righteous one will live in peace"
    score = lexical_overlap_score(text1, text2)
    assert 0.0 < score < 1.0


def test_overlap_both_empty_strings():
    """Two empty strings should yield 0.0 (not a division error)."""
    score = lexical_overlap_score("", "")
    assert score == 0.0


def test_overlap_one_empty_string():
    """One empty string should yield 0.0."""
    score = lexical_overlap_score("righteousness faith", "")
    assert score == 0.0


def test_overlap_only_stopwords():
    """Texts composed entirely of stopwords should yield 0.0 after stopword removal."""
    text1 = "the and a or but"
    text2 = "he she they we you"
    score = lexical_overlap_score(text1, text2)
    assert score == 0.0


def test_overlap_score_is_symmetric():
    """Jaccard similarity is symmetric: score(a, b) == score(b, a)."""
    text1 = "none is righteous no not one"
    text2 = "there is none righteous among men"
    score_ab = lexical_overlap_score(text1, text2)
    score_ba = lexical_overlap_score(text2, text1)
    assert abs(score_ab - score_ba) < 1e-9


def test_overlap_score_in_valid_range():
    """Score should always be in [0.0, 1.0]."""
    text1 = "Paul apostle servant Christ Jesus called"
    text2 = "Jesus Christ servant gospel Paul"
    score = lexical_overlap_score(text1, text2)
    assert 0.0 <= score <= 1.0


# ---------- find_lexical_matches ----------

SAMPLE_OT_VERSES = [
    {"book": "Psalm", "chapter": 14, "verse": 1, "text": "there is none righteous no not one"},
    {"book": "Psalm", "chapter": 53, "verse": 1, "text": "the fool says in his heart there is no god"},
    {"book": "Isaiah", "chapter": 53, "verse": 6, "text": "none righteous all gone astray"},
    {"book": "Genesis", "chapter": 1, "verse": 1, "text": "in the beginning god created the heavens and the earth"},
    {"book": "Habakkuk", "chapter": 2, "verse": 4, "text": "the righteous shall live by faith"},
]


def test_find_lexical_matches_returns_list():
    """find_lexical_matches should always return a list."""
    result = find_lexical_matches("none righteous not one", SAMPLE_OT_VERSES, threshold=0.5)
    assert isinstance(result, list)


def test_find_lexical_matches_detects_known_overlap():
    """Psalm 14:1 should appear in results for a query about 'none righteous'."""
    results = find_lexical_matches("there is none righteous", SAMPLE_OT_VERSES, threshold=0.1)
    refs = []
    for r in results:
        refs.append(r["ot_ref"])
    assert "Psalm 14:1" in refs


def test_find_lexical_matches_result_has_required_keys():
    """Each result dict must have ot_ref, ot_text, and lexical_score."""
    results = find_lexical_matches("righteous faith live", SAMPLE_OT_VERSES, threshold=0.0)
    for result in results:
        assert "ot_ref" in result
        assert "ot_text" in result
        assert "lexical_score" in result


def test_find_lexical_matches_sorted_descending():
    """Results should be sorted by lexical_score from highest to lowest."""
    results = find_lexical_matches("none righteous no not one", SAMPLE_OT_VERSES, threshold=0.0)
    for i in range(len(results) - 1):
        assert results[i]["lexical_score"] >= results[i + 1]["lexical_score"]


def test_find_lexical_matches_threshold_filters_low_scores():
    """A high threshold should filter out low-overlap verses."""
    results = find_lexical_matches("none righteous", SAMPLE_OT_VERSES, threshold=0.9)
    for result in results:
        assert result["lexical_score"] >= 0.9


def test_find_lexical_matches_threshold_zero_returns_all():
    """A threshold of 0.0 should return all OT verses (even zero-overlap ones)."""
    results = find_lexical_matches("none righteous", SAMPLE_OT_VERSES, threshold=0.0)
    assert len(results) == len(SAMPLE_OT_VERSES)


def test_find_lexical_matches_empty_ot_list():
    """An empty OT verse list should return an empty result list."""
    results = find_lexical_matches("none righteous", [], threshold=0.0)
    assert results == []


def test_find_lexical_matches_ot_ref_format():
    """The ot_ref field should follow the 'Book chapter:verse' format."""
    results = find_lexical_matches("righteous", SAMPLE_OT_VERSES, threshold=0.0)
    for result in results:
        ref = result["ot_ref"]
        # Should contain a space and a colon
        assert " " in ref
        assert ":" in ref
