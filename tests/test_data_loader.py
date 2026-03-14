"""
test_data_loader.py

Tests for src/data_loader.py — load_verses() and load_ground_truth().
All tests use temporary files created in-process; no fixture data files required.
"""

import json
import os
import tempfile

import pytest

from src.data_loader import load_verses, load_ground_truth


# ---------- Helpers ----------

def write_temp_json(data):
    """
    Write a Python object to a temporary JSON file and return its path.

    The file is NOT deleted by this helper — callers must delete it in a
    finally block to avoid temp file leaks.

    Parameters:
        data: Any JSON-serializable Python object.

    Returns:
        str: Absolute path to the temporary file.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(data, f)
        return f.name


# ---------- load_verses ----------

def test_load_verses_returns_list_of_dicts():
    """load_verses should return a list with the same length as the input array."""
    data = [
        {"book": "Romans", "chapter": 1, "verse": 1, "text": "Paul, a servant of Christ Jesus..."},
        {"book": "Romans", "chapter": 1, "verse": 2, "text": "which he promised beforehand..."},
    ]
    path = write_temp_json(data)
    try:
        verses = load_verses(path)
        assert isinstance(verses, list)
        assert len(verses) == 2
    finally:
        os.unlink(path)


def test_load_verses_preserves_fields():
    """load_verses should preserve all fields in each verse dict."""
    data = [{"book": "Romans", "chapter": 3, "verse": 10, "text": "None is righteous, no, not one"}]
    path = write_temp_json(data)
    try:
        verses = load_verses(path)
        verse = verses[0]
        assert verse["book"] == "Romans"
        assert verse["chapter"] == 3
        assert verse["verse"] == 10
        assert verse["text"] == "None is righteous, no, not one"
    finally:
        os.unlink(path)


def test_load_verses_empty_file():
    """load_verses should return an empty list for an empty JSON array."""
    path = write_temp_json([])
    try:
        verses = load_verses(path)
        assert verses == []
    finally:
        os.unlink(path)


def test_load_verses_missing_book_field():
    """load_verses should raise ValueError when 'book' is missing."""
    data = [{"chapter": 1, "verse": 1, "text": "Missing book field"}]
    path = write_temp_json(data)
    try:
        with pytest.raises(ValueError, match="book"):
            load_verses(path)
    finally:
        os.unlink(path)


def test_load_verses_missing_chapter_field():
    """load_verses should raise ValueError when 'chapter' is missing."""
    data = [{"book": "Romans", "verse": 1, "text": "Missing chapter field"}]
    path = write_temp_json(data)
    try:
        with pytest.raises(ValueError, match="chapter"):
            load_verses(path)
    finally:
        os.unlink(path)


def test_load_verses_missing_verse_field():
    """load_verses should raise ValueError when 'verse' is missing."""
    data = [{"book": "Romans", "chapter": 1, "text": "Missing verse field"}]
    path = write_temp_json(data)
    try:
        with pytest.raises(ValueError, match="verse"):
            load_verses(path)
    finally:
        os.unlink(path)


def test_load_verses_missing_text_field():
    """load_verses should raise ValueError when 'text' is missing."""
    data = [{"book": "Romans", "chapter": 1, "verse": 1}]
    path = write_temp_json(data)
    try:
        with pytest.raises(ValueError, match="text"):
            load_verses(path)
    finally:
        os.unlink(path)


def test_load_verses_file_not_found():
    """load_verses should raise FileNotFoundError for a non-existent path."""
    with pytest.raises(FileNotFoundError):
        load_verses("/this/path/does/not/exist/verses.json")


# ---------- load_ground_truth ----------

def test_load_ground_truth_returns_list():
    """load_ground_truth should return a list of record dicts."""
    data = [
        {"romans_ref": "Romans 3:10", "ot_ref": "Psalm 14:1", "tier": "quotation", "source": "NA28"}
    ]
    path = write_temp_json(data)
    try:
        records = load_ground_truth(path)
        assert isinstance(records, list)
        assert len(records) == 1
    finally:
        os.unlink(path)


def test_load_ground_truth_preserves_fields():
    """load_ground_truth should preserve all fields in each record."""
    data = [
        {"romans_ref": "Romans 1:17", "ot_ref": "Habakkuk 2:4", "tier": "quotation", "source": "UBS5"}
    ]
    path = write_temp_json(data)
    try:
        records = load_ground_truth(path)
        record = records[0]
        assert record["romans_ref"] == "Romans 1:17"
        assert record["ot_ref"] == "Habakkuk 2:4"
        assert record["tier"] == "quotation"
        assert record["source"] == "UBS5"
    finally:
        os.unlink(path)


def test_load_ground_truth_missing_tier():
    """load_ground_truth should raise ValueError when 'tier' is missing."""
    data = [{"romans_ref": "Romans 3:10", "ot_ref": "Psalm 14:1", "source": "NA28"}]
    path = write_temp_json(data)
    try:
        with pytest.raises(ValueError, match="tier"):
            load_ground_truth(path)
    finally:
        os.unlink(path)


def test_load_ground_truth_missing_source():
    """load_ground_truth should raise ValueError when 'source' is missing."""
    data = [{"romans_ref": "Romans 3:10", "ot_ref": "Psalm 14:1", "tier": "quotation"}]
    path = write_temp_json(data)
    try:
        with pytest.raises(ValueError, match="source"):
            load_ground_truth(path)
    finally:
        os.unlink(path)


def test_load_ground_truth_file_not_found():
    """load_ground_truth should raise FileNotFoundError for a non-existent path."""
    with pytest.raises(FileNotFoundError):
        load_ground_truth("/this/path/does/not/exist/ground_truth.json")
