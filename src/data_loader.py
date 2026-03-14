"""
data_loader.py

Loads and validates verse data from JSON files for use in the intertextuality pipeline.
All data is expected to follow the schemas documented in data/README.md.
"""

import json
import os


def load_verses(filepath):
    """
    Load a list of verse dicts from a JSON file and validate required fields.

    Each verse must have the fields: book, chapter, verse, text.
    Returns an empty list if the file contains an empty array.

    Parameters:
        filepath (str): Path to the JSON file containing verse data.

    Returns:
        list[dict]: A list of validated verse dicts, each with keys:
            - book (str): Book name, e.g. "Romans"
            - chapter (int): Chapter number
            - verse (int): Verse number
            - text (str): Verse text

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        ValueError: If any verse dict is missing one of the required fields.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Verse file not found: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        verses = json.load(f)

    required_fields = ["book", "chapter", "verse", "text"]
    validated = []

    for i, verse in enumerate(verses):
        for field in required_fields:
            if field not in verse:
                raise ValueError(
                    f"Verse at index {i} is missing required field: '{field}'. "
                    f"See data/README.md for the expected schema."
                )
        validated.append(verse)

    return validated


def load_ground_truth(filepath):
    """
    Load a list of ground truth allusion records from a JSON file.

    Each record documents a known relationship between a Romans verse and an OT verse,
    with a confidence tier and the scholarly source.

    Parameters:
        filepath (str): Path to the JSON file containing ground truth data.

    Returns:
        list[dict]: A list of validated records, each with keys:
            - romans_ref (str): e.g. "Romans 3:10"
            - ot_ref (str): e.g. "Psalm 14:1"
            - tier (str): One of "quotation", "allusion", "echo"
            - source (str): e.g. "NA28"

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        ValueError: If any record is missing one of the required fields.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Ground truth file not found: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        records = json.load(f)

    required_fields = ["romans_ref", "ot_ref", "tier", "source"]
    validated = []

    for i, record in enumerate(records):
        for field in required_fields:
            if field not in record:
                raise ValueError(
                    f"Ground truth record at index {i} is missing required field: '{field}'. "
                    f"See data/README.md for the expected schema."
                )
        validated.append(record)

    return validated
