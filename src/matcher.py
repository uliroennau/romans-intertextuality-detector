"""
matcher.py

Stage 1 of the intertextuality pipeline: lexical and string overlap matching.

Uses Jaccard similarity over content-word sets (stopwords removed) to identify
Old Testament verses with significant lexical overlap with a given Romans verse.
High lexical overlap is a strong signal for direct quotation or close allusion.
"""

import math

from src.preprocessor import clean_text, tokenize, strip_kjv_annotations


def build_idf_table(ot_verses):
    """
    Build an Inverse Document Frequency (IDF) table from the OT corpus.

    IDF measures how rare a term is across the corpus. Rare terms shared between
    a Romans verse and an OT verse are stronger signals of quotation than common
    terms like "lord" or "said".

    IDF formula: log(N / df) where N = total verses, df = verses containing term.

    Parameters:
        ot_verses (list[dict]): List of OT verse dicts with a 'text' field.

    Returns:
        dict[str, float]: Mapping from token to its IDF score.
    """
    from collections import Counter
    doc_freq = Counter()
    n_docs = len(ot_verses)

    for verse in ot_verses:
        cleaned = strip_kjv_annotations(verse["text"])
        tokens = set(tokenize(clean_text(cleaned)))
        for token in tokens:
            doc_freq[token] += 1

    idf = {}
    for token, df in doc_freq.items():
        idf[token] = math.log(n_docs / df)

    return idf


def idf_weighted_overlap_score(text1, text2, idf_table):
    """
    Compute IDF-weighted lexical overlap between two texts.

    Instead of treating all shared words equally (Jaccard), this weights each
    shared token by its IDF score. Rare shared words like "whosoever" contribute
    much more than common words like "lord". This makes the score more sensitive
    to distinctive lexical fingerprints that identify the specific OT source.

    The score is normalized by the total IDF weight of all query tokens so it
    stays in a comparable range.

    Parameters:
        text1 (str): First text string (the Romans verse, after cleaning).
        text2 (str): Second text string (the OT verse, raw or pre-cleaned).
        idf_table (dict[str, float]): IDF scores from build_idf_table().

    Returns:
        float: IDF-weighted overlap score >= 0.0. Not bounded at 1.0.
               Higher values indicate stronger evidence of direct quotation.
    """
    tokens1 = set(tokenize(clean_text(text1)))
    tokens2 = set(tokenize(clean_text(text2)))

    if not tokens1 or not tokens2:
        return 0.0

    shared = tokens1.intersection(tokens2)
    if not shared:
        return 0.0

    # Sum IDF scores of shared tokens
    shared_idf = sum(idf_table.get(t, 0.0) for t in shared)

    # Normalize by total IDF of query tokens (so a short query phrase isn't penalized)
    query_idf = sum(idf_table.get(t, 0.0) for t in tokens1)

    if query_idf == 0:
        return 0.0

    return shared_idf / query_idf


def lexical_overlap_score(text1, text2):
    """
    Compute the Jaccard similarity between two texts based on their content-word sets.

    The Jaccard index is defined as:
        |intersection(tokens1, tokens2)| / |union(tokens1, tokens2)|

    Stopwords are removed before comparison so that high-frequency function words
    do not inflate scores. Returns 0.0 for empty inputs.

    Parameters:
        text1 (str): First text string (raw or pre-cleaned).
        text2 (str): Second text string (raw or pre-cleaned).

    Returns:
        float: Jaccard similarity score in the range [0.0, 1.0].
               1.0 means the two texts share identical content-word sets.
               0.0 means no content words in common (or both inputs are empty).
    """
    tokens1 = set(tokenize(clean_text(text1)))
    tokens2 = set(tokenize(clean_text(text2)))

    # Both empty — treat as no overlap rather than perfect match
    if len(tokens1) == 0 and len(tokens2) == 0:
        return 0.0

    intersection = tokens1.intersection(tokens2)
    union = tokens1.union(tokens2)

    if len(union) == 0:
        return 0.0

    score = len(intersection) / len(union)
    return score


def find_lexical_matches(romans_verse_text, ot_verses, threshold=0.3):
    """
    Find Old Testament verses whose content-word overlap with a Romans verse
    meets or exceeds a given Jaccard threshold.

    Iterates over all OT verses, computes the Jaccard score for each, filters
    to those above the threshold, and returns them sorted by score descending.

    Parameters:
        romans_verse_text (str): The text of the Romans verse being analyzed.
        ot_verses (list[dict]): List of OT verse dicts. Each dict must have:
            - book (str): Book name
            - chapter (int): Chapter number
            - verse (int): Verse number
            - text (str): Verse text
        threshold (float): Minimum Jaccard score to include in results.
                           Default is 0.3. Use 0.0 to include all OT verses.

    Returns:
        list[dict]: A list of match dicts sorted by lexical_score descending.
                    Each dict contains:
                    - ot_ref (str): Verse reference, e.g. "Psalm 14:1"
                    - ot_text (str): The full OT verse text
                    - lexical_score (float): The Jaccard similarity score
    """
    matches = []

    for verse in ot_verses:
        score = lexical_overlap_score(romans_verse_text, verse["text"])

        if score >= threshold:
            ref = f"{verse['book']} {verse['chapter']}:{verse['verse']}"
            match = {
                "ot_ref": ref,
                "ot_text": verse["text"],
                "lexical_score": score,
            }
            matches.append(match)

    # Sort descending by lexical_score
    matches.sort(key=lambda x: x["lexical_score"], reverse=True)

    return matches
