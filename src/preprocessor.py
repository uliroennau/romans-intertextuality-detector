"""
preprocessor.py

Text cleaning, tokenization, and normalization utilities for biblical verse text.
Used by the matcher (Stage 1) and can be applied before embedding (Stage 2).
"""

import re
import string


# Common English stopwords that carry little lexical signal for allusion detection.
# Includes KJV-era function words (thee, thy, hath, etc.) alongside modern ones.
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "that", "this", "it", "he",
    "she", "they", "we", "you", "i", "his", "her", "their", "our", "your",
    "its", "not", "no", "nor", "so", "yet", "both", "either", "neither",
    "each", "few", "more", "most", "other", "some", "such", "than", "then",
    "when", "where", "who", "which", "what", "how", "all", "any", "into",
    "through", "during", "before", "after", "above", "below", "up", "down",
    "out", "about", "as", "if", "me", "him", "them", "us",
    # KJV / archaic function words
    "thee", "thou", "thy", "thine", "ye", "hath", "doth", "hast", "art",
    "wilt", "canst", "saith", "shalt", "unto", "upon", "thereof", "therein",
    "wherein", "whereby", "therefore", "thus", "also", "yea", "nay",
}


# KJV citation formulae that introduce OT quotations in Paul's letters.
# These phrases have no counterpart in the OT source text, so they must be
# stripped before embedding to prevent the model from matching on framing
# language instead of the actual quotation content.
CITATION_FORMULAE = [
    "as it is written,",
    "as it is written:",
    "it is written,",
    "it is written:",
    "for it is written,",
    "for it is written:",
    "the scripture saith,",
    "the scripture saith:",
    "for the scripture saith,",
    "for the scripture saith:",
    "as he saith,",
    "as he saith:",
    "as god saith,",
    "even as he said,",
    "which he had promised afore",
    # Additional formulae found in Romans
    "for what saith the scripture?",
    "what saith the scripture?",
    "for the scripture saith unto",
    "and david saith,",
    "david saith,",
    "as esaias said,",
    "esaias saith,",
    "moses saith,",
    "he saith,",
    "for he saith,",
    "as he saith also",
    "according as it is written,",
    "and again he saith,",
    "and again,",
]


def strip_kjv_annotations(text):
    """
    Remove KJV editorial annotations and citation formulae from verse text.

    Three types of noise are removed:
      1. Square-bracket psalm/song headers like [To the chief Musician, A Psalm of David.] —
         these are editorial superscriptions that have no counterpart in the quoted content
         and dilute embeddings for Psalm verses.
      2. Curly-brace annotations like {is} or {ashamed: or confounded} —
         these are KJV italics markers indicating words added by translators
         that do not appear in the Hebrew/Greek source.
      3. Citation formulae like "As it is written," that introduce OT
         quotations in Paul's letters but have no counterpart in the OT source.

    This function should be called before embedding so that the model matches
    on actual content rather than translation apparatus or framing language.

    Parameters:
        text (str): Raw verse text, possibly containing KJV annotations.

    Returns:
        str: Text with annotations and citation formulae removed, whitespace normalized.
    """
    # Remove square-bracket headers at the start of verses (Psalm superscriptions,
    # section headings, etc.). These appear as [To the chief Musician, A Psalm of David.]
    # and pollute embeddings with header vocabulary that has no match in NT quotations.
    text = re.sub(r'^\s*\[[^\]]*\]\s*', '', text)

    # Remove curly-brace annotations: {is}, {ashamed: or confounded}, etc.
    text = re.sub(r'\{[^}]*\}', '', text)

    # Remove citation formulae (case-insensitive) from the beginning or anywhere
    lower = text.lower()
    for formula in CITATION_FORMULAE:
        if formula in lower:
            # Find position and remove it (preserve case of surrounding text)
            start = lower.find(formula)
            text = text[:start] + text[start + len(formula):]
            lower = text.lower()

    # Remove leading punctuation artifacts left by stripping (e.g. ", Blessed..." -> "Blessed...")
    text = re.sub(r'^[\s,;:.\-]+', '', text)

    # Normalize whitespace left by removals
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def clean_text(text):
    """
    Clean and normalize a verse text string for lexical comparison.

    Steps applied in order:
      1. Lowercase
      2. Remove embedded standalone verse numbers (digits as whole words)
      3. Strip all punctuation
      4. Normalize runs of whitespace to a single space
      5. Strip leading/trailing whitespace

    Parameters:
        text (str): Raw verse text, e.g. "Paul, a servant of Christ Jesus..."

    Returns:
        str: Cleaned, normalized text suitable for tokenization.
    """
    # Lowercase
    text = text.lower()

    # Remove standalone verse numbers (e.g. "1 Paul" or "14 There is none")
    text = re.sub(r'\b\d+\b', '', text)

    # Remove all punctuation characters
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Collapse all whitespace (spaces, tabs, newlines) to a single space
    text = re.sub(r'\s+', ' ', text)

    # Strip leading and trailing whitespace
    text = text.strip()

    return text


def get_verse_id(book, chapter, verse):
    """
    Build a standardized verse reference string.

    Parameters:
        book (str): Book name, e.g. "Romans" or "Psalms".
        chapter (int): Chapter number.
        verse (int): Verse number.

    Returns:
        str: A reference string in the format "Book chapter:verse", e.g. "Romans 3:10".
    """
    ref = f"{book} {chapter}:{verse}"
    return ref


def tokenize(text):
    """
    Tokenize cleaned text into a list of content words, removing stopwords.

    Splits on whitespace and filters out tokens that are in the STOPWORDS set
    or are fewer than two characters (which tend to be noise after cleaning).

    Parameters:
        text (str): Pre-cleaned text (should already be lowercased and
                    have punctuation stripped).

    Returns:
        list[str]: List of meaningful word tokens for lexical comparison.
    """
    words = text.split()
    tokens = []

    for word in words:
        if word not in STOPWORDS and len(word) > 1:
            tokens.append(word)

    return tokens
