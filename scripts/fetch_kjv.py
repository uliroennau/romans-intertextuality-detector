"""
fetch_kjv.py

Downloads the complete King James Version (public domain) from the
scrollmapper/bible_databases GitHub repository and writes:

  data/raw/romans_esv.json  — all 433 verses of Romans (KJV)
  data/raw/ot_esv.json      — all ~23,000 OT verses (KJV)

Run:
    python scripts/fetch_kjv.py

No API key required. Requires an internet connection (~2 MB download).
The files are named *_esv.json for compatibility with the rest of the
pipeline — the text is KJV but the schema is identical.
"""

import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KJV_URL = (
    "https://raw.githubusercontent.com/thiagobodruk/"
    "bible/master/json/en_kjv.json"
)

ROMANS_OUT = os.path.join("data", "raw", "romans_esv.json")
OT_OUT = os.path.join("data", "raw", "ot_esv.json")

# Standard Bible book names indexed by their 1-based book number.
# Books 1-39 are the Old Testament; books 40-66 are the New Testament.
BOOK_NAMES = {
    1:  "Genesis",
    2:  "Exodus",
    3:  "Leviticus",
    4:  "Numbers",
    5:  "Deuteronomy",
    6:  "Joshua",
    7:  "Judges",
    8:  "Ruth",
    9:  "1 Samuel",
    10: "2 Samuel",
    11: "1 Kings",
    12: "2 Kings",
    13: "1 Chronicles",
    14: "2 Chronicles",
    15: "Ezra",
    16: "Nehemiah",
    17: "Esther",
    18: "Job",
    19: "Psalms",
    20: "Proverbs",
    21: "Ecclesiastes",
    22: "Song of Solomon",
    23: "Isaiah",
    24: "Jeremiah",
    25: "Lamentations",
    26: "Ezekiel",
    27: "Daniel",
    28: "Hosea",
    29: "Joel",
    30: "Amos",
    31: "Obadiah",
    32: "Jonah",
    33: "Micah",
    34: "Nahum",
    35: "Habakkuk",
    36: "Zephaniah",
    37: "Haggai",
    38: "Zechariah",
    39: "Malachi",
    40: "Matthew",
    41: "Mark",
    42: "Luke",
    43: "John",
    44: "Acts",
    45: "Romans",
    46: "1 Corinthians",
    47: "2 Corinthians",
    48: "Galatians",
    49: "Ephesians",
    50: "Philippians",
    51: "Colossians",
    52: "1 Thessalonians",
    53: "2 Thessalonians",
    54: "1 Timothy",
    55: "2 Timothy",
    56: "Titus",
    57: "Philemon",
    58: "Hebrews",
    59: "James",
    60: "1 Peter",
    61: "2 Peter",
    62: "1 John",
    63: "2 John",
    64: "3 John",
    65: "Jude",
    66: "Revelation",
}

ROMANS_BOOK_NUMBER = 45
OT_BOOK_RANGE = range(1, 40)  # books 1–39 inclusive


def download_kjv():
    """
    Download the KJV JSON file from GitHub and return the parsed data.

    The thiagobodruk/bible format is a JSON array of book objects:
      [ { "abbrev": "gn", "book": "Genesis", "chapters": [ [...], [...] ] }, ... ]
    Books appear in canonical order (Genesis first, Revelation last).
    Each chapter is an array of verse strings (0-indexed, so chapter[0] = verse 1).

    Returns:
        list[dict]: List of book objects, each with 'book' and 'chapters' keys.
    """
    print(f"Downloading KJV from:\n  {KJV_URL}\n")
    with urllib.request.urlopen(KJV_URL) as response:
        raw = response.read().decode("utf-8-sig")
    books = json.loads(raw)
    print(f"Downloaded {len(books)} books.")
    return books


def extract_verses(books):
    """
    Flatten the nested book/chapter/verse structure into a list of verse dicts.

    Parameters:
        books (list[dict]): List of book objects from download_kjv().

    Returns:
        tuple[list[dict], list[dict]]: (ot_verses, romans_verses), each a list
            of dicts with keys: book, chapter, verse, text.
    """
    ot_verses = []
    romans_verses = []

    # Books are 0-indexed in the array; book number = index + 1
    for book_index, book_obj in enumerate(books):
        book_number = book_index + 1
        book_name = BOOK_NAMES.get(book_number, book_obj.get("book", f"Book{book_number}"))
        chapters = book_obj["chapters"]

        for chapter_index, chapter_verses in enumerate(chapters):
            chapter_number = chapter_index + 1

            for verse_index, text in enumerate(chapter_verses):
                verse_number = verse_index + 1
                verse = {
                    "book": book_name,
                    "chapter": chapter_number,
                    "verse": verse_number,
                    "text": text,
                }

                if book_number in OT_BOOK_RANGE:
                    ot_verses.append(verse)
                elif book_number == ROMANS_BOOK_NUMBER:
                    romans_verses.append(verse)

    return ot_verses, romans_verses


def fetch_kjv():
    """
    Main function: download KJV, split into OT and Romans, write both files.
    """
    books = download_kjv()
    ot_verses, romans_verses = extract_verses(books)

    print(f"OT verses:     {len(ot_verses)}")
    print(f"Romans verses: {len(romans_verses)}")

    os.makedirs(os.path.join("data", "raw"), exist_ok=True)

    print(f"\nWriting {OT_OUT} ...")
    with open(OT_OUT, "w", encoding="utf-8") as f:
        json.dump(ot_verses, f, ensure_ascii=False, indent=2)
    print("Done.")

    print(f"Writing {ROMANS_OUT} ...")
    with open(ROMANS_OUT, "w", encoding="utf-8") as f:
        json.dump(romans_verses, f, ensure_ascii=False, indent=2)
    print("Done.")

    print(f"\nAll data written. Next step:")
    print(f"  python scripts/build_embeddings.py")


if __name__ == "__main__":
    fetch_kjv()
