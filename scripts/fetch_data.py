"""
fetch_data.py

Instructions and guidance for obtaining biblical verse data for the NT Intertextuality Detector.

ESV (English Standard Version) has copyright restrictions and cannot be distributed
freely. This script does not download data automatically. Instead, it prints clear
step-by-step guidance for three acquisition options, in order of recommendation.

Run this script for instructions:
    python scripts/fetch_data.py
"""


def print_separator():
    """Print a visual separator line."""
    print("=" * 70)


def print_option_1_api_bible():
    """
    Print instructions for obtaining ESV data via the API.Bible free tier.

    API.Bible provides a REST API with free-tier access to many Bible translations
    including the ESV. A free account is required.
    """
    print_separator()
    print("OPTION 1: ESV via API.Bible (recommended — most accurate translation)")
    print_separator()
    print("""
Steps:
  1. Create a free account at https://scripture.api.bible/
  2. Generate an API key from the dashboard.
  3. Find the ESV Bible ID. You can list available Bibles with:
       curl -H "api-key: YOUR_KEY" https://api.scripture.api.bible/v1/bibles
     The ESV ID is typically: f421fe261da7624f-01
  4. For each book, call the chapters/verses endpoint:
       GET /v1/bibles/{bibleId}/chapters/{chapterId}/verses
  5. For each verse, call:
       GET /v1/bibles/{bibleId}/verses/{verseId}?content-type=text&include-notes=false
  6. Format the output and save to data/raw/:
       data/raw/romans_esv.json    — chapters 1–16 only
       data/raw/ot_esv.json        — all 39 OT books

  NOTE: ESV text is copyright © 2001 by Crossway. Confirm that your use case
        complies with their API terms of service before publishing or distributing
        any output that contains ESV text verbatim.
""")


def print_option_2_kjv():
    """
    Print instructions for obtaining KJV data, which is in the public domain.

    The King James Version is public domain in most jurisdictions (originally
    published 1611) and is the most commonly used translation for NLP research
    on biblical texts. The vocabulary is slightly archaic but widely studied.
    """
    print_separator()
    print("OPTION 2: KJV (Public Domain) — Best for open research / redistribution")
    print_separator()
    print("""
The King James Version (KJV) is in the public domain and freely distributable.

  a) Download pre-formatted JSON from GitHub:
       https://github.com/aruljohn/Bible-kjv
     Clone the repo, then convert its format to the required schema (see below).

  b) Download USFM/CSV from eBible.org:
       https://ebible.org/find/details.php?id=eng-kjv
     Select "CSV" or "USFM" format and convert to JSON.

  c) Use the open-source 'bible-corpus' Python package:
       pip install bible-corpus
     Then iterate over books, chapters, and verses programmatically.

  After downloading, convert to the required schema and save:
    data/raw/romans_esv.json   (use romans_kjv.json if you prefer clearer naming)
    data/raw/ot_esv.json       (similarly, ot_kjv.json is fine)

  The code does not enforce ESV specifically — any translation in the correct
  schema will work. Just be consistent (don't mix translations).
""")


def print_option_3_manual():
    """
    Print a note about assembling a small hand-curated dataset for quick testing.
    """
    print_separator()
    print("OPTION 3: Small hand-curated dataset (for quick pipeline testing only)")
    print_separator()
    print("""
If you just want to test that the pipeline runs end-to-end before obtaining
the full corpus, you can create a minimal JSON file by hand with 10–20 verses.

Recommended verses to include for meaningful testing:
  Romans:  1:17, 3:10, 3:23, 4:3, 5:12, 8:28, 9:33, 10:11, 11:26, 15:3
  OT:
    Habakkuk 2:4   ("the righteous shall live by his faith")
    Psalm 14:1     ("there is none who does good")
    Psalm 53:1     ("there is none who does good")
    Isaiah 28:16   ("he who believes will not be in haste")
    Genesis 15:6   ("he believed God, and it was counted to him as righteousness")
    Isaiah 59:20   ("a Redeemer will come to Zion")

Save 5–10 Romans verses to data/raw/romans_esv.json and
the corresponding OT verses to data/raw/ot_esv.json.
""")


def print_schema():
    """
    Print a reminder of the required JSON schema for verse data files.
    """
    print_separator()
    print("REQUIRED JSON SCHEMA (both romans_esv.json and ot_esv.json)")
    print_separator()
    print("""
[
  {
    "book":    "Romans",                    // string — full book name, no abbreviations
    "chapter": 1,                           // integer — chapter number (1-indexed)
    "verse":   17,                          // integer — verse number (1-indexed)
    "text":    "For in it the righteousness of God is revealed..."
                                            // string — verse text only, no reference prefix
  },
  ...
]

For ground_truth.json schema, see data/README.md.

After saving data files, run:
    python scripts/build_embeddings.py
""")


if __name__ == "__main__":
    print()
    print("NT Intertextuality Detector — Data Acquisition Guide")
    print()
    print_option_1_api_bible()
    print_option_2_kjv()
    print_option_3_manual()
    print_schema()
    print_separator()
    print("Next: python scripts/build_embeddings.py")
    print_separator()
    print()
