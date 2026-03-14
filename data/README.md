# Data Directory

This directory holds all verse data for the NT Intertextuality Detector.

## Directory Structure

```
data/
├── raw/
│   ├── romans_esv.json     # Verses from Romans (ESV or KJV)
│   ├── ot_esv.json         # All Old Testament verses (ESV or KJV)
│   └── ground_truth.json   # Known allusions used for evaluation
└── processed/
    ├── romans_embeddings.npy  # Dense embeddings for Romans verses (generated)
    └── ot_embeddings.npy      # Dense embeddings for OT verses (generated)
```

## Populating the Data

See `scripts/fetch_data.py` for detailed instructions on obtaining verse data.
Run it with: `python scripts/fetch_data.py`

**Short version:**
- ESV requires a free API.Bible account (copyright-restricted for redistribution)
- KJV is public domain and can be downloaded from GitHub or eBible.org
- After downloading, convert to the schema below and place files in `data/raw/`

---

## JSON Schemas

### romans_esv.json and ot_esv.json

Both files share the same schema — a JSON array of verse objects:

```json
[
  {
    "book":    "Romans",
    "chapter": 1,
    "verse":   1,
    "text":    "Paul, a servant of Christ Jesus, called to be an apostle..."
  },
  {
    "book":    "Romans",
    "chapter": 1,
    "verse":   2,
    "text":    "which he promised beforehand through his prophets..."
  }
]
```

**Field descriptions:**
| Field     | Type    | Description                                     |
|-----------|---------|-------------------------------------------------|
| `book`    | string  | Full book name, e.g. `"Romans"` or `"Psalms"`  |
| `chapter` | integer | Chapter number (1-indexed)                      |
| `verse`   | integer | Verse number (1-indexed)                        |
| `text`    | string  | Verse text without any embedded reference prefix|

**Important:** Do not include verse reference prefixes in `text`
(e.g. do NOT write `"1:1 Paul, a servant..."` — just `"Paul, a servant..."`).

---

### ground_truth.json

A JSON array of known allusion/quotation records, used for evaluation:

```json
[
  {
    "romans_ref": "Romans 3:10",
    "ot_ref":     "Psalm 14:1",
    "tier":       "quotation",
    "source":     "NA28"
  },
  {
    "romans_ref": "Romans 1:17",
    "ot_ref":     "Habakkuk 2:4",
    "tier":       "quotation",
    "source":     "NA28"
  },
  {
    "romans_ref": "Romans 9:33",
    "ot_ref":     "Isaiah 28:16",
    "tier":       "allusion",
    "source":     "UBS5"
  }
]
```

**Field descriptions:**
| Field        | Type   | Description                                                   |
|--------------|--------|---------------------------------------------------------------|
| `romans_ref` | string | Romans verse in format `"Romans {chapter}:{verse}"`          |
| `ot_ref`     | string | OT verse in format `"{Book} {chapter}:{verse}"`              |
| `tier`       | string | One of: `"quotation"`, `"allusion"`, `"echo"`                |
| `source`     | string | Scholarly apparatus used (e.g. `"NA28"`, `"UBS5"`, `"manual"`) |

**Recommended sources for ground truth data:**
- Nestle-Aland 28th edition (NA28) appendix of OT quotations/allusions
- UBS Greek New Testament 5th edition (UBS5) OT cross-references
- Richard Hays, *Echoes of Scripture in the Letters of Paul* (1989)
- Christopher Stanley, *Arguing with Scripture* (2004)

---

## processed/

The `.npy` files in `processed/` are generated automatically. Do not edit them manually.

- Run `python scripts/build_embeddings.py` to generate `ot_embeddings.npy`
- Romans embeddings are generated on-the-fly during search (or can be pre-built similarly)
