"""
diagnose.py

Comprehensive diagnostic script for the NT Intertextuality Detector.
Tests all 9 ground truth pairs and reports rankings, scores, and failure patterns.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_verses
from src.embedder import Embedder
from src.pipeline import IntertextualityPipeline
from src.preprocessor import strip_kjv_annotations, clean_text, tokenize
from src.matcher import lexical_overlap_score

# Ground truth: Romans verse -> expected OT sources
GROUND_TRUTH = [
    {
        "romans_ref": "Romans 1:17",
        "ot_refs": ["Habakkuk 2:4"],
        "description": "righteous shall live by faith",
    },
    {
        "romans_ref": "Romans 3:10",
        # Corpus uses "Psalms" (plural), not "Psalm"
        "ot_refs": ["Psalms 14:1", "Psalms 53:1"],
        "description": "none is righteous",
    },
    {
        "romans_ref": "Romans 4:3",
        "ot_refs": ["Genesis 15:6"],
        "description": "Abraham believed God...righteousness",
    },
    {
        "romans_ref": "Romans 4:7",
        "ot_refs": ["Psalms 32:1"],
        "description": "blessed...transgression forgiven",
    },
    {
        "romans_ref": "Romans 8:36",
        "ot_refs": ["Psalms 44:22"],
        "description": "killed all the day long...sheep",
    },
    {
        "romans_ref": "Romans 9:33",
        "ot_refs": ["Isaiah 8:14", "Isaiah 28:16"],
        "description": "stone of stumbling/rock of offence",
    },
    {
        "romans_ref": "Romans 10:13",
        "ot_refs": ["Joel 2:32"],
        "description": "calls on the name of the Lord",
    },
    {
        "romans_ref": "Romans 11:26",
        "ot_refs": ["Isaiah 59:20"],
        "description": "Deliverer/Redeemer will come to Zion",
    },
    {
        "romans_ref": "Romans 15:3",
        "ot_refs": ["Psalms 69:9"],
        "description": "reproaches fell on me",
    },
]

TOP_K_SEARCH = 50  # Search top 50 to diagnose rank


def find_verse_text(verses, ref):
    """Look up a verse text by reference string."""
    parts = ref.split()
    # Handle multi-word book names like "1 Kings"
    if len(parts) == 2:
        book = parts[0]
        ch_v = parts[1]
    else:
        book = " ".join(parts[:-1])
        ch_v = parts[-1]

    chapter, verse = ch_v.split(":")
    chapter = int(chapter)
    verse = int(verse)

    for v in verses:
        if v["book"] == book and v["chapter"] == chapter and v["verse"] == verse:
            return v["text"]
    return None


def run_diagnostic(pipeline, ot_verses, romans_verses, top_k=50):
    """Run all ground truth pairs and return results."""
    results_summary = []

    for gt in GROUND_TRUTH:
        romans_ref = gt["romans_ref"]
        expected_ot_refs = gt["ot_refs"]
        description = gt["description"]

        # Find Romans verse text
        romans_text = find_verse_text(romans_verses, romans_ref)
        if romans_text is None:
            print(f"WARNING: Could not find {romans_ref} in Romans corpus")
            continue

        print(f"\n{'='*70}")
        print(f"Query: {romans_ref}")
        print(f"Text:  {romans_text}")
        print(f"Expected: {', '.join(expected_ot_refs)}")
        print(f"Description: {description}")

        # Strip citation formulae and show what gets embedded
        cleaned = strip_kjv_annotations(romans_text)
        print(f"After strip_kjv_annotations: {cleaned}")

        # Show the actual text of expected OT verses
        print("\nExpected OT verse texts:")
        for ot_ref in expected_ot_refs:
            ot_text = find_verse_text(ot_verses, ot_ref)
            if ot_text:
                print(f"  {ot_ref}: {ot_text}")
                # Show lexical overlap
                lex_score = lexical_overlap_score(romans_text, ot_text)
                print(f"  Lexical overlap score: {lex_score:.4f}")
                tokens_romans = set(tokenize(clean_text(romans_text)))
                tokens_ot = set(tokenize(clean_text(ot_text)))
                print(f"  Shared tokens: {tokens_romans & tokens_ot}")
            else:
                print(f"  {ot_ref}: NOT FOUND in corpus")

        # Run pipeline with large top_k
        pipeline_results = pipeline.run(romans_text, top_k=top_k)

        # Check rank of expected verses
        print(f"\nTop-5 results from pipeline:")
        for i, r in enumerate(pipeline_results[:5]):
            print(f"  #{i+1}: {r['ot_ref']} (semantic={r['semantic_score']:.4f}, "
                  f"lexical={r['lexical_score']:.4f}, tier={r['tier']})")
            print(f"        {r['ot_text'][:80]}...")

        # Find rank of expected verses
        found_ranks = {}
        for expected_ref in expected_ot_refs:
            found_ranks[expected_ref] = None
            for rank, r in enumerate(pipeline_results, start=1):
                if r["ot_ref"] == expected_ref:
                    found_ranks[expected_ref] = {
                        "rank": rank,
                        "semantic_score": r["semantic_score"],
                        "lexical_score": r["lexical_score"],
                        "tier": r["tier"],
                    }
                    break

        print(f"\nExpected verse rankings (in top-{top_k}):")
        all_found_in_top5 = True
        for ref, info in found_ranks.items():
            if info:
                print(f"  {ref}: rank={info['rank']}, sem={info['semantic_score']:.4f}, "
                      f"lex={info['lexical_score']:.4f}, tier={info['tier']}")
                if info["rank"] > 5:
                    all_found_in_top5 = False
            else:
                print(f"  {ref}: NOT IN TOP-{top_k}")
                all_found_in_top5 = False

        results_summary.append({
            "romans_ref": romans_ref,
            "description": description,
            "expected_ot_refs": expected_ot_refs,
            "found_ranks": found_ranks,
            "top5_refs": [r["ot_ref"] for r in pipeline_results[:5]],
            "all_found_in_top5": all_found_in_top5,
        })

    return results_summary


def print_summary(results_summary):
    """Print a concise summary table."""
    print("\n\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    top5_count = 0
    for res in results_summary:
        # Count how many expected refs are in top-5
        any_top5 = False
        rank_strs = []
        for ref, info in res["found_ranks"].items():
            if info:
                rank_strs.append(f"{ref}=#{info['rank']}")
                if info["rank"] <= 5:
                    any_top5 = True
            else:
                rank_strs.append(f"{ref}=NOT FOUND")

        status = "PASS" if any_top5 else "FAIL"
        if any_top5:
            top5_count += 1
        print(f"[{status}] {res['romans_ref']} ({res['description'][:30]}): "
              f"{', '.join(rank_strs)}")

    print(f"\n{top5_count}/{len(results_summary)} pairs have at least one expected verse in top-5")


def main():
    print("Loading OT verses and embeddings...")
    ot_verses = load_verses("data/raw/ot_esv.json")
    ot_embeddings = np.load("data/processed/ot_embeddings.npy")
    romans_verses = load_verses("data/raw/romans_esv.json")

    print(f"OT corpus: {len(ot_verses)} verses")
    print(f"Romans corpus: {len(romans_verses)} verses")
    print(f"Embeddings shape: {ot_embeddings.shape}")

    print("\nInitializing pipeline...")
    embedder = Embedder()
    pipeline = IntertextualityPipeline(ot_verses, ot_embeddings, embedder=embedder)

    results_summary = run_diagnostic(pipeline, ot_verses, romans_verses, top_k=TOP_K_SEARCH)
    print_summary(results_summary)


if __name__ == "__main__":
    main()
