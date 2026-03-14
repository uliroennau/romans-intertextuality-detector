"""
evaluate.py

Evaluates the intertextuality pipeline against ground truth data.

For each Romans verse that has at least one ground truth entry in ground_truth.json,
runs the pipeline and computes precision@k, recall@k, and F1@k for k = 5 and k = 10.
Prints a summary table at the end.

Prerequisites:
  - data/raw/romans_esv.json populated
  - data/raw/ot_esv.json populated
  - data/processed/ot_embeddings.npy generated (run scripts/build_embeddings.py)
  - data/raw/ground_truth.json populated with known allusions

Run:
    python scripts/evaluate.py
"""

import os
import sys

# Allow imports from the project root when running this script directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_verses, load_ground_truth
from src.embedder import Embedder
from src.pipeline import IntertextualityPipeline


# File paths relative to project root
ROMANS_VERSES_PATH = os.path.join("data", "raw", "romans_esv.json")
OT_VERSES_PATH = os.path.join("data", "raw", "ot_esv.json")
OT_EMBEDDINGS_PATH = os.path.join("data", "processed", "ot_embeddings.npy")
GROUND_TRUTH_PATH = os.path.join("data", "raw", "ground_truth.json")

# Evaluation cutoffs
K_VALUES = [5, 10]


def precision_at_k(predicted_refs, relevant_refs, k):
    """
    Compute precision@k: what fraction of the top-k predictions are relevant?

    Parameters:
        predicted_refs (list[str]): Ordered list of predicted OT references,
                                    most confident first.
        relevant_refs (set[str]): Set of ground truth OT references for this query.
        k (int): Rank cutoff.

    Returns:
        float: Precision at rank k, in [0.0, 1.0].
    """
    top_k = predicted_refs[:k]
    hits = 0
    for ref in top_k:
        if ref in relevant_refs:
            hits += 1
    if k == 0:
        return 0.0
    return hits / k


def recall_at_k(predicted_refs, relevant_refs, k):
    """
    Compute recall@k: what fraction of all relevant items appear in the top-k?

    Parameters:
        predicted_refs (list[str]): Ordered list of predicted OT references.
        relevant_refs (set[str]): Set of ground truth OT references for this query.
        k (int): Rank cutoff.

    Returns:
        float: Recall at rank k, in [0.0, 1.0].
               Returns 0.0 if relevant_refs is empty.
    """
    if len(relevant_refs) == 0:
        return 0.0
    top_k = predicted_refs[:k]
    hits = 0
    for ref in top_k:
        if ref in relevant_refs:
            hits += 1
    return hits / len(relevant_refs)


def f1_score(precision, recall):
    """
    Compute the F1 score from precision and recall.

    Parameters:
        precision (float): Precision value.
        recall (float): Recall value.

    Returns:
        float: F1 score in [0.0, 1.0]. Returns 0.0 if both are zero.
    """
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def check_required_files():
    """
    Verify that all required data files exist before proceeding.

    Exits with a descriptive error message if any file is missing.
    """
    required = [
        (ROMANS_VERSES_PATH, "Romans verse data"),
        (OT_VERSES_PATH, "OT verse data"),
        (OT_EMBEDDINGS_PATH, "OT embeddings — run scripts/build_embeddings.py first"),
        (GROUND_TRUTH_PATH, "Ground truth allusions"),
    ]
    missing = []
    for path, description in required:
        if not os.path.exists(path):
            missing.append(f"  - {path}  ({description})")

    if missing:
        print("ERROR: The following required files are missing:")
        for msg in missing:
            print(msg)
        print("\nSee data/README.md and scripts/fetch_data.py for setup instructions.")
        sys.exit(1)


def evaluate():
    """
    Main evaluation function.

    Loads all data and models, runs the pipeline for each Romans verse that has
    ground truth entries, accumulates precision/recall/F1 for each k, and prints
    a summary table.

    TODO: Once the TierClassifier is trained, pass it to IntertextualityPipeline here
          to evaluate the effect of SVM reranking on retrieval quality.
    """
    check_required_files()

    print("Loading verse data...")
    romans_verses = load_verses(ROMANS_VERSES_PATH)
    ot_verses = load_verses(OT_VERSES_PATH)

    print("Loading ground truth...")
    ground_truth = load_ground_truth(GROUND_TRUTH_PATH)

    if len(ground_truth) == 0:
        print("\nWARNING: ground_truth.json is empty. Nothing to evaluate.")
        print("Populate it with known allusions. See data/README.md for the schema.")
        sys.exit(0)

    print("Loading embeddings and initializing pipeline...")
    embedder = Embedder()
    ot_embeddings = embedder.load_embeddings(OT_EMBEDDINGS_PATH)

    pipeline = IntertextualityPipeline(
        ot_verses=ot_verses,
        ot_embeddings=ot_embeddings,
        embedder=embedder,
    )

    # Group ground truth by Romans reference: { "Romans 3:10" -> {"Psalm 14:1", ...} }
    gt_by_ref = {}
    for record in ground_truth:
        romans_ref = record["romans_ref"]
        if romans_ref not in gt_by_ref:
            gt_by_ref[romans_ref] = set()
        gt_by_ref[romans_ref].add(record["ot_ref"])

    # Build lookup: Romans ref -> verse text
    romans_text_by_ref = {}
    for verse in romans_verses:
        ref = f"{verse['book']} {verse['chapter']}:{verse['verse']}"
        romans_text_by_ref[ref] = verse["text"]

    # Accumulate scores per k
    scores_by_k = {}
    for k in K_VALUES:
        scores_by_k[k] = {"precision": [], "recall": [], "f1": []}

    num_evaluated = 0
    num_skipped = 0

    print(f"\nEvaluating {len(gt_by_ref)} unique Romans references from ground truth...\n")

    for romans_ref in sorted(gt_by_ref.keys()):
        relevant_refs = gt_by_ref[romans_ref]

        if romans_ref not in romans_text_by_ref:
            print(f"  SKIP '{romans_ref}' — not found in romans_esv.json")
            num_skipped += 1
            continue

        verse_text = romans_text_by_ref[romans_ref]
        max_k = max(K_VALUES)
        pipeline_results = pipeline.run(verse_text, top_k=max_k)

        predicted_refs = []
        for result in pipeline_results:
            predicted_refs.append(result["ot_ref"])

        for k in K_VALUES:
            p = precision_at_k(predicted_refs, relevant_refs, k)
            r = recall_at_k(predicted_refs, relevant_refs, k)
            f = f1_score(p, r)
            scores_by_k[k]["precision"].append(p)
            scores_by_k[k]["recall"].append(r)
            scores_by_k[k]["f1"].append(f)

        num_evaluated += 1

    # Print summary table
    print("\n" + "=" * 56)
    print(f"  Evaluation Results  ({num_evaluated} verses evaluated, {num_skipped} skipped)")
    print("=" * 56)
    print(f"  {'k':>4} | {'P@k':>10} | {'R@k':>10} | {'F1@k':>10}")
    print("  " + "-" * 52)

    for k in K_VALUES:
        entries_p = scores_by_k[k]["precision"]
        entries_r = scores_by_k[k]["recall"]
        entries_f = scores_by_k[k]["f1"]

        if len(entries_p) == 0:
            print(f"  {k:>4} | {'N/A':>10} | {'N/A':>10} | {'N/A':>10}")
            continue

        avg_p = sum(entries_p) / len(entries_p)
        avg_r = sum(entries_r) / len(entries_r)
        avg_f = sum(entries_f) / len(entries_f)
        print(f"  {k:>4} | {avg_p:>10.4f} | {avg_r:>10.4f} | {avg_f:>10.4f}")

    print("=" * 56)
    print()


if __name__ == "__main__":
    evaluate()
