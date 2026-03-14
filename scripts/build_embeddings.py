"""
build_embeddings.py

Generates dense vector embeddings for all Old Testament verses and saves
the result to data/processed/ot_embeddings.npy.

Run this script after populating data/raw/ot_esv.json with verse data:
    python scripts/build_embeddings.py

The output file is required before starting the API server or running evaluate.py.
Embeddings are generated in batches with a tqdm progress bar.
"""

import os
import sys

import numpy as np
from tqdm import tqdm

# Allow imports from the project root when running this script directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_verses
from src.embedder import Embedder
from src.preprocessor import strip_kjv_annotations


# File paths relative to project root
OT_VERSES_PATH = os.path.join("data", "raw", "ot_esv.json")
OUTPUT_PATH = os.path.join("data", "processed", "ot_embeddings.npy")

# Number of verses to embed in a single forward pass.
# Reduce this if you encounter out-of-memory errors.
BATCH_SIZE = 64


def build_embeddings():
    """
    Main function: load OT verses, embed them in batches, and save the result.

    Steps:
      1. Load all OT verses from OT_VERSES_PATH.
      2. Extract the text field from each verse.
      3. Initialize the Embedder and embed texts in batches of BATCH_SIZE.
      4. Stack all batch embeddings into a single array.
      5. Save the array to OUTPUT_PATH using numpy.save.

    The resulting .npy file has shape (num_verses, embedding_dim) and dtype float32.
    The i-th row corresponds to the i-th verse in ot_esv.json, preserving order.
    """
    print(f"Loading OT verses from: {OT_VERSES_PATH}")

    if not os.path.exists(OT_VERSES_PATH):
        print(f"\nERROR: File not found: {OT_VERSES_PATH}")
        print("Please populate OT verse data first.")
        print("Run:  python scripts/fetch_data.py  for instructions.")
        sys.exit(1)

    verses = load_verses(OT_VERSES_PATH)
    num_verses = len(verses)

    if num_verses == 0:
        print("\nERROR: ot_esv.json is empty. Populate it with OT verse data first.")
        print("Run:  python scripts/fetch_data.py  for instructions.")
        sys.exit(1)

    print(f"Loaded {num_verses} OT verses.")

    # Extract and clean each verse text.
    # strip_kjv_annotations removes {italics} markers and translator notes
    # so the model embeds actual content rather than KJV apparatus.
    texts = []
    for verse in verses:
        texts.append(strip_kjv_annotations(verse["text"]))

    print(f"\nInitializing sentence-transformers model...")
    embedder = Embedder()

    print(f"\nEmbedding {num_verses} verses in batches of {BATCH_SIZE}...")
    num_batches = (num_verses + BATCH_SIZE - 1) // BATCH_SIZE
    all_batch_embeddings = []

    for i in tqdm(range(num_batches), desc="Embedding OT verses", unit="batch"):
        start = i * BATCH_SIZE
        end = start + BATCH_SIZE
        batch_texts = texts[start:end]
        batch_embeddings = embedder.embed(batch_texts)
        all_batch_embeddings.append(batch_embeddings)

    # Stack all batches into one contiguous array
    all_embeddings = np.vstack(all_batch_embeddings)

    print(f"\nEmbedding complete.")
    print(f"  Shape:  {all_embeddings.shape}")
    print(f"  Dtype:  {all_embeddings.dtype}")

    # Ensure the output directory exists
    output_dir = os.path.dirname(OUTPUT_PATH)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"  Created directory: {output_dir}")

    embedder.save_embeddings(all_embeddings, OUTPUT_PATH)

    print(f"\nDone. OT embeddings saved to: {OUTPUT_PATH}")
    print(f"\nNext step: start the API server with:")
    print(f"  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    build_embeddings()
