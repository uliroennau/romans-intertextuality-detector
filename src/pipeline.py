"""
pipeline.py

Orchestrates all three stages of the intertextuality detection pipeline:

  Stage 1 (matcher.py)    — Lexical overlap: find OT verses sharing content words
  Stage 2 (retriever.py)  — Semantic retrieval: FAISS nearest-neighbor search
  Stage 3 (classifier.py) — Tier classification: label each result quotation/allusion/echo/none

The IntertextualityPipeline class is the main entry point for the API and scripts.
Initialize it once with pre-loaded data and call run() for each query verse.
"""

import numpy as np

from src.matcher import find_lexical_matches, build_idf_table, idf_weighted_overlap_score
from src.retriever import FAISSRetriever
from src.classifier import TierClassifier, build_features
from src.preprocessor import get_verse_id, strip_kjv_annotations

# Embedder is NOT imported here — that would pull in sentence_transformers/torch
# at module load time, exhausting memory on Render's free tier (512 MB).
# The embedder parameter to __init__ is optional; production always passes None.


class IntertextualityPipeline:
    """
    End-to-end pipeline for detecting Old Testament intertextuality in Romans.

    Combines lexical, semantic, and classification stages to return a ranked,
    tiered list of OT allusion candidates for any given Romans verse text.

    Usage:
        pipeline = IntertextualityPipeline(ot_verses, ot_embeddings)
        results = pipeline.run("For all have sinned and fall short of the glory of God")
    """

    def __init__(self, ot_verses, ot_embeddings, embedder=None, classifier=None):
        """
        Initialize the pipeline with pre-loaded OT verse data and model components.

        The FAISS index is built from ot_embeddings during __init__, so this step
        may take a moment for large corpora. All subsequent run() calls are fast.

        Parameters:
            ot_verses (list[dict]): List of OT verse dicts. Each must have:
                                    book, chapter, verse, text.
            ot_embeddings (np.ndarray): Pre-computed OT embeddings of shape
                                        (len(ot_verses), embedding_dim). The i-th
                                        row must correspond to ot_verses[i].
            embedder (Embedder, optional): Initialized Embedder instance for encoding
                                           query verses. If None, a new one is created.
            classifier (TierClassifier, optional): Trained TierClassifier. If None, a
                                                    new instance is created and the
                                                    heuristic fallback will be used.
        """
        self.ot_verses = ot_verses
        self.ot_embeddings = ot_embeddings

        # embedder is optional. At production runtime embedder=None is passed
        # and query_embedding is provided directly to run(), so the model is
        # never loaded. Locally, pass an initialized Embedder instance.
        self.embedder = embedder

        if classifier is None:
            # TODO: Load a pre-trained classifier from disk once training data is available.
            #       Until then, predict_with_fallback() will be used for all predictions.
            self.classifier = TierClassifier()
        else:
            self.classifier = classifier

        # Build the FAISS index once at init time
        self.retriever = FAISSRetriever()
        self.retriever.build_index(ot_embeddings)

        # Build IDF table for rare-word-weighted lexical scoring
        # This weights shared rare words (e.g. "whosoever") more heavily than
        # common words (e.g. "lord"), improving discrimination between close
        # paraphrases and the actual OT source of a quotation.
        self.idf_table = build_idf_table(ot_verses)

        print(f"Pipeline ready. OT corpus size: {len(ot_verses)} verses.")

    def run(self, romans_verse_text, top_k=10, query_embedding=None):
        """
        Run the full intertextuality detection pipeline for a given Romans verse.

        Stage 1: Compute Jaccard lexical scores for all OT verses (fast, in-memory).
        Stage 2: Embed the query verse and search FAISS for top-k*2 semantic neighbors.
        Stage 3: For each FAISS result, fetch the lexical score, build the feature
                 vector, assign a tier, and compile the final ranked list.

        Results are sorted by semantic_score descending and trimmed to top_k.
        Verses classified as "none" are retained in the output so callers can
        filter them if desired.

        Parameters:
            romans_verse_text (str): The plain text of the Romans verse to analyze.
                                     Should not include the reference prefix.
            top_k (int): Maximum number of results to return. Default is 10.

        Returns:
            list[dict]: Ranked list of OT allusion candidates. Each dict has:
                - ot_ref (str): OT verse reference, e.g. "Psalm 14:1"
                - ot_text (str): Full text of the OT verse
                - tier (str): "quotation", "allusion", "echo", or "none"
                - semantic_score (float): Cosine similarity score (rounded to 4 dp)
                - lexical_score (float): Jaccard overlap score (rounded to 4 dp)
        """
        # ----- Stage 1: Lexical matching over all OT verses -----
        # Use threshold=0.0 to capture all scores; we'll filter by semantic rank later.
        # Also collect top lexical-only matches to inject into the candidate pool,
        # since strong lexical overlap is a reliable quotation signal even when
        # semantic similarity is diluted by surrounding verse context.
        lexical_matches = find_lexical_matches(
            romans_verse_text, self.ot_verses, threshold=0.0
        )

        # Build a lookup dict: ot_ref -> lexical_score for fast access in Stage 3
        lexical_scores_by_ref = {}
        for match in lexical_matches:
            lexical_scores_by_ref[match["ot_ref"]] = match["lexical_score"]

        # Collect index of top lexical matches (threshold 0.15) to force into pool
        # This ensures strongly lexically-matched verses appear even if outside top-100 semantic.
        lexical_candidate_refs = set()
        for match in lexical_matches:
            if match["lexical_score"] >= 0.15:
                lexical_candidate_refs.add(match["ot_ref"])

        # Build ref->index lookup for injecting lexical candidates
        ref_to_idx = {}
        for i, v in enumerate(self.ot_verses):
            ref = get_verse_id(v["book"], v["chapter"], v["verse"])
            ref_to_idx[ref] = i

        # ----- Stage 2: Semantic retrieval via FAISS -----
        query_text_clean = strip_kjv_annotations(romans_verse_text)
        if query_embedding is None:
            if self.embedder is None:
                raise RuntimeError(
                    "No query_embedding provided and no Embedder available. "
                    "Pass a pre-computed query_embedding or initialize the pipeline with an Embedder."
                )
            query_embedding = self.embedder.embed([query_text_clean])[0]
        # Retrieve a large candidate pool (top 100) so that reranking has enough
        # material; quotation targets can appear beyond top-20 in semantic ranking.
        semantic_candidate_count = max(100, top_k * 5)
        semantic_results = self.retriever.search(query_embedding, top_k=semantic_candidate_count)

        # Build a score lookup from semantic results for injected lexical candidates
        idx_to_semantic_score = {}
        for result in semantic_results:
            idx_to_semantic_score[result["index"]] = result["score"]

        # ----- Stage 3: Combine scores, classify tier, and rank -----
        results = []
        seen_refs = set()

        # Process semantic results first
        for result in semantic_results:
            idx = result["index"]
            semantic_score = result["score"]

            # Guard against invalid indices from FAISS
            if idx < 0 or idx >= len(self.ot_verses):
                continue

            verse = self.ot_verses[idx]
            ref = get_verse_id(verse["book"], verse["chapter"], verse["verse"])

            if ref in seen_refs:
                continue
            seen_refs.add(ref)

            lexical_score = lexical_scores_by_ref.get(ref, 0.0)

            # IDF-weighted overlap: rare shared words count more than common ones.
            # This discriminates the true OT source (sharing distinctive vocabulary)
            # from verses that merely share common words like "lord" or "name".
            idf_lex = idf_weighted_overlap_score(
                query_text_clean, verse["text"], self.idf_table
            )

            # Combined score: semantic base + bonus for distinctive word overlap.
            # Clamp idf_lex contribution to prevent it from overwhelming semantic signal.
            combined_score = semantic_score + min(0.4 * idf_lex, 0.25)

            # Use heuristic fallback until trained classifier is available
            tier = self.classifier.predict_with_fallback(lexical_score, semantic_score)

            entry = {
                "ot_ref": ref,
                "ot_text": verse["text"],
                "tier": tier,
                "semantic_score": round(semantic_score, 4),
                "lexical_score": round(lexical_score, 4),
                "combined_score": round(combined_score, 4),
            }
            results.append(entry)

        # Inject high-lexical-overlap candidates that didn't appear in semantic top-100
        for ref in lexical_candidate_refs:
            if ref in seen_refs:
                continue
            idx = ref_to_idx.get(ref)
            if idx is None:
                continue
            seen_refs.add(ref)

            verse = self.ot_verses[idx]
            # Get semantic score by querying the index for this specific verse
            semantic_score = idx_to_semantic_score.get(idx, 0.0)
            if semantic_score == 0.0:
                # Compute actual score for this verse since it wasn't in top-100
                verse_embedding = self.ot_embeddings[idx]
                norm_v = np.linalg.norm(verse_embedding)
                norm_q = np.linalg.norm(query_embedding)
                if norm_v > 0 and norm_q > 0:
                    semantic_score = float(np.dot(verse_embedding, query_embedding) / (norm_v * norm_q))

            lexical_score = lexical_scores_by_ref.get(ref, 0.0)
            idf_lex = idf_weighted_overlap_score(
                query_text_clean, verse["text"], self.idf_table
            )
            combined_score = semantic_score + min(0.4 * idf_lex, 0.25)

            tier = self.classifier.predict_with_fallback(lexical_score, semantic_score)

            entry = {
                "ot_ref": ref,
                "ot_text": verse["text"],
                "tier": tier,
                "semantic_score": round(semantic_score, 4),
                "lexical_score": round(lexical_score, 4),
                "combined_score": round(combined_score, 4),
            }
            results.append(entry)

        # Sort by combined_score descending (boosts lexically+semantically strong matches)
        results.sort(key=lambda x: x["combined_score"], reverse=True)
        results = results[:top_k]

        return results
