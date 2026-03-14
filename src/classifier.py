"""
classifier.py

Stage 3 of the intertextuality pipeline: SVM-based reranker and tier labeler.

Combines lexical and semantic scores into feature vectors and classifies each
candidate match into one of four confidence tiers:

  quotation  — Paul is directly quoting the OT passage (verbatim or near-verbatim)
  allusion   — Paul is clearly invoking an OT passage without quoting it directly
  echo       — A possible but indirect resonance with OT language or theme
  none       — No meaningful intertextual relationship detected

When the SVM has not been trained (i.e. no labeled training data is available yet),
predict_with_fallback() provides a rule-based heuristic for use during development.
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


# Valid tier labels in descending order of confidence
TIERS = ["quotation", "allusion", "echo", "none"]


def build_features(lexical_score, semantic_score):
    """
    Assemble a feature vector from lexical and semantic similarity scores.

    Currently uses two features. Additional features can be added here as the
    project matures (e.g. rare-word overlap, named-entity overlap, syntactic
    similarity, or word-order preservation score).

    Parameters:
        lexical_score (float): Jaccard content-word overlap score from Stage 1.
                               Range: [0.0, 1.0].
        semantic_score (float): Cosine similarity score from FAISS Stage 2.
                                Range: [-1.0, 1.0], typically [0.0, 1.0] in practice.

    Returns:
        np.ndarray: A 1D float32 feature vector of shape (2,).
    """
    # TODO: Extend with additional features once labeled training data is available:
    #   - rare_word_overlap: Jaccard over words with corpus frequency < threshold
    #   - named_entity_overlap: proportion of shared named entities (people, places)
    #   - word_order_score: longest common subsequence ratio
    #   - tier_prior: base rate of each tier for this Romans verse (from NA28 data)
    features = np.array([lexical_score, semantic_score], dtype=np.float32)
    return features


class TierClassifier:
    """
    SVM-based classifier that assigns a confidence tier to each candidate allusion.

    Uses an RBF-kernel SVM (SVC) with StandardScaler normalization.
    Trained on manually labeled (feature, tier) pairs derived from ground_truth.json
    and the pipeline scores for those known allusions.

    Until training data is available, use predict_with_fallback() instead of predict().
    """

    def __init__(self):
        """
        Initialize the TierClassifier with an untrained SVM and scaler.

        The is_trained flag is set to False until train() is called successfully.
        """
        self.model = SVC(kernel="rbf", probability=True, class_weight="balanced")
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(self, X, y):
        """
        Train the SVM classifier on labeled feature vectors.

        Fits the StandardScaler on X and then trains the SVM on the scaled features.
        Sets is_trained = True on success.

        Parameters:
            X (list[np.ndarray] or np.ndarray): Feature vectors of shape
                                                (n_samples, n_features).
            y (list[str]): Tier label for each sample. Each value must be
                           one of the strings in TIERS.

        Raises:
            ValueError: If y contains labels not found in TIERS.
        """
        for label in y:
            if label not in TIERS:
                raise ValueError(
                    f"Invalid tier label '{label}'. Must be one of: {TIERS}"
                )

        X = np.array(X, dtype=np.float32)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True

        print(f"TierClassifier trained on {len(y)} samples.")

    def predict(self, X):
        """
        Predict tier labels for a list of feature vectors.

        Parameters:
            X (list[np.ndarray] or np.ndarray): Feature vectors of shape
                                                (n_samples, n_features).

        Returns:
            list[str]: Predicted tier label for each input vector.
                       Each value is one of the strings in TIERS.

        Raises:
            RuntimeError: If the classifier has not been trained yet.
                          Use predict_with_fallback() as an alternative.
        """
        if not self.is_trained:
            # TODO: Add model persistence (joblib.dump / joblib.load) so a trained
            #       model can be saved to disk and loaded here automatically.
            raise RuntimeError(
                "TierClassifier has not been trained. "
                "Call train() with labeled examples, or use predict_with_fallback() "
                "for rule-based tier assignment during development."
            )

        X = np.array(X, dtype=np.float32)
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)

        result = []
        for label in predictions:
            result.append(label)

        return result

    def predict_with_fallback(self, lexical_score, semantic_score):
        """
        Assign a tier using rule-based heuristics when the model is not trained.

        Thresholds were set conservatively based on typical score distributions
        observed in pilot testing. They should be replaced by the trained SVM
        as soon as labeled training data is available.

        Priority order: quotation > allusion > echo > none.

        Parameters:
            lexical_score (float): Jaccard content-word overlap from Stage 1.
            semantic_score (float): Cosine similarity from FAISS Stage 2.

        Returns:
            str: One of "quotation", "allusion", "echo", or "none".
        """
        # TODO: Replace this fallback with the trained SVM. To generate training data:
        #   1. Populate ground_truth.json with known allusions from NA28/UBS5
        #   2. Run the pipeline on each Romans verse to get lexical + semantic scores
        #   3. Use those (score, tier) pairs as training examples for train()

        # Tier 1 — Quotation: very high semantic similarity (near-verbatim match)
        # OR strong semantic + strong lexical overlap (clear direct quotation).
        # Thresholds calibrated on known NT quotations from ground_truth.json.
        #
        # Rule 1: near-verbatim (semantic >= 0.90) — e.g. Ps 44:22 for Romans 8:36
        # Rule 2: strong semantic AND distinctive lexical overlap — covers direct
        #          quotations where verse content is longer than the quoted portion
        #          (e.g. Habakkuk 2:4: sem=0.78, lex=0.27; Joel 2:32: sem=0.70, lex=0.27)
        # Rule 3: very high lexical + good semantic — e.g. Genesis 15:6: lex=0.43
        if semantic_score >= 0.90:
            tier = "quotation"
        elif semantic_score >= 0.70 and lexical_score >= 0.15:
            tier = "quotation"
        elif lexical_score >= 0.40 and semantic_score >= 0.65:
            tier = "quotation"
        # Tier 2 — Allusion: meaningful semantic similarity with some lexical overlap,
        # OR high semantic without strong lexical (thematic parallel).
        elif lexical_score >= 0.15 or semantic_score >= 0.65:
            tier = "allusion"
        # Tier 3 — Echo: weaker semantic resonance with OT themes
        elif semantic_score >= 0.45:
            tier = "echo"
        else:
            tier = "none"

        return tier
