"""
retriever.py

Stage 2 of the intertextuality pipeline: cosine similarity search over
Old Testament verse embeddings using NumPy matrix multiplication.

Vectors are L2-normalized at index-build time so that a dot product at
query time is equivalent to cosine similarity. For a corpus of ~23,000
verses this is fast enough that no approximate-search library is needed.

The public interface (build_index / search) is identical to the previous
FAISS-backed version, so no other module needs to change.
"""

import numpy as np


class FAISSRetriever:
    """
    Cosine similarity retriever backed by a normalized NumPy embedding matrix.

    Despite the class name (kept for interface compatibility), this
    implementation uses NumPy matrix multiplication rather than FAISS,
    which avoids native-library segfaults on Apple Silicon macOS.

    Intended workflow:
      1. Call build_index(ot_embeddings) once to store and normalize all OT vectors.
      2. Call search(query_embedding, top_k) for each Romans verse query.
    """

    def __init__(self):
        """
        Initialize the retriever with an empty index.
        """
        self.index_matrix = None   # shape: (num_verses, embedding_dim), L2-normalized
        self.embedding_dim = None

    def build_index(self, embeddings):
        """
        Store and L2-normalize the OT verse embedding matrix.

        Each row is divided by its L2 norm so that dot-product search at
        query time equals cosine similarity.

        Parameters:
            embeddings (np.ndarray): 2D array of shape (num_verses, embedding_dim).
                                     Will be cast to float32 if needed.
        """
        embeddings = np.array(embeddings, dtype=np.float32)
        self.embedding_dim = embeddings.shape[1]

        # L2-normalize each row so dot product == cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero for any zero vectors
        norms = np.where(norms == 0, 1.0, norms)
        self.index_matrix = embeddings / norms

        print(
            f"Index built: {self.index_matrix.shape[0]} vectors, "
            f"dimension {self.embedding_dim}"
        )

    def search(self, query_embedding, top_k=20):
        """
        Find the top-k OT verses most similar to a query embedding.

        Computes cosine similarity between the query and every indexed vector
        via a single matrix-vector dot product, then returns the top-k results
        sorted by score descending.

        Parameters:
            query_embedding (np.ndarray): 1D array of shape (embedding_dim,).
            top_k (int): Number of nearest neighbors to return. Default is 20.

        Returns:
            list[dict]: A list of result dicts ordered by score descending.
                        Each dict contains:
                        - index (int): Integer index of the OT verse in the
                                       original embeddings array (and ot_verses list)
                        - score (float): Cosine similarity in [-1, 1]

        Raises:
            RuntimeError: If build_index() has not been called yet.
        """
        if self.index_matrix is None:
            raise RuntimeError(
                "Index has not been built. Call build_index(embeddings) first."
            )

        # L2-normalize the query vector
        query = np.array(query_embedding, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        # Compute cosine similarity against all indexed vectors at once
        scores = self.index_matrix.dot(query)   # shape: (num_verses,)

        # Get indices of top-k scores (argpartition is faster than full argsort)
        actual_k = min(top_k, len(scores))
        top_indices = np.argpartition(scores, -actual_k)[-actual_k:]

        # Sort those top-k indices by score descending
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results = []
        for idx in top_indices:
            result = {
                "index": int(idx),
                "score": float(scores[idx]),
            }
            results.append(result)

        return results
