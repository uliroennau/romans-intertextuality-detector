"""
embedder.py

Wraps the sentence-transformers library to generate, save, and load
dense vector embeddings for biblical verse texts.

The model used is paraphrase-multilingual-mpnet-base-v2, which supports
multilingual input (useful for future Greek text support) and produces
768-dimensional embeddings.
"""

import numpy as np

# sentence_transformers (and torch) are imported lazily inside __init__ so that
# importing this module does NOT load PyTorch. On Render's free tier (512 MB RAM)
# torch alone exhausts memory before the server can start.
# Production runtime never calls Embedder() — it uses pre-computed .npy files.

# Default model. Multilingual so it can handle Greek input in future iterations.
# TODO: Evaluate other models (e.g. all-mpnet-base-v2 for English-only, or a
#       domain-adapted model trained on biblical/patristic text).
MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"


class Embedder:
    """
    Generates sentence embeddings using a pre-trained sentence-transformers model.

    The model is loaded once on initialization and reused across all embed() calls
    to avoid repeatedly loading large model weights. Embeddings can be persisted
    to disk with save_embeddings() and restored with load_embeddings().
    """

    def __init__(self, model_name=MODEL_NAME):
        """
        Initialize the Embedder and load the sentence-transformers model into memory.

        Parameters:
            model_name (str): The Hugging Face model ID or local path for the
                              sentence-transformers model. Defaults to
                              paraphrase-multilingual-mpnet-base-v2.
        """
        # Lazy import: torch is only pulled into memory when Embedder() is actually
        # instantiated (i.e. locally via scripts/), not at module import time.
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        self.model_name = model_name
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        print("Model loaded.")

    def embed(self, texts):
        """
        Generate dense vector embeddings for a list of text strings.

        Texts are passed directly to the sentence-transformers encode() method.
        The returned array has one row per input text.

        Parameters:
            texts (list[str]): List of text strings to embed. Can be verse texts
                               or any other string content.

        Returns:
            np.ndarray: A 2D float32 array of shape (len(texts), embedding_dim),
                        where embedding_dim is 768 for the default model.
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            batch_size=64,
        )
        return embeddings

    def save_embeddings(self, embeddings, path):
        """
        Save an embeddings array to disk as a NumPy .npy file.

        The file can later be restored with load_embeddings(). The .npy format
        preserves shape and dtype exactly.

        Parameters:
            embeddings (np.ndarray): The embeddings array to save.
            path (str): File path where the .npy file will be written.
                        Parent directories must exist.
        """
        np.save(path, embeddings)
        print(f"Embeddings saved to '{path}' — shape: {embeddings.shape}, dtype: {embeddings.dtype}")

    def load_embeddings(self, path):
        """
        Load an embeddings array from a NumPy .npy file.

        Parameters:
            path (str): File path to the saved .npy file.

        Returns:
            np.ndarray: The loaded embeddings array with its original shape and dtype.

        Raises:
            FileNotFoundError: If the file does not exist at the given path.
        """
        import os
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Embeddings file not found: {path}. "
                "Run scripts/build_embeddings.py to generate it."
            )
        embeddings = np.load(path)
        print(f"Embeddings loaded from '{path}' — shape: {embeddings.shape}, dtype: {embeddings.dtype}")
        return embeddings
