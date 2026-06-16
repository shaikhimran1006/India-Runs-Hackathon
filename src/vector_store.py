"""
TalentSync AI - FAISS Vector Store
Builds a FAISS index for fast approximate nearest-neighbor search
over 100k candidate embeddings on CPU within memory constraints.
"""

import logging
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


class VectorStore:
    """
    FAISS-backed vector index for fast candidate retrieval.
    Uses Inner Product (IP) similarity on L2-normalized vectors
    which is equivalent to cosine similarity.
    """

    def __init__(self):
        self.index = None
        self.candidate_ids: List[str] = []
        self.dimension: int = 0

    def build(self, embeddings: np.ndarray, candidate_ids: List[str]) -> None:
        """
        Build a FAISS index from candidate embeddings.

        Args:
            embeddings: float32 array of shape (N, dim), L2-normalized
            candidate_ids: list of candidate IDs matching embedding order
        """
        import faiss

        assert embeddings.ndim == 2, "Embeddings must be 2D array"
        assert embeddings.dtype == np.float32, "Embeddings must be float32"
        assert len(embeddings) == len(candidate_ids), "Mismatch between embeddings and IDs"

        self.dimension = embeddings.shape[1]
        self.candidate_ids = candidate_ids

        n = len(embeddings)
        logger.info(f"Building FAISS index for {n:,} candidates (dim={self.dimension})...")

        # Choose index type based on dataset size
        if n <= 50_000:
            # Flat index: exact search, very fast for <50k
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(embeddings)
            logger.info(f"Built FlatIP index ({n:,} vectors)")
        else:
            # IVF index: fast approximate search for 100k
            # n_lists: sqrt(n) is a good heuristic
            n_lists = min(1024, max(64, int(np.sqrt(n))))
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(
                quantizer, self.dimension, n_lists, faiss.METRIC_INNER_PRODUCT
            )
            # Train on a sample (or all if small enough)
            train_size = min(n, 50_000)
            train_data = embeddings[:train_size]
            logger.info(f"Training IVF index with {train_size:,} vectors, {n_lists} lists...")
            self.index.train(train_data)
            self.index.add(embeddings)
            # Set nprobe for recall/speed tradeoff
            self.index.nprobe = min(64, n_lists)
            logger.info(f"Built IVFFlat index ({n:,} vectors, nprobe={self.index.nprobe})")

    def search(self, query: np.ndarray, top_k: int = 1000) -> List[Tuple[str, float]]:
        """
        Search for top-k similar candidates.

        Args:
            query: float32 array of shape (dim,), L2-normalized
            top_k: number of candidates to retrieve

        Returns:
            List of (candidate_id, similarity_score) tuples, sorted descending
        """
        assert self.index is not None, "Index not built. Call build() first."

        query_2d = query.reshape(1, -1).astype(np.float32)
        top_k = min(top_k, len(self.candidate_ids))

        scores, indices = self.index.search(query_2d, top_k)

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= idx < len(self.candidate_ids):
                results.append((self.candidate_ids[idx], float(score)))

        return results

    def search_batch(
        self, queries: np.ndarray, top_k: int = 1000
    ) -> List[List[Tuple[str, float]]]:
        """Batch search for multiple queries."""
        assert self.index is not None
        queries_2d = queries.reshape(-1, self.dimension).astype(np.float32)
        scores, indices = self.index.search(queries_2d, top_k)

        results = []
        for q_scores, q_indices in zip(scores, indices):
            q_results = []
            for idx, score in zip(q_indices, q_scores):
                if 0 <= idx < len(self.candidate_ids):
                    q_results.append((self.candidate_ids[idx], float(score)))
            results.append(q_results)
        return results

    def save(self, path: str | Path) -> None:
        """Save the FAISS index to disk."""
        import faiss
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))
        logger.info(f"Saved FAISS index to {path}")

    def load(self, path: str | Path, candidate_ids: List[str]) -> None:
        """Load a saved FAISS index from disk."""
        import faiss
        path = Path(path)
        self.index = faiss.read_index(str(path))
        self.candidate_ids = candidate_ids
        self.dimension = self.index.d
        logger.info(f"Loaded FAISS index from {path} ({len(candidate_ids):,} candidates)")

    @property
    def size(self) -> int:
        return len(self.candidate_ids)
