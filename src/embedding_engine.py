"""
TalentSync AI - Embedding Engine
Generates semantic embeddings for JD and candidate profiles.
Uses BAAI/bge-small-en-v1.5 with CPU optimizations for <5 minute runtime.

Key optimizations:
- max_seq_length=64 (quadratic attention speedup)
- torch multi-threading
- Batch size tuned for CPU cache
"""

import os
import logging
import numpy as np
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
BATCH_SIZE = 64       # Smaller batches are often faster on CPU (cache locality)
MAX_SEQ_LENGTH = 64   # Cap at 64 tokens: (64^2 vs 512^2) = 64x faster attention


class EmbeddingEngine:
    """
    CPU-optimised sentence-transformer wrapper.
    Targeting <3 minutes for 100K candidates.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, cache_dir: Optional[str] = None):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return

        import torch
        # Use all CPU cores for matrix ops
        num_threads = os.cpu_count() or 4
        torch.set_num_threads(num_threads)
        torch.set_num_interop_threads(max(1, num_threads // 2))
        logger.info(f"PyTorch using {num_threads} CPU threads")

        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {self.model_name}")
        self._model = SentenceTransformer(
            self.model_name,
            cache_folder=self.cache_dir,
            device="cpu",
        )
        # Truncate to 64 tokens max — dramatically speeds up attention
        self._model.max_seq_length = MAX_SEQ_LENGTH
        logger.info(
            f"Model loaded | dim={self._model.get_sentence_embedding_dimension()} "
            f"| max_seq_len={MAX_SEQ_LENGTH}"
        )

    @property
    def model(self):
        self._load_model()
        return self._model

    def encode_query(self, text: str) -> np.ndarray:
        """Encode the JD semantic query."""
        self._load_model()
        # BGE instruction prefix for retrieval queries
        prefixed = f"Represent this sentence for searching relevant passages: {text[:256]}"
        emb = self._model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=1,
            convert_to_numpy=True,
        )
        return emb[0].astype(np.float32)

    def encode_candidates(
        self,
        texts: List[str],
        batch_size: int = BATCH_SIZE,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Encode 100K candidate texts in batches.
        Returns float32 array of shape (N, 384), L2-normalized.
        """
        self._load_model()
        logger.info(
            f"Encoding {len(texts):,} candidates | "
            f"batch={batch_size} | max_seq={MAX_SEQ_LENGTH} tokens"
        )

        all_embeddings = []
        for i in tqdm(
            range(0, len(texts), batch_size),
            desc="Encoding candidates",
            unit="batch",
            disable=not show_progress,
        ):
            batch = texts[i : i + batch_size]
            batch_emb = self._model.encode(
                batch,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=batch_size,
                convert_to_numpy=True,
            )
            all_embeddings.append(batch_emb)

        result = np.vstack(all_embeddings).astype(np.float32)
        logger.info(f"Encoding complete | shape={result.shape}")
        return result

    def encode_single(self, text: str) -> np.ndarray:
        self._load_model()
        emb = self._model.encode(
            [text[:300]],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return emb[0].astype(np.float32)


def cosine_similarity_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Dot product on L2-normalized vectors == cosine similarity."""
    return matrix @ query


def save_embeddings(embeddings: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), embeddings)
    logger.info(f"Saved embeddings to {path} | shape={embeddings.shape}")


def load_embeddings(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Embeddings not found: {path}")
    emb = np.load(str(path)).astype(np.float32)
    logger.info(f"Loaded embeddings from {path} | shape={emb.shape}")
    return emb
