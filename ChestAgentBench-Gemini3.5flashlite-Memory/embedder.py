"""
Text Embedding Backends for FAISS Workflow Memory
-------------------------------------------------
Provides a unified `BaseEmbedder` interface with three backends:
1. SentenceTransformerEmbedder (default): Local dense embeddings
   (e.g., `all-MiniLM-L6-v2` or `BAAI/bge-small-en-v1.5`), zero API quota cost.
2. GeminiEmbedder: Google Gemini embedding API (`models/text-embedding-004`).
3. HashingEmbedder: Lightweight deterministic n-gram hashing fallback for
   offline unit tests when neither torch/sentence-transformers nor API is used.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalizes a 2D float32 array row-wise for Cosine Similarity via IndexFlatIP."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class BaseEmbedder(ABC):
    """Abstract base class for workflow & query embedders."""

    @property
    @abstractmethod
    def dim(self) -> int:
        ...

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Returns L2-normalized float32 embeddings of shape (len(texts), dim)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Returns L2-normalized float32 embedding of shape (1, dim)."""
        return self.embed_texts([text])


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local dense embedder using `sentence-transformers` (recommended for Colab/GPU/CPU)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self._dim = int(self.model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return l2_normalize(vecs)


class GeminiEmbedder(BaseEmbedder):
    """Google Gemini Embedding API backend (`models/text-embedding-004`)."""

    def __init__(
        self,
        model_name: str = "models/text-embedding-004",
        api_key: Optional[str] = None,
        dimension: int = 768,
    ):
        import os
        import google.generativeai as genai

        key = (api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").split(",")[0].strip()
        if not key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY is required for GeminiEmbedder.")
        genai.configure(api_key=key)
        self._genai = genai
        self.model_name = model_name
        self._dim = dimension

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        embeddings = []
        for t in texts:
            res = self._genai.embed_content(model=self.model_name, content=t)
            embeddings.append(res["embedding"])
        return l2_normalize(np.array(embeddings, dtype=np.float32))


class HashingEmbedder(BaseEmbedder):
    """
    Deterministic feature-hashing embedder (word + char 3-gram TF) for fast
    unit testing and offline smoke runs without downloading model weights.
    """

    def __init__(self, dimension: int = 384):
        self._dim = dimension

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9_]+", text.lower())
            # Word unigrams + bigrams
            features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                idx = h % self._dim
                sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
                mat[row_idx, idx] += sign
        return l2_normalize(mat)


def create_embedder(backend: str = "sentence-transformer", **kwargs) -> BaseEmbedder:
    """Factory function for creating an embedder backend."""
    backend_norm = backend.strip().lower()
    if backend_norm in ("sentence-transformer", "st", "local", "huggingface"):
        return SentenceTransformerEmbedder(**kwargs)
    if backend_norm in ("gemini", "google"):
        return GeminiEmbedder(**kwargs)
    if backend_norm in ("hashing", "hash", "test"):
        return HashingEmbedder(**kwargs)
    raise ValueError(f"Unknown embedder backend: {backend}")
