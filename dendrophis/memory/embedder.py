"""Embedding providers for the memory system.

Provides a pluggable abstraction for computing text embeddings.
Supports multiple backends: spaCy (local), OpenAI (cloud), or none (ngram-only).
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    import httpx
    import numpy as np
    from spacy.language import Language

logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    """Abstract base class for embedding providers."""

    @abstractmethod
    def embed(self, text: str) -> np.ndarray | None:
        """Compute embedding for text. Returns None if embedding unavailable."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""

    @property
    def name(self) -> str:
        """Return a human-readable name for this embedder."""
        return self.__class__.__name__


class NullEmbedder(BaseEmbedder):
    """No-op embedder that always returns None. Useful for ngram-only mode."""

    def embed(self, text: str) -> None:
        return None

    @property
    def dimension(self) -> int:
        return 0

    @property
    def name(self) -> str:
        return "none"


class SpacyEmbedder(BaseEmbedder):
    """spaCy-based embedder using local language models."""

    def __init__(self, nlp: Language) -> None:
        self._nlp = nlp

    def embed(self, text: str) -> np.ndarray | None:
        import numpy as np

        doc = self._nlp(text)
        if doc.has_vector:
            return doc.vector.astype(np.float32)
        vectors = [token.vector for token in doc if token.has_vector and token.vector.any()]
        if vectors:
            return np.mean(vectors, axis=0).astype(np.float32)
        return None

    @property
    def dimension(self) -> int:
        return 300

    @property
    def name(self) -> str:
        return f"spacy:{self._nlp.meta.get('name', 'unknown')}"


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI embedding API client."""

    MODEL_DIMENSIONS: ClassVar[dict[str, int]] = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }
    _INITIAL_BACKOFF_SECONDS: ClassVar[float] = 5.0
    _MAX_BACKOFF_SECONDS: ClassVar[float] = 60.0

    def __init__(
        self,
        client: Any | None = None,
        model: str = "text-embedding-3-small",
        base_url: str | None = None,
        api_key: str | None = None,
        dimension: int | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._base_url = base_url
        self._api_key = api_key
        self._client_lock = threading.Lock()
        self._http_client: httpx.Client | None = None
        self._closed = False
        self._failure_warned = False
        self._consecutive_failures = 0
        self._backoff_until = 0.0

        if model in self.MODEL_DIMENSIONS:
            if dimension is not None and dimension != self.MODEL_DIMENSIONS[model]:
                known_dimension = self.MODEL_DIMENSIONS[model]
                raise ValueError(
                    f"Dimension {dimension} conflicts with known dimension {known_dimension} for model {model}"
                )
            self._dimension_override = None
        else:
            if dimension is None:
                known = ", ".join(self.MODEL_DIMENSIONS.keys())
                raise ValueError(f"Unknown OpenAI embedding model: {model}. Known models: {known}")
            if dimension <= 0:
                raise ValueError(f"Embedding dimension must be positive, got {dimension}")
            # Non-catalog model (e.g. a local omlx/LM Studio server) — use the explicit dimension.
            self._dimension_override = dimension

    def close(self) -> None:
        """Close the persistent HTTP client if opened (terminal)."""
        with self._client_lock:
            self._closed = True
            http_client = self._http_client
            self._http_client = None
        if http_client is not None:
            with contextlib.suppress(Exception):
                http_client.close()

    def embed(self, text: str) -> np.ndarray | None:
        with self._client_lock:
            if self._closed:
                return None
            active_client = self._client
            in_backoff = active_client is None and self._backoff_until > 0.0 and time.monotonic() < self._backoff_until
        if in_backoff:
            logger.debug("Embedding skipped during outage backoff (model=%s)", self._model)
            return None
        try:
            if active_client is not None:
                response = active_client.embeddings.create(
                    model=self._model,
                    input=text,
                )
                embedding = response.data[0].embedding
            else:
                embedding = self._fetch_embedding_httpx(text)

            if embedding is None:
                self._warn_failure("endpoint returned no embedding")
                return None
            import numpy as np

            with self._client_lock:
                self._failure_warned = False
                self._consecutive_failures = 0
                self._backoff_until = 0.0
            return np.array(embedding, dtype=np.float32)
        except Exception as exc:
            self._warn_failure(str(exc))
            return None

    def _warn_failure(self, detail: str) -> None:
        """Warn once per outage so a broken embedder is visible - semantic search
        silently degrades to keyword-only while embed() keeps returning None.
        Repeat failures stay at debug until an embed succeeds again."""
        with self._client_lock:
            self._consecutive_failures += 1
            backoff_delay = min(
                self._MAX_BACKOFF_SECONDS,
                self._INITIAL_BACKOFF_SECONDS * (2 ** (self._consecutive_failures - 1)),
            )
            self._backoff_until = time.monotonic() + backoff_delay
            already_warned = self._failure_warned
            if not already_warned:
                self._failure_warned = True
        if already_warned:
            logger.debug("Embedding failed (model=%s): %s", self._model, detail)
        else:
            logger.warning(
                "Embedding failed (model=%s): %s - semantic memory search degrades to keyword-only until this recovers",
                self._model,
                detail,
            )

    def _fetch_embedding_httpx(self, text: str) -> list[float] | None:
        """Fetch embedding using a persistent httpx client."""
        if self._base_url is None or self._api_key is None:
            return None

        normalized_base = self._base_url.rstrip("/")
        url = f"{normalized_base}/embeddings" if normalized_base.endswith("/v1") else f"{normalized_base}/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model,
            "input": text,
        }

        with self._client_lock:
            if self._closed:
                return None
            if self._http_client is None or self._http_client.is_closed:
                import httpx

                self._http_client = httpx.Client(timeout=30.0)
            http_client = self._http_client

        response = http_client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        response_data = response.json()
        return response_data["data"][0]["embedding"]

    @property
    def dimension(self) -> int:
        if self._dimension_override is not None:
            return self._dimension_override
        return self.MODEL_DIMENSIONS[self._model]

    @property
    def name(self) -> str:
        return f"openai:{self._model}"


def create_embedder(
    embedder_type: str,
    nlp: Language | None = None,
    openai_client: Any | None = None,
    openai_model: str = "text-embedding-3-small",
    base_url: str | None = None,
    api_key: str | None = None,
    dimension: int | None = None,
) -> BaseEmbedder:
    """Factory function to create embedders by name."""
    if embedder_type == "none":
        return NullEmbedder()
    if embedder_type == "spacy":
        if nlp is None:
            raise ValueError("spacy embedder requires nlp parameter")
        return SpacyEmbedder(nlp)
    if embedder_type == "openai":
        if openai_client is not None:
            return OpenAIEmbedder(openai_client, openai_model, dimension=dimension)
        if base_url is not None and api_key is not None:
            return OpenAIEmbedder(None, openai_model, base_url=base_url, api_key=api_key, dimension=dimension)
        raise ValueError("openai embedder requires either openai_client parameter or both base_url and api_key")
    raise ValueError(f"Unknown embedder type: {embedder_type}. Use 'none', 'spacy', or 'openai'.")
