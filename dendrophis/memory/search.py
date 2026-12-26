"""Memory search — spaCy vector similarity + ngram fallback + tag filtering."""

from __future__ import annotations

import re
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dendrophis.memory.memory import MemoryStore, _blob_to_vector, _escape_like_prefix
from dendrophis.memory.models import MemorySearchResult

if TYPE_CHECKING:
    import numpy as np

    from dendrophis.memory.models import MemoryEntry

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class MemorySearcher:
    """Search memories using spaCy embeddings, ngram overlap, or hybrid scoring."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store
        self._cache_lock = threading.Lock()
        self._external_generation: int = 0
        self._seen_conn_state: dict[int, tuple[int, int]] = {}
        self._vector_cache_version: tuple[Any, ...] = ()
        self._vector_cache: dict[
            tuple[Any, ...],
            tuple[list[MemoryEntry], list[str], dict[int, tuple[list[int], Any]]],
        ] = {}

    @staticmethod
    def _file_stat_signature(path: Path | None) -> tuple[int, int, int, int]:
        """Return (db_mtime_ns, db_size, wal_mtime_ns, wal_size) for cross-process change detection."""
        if path is None:
            return (0, 0, 0, 0)
        try:
            db_stat = path.stat()
            db_mtime_ns = db_stat.st_mtime_ns
            db_size = db_stat.st_size
        except OSError:
            db_mtime_ns = 0
            db_size = 0
        wal_path = Path(f"{path}-wal")
        try:
            wal_stat = wal_path.stat()
            wal_mtime_ns = wal_stat.st_mtime_ns
            wal_size = wal_stat.st_size
        except OSError:
            wal_mtime_ns = 0
            wal_size = 0
        return (db_mtime_ns, db_size, wal_mtime_ns, wal_size)

    def _current_store_version(self) -> tuple[Any, ...]:
        write_version = getattr(self._store, "_write_version", 0)
        db_path = getattr(self._store, "_db_path", None)
        file_stat = self._file_stat_signature(db_path if isinstance(db_path, Path) else None)
        conn_key: int | None = None
        data_version: int | None = None
        try:
            with self._store._connect() as conn:
                conn_key = id(conn)
                data_version = int(conn.execute("PRAGMA data_version").fetchone()[0])
        except Exception:
            conn_key = None
            data_version = None

        with self._cache_lock:
            # PRAGMA data_version is per-connection in SQLite; track deltas per
            # connection instead of putting the raw number in the shared cache key,
            # which would thrash across threads using separate thread-local conns.
            if conn_key is not None and data_version is not None:
                previous_state = self._seen_conn_state.get(conn_key)
                if previous_state is not None:
                    prev_write_version, prev_data_version = previous_state
                    if data_version != prev_data_version and write_version == prev_write_version:
                        self._external_generation += 1
                elif len(self._seen_conn_state) >= 64:
                    self._seen_conn_state.clear()
                self._seen_conn_state[conn_key] = (write_version, data_version)
            return (write_version, self._external_generation, file_stat)

    def _get_cached_candidates(
        self,
        *,
        project_id: str | None,
        source: str | None,
        tag: str | None,
        project_ids: list[str] | None,
        need_vectors: bool,
    ) -> tuple[list[MemoryEntry], list[str], dict[int, tuple[list[int], Any]]]:
        """Return (candidates, lower_contents, matrices_by_dim) cached per store version."""
        filter_key = (project_id, source, tag, tuple(project_ids) if project_ids is not None else None, need_vectors)
        version_before = self._current_store_version()
        with self._cache_lock:
            if version_before != self._vector_cache_version:
                self._vector_cache.clear()
                self._vector_cache_version = version_before
            cached_bundle = self._vector_cache.get(filter_key)
            if cached_bundle is not None:
                return cached_bundle

        candidates = self._store.list_memories(
            project_id=project_id,
            source=source,
            tag=tag,
            limit=500,
            project_ids=project_ids,
            include_embeddings=need_vectors,
        )
        lower_contents = [entry.content.lower() for entry in candidates]
        matrices_by_dim: dict[int, tuple[list[int], Any]] = {}

        if need_vectors and candidates:
            import numpy as np

            grouped_indices: dict[int, list[int]] = {}
            grouped_vectors: dict[int, list[np.ndarray]] = {}
            for candidate_index, entry in enumerate(candidates):
                if entry.embedding_blob is None:
                    continue
                try:
                    vector = _blob_to_vector(entry.embedding_blob)
                except ValueError:
                    continue
                if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
                    continue
                dim = int(vector.shape[0])
                grouped_indices.setdefault(dim, []).append(candidate_index)
                grouped_vectors.setdefault(dim, []).append(vector)

            for dim, vector_list in grouped_vectors.items():
                matrix = np.vstack(vector_list).astype(np.float32, copy=False)
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                safe_norms = np.where(norms > 0, norms, 1.0)
                unit_matrix = matrix / safe_norms
                zero_mask = norms[:, 0] == 0
                if np.any(zero_mask):
                    unit_matrix[zero_mask] = 0.0
                matrices_by_dim[dim] = (grouped_indices[dim], unit_matrix)

        bundle = (candidates, lower_contents, matrices_by_dim)
        version_after = self._current_store_version()
        with self._cache_lock:
            if version_after != self._vector_cache_version:
                self._vector_cache.clear()
                self._vector_cache_version = version_after
            if version_after == version_before:
                if len(self._vector_cache) >= 16:
                    self._vector_cache.clear()
                self._vector_cache[filter_key] = bundle
        return bundle

    # ------------------------------------------------------------------
    # Public search API
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        limit: int = 5,
        project_id: str | None = None,
        tag: str | None = None,
        source: str | None = None,
        min_score: float = 0.0,
        project_ids: list[str] | None = None,
        *,
        skip_embedding: bool = False,
    ) -> list[MemorySearchResult]:
        """Search memories for a query using hybrid vector + ngram + recency + usage scoring."""
        query_vec = None if skip_embedding else self._store.compute_embedding(query)
        query_unit: Any = None
        query_dim = 0
        if query_vec is not None:
            import numpy as np

            if query_vec.ndim == 1 and query_vec.size > 0 and np.all(np.isfinite(query_vec)):
                query_norm = float(np.linalg.norm(query_vec))
                if query_norm > 0:
                    query_unit = (query_vec / query_norm).astype(np.float32, copy=False)
                    query_dim = int(query_unit.shape[0])

        candidates, lower_contents, matrices_by_dim = self._get_cached_candidates(
            project_id=project_id,
            source=source,
            tag=tag,
            project_ids=project_ids,
            need_vectors=query_unit is not None,
        )
        if not candidates:
            return []

        vec_scores: dict[int, float] = {}
        if query_unit is not None and query_dim in matrices_by_dim:
            row_indices, unit_matrix = matrices_by_dim[query_dim]
            dot_scores = (unit_matrix @ query_unit).tolist()
            vec_scores = dict(zip(row_indices, dot_scores, strict=True))

        query_tokens = _TOKEN_RE.findall(query.lower())
        ngram_size = 1 if len(query_tokens) < 2 else 2
        query_ngrams = Counter(self._tokens_to_ngrams(query_tokens, ngram_size))
        # Substring signal: "dogfood" must match "dogfooding". Exact-token
        # ngrams miss morphological variants, which is exactly the case a
        # short keyword query hits most often.
        query_substrings = {token for token in query_tokens if len(token) >= 4}
        reference_now = datetime.now()

        scored: list[tuple[float, MemoryEntry, str]] = []
        for candidate_index, entry in enumerate(candidates):
            lower_content = lower_contents[candidate_index]
            vec_score = vec_scores.get(candidate_index)
            has_matching_vector = vec_score is not None

            ngram_score = self._ngram_similarity_lower(query_ngrams, lower_content, ngram_size)
            substring_score = self._substring_coverage_lower(query_substrings, lower_content)
            recency_score = self._recency_score(entry.created_at, now=reference_now)
            usage_score = min(entry.score / 10.0, 1.0)

            if has_matching_vector:
                lexical_score = max(ngram_score, substring_score)
                # A literal substring hit is strong evidence the memory is
                # about the query; short-query embeddings are noisy enough
                # (unrelated memories can score 0.58 cosine) that a fixed
                # 0.20 lexical weight lets noise win. Scale lexical weight
                # up with substring coverage so exact-ish matches dominate.
                vector_weight = 0.70 - 0.35 * substring_score
                lexical_weight = 0.20 + 0.35 * substring_score
                final_score = (
                    vector_weight * float(vec_score)
                    + lexical_weight * lexical_score
                    + 0.05 * recency_score
                    + 0.05 * usage_score
                )
                method = "hybrid"
            else:
                lexical_score = max(ngram_score, substring_score)
                final_score = 0.90 * lexical_score + 0.07 * recency_score + 0.03 * usage_score
                method = "ngram"

            if final_score >= min_score:
                scored.append((final_score, entry, method))

        scored.sort(key=lambda scored_tuple: scored_tuple[0], reverse=True)
        return [
            MemorySearchResult(memory=entry, score=round(score, 4), method=method)
            for score, entry, method in scored[:limit]
        ]

    def search_semantic(
        self,
        query: str,
        limit: int = 5,
        project_id: str | None = None,
        tag: str | None = None,
        source: str | None = None,
        min_score: float = 0.0,
        project_ids: list[str] | None = None,
    ) -> list[MemorySearchResult] | None:
        """Pure embedding cosine search — no ngram/recency mixing.

        Returns None when the query cannot be embedded (no embedder, or the
        embedder endpoint is down), so callers can distinguish "embeddings
        unavailable" from "nothing matched". Entries without a stored vector
        are skipped. Scores are raw cosine similarity in [-1, 1].
        """
        query_vec = self._store.compute_embedding(query)
        if query_vec is None:
            return None

        import numpy as np

        if query_vec.ndim != 1 or query_vec.size == 0 or not np.all(np.isfinite(query_vec)):
            return None

        query_norm = float(np.linalg.norm(query_vec))
        if query_norm == 0:
            return None

        query_unit = (query_vec / query_norm).astype(np.float32, copy=False)
        query_dim = int(query_unit.shape[0])

        candidates, _lower_contents, matrices_by_dim = self._get_cached_candidates(
            project_id=project_id,
            source=source,
            tag=tag,
            project_ids=project_ids,
            need_vectors=True,
        )
        if not candidates or query_dim not in matrices_by_dim:
            return []

        row_indices, unit_matrix = matrices_by_dim[query_dim]
        similarities = (unit_matrix @ query_unit).tolist()
        scored: list[tuple[float, MemoryEntry]] = []
        for candidate_index, similarity in zip(row_indices, similarities, strict=True):
            if similarity >= min_score:
                scored.append((similarity, candidates[candidate_index]))

        scored.sort(key=lambda scored_tuple: scored_tuple[0], reverse=True)
        return [
            MemorySearchResult(memory=entry, score=round(score, 4), method="semantic")
            for score, entry in scored[:limit]
        ]

    def search_by_tag(
        self,
        tag: str,
        limit: int = 10,
        project_id: str | None = None,
        project_ids: list[str] | None = None,
    ) -> list[MemorySearchResult]:
        """Get memories for a tag, sorted by recency and usage score."""
        candidates = self._store.list_memories(
            project_id=project_id,
            tag=tag,
            limit=200,
            project_ids=project_ids,
            include_embeddings=False,
        )
        if not candidates:
            return []

        reference_now = datetime.now()
        scored: list[tuple[float, MemoryEntry]] = []
        for entry in candidates:
            recency = self._recency_score(entry.created_at, now=reference_now)
            usage = min(entry.score / 10.0, 1.0)
            final = 0.6 * recency + 0.4 * usage
            scored.append((final, entry))

        scored.sort(key=lambda scored_tuple: scored_tuple[0], reverse=True)
        return [
            MemorySearchResult(memory=entry, score=round(score, 4), method="tag") for score, entry in scored[:limit]
        ]

    def search_by_project(
        self,
        project_id: str,
        query: str | None = None,
        limit: int = 10,
    ) -> list[MemorySearchResult]:
        """Search within a specific project. If query is None, return all memories."""
        if query:
            return self.search(query, limit=limit, project_id=project_id)
        candidates = self._store.list_memories(project_id=project_id, limit=limit, include_embeddings=False)
        return [MemorySearchResult(memory=entry, score=1.0, method="project") for entry in candidates]

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ngram_similarity(query: str, content: str, ngram_size: int = 2) -> float:
        """Compute n-gram overlap similarity between query and content."""
        query_tokens = _TOKEN_RE.findall(query.lower())
        actual_size = 1 if len(query_tokens) < ngram_size else ngram_size
        query_ngrams = Counter(MemorySearcher._tokens_to_ngrams(query_tokens, actual_size))
        return MemorySearcher._ngram_similarity_lower(query_ngrams, content.lower(), actual_size)

    @staticmethod
    def _substring_coverage_lower(query_substrings: set[str], content_lower: str) -> float:
        if not query_substrings:
            return 0.0
        matched = sum(1 for token in query_substrings if token in content_lower)
        return matched / len(query_substrings)

    @staticmethod
    def _substring_coverage(query_substrings: set[str], content: str) -> float:
        """Fraction of query tokens (len >= 4) found as substrings of content."""
        if not query_substrings:
            return 0.0
        return MemorySearcher._substring_coverage_lower(query_substrings, content.lower())

    @staticmethod
    def _ngram_similarity_lower(query_ngrams: Counter[str], content_lower: str, ngram_size: int) -> float:
        if not query_ngrams:
            return 0.0
        content_ngrams = Counter(MemorySearcher._tokens_to_ngrams(_TOKEN_RE.findall(content_lower), ngram_size))
        if not content_ngrams:
            return 0.0
        intersection = sum((query_ngrams & content_ngrams).values())
        union = sum((query_ngrams | content_ngrams).values())
        if union == 0:
            return 0.0
        return intersection / union

    @staticmethod
    def _ngram_similarity_with_counter(query_ngrams: Counter[str], content: str, ngram_size: int) -> float:
        return MemorySearcher._ngram_similarity_lower(query_ngrams, content.lower(), ngram_size)

    @staticmethod
    def _tokens_to_ngrams(tokens: list[str], ngram_size: int) -> list[str]:
        if len(tokens) < ngram_size:
            return tokens
        return [
            " ".join(tokens[start_idx : start_idx + ngram_size]) for start_idx in range(len(tokens) - ngram_size + 1)
        ]

    @staticmethod
    def _token_ngrams(text: str, ngram_size: int) -> list[str]:
        """Extract n-grams from text (lowercased, alphanumeric tokens)."""
        tokens = _TOKEN_RE.findall(text.lower())
        return MemorySearcher._tokens_to_ngrams(tokens, ngram_size)

    @staticmethod
    def _recency_score(created_at: str, now: datetime | None = None) -> float:
        """Compute recency score (0..1) with exponential decay (half-life 30 days)."""
        try:
            created = datetime.fromisoformat(created_at)
            if created.tzinfo is not None:
                created = created.astimezone().replace(tzinfo=None)
            current_time = now if now is not None else datetime.now()
            age_days = (current_time - created).total_seconds() / 86400
            half_life = 30.0
            return 0.5 ** (age_days / half_life)
        except (ValueError, TypeError):
            return 0.5

    # ------------------------------------------------------------------
    # Tag autocomplete
    # ------------------------------------------------------------------

    def autocomplete_tags(self, prefix: str, limit: int = 10) -> list[tuple[str, int]]:
        """Get tag suggestions matching a prefix, sorted by usage count."""
        if not prefix:
            return self._store.get_stats().top_tags[:limit]
        escaped_prefix = _escape_like_prefix(prefix)
        with self._store._connect() as conn:
            cursor = conn.cursor()
            try:
                rows = cursor.execute(
                    "SELECT name, memory_count FROM tags WHERE name LIKE ? ESCAPE '\\' "
                    "ORDER BY memory_count DESC LIMIT ?",
                    (f"{escaped_prefix}%", limit),
                ).fetchall()
                return [(row["name"], row["memory_count"]) for row in rows]
            finally:
                cursor.close()
