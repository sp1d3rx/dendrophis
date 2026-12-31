from __future__ import annotations

import logging
from datetime import UTC
from pathlib import Path
from typing import ClassVar
from unittest.mock import MagicMock

import numpy as np
import pytest

from dendrophis.memory.embedder import (
    BaseEmbedder,
    NullEmbedder,
    OpenAIEmbedder,
    SpacyEmbedder,
    create_embedder,
)
from dendrophis.memory.memory import MemoryStore, _blob_to_vector, _vector_to_blob
from dendrophis.memory.models import MemoryEntry
from dendrophis.memory.project import (
    _EXTENSION_MAP,
    FileEntry,
    ProjectPrimer,
    _hash_file,
    _project_id,
    delete_primer,
    detect_project_root,
    list_primers,
    load_primer,
    save_primer,
)
from dendrophis.memory.search import MemorySearcher
from dendrophis.ui.screens.main import MainScreen
from dendrophis.ui.screens.memory_viewer import MemoryViewerScreen

pytestmark = [
        pytest.mark.subsystem_memory,
    pytest.mark.subsystem_ui,
]


@pytest.fixture
def store(tmp_path):
    """Create a MemoryStore instance without spaCy model."""
    db_file = tmp_path / "test_memory.db"
    return MemoryStore(str(db_file), nlp=None)


@pytest.fixture
def store_with_fake_nlp(tmp_path):
    """Create a MemoryStore with a fake NLP model for embedding tests."""

    class FakeToken:
        def __init__(self, text):
            self.text = text
            self.has_vector = True
            self.vector = np.random.randn(300).astype(np.float32)

    class FakeDoc:
        def __init__(self, text):
            self.text = text
            self.has_vector = True
            self.vector = np.random.randn(300).astype(np.float32)

        def __iter__(self):
            return iter([FakeToken(token_text) for token_text in self.text.split()])

    class FakeNLP:
        def __call__(self, text):
            return FakeDoc(text)

    db_file = tmp_path / "test_memory_with_nlp.db"
    return MemoryStore(str(db_file), nlp=FakeNLP())


class StaticEmbedder(BaseEmbedder):
    """Deterministic embedder for semantic-path tests: exact text -> fixed vector."""

    def __init__(self, vectors: dict[str, list[float]], default: list[float] | None = None):
        self._vectors = {text: np.array(vec, dtype=np.float32) for text, vec in vectors.items()}
        self._default = np.array(default, dtype=np.float32) if default is not None else None

    def embed(self, text: str) -> np.ndarray | None:
        return self._vectors.get(text, self._default)

    @property
    def dimension(self) -> int:
        return 3

    @property
    def name(self) -> str:
        return "static"


class TestVectorBlobHelpersAndEntry:
    """Tests for vector/blob serialization and MemoryEntry model."""

    @pytest.mark.tier2
    def test_vector_to_blob_and_back(self):
        """Round-trip vector serialization preserves data, and empty blob handles safely."""
        original = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        blob = _vector_to_blob(original)
        restored = _blob_to_vector(blob)
        np.testing.assert_array_almost_equal(original, restored)

        result_empty = _blob_to_vector(b"")
        assert len(result_empty) == 0

    @pytest.mark.tier1
    def test_entry_serialization_roundtrip(self):
        """Serialization to/from dictionary works and strips raw embedding blob."""
        entry = MemoryEntry(
            id="test123",
            content="test content",
            tags=["tag1", "tag2"],
            source="manual",
            project_id="proj1",
            session_id="sess1",
            created_at="2024-01-01",
            updated_at="2024-01-02",
            score=1.5,
            embedding_blob=b"some_blob",
        )
        serialized_dict = entry.to_dict()
        assert serialized_dict["id"] == "test123"
        assert serialized_dict["content"] == "test content"
        assert serialized_dict["tags"] == ["tag1", "tag2"]
        assert "embedding_blob" not in serialized_dict

        loaded_entry = MemoryEntry.from_dict(serialized_dict)
        assert loaded_entry.id == "test123"
        assert loaded_entry.content == "test content"
        assert loaded_entry.tags == ["tag1", "tag2"]
        assert loaded_entry.score == 1.5


class TestMemoryStoreCRUDAndListing:
    """Consolidated CRUD and listing/filtering tests for MemoryStore."""

    @pytest.mark.tier1
    def test_memory_store_lifecycle_and_crud(self, store):
        """Verify saving, retrieving, updating, and deleting memories."""
        # 1. Save and retrieve
        entry = store.save_memory(
            content="test content",
            tags=["test", "memory"],
            source="manual",
            project_id="proj1",
        )
        assert entry.id is not None
        assert len(entry.id) == 16

        retrieved = store.get_memory(entry.id)
        assert retrieved is not None
        assert retrieved.content == "test content"
        assert retrieved.tags == ["test", "memory"]

        # Get nonexistent
        assert store.get_memory("nonexistent") is None

        # 2. Update content and tags
        updated = store.update_memory(entry.id, content="updated content", tags=["new_tag"])
        assert updated is not None
        assert updated.content == "updated content"
        assert updated.tags == ["new_tag"]

        # 3. Delete memory
        assert store.delete_memory(entry.id) is True
        assert store.get_memory(entry.id) is None
        assert store.delete_memory("nonexistent") is False

    @pytest.mark.tier2
    def test_shortened_id_resolves_uniquely(self, store):
        """get/update/delete accept a unique ID prefix (shortened ID)."""
        entry = store.save_memory(content="prefix target", source="manual", project_id="proj1")
        prefix = entry.id[:8]

        assert store.get_memory(prefix) is not None
        assert store.get_memory(prefix).id == entry.id  # type: ignore[union-attr]

        updated = store.update_memory(prefix, content="prefix updated")
        assert updated is not None
        assert updated.content == "prefix updated"

        assert store.delete_memory(prefix) is True
        assert store.get_memory(entry.id) is None

    @pytest.mark.tier2
    def test_ambiguous_prefix_does_not_resolve(self, store):
        """A prefix matching multiple memories resolves to nothing, never a guess."""
        first = store.save_memory(content="first", source="manual", project_id="proj1")
        second = store.save_memory(content="second", source="manual", project_id="proj1")
        # Force a shared 4-char prefix; the resolver must refuse both.
        with store._connect() as conn:
            conn.execute("UPDATE memories SET id = ? WHERE id = ?", ("aaaa1111bbbb2222", first.id))
            conn.execute("UPDATE memories SET id = ? WHERE id = ?", ("aaaa3333dddd4444", second.id))
        assert store.get_memory("aaaa") is None
        assert store.delete_memory("aaaa") is False
        assert store.get_memory("aaaa1111") is not None

    @pytest.mark.tier2
    def test_list_memories_and_filtering(self, store):
        """Verify list_memories and its filter parameters."""
        assert store.list_memories() == []

        # Populate memory store
        store.save_memory(content="python code", project_id="project_one", source="manual", tags=["python", "code"])
        store.save_memory(content="rust code", project_id="project_two", source="auto", tags=["rust", "code"])
        store.save_memory(content="python data", project_id="project_one", source="manual", tags=["python", "data"])

        # Filter by project
        results_project = store.list_memories(project_id="project_one")
        assert len(results_project) == 2
        assert all(result.project_id == "project_one" for result in results_project)

        # Filter by source
        results_source = store.list_memories(source="auto")
        assert len(results_source) == 1
        assert results_source[0].content == "rust code"

        # Filter by tag
        results_tag = store.list_memories(tag="python")
        assert len(results_tag) == 2

        # Test limit and offset
        results_limit = store.list_memories(limit=1, offset=1)
        assert len(results_limit) == 1


class TestMemoryStoreStatsTagsAndScoring:
    """Consolidated stats, tags, and scoring tests for MemoryStore."""

    @pytest.mark.tier2
    def test_stats_and_tag_lifecycle(self, store):
        """Verify store stats and tags reflect addition, update, and deletion of memories."""
        # Empty stats
        empty_stats = store.get_stats()
        assert empty_stats.total_memories == 0
        assert empty_stats.total_projects == 0

        # Save memories with tags
        entry_one = store.save_memory(content="first", project_id="project_one", tags=["tag1", "tag2"])
        store.save_memory(content="second", project_id="project_one", tags=["tag1"])
        store.save_memory(content="third", project_id="project_two", tags=["tag3"])

        stats = store.get_stats()
        assert stats.total_memories == 3
        assert stats.total_projects == 2
        assert stats.total_tags == 3

        tag_counts = dict(stats.top_tags)
        assert tag_counts.get("tag1") == 2
        assert tag_counts.get("tag2") == 1

        # Update to remove a tag
        store.update_memory(entry_one.id, tags=["tag1"])
        stats_updated = store.get_stats()
        tag_counts_updated = dict(stats_updated.top_tags)
        assert tag_counts_updated.get("tag1") == 2
        assert tag_counts_updated.get("tag2", 0) == 0

    @pytest.mark.tier2
    def test_scoring_increments(self, store):
        """A new memory starts at 0.0; score is a usage counter, not relevance."""
        entry = store.save_memory(content="score test")
        assert entry.score == 0.0
        store.increment_score(entry.id, amount=1.5)
        updated = store.get_memory(entry.id)
        assert updated is not None
        assert updated.score == 1.5


class TestMemoryStoreEmbeddingsAndSearch:
    """Consolidated tests for embeddings, similarity, and search functionality."""

    @pytest.mark.tier1
    def test_embeddings_and_similarity(self, store, store_with_fake_nlp):
        """Verify embedding saving, computation, and similarity metrics."""
        # Save with embedding
        embedding_vector = np.random.randn(300).astype(np.float32)
        entry = store.save_memory(content="embedded", embedding=embedding_vector)
        retrieved = store.get_memory(entry.id)
        assert retrieved is not None
        np.testing.assert_array_almost_equal(embedding_vector, _blob_to_vector(retrieved.embedding_blob))

        # NLP embeddings
        assert store.compute_embedding("test") is None
        nlp_embedding = store_with_fake_nlp.compute_embedding("test")
        assert nlp_embedding is not None
        assert len(nlp_embedding) == 300

        # Cosine similarity
        vector_one = np.array([1.0, 0.0, 0.0])
        vector_two = np.array([1.0, 0.0, 0.0])
        assert store.cosine_similarity(vector_one, vector_two) == 1.0

        vector_three = np.array([0.0, 1.0, 0.0])
        assert store.cosine_similarity(vector_one, vector_three) == 0.0

        vector_zero = np.zeros(3)
        assert store.cosine_similarity(vector_zero, vector_one) == 0.0

    @pytest.mark.tier2
    def test_searcher_operations(self, store):
        """Verify MemorySearcher results and filters."""
        searcher = MemorySearcher(store)
        assert searcher.search("query") == []

        # Populate and search
        store.save_memory(content="python programming language", project_id="project_one", tags=["python"])
        store.save_memory(content="rust programming language", project_id="project_two", tags=["rust"])

        results = searcher.search("python")
        assert len(results) >= 1
        assert "python" in results[0].memory.content

        results_tag = searcher.search("programming", tag="rust")
        assert len(results_tag) == 1
        assert "rust" in results_tag[0].memory.tags

        results_project = searcher.search("programming", project_id="project_one")
        assert len(results_project) == 1
        assert results_project[0].memory.project_id == "project_one"

    @pytest.mark.tier2
    def test_substring_coverage_matches_morphological_variants(self):
        """ "dogfood" must match "dogfooding" — exact-token ngrams miss this."""
        coverage = MemorySearcher._substring_coverage
        assert coverage({"dogfood"}, 'user says "dogfooding step"') == 1.0
        assert coverage({"dogfood"}, "unrelated caveman style memory") == 0.0
        # Partial coverage: only some query tokens present
        assert coverage({"dogfood", "zebra"}, "dogfooding step") == 0.5
        # The >= 4 char gate lives in search(), which filters query tokens
        # before calling this; an already-filtered short token simply never
        # reaches here, and an empty set scores 0.
        assert coverage(set(), "anything") == 0.0

    @pytest.mark.tier2
    def test_substring_match_outranks_semantic_noise(self, tmp_path):
        """A literal substring hit must beat a higher-cosine but unrelated memory.

        Regression: short-query embeddings are noisy (unrelated memories can
        score ~0.58 cosine), so a fixed lexical weight let noise rank above
        the memory that actually contains the query term.
        """
        store = MemoryStore(str(tmp_path / "rank.db"))

        class NoiseEmbedder(BaseEmbedder):
            """Gives the unrelated memory a high cosine, the target a low one."""

            def embed(self, text: str) -> np.ndarray | None:
                if text == "dogfood":
                    return np.array([1.0, 0.0, 0.0], dtype=np.float32)
                return None

            @property
            def dimension(self) -> int:
                return 3

            @property
            def name(self) -> str:
                return "noise"

        store.embedder = NoiseEmbedder()
        # Target scores high cosine via a matching embedding; noise scores low.
        target_vector = np.array([0.9, 0.1, 0.0], dtype=np.float32)
        noise_vector = np.array([0.1, 0.9, 0.0], dtype=np.float32)
        target = store.save_memory(content='user says "dogfooding step"', embedding=target_vector)
        noise = store.save_memory(content="unrelated caveman style memory", embedding=noise_vector)

        searcher = MemorySearcher(store)
        results = searcher.search("dogfood", limit=2)
        ranked_ids = [result.memory.id for result in results]
        # The memory containing "dogfood" ranks first despite lower cosine.
        assert ranked_ids[0] == target.id
        assert noise.id in ranked_ids


class TestMemoryEmbedders:
    """Consolidated tests for NullEmbedder, SpacyEmbedder, OpenAIEmbedder, and factory."""

    @pytest.mark.tier2
    def test_null_embedder(self):
        """Verify NullEmbedder properties and return value."""
        embedder = NullEmbedder()
        assert embedder.embed("test text") is None
        assert embedder.dimension == 0
        assert embedder.name == "none"

    @pytest.mark.tier2
    def test_spacy_embedder(self):
        """Verify SpacyEmbedder embeds using spaCy NLP and exposes properties."""

        class FakeDoc:
            def __init__(self, text):
                self.text = text
                self.has_vector = True
                self.vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        class FakeNLP:
            meta: ClassVar[dict[str, str]] = {"name": "fake_model"}

            def __call__(self, text):
                return FakeDoc(text)

        embedder = SpacyEmbedder(FakeNLP())
        result = embedder.embed("test")
        assert result is not None
        np.testing.assert_array_almost_equal(result, [1.0, 2.0, 3.0])
        assert embedder.dimension == 300
        assert embedder.name == "spacy:fake_model"

    @pytest.mark.tier2
    def test_openai_embedder(self):
        """Verify OpenAIEmbedder client interactions, models, and dimensions."""

        class FakeClient:
            pass

        embedder_small = OpenAIEmbedder(FakeClient(), model="text-embedding-3-small")
        assert embedder_small.dimension == 1536
        assert embedder_small.name == "openai:text-embedding-3-small"

        embedder_large = OpenAIEmbedder(FakeClient(), model="text-embedding-3-large")
        assert embedder_large.dimension == 3072

        with pytest.raises(ValueError, match="Unknown OpenAI embedding model"):
            OpenAIEmbedder(FakeClient(), model="unknown_model")

        # Fake embedding client calls
        class FakeEmbeddingData:
            embedding: ClassVar[list] = [1.0, 2.0, 3.0]

        class FakeResponse:
            data: ClassVar[list] = [FakeEmbeddingData()]

        class FakeEmbeddings:
            def create(self, model, input):
                return FakeResponse()

        class FakeEmbeddingClient:
            embeddings = FakeEmbeddings()

        embedder_client = OpenAIEmbedder(FakeEmbeddingClient(), model="text-embedding-3-small")
        result = embedder_client.embed("test")
        np.testing.assert_array_almost_equal(result, [1.0, 2.0, 3.0])

        # Exception handling
        class FakeFailingClient:
            def embeddings(self):
                return self

            def create(self, model, input):
                raise Exception("API error")

        embedder_failing = OpenAIEmbedder(FakeFailingClient(), model="text-embedding-3-small")
        assert embedder_failing.embed("test") is None

    @pytest.mark.tier2
    def test_openai_embedder_custom_model_dimension(self):
        """Non-catalog models (e.g. local omlx/LM Studio servers) work with an explicit dimension."""
        embedder = OpenAIEmbedder(model="Qwen3-Embedding-0.6B-8bit", dimension=1024)
        assert embedder.dimension == 1024
        assert embedder.name == "openai:Qwen3-Embedding-0.6B-8bit"

        # Unknown model without dimension still rejected
        with pytest.raises(ValueError, match="Unknown OpenAI embedding model"):
            OpenAIEmbedder(model="some-unknown-model")

        # Dimension conflicting with a known model rejected
        with pytest.raises(ValueError, match="conflicts"):
            OpenAIEmbedder(model="text-embedding-3-small", dimension=999)

        # Non-positive dimension rejected
        with pytest.raises(ValueError, match="positive"):
            OpenAIEmbedder(model="some-unknown-model", dimension=0)

    @pytest.mark.tier2
    def test_create_embedder_factory(self):
        """Verify create_embedder instantiates correct classes."""
        assert isinstance(create_embedder("none"), NullEmbedder)

        class FakeNLP:
            meta: ClassVar[dict] = {"name": "test"}

            def __call__(self, text):
                return type("Doc", (), {"has_vector": False})()

        assert isinstance(create_embedder("spacy", nlp=FakeNLP()), SpacyEmbedder)

        # OpenAI branch with custom model + dimension pass-through
        custom_embedder = create_embedder(
            "openai",
            base_url="http://localhost:8000/v1",
            api_key="dummy",
            openai_model="Qwen3-Embedding-0.6B-8bit",
            dimension=1024,
        )
        assert isinstance(custom_embedder, OpenAIEmbedder)
        assert custom_embedder.dimension == 1024


class TestMemoryViewerScreenIntegration:
    """Consolidated test cases for MemoryViewerScreen."""

    @pytest.mark.tier2
    def test_memory_viewer_screen_lifecycle_and_bindings(self):
        """Verify screen instantiation, hotkey bindings, and push screen actions."""
        session_mock = MagicMock()
        screen = MemoryViewerScreen(session=session_mock)
        assert screen._session == session_mock

        # MainScreen binding for ctrl+m
        has_binding = False
        for binding_tuple in MainScreen.BINDINGS:
            if binding_tuple[0] == "ctrl+m" and binding_tuple[1] == "open_memory_viewer":
                has_binding = True
                break
        assert has_binding is True

        # Open memory viewer action
        event_bus_mock = MagicMock()
        app_mock = MagicMock()

        from textual._context import active_app

        main_screen = MainScreen(session=session_mock, event_bus=event_bus_mock)

        reset_token = active_app.set(app_mock)
        try:
            main_screen.action_open_memory_viewer()
        finally:
            active_app.reset(reset_token)

        app_mock.push_screen.assert_called_once()
        arguments, _unused_kwargs = app_mock.push_screen.call_args
        assert isinstance(arguments[0], MemoryViewerScreen)
        assert arguments[0]._session == session_mock


class TestProjectMemorySystem:
    """Consolidated tests for project ID, hashing, FileEntry, ProjectPrimer, change detection, and IO."""

    @pytest.mark.tier2
    def test_project_id_generation(self, tmp_path):
        """Verify project ID generation for git and non-git projects."""
        # Case 1: Git repo HTTPS
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        config_path = git_dir / "config"
        config_path.write_text('[remote "origin"]\n    url = https://github.com/user/repo.git\n')
        head = git_dir / "HEAD"
        head.write_text("ref: refs/heads/main\n")

        project_id = _project_id(tmp_path)
        assert project_id == "github.com/user/repo"

        # Case 2: Non-git project uses hashed path
        non_git_path = tmp_path / "nongit"
        non_git_path.mkdir()
        project_id_nongit = _project_id(non_git_path)
        assert project_id_nongit.startswith("anon:")
        assert len(project_id_nongit) == 17

    @pytest.mark.tier2
    def test_file_hashing_and_entry(self, tmp_path):
        """Verify file hashing and FileEntry initialization."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("hello world")
        hash_one = _hash_file(test_file)
        hash_two = _hash_file(test_file)
        assert hash_one == hash_two
        assert len(hash_one) == 64
        assert _hash_file(Path("/nonexistent/file.txt")) is None

        # FileEntry defaults
        entry_default = FileEntry(path="test.py", content_hash="abc123")
        assert entry_default.path == "test.py"
        assert entry_default.language == ""

        # FileEntry fields
        entry_fields = FileEntry(
            path="src/main.py",
            content_hash="def456",
            language="python",
            summary="Main entry",
            size_bytes=1024,
        )
        assert entry_fields.language == "python"

    @pytest.mark.tier2
    def test_project_primer_operations(self, tmp_path):
        """Verify ProjectPrimer field serialization and change detection."""
        primer = ProjectPrimer(project_id="test_project", project_root=str(tmp_path))
        assert primer.project_id == "test_project"
        assert primer.turn_count == 0

        # Serialization
        primer.add_file("main.py", "print('hello')", summary="main script")
        serialized_dict = primer.to_dict()
        assert serialized_dict["project_id"] == "test_project"
        assert len(serialized_dict["key_files"]) == 1

        deserialized_primer = ProjectPrimer.from_dict(serialized_dict)
        assert deserialized_primer.project_id == "test_project"
        assert len(deserialized_primer.key_files) == 1
        assert deserialized_primer.key_files[0].path == "main.py"

        # Change detection
        test_file = tmp_path / "main.py"
        test_file.write_text("print('hello')")
        assert primer.verify_files(tmp_path) == []

        test_file.write_text("print('changed')")
        changed_files = primer.verify_files(tmp_path)
        assert "main.py" in changed_files
        assert primer.has_stale_files()

        primer.mark_fresh("main.py")
        assert not primer.has_stale_files()

        # Language detection and extension map
        primer.add_file("main.rs", "fn main() {}")
        assert primer.key_files[1].language == "rust"
        assert _EXTENSION_MAP["py"] == "python"

        # Remove file
        primer.remove_file("main.py")
        assert len(primer.key_files) == 1

    @pytest.mark.tier2
    def test_from_dict_does_not_mutate_input(self, tmp_path):
        """from_dict must not mutate the caller's dict (no destructive pop)."""
        data = {
            "project_id": "p1",
            "project_root": str(tmp_path),
            "key_files": [{"path": "a.py", "content_hash": "h1"}],
        }
        snapshot = dict(data)

        primer = ProjectPrimer.from_dict(data)

        assert primer.project_id == "p1"
        assert len(primer.key_files) == 1
        assert primer.key_files[0].path == "a.py"
        # The caller's dict must be untouched: key_files preserved, no keys removed
        assert data == snapshot
        assert data["key_files"] == [{"path": "a.py", "content_hash": "h1"}]

        # An explicit _stale_files key must also be absorbed without removal
        data_with_stale = {"project_id": "p2", "project_root": str(tmp_path), "_stale_files": ["a.py"]}
        before = dict(data_with_stale)
        ProjectPrimer.from_dict(data_with_stale)
        assert data_with_stale == before

    @pytest.mark.tier2
    def test_project_root_detection(self, tmp_path, monkeypatch):
        """Verify project root detection logic."""
        git_dir = tmp_path / "subdir" / ".git"
        git_dir.mkdir(parents=True)
        assert detect_project_root(str(tmp_path / "subdir" / "file.txt")) == tmp_path / "subdir"

        monkeypatch.chdir(tmp_path)
        assert detect_project_root() == tmp_path

    @pytest.mark.tier2
    def test_primer_io_lifecycle(self, tmp_path):
        """Verify saving, loading, listing, and deleting primers."""
        import dendrophis.memory.project as project_module

        original = project_module._PRIMER_DIR
        project_module._PRIMER_DIR = tmp_path
        try:
            primer_one = ProjectPrimer(project_id="proj_one", project_root="/path/one", project_name="Project One")
            primer_one.add_file("main.py", "print('one')")
            save_primer(primer_one)

            primer_two = ProjectPrimer(project_id="proj_two", project_root="/path/two", project_name="Project Two")
            save_primer(primer_two)

            # Load
            loaded = load_primer("proj_one")
            assert loaded is not None
            assert loaded.project_name == "Project One"

            # List
            primer_list = list_primers()
            assert len(primer_list) == 2

            # Delete
            assert delete_primer("proj_one") is True
            assert load_primer("proj_one") is None
        finally:
            project_module._PRIMER_DIR = original


# --- A: tz-aware timestamp normalization --------------------------------------
#
# All persisted timestamps are naive local ISO strings, but a timestamp carrying
# a UTC offset (e.g. written by an external tool) used to break the naive
# arithmetic and silently degrade to the "unknown" defaults.


@pytest.mark.tier2
def test_recency_score_accepts_tz_aware_timestamps():
    from datetime import datetime, timedelta, timezone

    from dendrophis.memory.search import MemorySearcher

    aware_recent = datetime.now(UTC).isoformat()
    assert MemorySearcher._recency_score(aware_recent) > 0.9  # was 0.5 (TypeError default)

    # Naive timestamps still work, and unparseable input still gets the default.
    naive_old = (datetime.now() - timedelta(days=60)).isoformat()
    assert MemorySearcher._recency_score(naive_old) < 0.3
    assert MemorySearcher._recency_score("not-a-date") == 0.5


@pytest.mark.tier2
def test_humanize_time_accepts_tz_aware_timestamps():
    from datetime import datetime, timedelta, timezone

    from dendrophis.memory.association import MemoryAssociationGenerator

    aware_now = datetime.now(UTC).isoformat()
    assert MemoryAssociationGenerator._humanize_time(aware_now) == "earlier today"

    aware_days_ago = (datetime.now(UTC) - timedelta(days=3)).isoformat()
    expected = (datetime.now() - timedelta(days=3)).strftime("%A")
    assert MemoryAssociationGenerator._humanize_time(aware_days_ago) == expected


class TestSearchSemantic:
    """MemorySearcher.search_semantic - pure cosine over stored vectors."""

    @pytest.mark.tier2
    def test_returns_none_without_embedder(self, store):
        """NullEmbedder -> None (signal that embeddings are unavailable, not 'no matches')."""
        store.save_memory(content="anything")
        assert MemorySearcher(store).search_semantic("anything") is None

    @pytest.mark.tier2
    def test_cosine_ranking_method_and_min_score(self, tmp_path):
        embedder = StaticEmbedder(
            {
                "fruit query": [1.0, 0.0, 0.0],
                "fruit salad recipe": [1.0, 0.0, 0.0],  # cosine 1.0
                "fruit nutrition facts": [0.9, 0.1, 0.0],  # high cosine
                "quantum entanglement": [0.0, 1.0, 0.0],  # cosine 0.0
            }
        )
        store = MemoryStore(str(tmp_path / "semantic.db"), embedder=embedder)
        exact_id = store.save_memory(content="fruit salad recipe").id
        store.save_memory(content="fruit nutrition facts")
        store.save_memory(content="quantum entanglement")

        searcher = MemorySearcher(store)
        results = searcher.search_semantic("fruit query", limit=5, min_score=0.0)
        assert results is not None
        assert all(result.method == "semantic" for result in results)
        assert results[0].memory.id == exact_id
        assert results[0].score == pytest.approx(1.0)
        assert results[-1].score == pytest.approx(0.0)  # orthogonal ranks last

        filtered = searcher.search_semantic("fruit query", limit=5, min_score=0.5)
        assert filtered is not None
        assert all(result.score >= 0.5 for result in filtered)
        assert all(result.memory.content != "quantum entanglement" for result in filtered)

    @pytest.mark.tier2
    def test_skips_entries_without_vectors(self, tmp_path):
        embedder = StaticEmbedder({"query": [1.0, 0.0, 0.0], "vec memory": [1.0, 0.0, 0.0]})
        store = MemoryStore(str(tmp_path / "mixed.db"), embedder=embedder)
        store.save_memory(content="vec memory")  # stored with a vector
        store.embedder = NullEmbedder()
        store.save_memory(content="no vec memory")  # stored with NULL embedding
        store.embedder = embedder

        results = MemorySearcher(store).search_semantic("query", min_score=0.0)
        assert results is not None
        assert [result.memory.content for result in results] == ["vec memory"]

    @pytest.mark.tier2
    def test_project_ids_scoping(self, tmp_path):
        embedder = StaticEmbedder({"query": [1.0, 0.0, 0.0], "a memory": [1.0, 0.0, 0.0], "b memory": [1.0, 0.0, 0.0]})
        store = MemoryStore(str(tmp_path / "scoped.db"), embedder=embedder)
        store.save_memory(content="a memory", project_id="proj_a")
        store.save_memory(content="b memory", project_id="proj_b")

        results = MemorySearcher(store).search_semantic("query", project_ids=["proj_a"])
        assert results is not None
        assert [result.memory.project_id for result in results] == ["proj_a"]


class TestAssociationSemantic:
    """on_turn is semantic when the embedder works; keyword hybrid only as fallback."""

    @staticmethod
    def _force_trigger(generator):
        generator._turns_since_last = 0
        generator._next_trigger = 1

    @pytest.mark.tier2
    def test_semantic_match_without_keyword_overlap(self, tmp_path):
        from dendrophis.memory.association import MemoryAssociationGenerator

        embedder = StaticEmbedder(
            {
                "tell me about boats": [1.0, 0.0, 0.0],
                # cosine 1.0 with the trigger but shares no words with it
                "sailing dinghy purchase decision": [1.0, 0.0, 0.0],
                "unrelated tax note": [0.0, 1.0, 0.0],
            }
        )
        store = MemoryStore(str(tmp_path / "assoc.db"), embedder=embedder)
        store.save_memory(content="sailing dinghy purchase decision", project_id="global")
        store.save_memory(content="unrelated tax note", project_id="global")

        generator = MemoryAssociationGenerator(store)
        self._force_trigger(generator)
        event = generator.on_turn("tell me about boats")
        assert event is not None
        assert event.confidence == "strong"
        assert event.memory_content == "sailing dinghy purchase decision"
        assert event.relevance_score == pytest.approx(1.0)

    @pytest.mark.tier2
    def test_weak_tier_for_moderate_cosine(self, tmp_path):
        from dendrophis.memory.association import MemoryAssociationGenerator

        # cosine ~0.41: above the weak floor (0.35), below strong (0.5)
        embedder = StaticEmbedder(
            {"trigger words": [1.0, 0.0, 0.0], "some memory": [0.4, 0.9, 0.0], "other memory": [0.0, 1.0, 0.0]}
        )
        store = MemoryStore(str(tmp_path / "assoc_weak.db"), embedder=embedder)
        store.save_memory(content="some memory", project_id="global")
        store.save_memory(content="other memory", project_id="global")

        generator = MemoryAssociationGenerator(store)
        self._force_trigger(generator)
        event = generator.on_turn("trigger words")
        assert event is not None
        assert event.confidence == "weak"
        assert event.memory_content == "some memory"

    @pytest.mark.tier2
    def test_below_weak_threshold_goes_random(self, tmp_path):
        from dendrophis.memory.association import MemoryAssociationGenerator

        embedder = StaticEmbedder({"zzz qqq": [0.0, 0.0, 1.0], "some memory": [1.0, 0.0, 0.0]})
        store = MemoryStore(str(tmp_path / "assoc_random.db"), embedder=embedder)
        store.save_memory(content="some memory", project_id="global")

        generator = MemoryAssociationGenerator(store)
        self._force_trigger(generator)
        event = generator.on_turn("zzz qqq")
        assert event is not None
        assert event.confidence == "random"  # cosine 0.0 < weak floor -> mind wanders
        assert event.memory_content == "some memory"

    @pytest.mark.tier2
    def test_keyword_fallback_when_embedder_unavailable(self, tmp_path):
        from dendrophis.memory.association import MemoryAssociationGenerator

        store = MemoryStore(str(tmp_path / "assoc_fallback.db"), nlp=None)  # NullEmbedder
        store.save_memory(content="python programming language notes", project_id="global")

        generator = MemoryAssociationGenerator(store)
        self._force_trigger(generator)
        event = generator.on_turn("python programming language")
        assert event is not None
        assert event.confidence in ("strong", "weak")
        assert "python programming language notes" in event.memory_content


class TestOpenAIEmbedderFailureSignal:
    """A broken embedder must be visible: one warning per outage, not silent debug."""

    @pytest.mark.tier2
    def test_warns_once_per_outage_and_resets_on_success(self, caplog):
        class FakeFailingClient:
            def embeddings(self):
                return self

            def create(self, model, input):
                raise RuntimeError("API error")

        class FakeEmbeddingData:
            embedding: ClassVar[list] = [1.0, 2.0, 3.0]

        class FakeResponse:
            data: ClassVar[list] = [FakeEmbeddingData()]

        class FakeEmbeddings:
            def create(self, model, input):
                return FakeResponse()

        class FakeWorkingClient:
            embeddings = FakeEmbeddings()

        embedder = OpenAIEmbedder(FakeFailingClient(), model="text-embedding-3-small")
        with caplog.at_level(logging.DEBUG, logger="dendrophis.memory.embedder"):
            assert embedder.embed("a") is None
            assert embedder.embed("b") is None
        warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "degrades to keyword-only" in warnings[0].getMessage()

        # A success clears the flag, so the next outage warns again.
        embedder._client = FakeWorkingClient()
        with caplog.at_level(logging.DEBUG, logger="dendrophis.memory.embedder"):
            assert embedder.embed("c") is not None
            assert embedder._failure_warned is False
            embedder._client = FakeFailingClient()
            assert embedder.embed("d") is None
        warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
        assert len(warnings) == 2


class TestMemoryStoreStabilityRegressions:
    """Regression tests for memory summaries, thread-safe close, prefix score, and search hygiene."""

    @pytest.mark.tier2
    def test_summary_preserved_across_update_get_list_and_search(self, store):
        entry = store.save_memory(content="Detailed architecture note about SQLite WAL locking.", project_id="proj1")
        updated = store.update_memory(entry.id, summary="SQLite WAL locking summary")
        assert updated is not None
        assert updated.summary == "SQLite WAL locking summary"

        fetched = store.get_memory(entry.id)
        assert fetched is not None
        assert fetched.summary == "SQLite WAL locking summary"

        listed = store.list_memories(project_id="proj1", include_embeddings=False)
        assert len(listed) == 1
        assert listed[0].summary == "SQLite WAL locking summary"

        searcher = MemorySearcher(store)
        results = searcher.search("WAL locking", project_id="proj1")
        assert len(results) == 1
        assert results[0].memory.summary == "SQLite WAL locking summary"

    @pytest.mark.tier2
    def test_close_invalidates_other_thread_cached_connection(self, tmp_path):
        import threading

        store = MemoryStore(str(tmp_path / "threaded_close.db"), nlp=None)
        store.save_memory(content="initial memory")

        worker_errors: list[Exception] = []
        ready_event = threading.Event()
        continue_event = threading.Event()

        def worker_task() -> None:
            try:
                assert len(store.list_memories()) == 1
                ready_event.set()
                continue_event.wait(timeout=5.0)
                # After main thread calls close(), this worker must transparently
                # open a fresh connection instead of reusing the closed one.
                assert len(store.list_memories()) == 1
            except Exception as worker_error:
                worker_errors.append(worker_error)

        worker_thread = threading.Thread(target=worker_task)
        worker_thread.start()
        assert ready_event.wait(timeout=5.0)
        store.close()
        continue_event.set()
        worker_thread.join(timeout=5.0)
        store.close()

        assert worker_errors == []

    @pytest.mark.tier2
    def test_increment_score_resolves_unique_prefix(self, store):
        entry = store.save_memory(content="prefix score target")
        store.increment_score(entry.id[:8], amount=2.5)
        refreshed = store.get_memory(entry.id)
        assert refreshed is not None
        assert refreshed.score == 2.5

    @pytest.mark.tier2
    def test_search_skips_corrupt_and_non_finite_embedding_blobs(self, tmp_path):
        embedder = StaticEmbedder({"alpha": [1.0, 0.0, 0.0], "alpha valid entry": [1.0, 0.0, 0.0]})
        store = MemoryStore(str(tmp_path / "corrupt_blob.db"), embedder=embedder)
        good_entry = store.save_memory(content="alpha valid entry")
        corrupt_entry = store.save_memory(content="corrupt blob entry")
        nan_entry = store.save_memory(content="nan blob entry")

        with store._connect() as conn:
            # 3 bytes is not a multiple of float32 (4 bytes)
            conn.execute("UPDATE memories SET embedding = ? WHERE id = ?", (b"abc", corrupt_entry.id))
            nan_blob = np.array([float("nan"), 0.0, 0.0], dtype=np.float32).tobytes()
            conn.execute("UPDATE memories SET embedding = ? WHERE id = ?", (nan_blob, nan_entry.id))

        searcher = MemorySearcher(store)
        hybrid_results = searcher.search("alpha")
        assert any(result.memory.id == good_entry.id for result in hybrid_results)

        semantic_results = searcher.search_semantic("alpha")
        assert semantic_results is not None
        assert [result.memory.id for result in semantic_results] == [good_entry.id]

    @pytest.mark.tier2
    def test_autocomplete_tags_escapes_like_wildcards(self, store):
        store.save_memory(content="memory one", tags=["foo_bar", "fooXbar", "percent%tag", "plain"])
        searcher = MemorySearcher(store)

        underscore_matches = [tag_name for tag_name, _count in searcher.autocomplete_tags("foo_")]
        assert underscore_matches == ["foo_bar"]

        percent_matches = [tag_name for tag_name, _count in searcher.autocomplete_tags("percent%")]
        assert percent_matches == ["percent%tag"]

    @pytest.mark.tier2
    def test_project_primer_verify_preserves_staleness_across_calls_and_reload(self, tmp_path):
        """Repeated verify_files() calls or reload must keep changed files stale until mark_fresh()."""
        from dendrophis.memory import project as project_module

        original_dir = project_module._PRIMER_DIR
        project_module._PRIMER_DIR = tmp_path / "primers"
        try:
            target = tmp_path / "module.py"
            target.write_text("value = 1\n")
            primer = ProjectPrimer(project_id="stale_test", project_root=str(tmp_path), project_name="stale")
            primer.add_file("module.py", "value = 1\n", summary="Original summary")
            save_primer(primer)

            target.write_text("value = 2\n")
            assert primer.verify_files(tmp_path) == ["module.py"]
            # Second call before mark_fresh must still report stale!
            assert primer.verify_files(tmp_path) == ["module.py"]
            assert primer.has_stale_files()

            # Saving and reloading before mark_fresh must also preserve staleness!
            save_primer(primer)
            reloaded = load_primer("stale_test")
            assert reloaded is not None
            assert reloaded.verify_files(tmp_path) == ["module.py"]

            # add_file after verify_files must invalidate stale summary & clear _stale_files
            reloaded.add_file("module.py", "value = 2\n", summary="Fresh summary")
            assert not reloaded.has_stale_files()
            assert reloaded.key_files[0].summary == "Fresh summary"

            # mark_fresh advances content_hash and restores mtime_ns so next verify is clean
            target.write_text("value = 3\n")
            assert reloaded.verify_files(tmp_path) == ["module.py"]
            reloaded.mark_fresh("module.py")
            assert not reloaded.has_stale_files()
            assert reloaded.key_files[0].mtime_ns > 0
            assert reloaded.verify_files(tmp_path) == []
        finally:
            project_module._PRIMER_DIR = original_dir

    @pytest.mark.tier2
    def test_searcher_cache_does_not_thrash_across_threads_and_detects_external_writes(self, tmp_path):
        """Separate thread-local connections must share cache without thrashing and still
        invalidate when an external SQLite connection modifies the database."""
        import sqlite3
        import threading

        db_path = tmp_path / "threaded_search.db"
        store = MemoryStore(str(db_path))
        try:
            store.save_memory(content="shared cached entry", tags=["shared"])
            searcher = MemorySearcher(store)

            # Warm cache on main thread.
            first_bundle = searcher._get_cached_candidates(
                project_id=None, source=None, tag=None, project_ids=None, need_vectors=False
            )
            worker_bundles = []

            def run_in_worker() -> None:
                worker_bundles.append(
                    searcher._get_cached_candidates(
                        project_id=None, source=None, tag=None, project_ids=None, need_vectors=False
                    )
                )

            worker_thread = threading.Thread(target=run_in_worker)
            worker_thread.start()
            worker_thread.join(timeout=5.0)

            assert len(worker_bundles) == 1
            # Same cached bundle object reused across threads (no PRAGMA data_version thrash)
            assert worker_bundles[0] is first_bundle

            # External write via a separate SQLite connection must invalidate cache.
            external_conn = sqlite3.connect(str(db_path))
            try:
                external_conn.execute(
                    "INSERT INTO memories (id, content, tags, source, created_at, updated_at, score, project_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        "ext_mem_1",
                        "externally inserted entry",
                        "[]",
                        "manual",
                        "2026-12-25T00:00:00",
                        "2026-12-25T00:00:00",
                        0.0,
                        None,
                    ),
                )
                external_conn.commit()
            finally:
                external_conn.close()

            after_external_bundle = searcher._get_cached_candidates(
                project_id=None, source=None, tag=None, project_ids=None, need_vectors=False
            )
            assert after_external_bundle is not first_bundle
            assert any(entry.id == "ext_mem_1" for entry in after_external_bundle[0])
        finally:
            store.close()
