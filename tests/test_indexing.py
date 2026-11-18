import uuid

import chromadb
import pytest

from src import rag


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Two small documents and an in-memory vector store holding an old index."""
    docs = tmp_path / "documents"
    docs.mkdir()
    (docs / "a.txt").write_text("Вработените имаат право на годишен одмор. " * 30, encoding="utf-8")
    (docs / "b.txt").write_text("Expenses above the limit need manager approval. " * 30, encoding="utf-8")

    client = chromadb.EphemeralClient()
    name = f"test_{uuid.uuid4().hex}"
    old = client.create_collection(name, metadata=rag.COLLECTION_META)
    old.add(ids=["old_0"], documents=["old chunk"], embeddings=[[1.0, 0.0]],
            metadatas=[{"source": "old.txt"}])

    monkeypatch.setattr(rag, "DOCUMENTS_DIR", docs)
    monkeypatch.setattr(rag, "LABELS_FILE", tmp_path / "labels.json")
    monkeypatch.setattr(rag, "MANIFEST_FILE", tmp_path / "manifest.csv")
    monkeypatch.setattr(rag, "BM25_INDEX_FILE", tmp_path / "bm25_index.json")
    monkeypatch.setattr(rag, "client", client)
    monkeypatch.setattr(rag, "collection", old)
    monkeypatch.setattr(rag, "COLLECTION_NAME", name)
    monkeypatch.setattr(rag, "BATCH_SIZE", 2)
    monkeypatch.setattr(rag, "EMBED_RETRY_SECONDS", 0)
    yield client
    client.delete_collection(name)


def fake_embeddings(texts):
    return [[1.0, float(len(t))] for t in texts]


def test_index_contains_every_document(corpus, monkeypatch):
    monkeypatch.setattr(rag, "create_embeddings", fake_embeddings)

    rag.index_documents()

    counts = rag.index_counts()
    assert set(counts) == {"a.txt", "b.txt"}
    assert sum(counts.values()) == len(rag.load_documents())
    assert rag.BM25_INDEX_FILE.exists()


def test_dropped_connection_is_retried(corpus, monkeypatch):
    calls = {"n": 0}

    def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 3:
            raise ConnectionError("Failed to connect to Ollama")
        return fake_embeddings(texts)

    monkeypatch.setattr(rag, "create_embeddings", flaky)

    rag.index_documents()

    assert set(rag.index_counts()) == {"a.txt", "b.txt"}


def test_failed_run_keeps_the_previous_index(corpus, monkeypatch):
    calls = {"n": 0}

    def dies_midway(texts):
        calls["n"] += 1
        if calls["n"] > 1:   # first batch works, Ollama is gone after it
            raise ConnectionError("Failed to connect to Ollama")
        return fake_embeddings(texts)

    monkeypatch.setattr(rag, "create_embeddings", dies_midway)

    with pytest.raises(ConnectionError):
        rag.index_documents()

    # No half-built index: the old one is untouched.
    assert rag.index_counts() == {"old.txt": 1}
