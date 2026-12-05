"""Retrieval tests. A tiny word-count embedder stands in for the real model so tests are fast and offline."""
import numpy as np

from rag import DocIndex, chunk_text

VOCAB = ["cpu", "cron", "daily", "memory", "swap", "network", "alarm", "threshold"]


def fake_embed(texts):
    vecs = np.array([[t.lower().count(w) for w in VOCAB] for t in texts], dtype="float32") + 1e-3
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


CHUNKS = [
    {"id": "a#0", "title": "Cron", "url": "u1", "text": "cron runs a daily job, cron schedule"},
    {"id": "b#0", "title": "Memory", "url": "u2", "text": "memory pressure and swap usage, memory leaks"},
    {"id": "c#0", "title": "Alarms", "url": "u3", "text": "alarm threshold settings, alarm states"},
]


def test_chunks_respect_size_and_drop_tiny_bits():
    text = "\n".join(["x" * 300] * 10)
    chunks = chunk_text(text, size=1000, min_size=200)
    assert len(chunks) == 4  # 3 lines fit per chunk (909 chars), the 10th line makes a 300-char chunk
    assert all(len(c) <= 1000 for c in chunks)
    assert chunk_text("menu\nhome\nabout") == []  # tiny leftover is dropped


def test_search_finds_the_matching_chunk():
    index = DocIndex.build(CHUNKS, embed=fake_embed)
    hits = index.search("daily cron spike", k=2)
    assert hits[0]["id"] == "a#0"
    assert set(hits[0]) == {"id", "title", "url", "text", "score"}
    assert len(hits) == 2


def test_save_and_load_give_the_same_results(tmp_path):
    DocIndex.build(CHUNKS, embed=fake_embed).save(tmp_path)
    loaded = DocIndex.load(tmp_path, embed=fake_embed)
    assert loaded.search("swap memory", k=1)[0]["id"] == "b#0"
