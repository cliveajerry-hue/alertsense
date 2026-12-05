"""Search a small library of public troubleshooting docs (RAG).

Build the index once from the project root:  python src/rag.py
That reads data/docs/*.txt (from src/fetch_docs.py) and writes data/index/.
"""
import json
from functools import cache
from pathlib import Path

import faiss
import numpy as np

from fetch_docs import read_sources

DOCS, INDEX = Path("data/docs"), Path("data/index")
MODEL = "all-MiniLM-L6-v2"  # small local embedding model, runs on CPU, no API key


@cache
def _model():
    from sentence_transformers import SentenceTransformer  # slow import, so only when needed
    return SentenceTransformer(MODEL)


def embed_texts(texts: list[str]) -> np.ndarray:
    """One unit-length vector per text, so inner product = cosine similarity."""
    return _model().encode(texts, normalize_embeddings=True, batch_size=32).astype("float32")


def chunk_text(text: str, size: int = 1000, min_size: int = 200) -> list[str]:
    """Pack whole lines into chunks of about `size` characters. Tiny leftovers (menus, footers) are dropped."""
    chunks, current = [], ""
    for line in text.splitlines():
        if current and len(current) + len(line) > size:
            chunks.append(current)
            current = ""
        current += line[:size] + "\n"  # cap very long lines so one line never makes a huge chunk
    chunks.append(current)
    return [c.strip() for c in chunks if len(c.strip()) >= min_size]


class DocIndex:
    """FAISS index over doc chunks. Each chunk is a dict: id, title, url, text."""

    def __init__(self, chunks: list[dict], vectors: np.ndarray, embed=embed_texts):
        self.chunks, self.embed = chunks, embed
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # exact search, fine for about 1000 chunks
        self.index.add(vectors)

    @classmethod
    def build(cls, chunks: list[dict], embed=embed_texts) -> "DocIndex":
        return cls(chunks, embed([c["text"] for c in chunks]), embed)

    def search(self, query: str, k: int = 4) -> list[dict]:
        scores, ids = self.index.search(self.embed([query]), k)
        return [{**self.chunks[i], "score": round(float(s), 3)} for s, i in zip(scores[0], ids[0]) if i >= 0]

    def save(self, folder: Path = INDEX) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "chunks.faiss"))
        (folder / "chunks.json").write_text(json.dumps(self.chunks, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path = INDEX, embed=embed_texts) -> "DocIndex":
        obj = cls.__new__(cls)
        obj.chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        obj.index, obj.embed = faiss.read_index(str(folder / "chunks.faiss")), embed
        return obj


def load_chunks() -> list[dict]:
    chunks = []
    for src in read_sources():
        path = DOCS / f"{src['id']}.txt"
        if not path.exists():
            continue
        for n, text in enumerate(chunk_text(path.read_text(encoding="utf-8"))):
            chunks.append({"id": f"{src['id']}#{n}", "title": src["title"], "url": src["url"], "text": text})
    return chunks


def main() -> None:
    chunks = load_chunks()
    index = DocIndex.build(chunks)
    index.save()
    print(f"indexed {len(chunks)} chunks from {len({c['url'] for c in chunks})} docs into {INDEX}")
    for hit in index.search("CPU spike at the same time every day caused by a scheduled cron job", k=3):
        print(hit["score"], hit["id"], hit["text"][:100].replace("\n", " "))


if __name__ == "__main__":
    main()
