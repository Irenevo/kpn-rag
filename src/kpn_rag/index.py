import hashlib
import json
import re
from pathlib import Path
from typing import Any

import bm25s
import numpy as np

from .config import EMBED_MODEL, EMBED_MODEL_LABEL, ROOT
from .data import load_local_corpus
from .llm import embedding

INDEX_DIR = ROOT / "indexes"
BM25_DIR = INDEX_DIR / "bm25"
TOKEN_RE = re.compile(
    r"[A-Za-z]+(?:[./][A-Za-z0-9_]+)*|[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+"
)


def code_tokens(text: str) -> list[str]:
    """Keep full code paths/identifiers while also indexing their components."""
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text):
        raw = match.group(0)
        tokens.append(raw.lower())
        if "." in raw or "/" in raw or "_" in raw or any(c.isupper() for c in raw[1:]):
            pieces = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+", raw)
            tokens.extend(piece.lower() for piece in pieces if piece.lower() != raw.lower())
    return tokens


def build_bm25(documents: list[dict[str, Any]]) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    corpus = [doc["indexed_text"] for doc in documents]
    tokens = [code_tokens(text) for text in corpus]
    model = bm25s.BM25()
    model.index(tokens)
    model.save(str(BM25_DIR), corpus=corpus)
    with (INDEX_DIR / "doc_ids.json").open("w", encoding="utf-8") as handle:
        json.dump([doc["doc_id"] for doc in documents], handle)


def load_bm25() -> tuple[Any, list[str]]:
    model = bm25s.BM25.load(str(BM25_DIR), mmap=True)
    with (INDEX_DIR / "doc_ids.json").open(encoding="utf-8") as handle:
        ids = json.load(handle)
    return model, ids


def _embedding_key() -> str:
    safe_label = re.sub(r"[^A-Za-z0-9._-]", "_", EMBED_MODEL_LABEL)
    fingerprint = hashlib.sha256(EMBED_MODEL.encode()).hexdigest()[:10]
    return f"{safe_label}-{fingerprint}"


def _embed_cache_dir() -> Path:
    return INDEX_DIR / f"embeddings-{_embedding_key()}"


def _embedding_path() -> Path:
    return INDEX_DIR / f"embeddings-{_embedding_key()}.npy"


def build_embeddings(documents: list[dict[str, Any]], batch_size: int = 128) -> np.ndarray:
    final_path = _embedding_path()
    cache_dir = _embed_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    texts = [doc["indexed_text"] for doc in documents]
    batches: list[np.ndarray] = []
    for batch_id, start in enumerate(range(0, len(texts), batch_size)):
        batch_path = cache_dir / f"batch-{batch_id:05d}.npy"
        count = min(batch_size, len(texts) - start)
        if batch_path.exists():
            batch = np.load(batch_path)
            if batch.ndim != 2 or batch.shape[0] != count:
                batch_path.unlink()
                batch = np.asarray(embedding(texts[start : start + count], EMBED_MODEL), dtype=np.float32)
                np.save(batch_path, batch)
        else:
            batch = np.asarray(embedding(texts[start : start + count], EMBED_MODEL), dtype=np.float32)
            np.save(batch_path, batch)
        batches.append(batch)
    if not batches:
        raise ValueError("Cannot create embeddings for an empty corpus")
    matrix = np.concatenate(batches).astype(np.float32, copy=False)
    if matrix.shape[0] != len(documents):
        raise ValueError("Embedding count does not match corpus size")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embedding API returned a zero vector")
    matrix /= norms
    np.save(final_path, matrix)
    return matrix


def load_embeddings() -> np.ndarray:
    return np.load(_embedding_path(), mmap_mode="r")


def ingest_indexes(documents: list[dict[str, Any]]) -> None:
    build_bm25(documents)
    build_embeddings(documents)
