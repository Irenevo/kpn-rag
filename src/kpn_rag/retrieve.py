import time
import hashlib
import re
from typing import Any

import numpy as np

from .config import EMBED_MODEL, GEN_MODEL
from .index import code_tokens, load_bm25, load_embeddings
from .llm import completion, embedding
from .config import ROOT

RRF_K = 60
RANK_DEPTH = 100
TOP_K = 15


def _bm25_rank(model: Any, query: str, k: int = RANK_DEPTH) -> list[int]:
    tokens = code_tokens(query)
    if not tokens:
        return []
    result = model.retrieve([tokens], k=k)
    return [int(index) for index in result.documents[0] if int(index) >= 0]


def _dense_rank(matrix: np.ndarray, query: str, k: int = RANK_DEPTH) -> list[int]:
    vector = np.asarray(embedding([query], EMBED_MODEL)[0], dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Query embedding is a zero vector")
    scores = np.asarray(matrix @ (vector / norm)).reshape(-1)
    k = min(k, scores.size)
    if k <= 0:
        return []
    candidates = np.argpartition(scores, -k)[-k:]
    return candidates[np.argsort(scores[candidates])[::-1]].astype(int).tolist()


def draft_hypothetical_answer(question: str) -> str:
    cache_dir = ROOT / "indexes" / "cache" / "hyde"
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", GEN_MODEL)
    cache_key = hashlib.sha256(question.encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"{safe_model}-{cache_key}.txt"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")
    prompt = (
        "Write a concise documentation-style hypothetical answer to the question below. "
        "Do not mention that it is hypothetical. Do not invent version-specific facts.\n\n"
        f"Question: {question}"
    )
    answer = completion(
        GEN_MODEL,
        [{"role": "user", "content": prompt}],
        max_tokens=300,
    )
    cache_path.write_text(answer, encoding="utf-8")
    return answer


def reciprocal_rank_fusion(rank_lists: list[list[int]], k: int = RRF_K) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rank_lists:
        for rank, doc_index in enumerate(ranking, start=1):
            scores[doc_index] = scores.get(doc_index, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda doc_index: (-scores[doc_index], doc_index))


class Retriever:
    def __init__(self) -> None:
        self.bm25, self.doc_ids = load_bm25()
        self.embeddings = load_embeddings()
        if self.embeddings.shape[0] != len(self.doc_ids):
            raise ValueError("BM25 and embedding index document counts differ")

    def rank(
        self, question: str, *, method: str = "hybrid", use_hyde: bool = True
    ) -> tuple[list[int], float]:
        started = time.perf_counter()
        if method in ("bm25", "hybrid"):
            bm25_rank = _bm25_rank(self.bm25, question)
        else:
            bm25_rank = []
        if method in ("dense", "hybrid"):
            dense_rank = _dense_rank(self.embeddings, question)
        else:
            dense_rank = []
        if method == "bm25":
            ranking = bm25_rank
        elif method == "dense":
            ranking = dense_rank
        elif method == "hybrid":
            rank_lists = [bm25_rank, dense_rank]
            if use_hyde:
                hypothetical = draft_hypothetical_answer(question)
                rank_lists.append(_dense_rank(self.embeddings, hypothetical))
            ranking = reciprocal_rank_fusion(rank_lists)
        else:
            raise ValueError(f"Unknown retrieval method: {method}")
        return ranking, time.perf_counter() - started

    def retrieve(
        self,
        question: str,
        documents: list[dict[str, Any]],
        *,
        method: str = "hybrid",
        top_k: int = TOP_K,
        use_hyde: bool = True,
    ) -> tuple[list[dict[str, Any]], float]:
        if [str(doc["doc_id"]) for doc in documents] != self.doc_ids:
            raise ValueError("Corpus documents do not match the indexed doc ID order")
        ranking, elapsed = self.rank(question, method=method, use_hyde=use_hyde)
        items = []
        for index in ranking[:top_k]:
            doc = dict(documents[index])
            doc["score"] = float(len(ranking) - ranking.index(index))
            items.append(doc)
        return items, elapsed


def retrieve_ranked(
    question: str,
    method: str = "hybrid",
    *,
    use_hyde: bool = False,
) -> tuple[list[str], float]:
    """Return all ranked document IDs, used by the retrieval-only evaluation."""
    retriever = Retriever()
    ranking, elapsed = retriever.rank(question, method=method, use_hyde=use_hyde)
    return [retriever.doc_ids[index] for index in ranking], elapsed
