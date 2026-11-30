import json
import math
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset

from .config import ROOT

RAW = ROOT / "data" / "raw"
CORPUS_PATH = RAW / "corpus.jsonl"
QUERIES_PATH = RAW / "queries.jsonl"
SPLITS_PATH = ROOT / "data" / "splits.json"


def source_path(doc_id: str, title: str = "") -> str:
    """Extract the file path portion of a FreshStack chunk ID."""
    head = doc_id.rsplit("_", 2)
    if len(head) == 3 and head[1].isdigit() and head[2].isdigit():
        return head[0]
    for delimiter in ("::", "#"):
        if delimiter in doc_id:
            return doc_id.split(delimiter, 1)[0]
    head, separator, tail = doc_id.rpartition(":")
    if separator and tail.isdigit():
        return head
    return title or doc_id


def indexed_text(doc_id: str, text: str, title: str = "") -> str:
    return f"File: {source_path(doc_id, title)}\n{text}"


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize_corpus_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    variants: dict[str, set[str]] = {}
    for row in rows:
        doc_id = str(row["_id"])
        text = str(row.get("text") or "")
        title = str(row.get("title") or "")
        if doc_id not in grouped:
            grouped[doc_id] = {"doc_id": doc_id, "title": title}
            variants[doc_id] = set()
        if text not in variants[doc_id]:
            variants[doc_id].add(text)
            grouped[doc_id].setdefault("text_variants", []).append(text)
    docs = []
    for doc_id, record in grouped.items():
        chunks = record.pop("text_variants")
        text = "\n\n".join(chunks)
        docs.append({
            **record,
            "text": text,
            "indexed_text": indexed_text(doc_id, text, record["title"]),
        })
    return docs


def load_local_corpus() -> list[dict[str, Any]]:
    if not CORPUS_PATH.exists():
        raise FileNotFoundError("Run `kpn-rag ingest` first to download the dataset.")
    return _read_jsonl(CORPUS_PATH)


def load_local_queries() -> list[dict[str, Any]]:
    if not QUERIES_PATH.exists():
        raise FileNotFoundError("Run `kpn-rag ingest` first to download the dataset.")
    return _read_jsonl(QUERIES_PATH)


def ensure_splits(queries: list[dict[str, Any]]) -> dict[str, list[str]]:
    if SPLITS_PATH.exists():
        with SPLITS_PATH.open(encoding="utf-8") as handle:
            split = json.load(handle)
        expected = set(split.get("dev", [])) | set(split.get("test", []))
        actual = {str(query["query_id"]) for query in queries}
        if expected != actual:
            raise ValueError("Saved split IDs do not match the downloaded query dataset")
        return split

    ids = sorted(str(query["query_id"]) for query in queries)
    shuffled = ids.copy()
    random.Random(42).shuffle(shuffled)
    dev_size = math.ceil(len(ids) * 0.30)
    split = {"seed": 42, "dev": sorted(shuffled[:dev_size]), "test": sorted(shuffled[dev_size:])}
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SPLITS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(split, handle, indent=2)
        handle.write("\n")
    return split


def ingest_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]]]:
    RAW.mkdir(parents=True, exist_ok=True)
    if CORPUS_PATH.exists() and QUERIES_PATH.exists():
        docs = load_local_corpus()
        query_rows = load_local_queries()
        return docs, query_rows, ensure_splits(query_rows)
    if CORPUS_PATH.exists() != QUERIES_PATH.exists():
        raise FileNotFoundError("Only part of the local dataset cache exists; remove it and rerun ingest.")
    corpus = load_dataset("freshstack/corpus-oct-2024", "langchain", split="train")
    queries = load_dataset("freshstack/queries-oct-2024", "langchain", split="test")
    docs = normalize_corpus_rows(list(corpus))
    query_rows = []
    seen_query_ids: set[str] = set()
    for row in queries:
        query_id = str(row["query_id"])
        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate query ID: {query_id}")
        seen_query_ids.add(query_id)
        query_rows.append({
            "query_id": query_id,
            "query_title": str(row.get("query_title") or ""),
            "query_text": str(row.get("query_text") or ""),
            "answer_text": str(row.get("answer_text") or ""),
            "nuggets": row.get("nuggets") or [],
        })
    query_rows.sort(key=lambda query: query["query_id"])
    _write_jsonl(CORPUS_PATH, docs)
    _write_jsonl(QUERIES_PATH, query_rows)
    split = ensure_splits(query_rows)
    return docs, query_rows, split


def query_text(query: dict[str, Any]) -> str:
    return f"{query['query_title']} {query['query_text']}".strip()


def query_qrels(query: dict[str, Any]) -> dict[str, int]:
    qrels: dict[str, int] = {}
    for nugget in query.get("nuggets", []):
        for doc_id in nugget.get("relevant_corpus_ids", []):
            key = str(doc_id)
            qrels[key] = qrels.get(key, 0) + 1
    return qrels


def query_citation_judgments(query: dict[str, Any]) -> tuple[set[str], set[str]]:
    relevant: set[str] = set()
    non_relevant: set[str] = set()
    for nugget in query.get("nuggets", []):
        relevant.update(str(doc_id) for doc_id in nugget.get("relevant_corpus_ids", []))
        non_relevant.update(str(doc_id) for doc_id in nugget.get("non_relevant_corpus_ids", []))
    non_relevant.difference_update(relevant)
    return relevant, non_relevant


def query_nugget_qrels(query: dict[str, Any]) -> dict[str, set[str]]:
    return {
        str(nugget.get("_id", index)): {
            str(doc_id) for doc_id in nugget.get("relevant_corpus_ids", [])
        }
        for index, nugget in enumerate(query.get("nuggets", []))
    }
