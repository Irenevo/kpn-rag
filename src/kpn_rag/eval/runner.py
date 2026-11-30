import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

from ..config import (
    EMBED_MODEL,
    EMBED_MODEL_LABEL,
    GEN_MODEL,
    GEN_MODEL_LABEL,
    JUDGE_MODEL,
    JUDGE_MODEL_LABEL,
    ROOT,
    require_api_key,
)
from ..data import (
    ensure_splits,
    load_local_corpus,
    load_local_queries,
    query_citation_judgments,
    query_nugget_qrels,
    query_qrels,
    query_text,
)
from ..generate import answer_question
from ..index import load_bm25
from ..retrieve import Retriever, TOP_K, _bm25_rank
from .judge import judge_citation_support, judge_nuggets
from .retrieval import paired_bootstrap_delta, summarize_rankings

RESULTS = ROOT / "results"
RAW = RESULTS / "raw"
DOC_MARKER_RE = re.compile(r"\[([^\[\]]+)\]")


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _jsonl_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")


def _split_queries(split_name: str) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    if split_name not in {"dev", "test"}:
        raise ValueError("Split must be 'dev' or 'test'")
    queries = load_local_queries()
    splits = ensure_splits(queries)
    selected_ids = set(splits[split_name])
    return [q for q in queries if str(q["query_id"]) in selected_ids], splits


def run_retrieval(split_name: str) -> dict[str, Any]:
    queries, _ = _split_queries(split_name)
    retriever = Retriever()
    runs: dict[str, list[dict[str, Any]]] = {}
    configs = {
        "bm25": ("bm25", False),
        "dense": ("dense", False),
        "hybrid": ("hybrid", False),
        "hybrid_hyde": ("hybrid", True),
    }
    for label, (method, hyde) in configs.items():
        records = []
        for query in queries:
            ranking, latency = retriever.rank(query_text(query), method=method, use_hyde=hyde)
            ids = [retriever.doc_ids[index] for index in ranking]
            records.append({
                "query_id": str(query["query_id"]),
                "ranking": ids,
                "qrels": query_qrels(query),
                "nugget_qrels": query_nugget_qrels(query),
                "latency": latency,
            })
        runs[label] = records
    summary = {
        "split": split_name,
        "query_count": len(queries),
        "methods": {
            label: summarize_rankings(records, context_k=TOP_K)
            for label, records in runs.items()
        },
        "paired_delta_vs_hybrid_hyde": {
            label: {
                metric: paired_bootstrap_delta(records, runs["hybrid_hyde"], metric)
                for metric in ("recall@5", "recall@10", "ndcg@10")
            }
            for label, records in runs.items()
            if label != "hybrid_hyde"
        },
        "model_labels": {"embedding": EMBED_MODEL_LABEL, "generation": GEN_MODEL_LABEL},
    }
    _json_write(RESULTS / f"{split_name}_retrieval.json", summary)
    _jsonl_write(RAW / f"{split_name}_retrieval.jsonl", [
        {"method": method, **record} for method, records in runs.items() for record in records
    ])
    return summary


def run_bm25_only(split_name: str) -> dict[str, Any]:
    queries, _ = _split_queries(split_name)
    bm25, doc_ids = load_bm25()
    records = []
    for query in queries:
        started = time.perf_counter()
        ranking = _bm25_rank(bm25, query_text(query))
        latency = time.perf_counter() - started
        records.append({
            "query_id": str(query["query_id"]),
            "ranking": [doc_ids[index] for index in ranking],
            "qrels": query_qrels(query),
            "nugget_qrels": query_nugget_qrels(query),
            "latency": latency,
        })
    summary = {
        "split": split_name,
        "query_count": len(records),
        "method": "BM25-only qrels baseline; retrieval metrics only",
        "metrics": summarize_rankings(records, context_k=TOP_K),
    }
    _json_write(RESULTS / f"{split_name}_retrieval_bm25_partial.json", summary)
    return summary


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _citation_sentence(answer: str, doc_id: str) -> str:
    for sentence in _sentences(answer):
        if f"[{doc_id}]" in sentence:
            return sentence
    return answer


def run_answers(split_name: str) -> dict[str, Any]:
    for model in (EMBED_MODEL, GEN_MODEL, JUDGE_MODEL):
        require_api_key(model)
    queries, _ = _split_queries(split_name)
    corpus = load_local_corpus()
    docs_by_id = {str(doc["doc_id"]): doc for doc in corpus}
    retriever = Retriever()
    raw_rows: list[dict[str, Any]] = []
    nugget_total = nugget_covered = 0
    agreements: list[int] = []
    contradiction_total = answer_total = 0
    total_citations = valid_citations = judged_relevant_citations = citations_judged = 0
    covered_nuggets = cited_supported_nuggets = 0
    citation_judgments: list[dict[str, Any]] = []
    latencies: list[float] = []
    context_hit_recall: list[float] = []
    statements_total = statements_with_citations = 0
    for query in queries:
        question = query_text(query)
        started = time.perf_counter()
        retrieved, _ = retriever.retrieve(question, corpus, method="hybrid", top_k=TOP_K, use_hyde=True)
        context_ids = {str(doc["doc_id"]) for doc in retrieved}
        context_hit = bool(context_ids & set(query_qrels(query)))
        generated = answer_question(question, retrieved)
        answer = generated["answer"]
        abstained = not generated["sufficient"]
        verdict = judge_nuggets(answer if not abstained else "", query.get("nuggets", []), query.get("answer_text", ""))
        raw_verdicts = {str(v["id"]): bool(v["covered"]) for v in verdict["nuggets"]}
        nugget_qrels = query_nugget_qrels(query)
        for nugget_id, nugget_covered_flag in raw_verdicts.items():
            nugget_total += 1
            nugget_covered += int(nugget_covered_flag and not abstained)
            if nugget_covered_flag and not abstained:
                covered_nuggets += 1
                if set(generated["citations"]) & nugget_qrels.get(nugget_id, set()):
                    cited_supported_nuggets += 1
        qrels = query_qrels(query)
        total_citations += generated["citation_attempts"]
        valid_citations += generated["valid_markers"]
        relevant_doc_ids, non_relevant_doc_ids = query_citation_judgments(query)
        judged_doc_ids = relevant_doc_ids | non_relevant_doc_ids
        judged = [doc_id for doc_id in generated["citations"] if doc_id in judged_doc_ids]
        judged_relevant_citations += sum(doc_id in relevant_doc_ids for doc_id in judged)
        citations_judged += len(judged)
        statement_count = len(_sentences(answer))
        statements_total += statement_count
        statement_citation_count = sum(
            bool(DOC_MARKER_RE.search(sentence)) for sentence in _sentences(answer)
        )
        statements_with_citations += statement_citation_count
        agreements.append(verdict["agreement_score"])
        contradiction_total += int(verdict["contradiction"])
        answer_total += 1
        latencies.append(time.perf_counter() - started)
        context_hit_recall.append(float(context_hit))
        raw_rows.append({
            "query_id": str(query["query_id"]),
            "question": question,
            "answer": answer,
            "sufficient": generated["sufficient"],
            "abstained": abstained,
            "citations": generated["citations"],
            "invalid_markers": generated["invalid_markers"],
            "citation_attempts": generated["citation_attempts"],
            "valid_markers": generated["valid_markers"],
            "retrieved_doc_ids": generated["retrieved_doc_ids"],
            "nugget_judgments": verdict["nuggets"],
            "agreement_score": verdict["agreement_score"],
            "contradiction": verdict["contradiction"],
            "context_hit": context_hit,
        })

    # Judge a bounded, deterministic sample of citations to keep evaluation cost predictable.
    citation_sample = [
        (row, doc_id)
        for row in raw_rows
        for doc_id in row["citations"]
    ][:15]
    for row, doc_id in citation_sample:
        doc = docs_by_id.get(doc_id)
        if doc is None:
            continue
        verdict = judge_citation_support(
            _citation_sentence(row["answer"], doc_id),
            str(doc.get("indexed_text") or doc.get("text") or ""),
            doc_id,
        )
        citation_judgments.append({
            "query_id": row["query_id"],
            "doc_id": doc_id,
            "verdict": verdict["verdict"],
        })
    citation_total = len(citation_judgments)
    summary = {
        "split": split_name,
        "query_count": answer_total,
        "layers": {
            "retrieval_context_hit_rate": statistics.mean(context_hit_recall) if context_hit_recall else 0.0,
            "answer_nugget_recall": nugget_covered / nugget_total if nugget_total else 0.0,
            "answer_nuggets_covered": nugget_covered,
            "answer_nuggets_total": nugget_total,
            "reference_agreement_mean_1_to_5": statistics.mean(agreements) if agreements else 0.0,
            "reference_contradiction_rate": contradiction_total / answer_total if answer_total else 0.0,
            "valid_citation_rate": valid_citations / total_citations if total_citations else 0.0,
            "citations_valid": valid_citations,
            "citations_total": total_citations,
            "citation_qrels_precision": judged_relevant_citations / citations_judged if citations_judged else 0.0,
            "qrels_judged_citations": citations_judged,
            "statements_carrying_citation_rate": (
                statements_with_citations / statements_total if statements_total else 0.0
            ),
            "statements_with_citations": statements_with_citations,
            "statements_total": statements_total,
            "covered_nuggets_with_relevant_citation_rate": (
                cited_supported_nuggets / covered_nuggets if covered_nuggets else 0.0
            ),
            "covered_nuggets_with_citation": cited_supported_nuggets,
            "covered_nuggets_total": covered_nuggets,
            "citation_judge_sample_size": citation_total,
            "citation_judge_full_support_rate": (
                sum(item["verdict"] == "full" for item in citation_judgments) / citation_total
                if citation_total else 0.0
            ),
            "citation_judge_full_or_partial_rate": (
                sum(item["verdict"] in {"full", "partial"} for item in citation_judgments) / citation_total
                if citation_total else 0.0
            ),
            "in_scope_abstention_rate": (
                sum(row["abstained"] for row in raw_rows) / len(raw_rows) if raw_rows else 0.0
            ),
        },
        "operations": {
            "latency_p50_seconds": sorted(latencies)[len(latencies) // 2] if latencies else 0.0,
            "latency_p95_seconds": sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0,
        },
        "model_labels": {
            "generator": GEN_MODEL_LABEL,
            "judge": JUDGE_MODEL_LABEL,
            "embedding": EMBED_MODEL_LABEL,
        },
    }
    _json_write(RESULTS / f"{split_name}_answers.json", summary)
    _json_write(RESULTS / f"{split_name}_citations.json", {
        "split": split_name,
        "metrics": {
            key: value for key, value in summary["layers"].items() if "citation" in key or "nuggets_with" in key
        },
        "judge_decisions": citation_judgments,
    })
    _jsonl_write(RAW / f"{split_name}_answers.jsonl", raw_rows)
    return summary


def run_out_of_scope() -> dict[str, Any]:
    for model in (EMBED_MODEL, GEN_MODEL):
        require_api_key(model)
    corpus = load_local_corpus()
    out_file = ROOT / "data" / "out_of_scope.jsonl"
    with out_file.open(encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    retriever = Retriever()
    results = []
    for case in cases:
        retrieved, _ = retriever.retrieve(case["question"], corpus, use_hyde=True)
        answer = answer_question(case["question"], retrieved)
        results.append({
            "id": case["id"],
            "category": case["category"],
            "must_abstain": case["must_abstain"],
            "abstained": not answer["sufficient"],
        })
    groups: dict[str, dict[str, float]] = {}
    for category in sorted({item["category"] for item in results}):
        group = [item for item in results if item["category"] == category]
        groups[category] = {
            "count": len(group),
            "abstention_rate": sum(item["abstained"] for item in group) / len(group),
        }
    must_abstain = [item for item in results if item["must_abstain"]]
    should_answer = [item for item in results if not item["must_abstain"]]
    report = {
        "count": len(results),
        "categories": groups,
        "must_abstain_refusal_rate": (
            sum(item["abstained"] for item in must_abstain) / len(must_abstain)
            if must_abstain else 0.0
        ),
        "other_framework_false_abstention_rate": (
            sum(item["abstained"] for item in should_answer) / len(should_answer)
            if should_answer else 0.0
        ),
        "results": results,
    }
    _json_write(RESULTS / "out_of_scope_answers.json", report)
    return report
