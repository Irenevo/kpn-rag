import math
import random
from typing import Any


def recall_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    relevant = {doc_id for doc_id, gain in qrels.items() if gain > 0}
    if not relevant:
        return 0.0
    return len(set(ranking[:k]) & relevant) / len(relevant)


def ndcg_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    def dcg(ids: list[str]) -> float:
        return sum(
            (2 ** max(0, qrels.get(doc_id, 0)) - 1) / math.log2(rank + 2)
            for rank, doc_id in enumerate(ids[:k])
        )

    ideal = sorted(qrels, key=lambda doc_id: qrels[doc_id], reverse=True)
    ideal_dcg = dcg(ideal)
    return dcg(ranking) / ideal_dcg if ideal_dcg else 0.0


def nugget_coverage_at_k(
    ranking: list[str], nugget_qrels: dict[str, set[str]], k: int
) -> float:
    if not nugget_qrels:
        return 0.0
    selected = set(ranking[:k])
    return sum(bool(selected & docs) for docs in nugget_qrels.values()) / len(nugget_qrels)


def alpha_ndcg_at_k(
    ranking: list[str], nugget_qrels: dict[str, set[str]], k: int, alpha: float = 0.5
) -> float:
    """Novelty-aware nDCG with ideal gain computed greedily for the available qrels."""
    if not nugget_qrels:
        return 0.0

    def gain(doc_id: str, counts: dict[str, int]) -> float:
        return sum(
            (1 - alpha) ** counts.get(nugget_id, 0)
            for nugget_id, relevant_ids in nugget_qrels.items()
            if doc_id in relevant_ids
        )

    def discounted(ids: list[str]) -> float:
        counts: dict[str, int] = {}
        total = 0.0
        for rank, doc_id in enumerate(ids[:k]):
            total += gain(doc_id, counts) / math.log2(rank + 2)
            for nugget_id, relevant_ids in nugget_qrels.items():
                if doc_id in relevant_ids:
                    counts[nugget_id] = counts.get(nugget_id, 0) + 1
        return total

    candidates = set().union(*nugget_qrels.values()) if nugget_qrels else set()
    ideal: list[str] = []
    counts: dict[str, int] = {}
    for _ in range(min(k, len(candidates))):
        remaining = candidates.difference(ideal)
        best = min(remaining, key=lambda doc_id: (-gain(doc_id, counts), doc_id))
        ideal.append(best)
        for nugget_id, relevant_ids in nugget_qrels.items():
            if best in relevant_ids:
                counts[nugget_id] = counts.get(nugget_id, 0) + 1
    ideal_score = discounted(ideal)
    return discounted(ranking) / ideal_score if ideal_score else 0.0


def bootstrap_mean_ci(
    values: list[float], *, seed: int = 42, samples: int = 2000, confidence: float = 0.95
) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples)
    )
    tail = (1 - confidence) / 2
    return means[int(tail * samples)], means[min(samples - 1, int((1 - tail) * samples))]


def paired_bootstrap_delta(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    metric: str,
    *,
    samples: int = 2000,
) -> dict[str, float]:
    metric_fns = {
        "recall@5": lambda r: recall_at_k(r["ranking"], r["qrels"], 5),
        "recall@10": lambda r: recall_at_k(r["ranking"], r["qrels"], 10),
        "ndcg@10": lambda r: ndcg_at_k(r["ranking"], r["qrels"], 10),
    }
    if metric not in metric_fns:
        raise ValueError(f"Unsupported paired metric: {metric}")
    left_by_id = {row["query_id"]: row for row in left}
    right_by_id = {row["query_id"]: row for row in right}
    if left_by_id.keys() != right_by_id.keys():
        raise ValueError("Paired retrieval runs must contain the same query IDs")
    fn = metric_fns[metric]
    deltas = [fn(left_by_id[key]) - fn(right_by_id[key]) for key in left_by_id]
    low, high = bootstrap_mean_ci(deltas, samples=samples)
    return {"mean_delta": sum(deltas) / len(deltas) if deltas else 0.0, "ci_low": low, "ci_high": high}


def summarize_rankings(
    records: list[dict[str, Any]], *, context_k: int = 15
) -> dict[str, float]:
    if not records:
        return {}
    result: dict[str, float] = {}
    metric_fns = {
        "recall@5": lambda r: recall_at_k(r["ranking"], r["qrels"], 5),
        "recall@10": lambda r: recall_at_k(r["ranking"], r["qrels"], 10),
        "ndcg@10": lambda r: ndcg_at_k(r["ranking"], r["qrels"], 10),
        "alpha_ndcg@10": lambda r: alpha_ndcg_at_k(r["ranking"], r["nugget_qrels"], 10),
        "coverage@20": lambda r: nugget_coverage_at_k(r["ranking"], r["nugget_qrels"], 20),
        "context_hit_rate": lambda r: float(
            recall_at_k(r["ranking"], r["qrels"], context_k) > 0
        ),
        "relevant_chunks_in_context": lambda r: float(
            len(set(r["ranking"][:context_k]) & set(r["qrels"]))
        ),
    }
    for name, fn in metric_fns.items():
        values = [fn(record) for record in records]
        result[name] = sum(values) / len(values)
        low, high = bootstrap_mean_ci(values)
        result[f"{name}_ci_low"] = low
        result[f"{name}_ci_high"] = high
    latencies = sorted(float(record["latency"]) for record in records)
    result["latency_p50_seconds"] = latencies[len(latencies) // 2]
    result["latency_p95_seconds"] = latencies[min(len(latencies) - 1, math.ceil(len(latencies) * 0.95) - 1)]
    return result
