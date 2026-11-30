import argparse
import json
import random
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
HANDCHECK = RESULTS / "judge_handcheck.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def make_sample(split: str, sample_size: int = 15) -> None:
    answer_path = RESULTS / "raw" / f"{split}_answers.jsonl"
    citation_path = RESULTS / f"{split}_citations.json"
    if not answer_path.exists() or not citation_path.exists():
        raise FileNotFoundError(f"Run `kpn-rag eval-answers --split {split}` first.")
    answers = read_jsonl(answer_path)
    answer_decisions = []
    for row in answers:
        for verdict in row.get("nugget_judgments", []):
            answer_decisions.append({
                "decision_id": f"nugget:{row['query_id']}:{verdict['id']}",
                "kind": "nugget_coverage",
                "query_id": row["query_id"],
                "item_id": verdict["id"],
                "model_verdict": verdict["covered"],
                "human_verdict": None,
            })
    citation_payload = json.loads(citation_path.read_text(encoding="utf-8"))
    citation_decisions = [
        {
            "decision_id": f"citation:{item['query_id']}:{item['doc_id']}",
            "kind": "citation_support",
            "query_id": item["query_id"],
            "item_id": item["doc_id"],
            "model_verdict": item["verdict"],
            "human_verdict": None,
        }
        for item in citation_payload.get("judge_decisions", [])
    ]
    rng = random.Random(42)
    sample = []
    for decisions in (answer_decisions, citation_decisions):
        rng.shuffle(decisions)
        sample.extend(decisions[:sample_size])
    RESULTS.mkdir(parents=True, exist_ok=True)
    with HANDCHECK.open("w", encoding="utf-8") as handle:
        for row in sample:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Created {len(sample)} blind hand-check rows at {HANDCHECK}")
    print("Fill human_verdict: boolean for nugget_coverage, or full/partial/none for citation_support.")


def score() -> None:
    if not HANDCHECK.exists():
        raise FileNotFoundError(f"Create the hand-check sample first: {HANDCHECK}")
    rows = read_jsonl(HANDCHECK)
    scored = [row for row in rows if row.get("human_verdict") is not None]
    if not scored:
        raise ValueError(f"No human_verdict values filled in {HANDCHECK}")
    agreement: dict[str, dict[str, float]] = {}
    for kind in sorted({row["kind"] for row in scored}):
        group = [row for row in scored if row["kind"] == kind]
        matches = sum(row["model_verdict"] == row["human_verdict"] for row in group)
        agreement[kind] = {"checked": len(group), "agreement": matches / len(group)}
    print(json.dumps({"checked": len(scored), "agreement": agreement}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("make", "score"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    if args.action == "make":
        make_sample(args.split)
    else:
        score()


if __name__ == "__main__":
    main()
