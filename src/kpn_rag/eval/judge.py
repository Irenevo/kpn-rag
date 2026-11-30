import json
from typing import Any

from ..config import JUDGE_MODEL
from ..llm import completion, parse_json_object


def _validate_nugget_result(
    result: dict[str, Any], nuggets: list[dict[str, Any]]
) -> dict[str, Any]:
    if not isinstance(result.get("nuggets"), list):
        raise ValueError("Nugget judge response is missing its nuggets list")
    score = result.get("agreement_score")
    if not isinstance(score, int) or not 1 <= score <= 5:
        raise ValueError("Judge agreement_score must be an integer from 1 to 5")
    if not isinstance(result.get("contradiction"), bool):
        raise ValueError("Judge contradiction must be boolean")
    by_id = {str(item.get("id")): item for item in result["nuggets"] if isinstance(item, dict)}
    checked = []
    for i, nugget in enumerate(nuggets):
        nugget_id = str(nugget.get("_id", i))
        verdict = by_id.get(nugget_id)
        if not verdict or not isinstance(verdict.get("covered"), bool):
            raise ValueError(f"Judge omitted a valid coverage verdict for {nugget_id}")
        checked.append({"id": nugget_id, "covered": verdict["covered"]})
    return {
        "nuggets": checked,
        "agreement_score": score,
        "contradiction": result["contradiction"],
    }


def judge_nuggets(answer: str, nuggets: list[dict[str, Any]], reference: str) -> dict[str, Any]:
    rubric = {
        "task": "Evaluate answer coverage of each supplied factual nugget and consistency with the reference answer.",
        "answer": answer,
        "nuggets": [
            {"id": str(nugget.get("_id", i)), "text": nugget.get("text", "")}
            for i, nugget in enumerate(nuggets)
        ],
        "reference_answer": reference,
        "output": {
            "nuggets": [{"id": "string", "covered": "boolean"}],
            "agreement_score": "integer from 1 to 5",
            "contradiction": "boolean",
        },
        "rules": [
            "Mark covered only when the answer explicitly states the nugget fact or an unambiguous equivalent.",
            "Do not give credit for a citation alone.",
            "If the answer abstains, mark every nugget uncovered.",
            "Use the reference answer only to score agreement and contradiction, not to infer coverage.",
            "Return JSON only.",
        ],
    }
    messages = [{"role": "user", "content": json.dumps(rubric, ensure_ascii=False)}]
    completion_options: dict[str, Any] = {"max_tokens": 1200}
    if JUDGE_MODEL.startswith("openai/"):
        completion_options["response_format"] = {"type": "json_object"}
    for attempt in range(2):
        response = completion(JUDGE_MODEL, messages, **completion_options)
        try:
            return _validate_nugget_result(parse_json_object(response), nuggets)
        except ValueError as exc:
            if attempt:
                raise ValueError(f"Nugget judge response remained invalid after retry: {exc}") from exc
            messages.extend([
                {"role": "assistant", "content": response},
                {
                    "role": "user",
                    "content": (
                        "Your previous response did not match the required schema. Return JSON only "
                        "with a `nuggets` array containing exactly one `{id, covered}` object for "
                        "every input nugget, plus `agreement_score` (integer 1-5) and "
                        "`contradiction` (boolean)."
                    ),
                },
            ])
    raise AssertionError("Unreachable")


def judge_citation_support(
    answer_claim: str, source_text: str, doc_id: str
) -> dict[str, Any]:
    prompt = {
        "task": "Judge whether the cited source supports the answer claim.",
        "claim": answer_claim,
        "citation_doc_id": doc_id,
        "source_text": source_text,
        "allowed_verdicts": ["full", "partial", "none"],
        "instruction": "Return JSON only: {\"verdict\":\"full|partial|none\"}.",
    }
    messages = [{"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}]
    completion_options: dict[str, Any] = {"max_tokens": 100}
    if JUDGE_MODEL.startswith("openai/"):
        completion_options["response_format"] = {"type": "json_object"}
    for attempt in range(2):
        response = completion(JUDGE_MODEL, messages, **completion_options)
        try:
            result = parse_json_object(response)
            if result.get("verdict") not in {"full", "partial", "none"}:
                raise ValueError("Citation judge returned an invalid verdict")
            return {"verdict": result["verdict"]}
        except ValueError as exc:
            if attempt:
                raise ValueError(f"Citation judge response remained invalid after retry: {exc}") from exc
            messages.extend([
                {"role": "assistant", "content": response},
                {
                    "role": "user",
                    "content": (
                        "Your previous response did not match the required schema. Return only "
                        "valid JSON exactly as {\"verdict\":\"full|partial|none\"}."
                    ),
                },
            ])
    raise AssertionError("Unreachable")
