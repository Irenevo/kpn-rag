import re
from typing import Any

from .config import GEN_MODEL
from .llm import completion, parse_json_object

MARKER_GROUP_RE = re.compile(r"\[([^\[\]]*)\]")
MARKER_NUMBER_RE = re.compile(r"\bS(\d+)\b")

PROMPT_V2 = """You answer the user's question using only the supplied FreshStack documentation chunks.
If the chunks do not contain enough evidence, set sufficient to false and say you cannot answer from the available sources.
Never rely on outside knowledge. Write a concise, useful answer. Every factual claim must cite one or more
supporting source markers exactly as shown, such as [S1]. Omit claims you cannot support.
Return only a JSON object with exactly these fields:
{{"sufficient": true, "answer": "Answer with [S#] markers"}}
When abstaining, return sufficient=false and explain briefly in answer.

Question:
{question}

Sources:
{sources}
"""


def parse_model_answer(raw: str) -> dict[str, Any]:
    value = parse_json_object(raw)
    if not isinstance(value.get("sufficient"), bool):
        raise ValueError("Generation JSON must include boolean 'sufficient'")
    if not isinstance(value.get("answer"), str):
        raise ValueError("Generation JSON must include string 'answer'")
    return {"sufficient": value["sufficient"], "answer": value["answer"]}


def resolve_source_markers(
    answer: str, numbered_sources: dict[int, dict[str, Any]]
) -> tuple[str, list[str], list[int], int]:
    cited_numbers = sorted({
        int(number)
        for group in MARKER_GROUP_RE.findall(answer)
        for number in MARKER_NUMBER_RE.findall(group)
    })
    valid_numbers = {number for number in cited_numbers if number in numbered_sources}
    invalid_numbers = sorted(set(cited_numbers) - valid_numbers)

    def replace_group(match: re.Match[str]) -> str:
        numbers = MARKER_NUMBER_RE.findall(match.group(1))
        if not numbers:
            return match.group(0)
        mapped = [
            f"[{numbered_sources[int(number)]['doc_id']}]"
            for number in dict.fromkeys(numbers)
            if int(number) in numbered_sources
        ]
        return ", ".join(mapped)

    rendered = MARKER_GROUP_RE.sub(replace_group, answer).strip()
    citations = [str(numbered_sources[number]["doc_id"]) for number in sorted(valid_numbers)]
    return rendered, citations, invalid_numbers, len(cited_numbers)


def answer_question(question: str, retrieved: list[dict[str, Any]]) -> dict[str, Any]:
    numbered: dict[int, dict[str, Any]] = {}
    source_blocks = []
    for number, doc in enumerate(retrieved, start=1):
        numbered[number] = doc
        source_blocks.append(
            f"[S{number}] doc_id={doc['doc_id']}\n{doc.get('indexed_text') or doc.get('text', '')}"
        )
    prompt = PROMPT_V2.format(question=question, sources="\n\n".join(source_blocks))
    messages = [{"role": "user", "content": prompt}]
    response_format = {"type": "json_object"} if GEN_MODEL.startswith("openai/") else None
    completion_options: dict[str, Any] = {"max_tokens": 1000}
    if response_format is not None:
        completion_options["response_format"] = response_format
    for attempt in range(2):
        response = completion(GEN_MODEL, messages, **completion_options)
        try:
            parsed = parse_model_answer(response)
            break
        except ValueError as exc:
            if attempt:
                raise ValueError(f"Generation response remained invalid after retry: {exc}") from exc
            messages.extend([
                {"role": "assistant", "content": response},
                {
                    "role": "user",
                    "content": (
                        "Your previous response was not valid JSON. Return only one valid JSON "
                        "object with exactly `sufficient` (boolean) and `answer` (string). Escape "
                        "all quotation marks and newlines inside the answer string."
                    ),
                },
            ])
    rendered, citations, invalid_numbers, citation_attempts = resolve_source_markers(
        parsed["answer"], numbered
    )
    return {
        "sufficient": parsed["sufficient"],
        "answer": rendered,
        "citations": citations,
        "citation_attempts": citation_attempts,
        "valid_markers": citation_attempts - len(invalid_numbers),
        "invalid_markers": invalid_numbers,
        "retrieved_doc_ids": [str(doc["doc_id"]) for doc in retrieved],
    }
