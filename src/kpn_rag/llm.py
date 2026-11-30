import json
import time
from typing import Any

import litellm

from .config import LLM_API_BASE, require_api_key


def completion(
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    retries: int = 5,
    **kwargs: Any,
) -> str:
    api_key = require_api_key(model)
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = litellm.completion(
                model=model,
                messages=messages,
                temperature=temperature,
                api_base=LLM_API_BASE or None,
                api_key=api_key,
                **kwargs,
            )
            content = response.choices[0].message.content
            if not isinstance(content, str):
                raise ValueError("Model returned no text content")
            return content
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 16))
    raise RuntimeError(f"Completion failed after {retries} attempts") from last_error


def embedding(texts: list[str], model: str, *, batch_size: int = 128) -> list[list[float]]:
    api_key = require_api_key(model)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                response = litellm.embedding(
                    model=model,
                    input=batch,
                    api_base=LLM_API_BASE or None,
                    api_key=api_key,
                )
                rows = sorted(response["data"], key=lambda row: row["index"])
                if len(rows) != len(batch):
                    raise ValueError("Embedding response row count does not match request")
                vectors.extend(row["embedding"] for row in rows)
                break
            except Exception as exc:
                last_error = exc
                if attempt < 4:
                    time.sleep(min(2**attempt, 16))
        else:
            raise RuntimeError("Embedding request failed after 5 attempts") from last_error
    return vectors


def parse_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Model response did not contain a JSON object")
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Model response JSON must be an object")
    return value
