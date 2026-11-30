import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

if os.getenv("USE_SYSTEM_CERTS") == "1":
    try:
        import truststore
    except ImportError as exc:
        raise RuntimeError("Install truststore or unset USE_SYSTEM_CERTS") from exc
    truststore.inject_into_ssl()

LLM_API_BASE = os.getenv("LLM_API_BASE", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GEN_MODEL = os.getenv("GEN_MODEL", "openai/gpt-4.1-mini")
GEN_MODEL_LABEL = os.getenv("GEN_MODEL_LABEL", "gpt-4.1-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-4.1")
JUDGE_MODEL_LABEL = os.getenv("JUDGE_MODEL_LABEL", "gpt-4.1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "openai/text-embedding-3-small")
EMBED_MODEL_LABEL = os.getenv("EMBED_MODEL_LABEL", "text-embedding-3-small")


def require_api_key(model: str | None = None) -> str:
    if LLM_API_BASE and LLM_API_KEY:
        key = LLM_API_KEY
    elif model and model.startswith("anthropic/"):
        key = ANTHROPIC_API_KEY or LLM_API_KEY
    elif model and model.startswith("openai/"):
        key = OPENAI_API_KEY or LLM_API_KEY
    else:
        key = LLM_API_KEY or OPENAI_API_KEY or ANTHROPIC_API_KEY
    if not key:
        raise RuntimeError(
            "Set the provider API key in .env (LLM_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY)."
        )
    return key
