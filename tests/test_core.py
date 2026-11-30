import json

import pytest

from kpn_rag.data import (
    ensure_splits,
    indexed_text,
    normalize_corpus_rows,
    query_citation_judgments,
    source_path,
)
from kpn_rag.eval.retrieval import (
    alpha_ndcg_at_k,
    ndcg_at_k,
    nugget_coverage_at_k,
    recall_at_k,
)
from kpn_rag.generate import PROMPT_V2, parse_model_answer, resolve_source_markers
from kpn_rag.index import code_tokens
from kpn_rag.llm import parse_json_object
from kpn_rag.retrieve import reciprocal_rank_fusion


def test_code_tokens_preserve_identifier_and_split_parts():
    tokens = code_tokens("RetrievalQA.from_chain_type max_tokens ChatOpenAI")
    assert "retrievalqa.from_chain_type" in tokens
    assert "retrieval" in tokens
    assert "qa" in tokens
    assert "chain" in tokens
    assert "type" in tokens
    assert "max" in tokens
    assert "tokens" in tokens
    assert "chat" in tokens
    assert "chatopenai" in tokens
    assert "open" in tokens
    assert "ai" in tokens


def test_rrf_uses_one_based_rank_and_deduplicates():
    assert reciprocal_rank_fusion([[2, 1], [1, 3]], k=60) == [1, 2, 3]


def test_retrieval_metrics_use_qrels_and_nuggets():
    qrels = {"a": 2, "b": 1, "c": 0}
    assert recall_at_k(["b", "c"], qrels, 2) == pytest.approx(0.5)
    assert ndcg_at_k(["a", "b"], qrels, 2) == pytest.approx(1.0)
    nuggets = {"n1": {"a"}, "n2": {"b"}}
    assert nugget_coverage_at_k(["b"], nuggets, 1) == pytest.approx(0.5)
    assert alpha_ndcg_at_k(["a", "b"], nuggets, 2) == pytest.approx(1.0)


def test_jsonl_writer_serializes_nested_sets_deterministically(tmp_path):
    from kpn_rag.eval.runner import _jsonl_write

    output = tmp_path / "records.jsonl"
    _jsonl_write(output, [{"nugget_qrels": {"n1": {"b", "a"}}}])
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "nugget_qrels": {"n1": ["a", "b"]}
    }


def test_dataset_path_is_prepended_without_changing_chunk_body():
    assert source_path("repo/path/to/file.py:123", "title") == "repo/path/to/file.py"
    assert indexed_text("repo/path/to/file.py:123", "body", "title") == "File: repo/path/to/file.py\nbody"


def test_citation_qrels_include_explicit_nonrelevant_ids():
    relevant, non_relevant = query_citation_judgments({
        "nuggets": [
            {"relevant_corpus_ids": ["a", "shared"], "non_relevant_corpus_ids": ["b", "shared"]}
        ]
    })
    assert relevant == {"a", "shared"}
    assert non_relevant == {"b"}


def test_duplicate_ids_collapse_while_distinct_dataset_variants_are_preserved():
    docs = normalize_corpus_rows([
        {"_id": "p/file.py_0_10", "text": "first", "title": "file"},
        {"_id": "p/file.py_0_10", "text": "first", "title": "file"},
        {"_id": "p/file.py_0_10", "text": "alternate", "title": "file"},
    ])
    assert len(docs) == 1
    assert docs[0]["text"] == "first\n\nalternate"
    assert docs[0]["indexed_text"].startswith("File: p/file.py\n")


def test_seeded_split_is_sorted_stable_and_30_70(tmp_path, monkeypatch):
    from kpn_rag import data

    split_path = tmp_path / "splits.json"
    monkeypatch.setattr(data, "SPLITS_PATH", split_path)
    queries = [{"query_id": str(i)} for i in range(203)]
    first = ensure_splits(queries)
    split_path.unlink()
    second = ensure_splits(queries)
    assert first == second
    assert len(first["dev"]) == 61
    assert len(first["test"]) == 142
    assert first["dev"] == sorted(first["dev"])


def test_json_and_generation_schemas_are_checked():
    assert parse_json_object('prefix {"sufficient":true} suffix') == {"sufficient": True}
    assert parse_model_answer('{"sufficient":false,"answer":"I cannot tell."}') == {
        "sufficient": False,
        "answer": "I cannot tell.",
    }
    with pytest.raises(ValueError):
        parse_model_answer('{"sufficient":"false","answer":"no"}')


def test_nugget_judge_retries_schema_invalid_response(monkeypatch):
    from kpn_rag.eval import judge

    responses = iter([
        '{"agreement_score":4,"contradiction":false}',
        '{"nuggets":[{"id":"n1","covered":true}],"agreement_score":4,"contradiction":false}',
    ])
    calls = []

    def fake_completion(model, messages, **kwargs):
        calls.append((messages, kwargs))
        return next(responses)

    monkeypatch.setattr(judge, "JUDGE_MODEL", "openai/test-model")
    monkeypatch.setattr(judge, "completion", fake_completion)
    assert judge.judge_nuggets("answer", [{"_id": "n1", "text": "fact"}], "reference") == {
        "nuggets": [{"id": "n1", "covered": True}],
        "agreement_score": 4,
        "contradiction": False,
    }
    assert len(calls) == 2
    assert calls[0][1]["response_format"] == {"type": "json_object"}


def test_source_markers_map_back_to_doc_ids_and_flag_unknown_ids():
    rendered, citations, invalid, attempts = resolve_source_markers(
        "Claim [S1, S2]. Missing [S9].",
        {1: {"doc_id": "a.py"}, 2: {"doc_id": "b.py"}},
    )
    assert rendered == "Claim [a.py], [b.py]. Missing ."
    assert citations == ["a.py", "b.py"]
    assert invalid == [9]
    assert attempts == 3


def test_answer_question_retries_invalid_json(monkeypatch):
    from kpn_rag import generate

    responses = iter([
        '{"sufficient": true, "answer": "Call chain.invoke("input") [S1]"}',
        '{"sufficient": true, "answer": "Call chain.invoke(`input`) [S1]"}',
    ])
    calls = []

    def fake_completion(model, messages, **kwargs):
        calls.append((messages, kwargs))
        return next(responses)

    monkeypatch.setattr(generate, "GEN_MODEL", "openai/test-model")
    monkeypatch.setattr(generate, "completion", fake_completion)
    result = generate.answer_question(
        "question", [{"doc_id": "source.py", "indexed_text": "source"}]
    )
    assert result["answer"] == "Call chain.invoke(`input`) [source.py]"
    assert len(calls) == 2
    assert calls[0][1]["response_format"] == {"type": "json_object"}
    assert calls[0][1]["response_format"] == {"type": "json_object"}


def test_prompt_format_and_provider_key_selection(monkeypatch):
    import kpn_rag.config as config

    assert "Question:\nquestion" in PROMPT_V2.format(question="question", sources="source")
    monkeypatch.setattr(config, "LLM_API_BASE", "")
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "anthropic-test-key")
    assert config.require_api_key("openai/gpt-4.1-mini") == "openai-test-key"
    assert config.require_api_key("anthropic/claude-sonnet-4-5") == "anthropic-test-key"
    monkeypatch.setattr(config, "LLM_API_BASE", "https://api.example.test")
    monkeypatch.setattr(config, "LLM_API_KEY", "gateway-test-key")
    assert config.require_api_key("openai/model") == "gateway-test-key"


def test_leak_guard_rejects_private_paths_and_credential_signatures():
    from scripts.check_no_internal_refs import forbidden_path, secret_signature

    assert forbidden_path(".env")
    assert forbidden_path("instructions/assignment.pdf")
    assert forbidden_path("results/raw/test.jsonl")
    assert not forbidden_path(".env.example")
    assert not forbidden_path("src/kpn_rag/config.py")
    fake_openai_value = b"OPENAI_API_KEY=sk-proj-" + b"a" * 24
    assert secret_signature(fake_openai_value)
    assert not secret_signature(b"OPENAI_API_KEY=")
