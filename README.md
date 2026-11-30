# LangChain Technical Knowledge Assistant

A retrieval-augmented assistant over the FreshStack October 2024 LangChain corpus. It uses the
dataset's original chunks and IDs, cites retrieved evidence, and abstains when its sources are
insufficient. Evaluation questions and their answers are used only by the evaluation commands,
never by chat or ask.

## Setup

Requires Python 3.11 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
```

Set `LLM_API_KEY` (or `OPENAI_API_KEY`) in the local, ignored `.env` file.
`.env.example` lists the supported settings.
By default the models are `openai/gpt-4.1-mini`, `openai/gpt-4.1`, and
`openai/text-embedding-3-small`; model IDs and the optional compatible API base are configured
only in `.env`. The `*_LABEL` values are safe display names used in reports. For Claude, set
`ANTHROPIC_API_KEY` and use an `anthropic/...` generator or judge model; embeddings remain on
OpenAI. For corporate certificate stores, keep `USE_SYSTEM_CERTS=1`.

Install the local pre-commit guard once:

```powershell
git config core.hooksPath .githooks
```

Add private URL/model/key fragments (never the full key) to the ignored `.leakguard` file before
committing. The hook fails closed if that file is missing or empty, and rejects private local
paths and common credential-shaped values. Run
`python scripts/check_no_internal_refs.py --all` to scan all non-ignored files before staging.

## Push as a new GitHub repository

The local Git repository is initialized on `main` and has no remote or commits yet. Create a new,
empty GitHub repository first, then review and push:

```powershell
git add .
git diff --cached --check
git status --short
git commit -m "Initial project"
git remote add origin https://github.com/<owner>/<repository>.git
git push -u origin main
```

The local `.env`, `.leakguard`, handover notes, assignment PDF, indexes, downloaded raw data,
virtual environment, and VS Code-local settings are excluded from Git.

## Commands

```powershell
kpn-rag ingest
kpn-rag chat
kpn-rag ask "How do I return source documents from RetrievalQA?" --show-context
kpn-rag eval-retrieval --split dev
kpn-rag eval-retrieval --split test     # optional one-time held-out retrieval comparison
kpn-rag eval-bm25 --split dev          # offline qrels baseline; no model API call
kpn-rag eval-answers --split dev --out-of-scope
kpn-rag eval-answers --split test
python scripts/judge_handcheck.py make --split dev
# Fill the human_verdict fields in results/judge_handcheck.jsonl, then:
python scripts/judge_handcheck.py score
pytest
```

`ingest` downloads `freshstack/corpus-oct-2024` and `freshstack/queries-oct-2024` (the
`langchain` configuration), caches the raw data locally, writes the fixed split, then builds
BM25 and embedding indexes. Embeddings are cached batch-by-batch in `indexes/` so an interrupted
build resumes. The dataset may require an accessible Hugging Face connection on first ingest.

The split is made by sorting all 203 query IDs, shuffling with Python's `random.Random(42)`, and
assigning the first ceiling(30%) (61 queries) to dev. The other 142 queries are held out for test.
It is persisted as `data/splits.json`; do not tune on test.

## Retrieval and answer design

```text
question ─┬─► code-aware BM25 ───────────────top 100─┐
          ├─► query embedding / cosine ──────top 100─┼─► equal-weight RRF (k=60) ─► top 15
          └─► HyDE answer → embedding search─top 100─┘                     │
                                                                           ▼
                                                      prompt v2 → JSON → citation mapping
```

* **Corpus:** the dataset's own chunks and IDs are preserved. The source file path is prepended
  to each chunk for indexing. Repeated rows with the same chunk ID are collapsed; distinct text
  variants under a colliding ID are combined rather than discarding either. No query/evaluation
  data is exposed to the assistant.
  The current dataset download contains 49,514 rows and 49,505 unique chunk IDs.
* **BM25:** `bm25s` with a code-aware tokenizer that keeps full identifiers while splitting
  CamelCase and snake_case components. Dotted identifiers remain searchable.
* **Dense retrieval:** API embeddings stored and cosine-searched as NumPy arrays.
* **Fusion:** three ranked lists (BM25, query embedding, and HyDE embedding) are fused with
  equal weights using RRF with `k=60`; each source list contributes its top 100.
* **Context:** 15 chunks are passed to the generator. Prompt v2 asks for every factual statement
  to be supported by supplied sources, and the model returns JSON
  `{"sufficient": boolean, "answer": string}`.
* **Citations:** context sources are labelled `[S1]` through `[S15]`. The response markers are
  resolved back to corpus `doc_id`s in code; unknown markers are removed and recorded.
* **Abstention:** `sufficient=false` marks an abstention. Out-of-scope behavior is evaluated
  separately on the small hand-written set in `data/out_of_scope.jsonl`.
* **Provider abstraction:** all chat and embedding requests use LiteLLM. No vendor-specific
  structured-output feature is required, so provider/model changes are environment settings.

Prompt v1 was considered as a simpler per-sentence citation instruction; prompt v2 was chosen
for its stricter claim-level grounding. The v1/v2 comparison is intentionally not being rerun.
An LLM reranker was considered but not selected to keep this implementation focused on measured
retrieval and avoid another model dependency; that experiment is intentionally not being rerun.

## Evaluation

The evaluation reports three distinct layers:

1. **Retrieval:** qrels-based Recall@5/10, nDCG@10, α-nDCG@10 and nugget Coverage@20, plus
   context hit rate, relevant chunks in context, latency percentiles, and bootstrap confidence
   intervals. Retrieval comparison covers BM25, dense, hybrid RRF, and hybrid with HyDE.
2. **Answers:** gpt-4.1 judge checks each dataset nugget for coverage and scores agreement with
   the reference answer, including a contradiction flag. Abstained answers earn no nugget
   coverage.
3. **Citations:** code checks that cited IDs came from the provided context; qrels measure
   citation relevance and nugget-level citation support. A model judge checks citation support
   as a supplement. The hand-check script produces blind nugget/citation samples and scores
   human agreement after `human_verdict` is filled.

Aggregate JSON reports are written under `results/`. Per-query records are kept in the ignored
`results/raw/` directory. Model IDs are not written to reports; only the safe `*_LABEL` values
are recorded.

### Results

The following dev results were measured with the rebuilt indexes and the configured models.
Retrieval confidence intervals are 95% bootstrap intervals over queries.

| Dev retrieval | Recall@5 | Recall@10 (95% CI) | nDCG@10 | α-nDCG@10 | Nugget coverage@20 | Context hit@15 | Latency p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.117 | 0.181 (0.130–0.234) | 0.193 | 0.301 | 0.536 | 0.721 | 13 / 35 ms |
| Dense | 0.106 | 0.155 (0.114–0.206) | 0.162 | 0.262 | 0.601 | 0.705 | 175 / 199 ms |
| Hybrid RRF | 0.117 | 0.177 (0.131–0.225) | 0.201 | 0.305 | 0.627 | 0.754 | 188 / 224 ms |
| Hybrid RRF + HyDE | 0.130 | 0.215 (0.170–0.266) | 0.227 | 0.337 | 0.700 | 0.803 | 375 / 431 ms |

On the 61 dev questions, hybrid+HyDE had the strongest measured retrieval scores among the
compared configurations. Its paired difference in Recall@10 versus hybrid RRF was +0.038
(95% CI +0.011 to +0.072). This is a dev-set result, not a held-out test result.

| Dev answer / citation metric | Result |
|---|---:|
| Answer nugget recall | 118 / 186 (0.634) |
| Mean reference agreement (1–5) | 4.10 |
| Reference contradiction rate | 0 / 61 (0.000) |
| Valid citation markers | 270 / 270 (1.000) |
| Qrels precision on judged citations | 77 / 198 (0.389) |
| Statements with at least one citation | 156 / 688 (0.227) |
| Covered nuggets with a qrels-relevant citation | 73 / 118 (0.619) |
| Citation judge sample: full / partial-or-full support | 8 / 15 (0.533) / 13 / 15 (0.867) |
| In-scope abstention rate | 1 / 61 (0.016) |
| Answer latency p50 / p95 | 6.46 / 10.23 s |

The handwritten out-of-scope set contains 20 questions: the system abstained on 12/20
must-abstain cases (0.60 refusal rate) and falsely abstained on 0/other cases. This small set is
an initial check, not a broad safety guarantee.

The frozen retrieval configurations were evaluated once on the held-out test set; no test results
were used for tuning.

| Test retrieval | Recall@5 | Recall@10 (95% CI) | nDCG@10 | α-nDCG@10 | Nugget coverage@20 | Context hit@15 | Latency p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.093 | 0.168 (0.130–0.209) | 0.142 | 0.226 | 0.507 | 0.683 | 11 / 65 ms |
| Dense | 0.099 | 0.140 (0.106–0.177) | 0.140 | 0.224 | 0.521 | 0.634 | 166 / 207 ms |
| Hybrid RRF | 0.129 | 0.189 (0.150–0.230) | 0.176 | 0.274 | 0.589 | 0.746 | 178 / 216 ms |
| Hybrid RRF + HyDE | 0.149 | 0.217 (0.176–0.260) | 0.196 | 0.296 | 0.624 | 0.768 | 347 / 424 ms |

Hybrid+HyDE had the strongest retrieval scores among the compared configurations on both splits.
On test, its paired difference versus hybrid RRF was +0.028 Recall@10 (95% CI +0.009 to +0.050)
and +0.020 nDCG@10 (95% CI +0.003 to +0.039).

The selected hybrid+HyDE answer/citation evaluation was run once on the held-out test set:

| Test answer / citation metric | Result |
|---|---:|
| Retrieval context hit rate | 109 / 142 (0.768) |
| Answer nugget recall | 251 / 453 (0.554) |
| Mean reference agreement (1–5) | 4.08 |
| Reference contradiction rate | 0 / 142 (0.000) |
| Valid citation markers | 498 / 500 (0.996) |
| Qrels precision on judged citations | 173 / 366 (0.473) |
| Statements with at least one citation | 336 / 1,434 (0.234) |
| Covered nuggets with a qrels-relevant citation | 164 / 251 (0.653) |
| Citation judge sample: full / partial-or-full support | 8 / 15 (0.533) / 13 / 15 (0.867) |
| In-scope abstention rate | 13 / 142 (0.092) |
| Answer latency p50 / p95 | 6.24 / 10.29 s |

These are final held-out answer/citation results for the frozen prompt v2 and hybrid+HyDE
configuration, and are separate from the qrels-based retrieval metrics above.

A 30-item blind human hand-check sample has been generated at `results/judge_handcheck.jsonl`;
it needs human verdicts before human/model agreement can be scored.

## Limitations

* The corpus is an October 2024 snapshot and may not describe current APIs.
* Dataset qrels are incomplete; qrels-based citation relevance can undercount valid support.
* Nugget/citation judgments use an LLM and need manual spot checks; the judge is not ground truth.
* Brute-force NumPy cosine search is appropriate for this corpus scale but not intended for very
  large collections.
* HyDE adds a generation request and therefore extra latency/cost.

## Layout

```text
src/kpn_rag/
  config.py                 .env and provider configuration
  llm.py                    LiteLLM completion and embedding wrappers
  data.py                   FreshStack download, local cache, qrels and split
  index.py                  code-aware BM25 and resumable NumPy embeddings
  retrieve.py               retrieval lists, RRF and HyDE
  generate.py               prompt v2, JSON validation and citation mapping
  eval/                     retrieval metrics, LLM judges and evaluation runners
  cli.py                    ingest, ask, chat and evaluation commands
scripts/
  check_no_internal_refs.py local leak guard
  judge_handcheck.py        hand-check sample and agreement report
tests/                      focused unit tests
data/                       split and out-of-scope cases; raw data is ignored
results/                    safe aggregates; raw per-query records are ignored
```
