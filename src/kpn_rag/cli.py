import json
import typer
from rich.console import Console
from rich.prompt import Prompt

from .config import EMBED_MODEL, GEN_MODEL, JUDGE_MODEL, require_api_key
from .data import ingest_data, load_local_corpus
from .eval.runner import run_answers, run_bm25_only, run_out_of_scope, run_retrieval
from .generate import answer_question
from .index import ingest_indexes
from .retrieve import Retriever, TOP_K

app = typer.Typer(no_args_is_help=True, help="FreshStack LangChain RAG assistant")
console = Console()


def _require_models(*models: str) -> None:
    try:
        for model in models:
            require_api_key(model)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command()
def ingest() -> None:
    """Download FreshStack data, create the fixed split, and build indexes."""
    _require_models(EMBED_MODEL)
    with console.status("Loading the FreshStack corpus and query labels..."):
        documents, queries, split = ingest_data()
    console.print(
        f"Loaded [bold]{len(documents):,}[/bold] chunks and {len(queries)} evaluation queries "
        f"({len(split['dev'])} dev / {len(split['test'])} test)."
    )
    with console.status("Building the BM25 index and resumable NumPy embeddings..."):
        ingest_indexes(documents)
    console.print("Ingest complete. Query data is reserved for evaluation.")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to answer from the corpus"),
    show_context: bool = typer.Option(False, "--show-context", help="Display retrieved chunks"),
) -> None:
    """Answer one question from the indexed corpus."""
    _require_models(EMBED_MODEL, GEN_MODEL)
    corpus = load_local_corpus()
    retriever = Retriever()
    sources, _ = retriever.retrieve(question, corpus, top_k=TOP_K, use_hyde=True)
    result = answer_question(question, sources)
    console.print(result["answer"])
    if not result["sufficient"]:
        console.print("[yellow]The indexed sources did not provide enough evidence.[/yellow]")
    if show_context:
        for i, source in enumerate(sources, start=1):
            console.print(f"\n[S{i}] {source['doc_id']}\n{source['indexed_text'][:2500]}")


@app.command()
def chat() -> None:
    """Start an interactive session; type 'exit' to quit."""
    _require_models(EMBED_MODEL, GEN_MODEL)
    corpus = load_local_corpus()
    retriever = Retriever()
    show_context = False
    console.print("Ask about the indexed FreshStack corpus. Use 'context on/off' or 'exit'.")
    while True:
        question = Prompt.ask("[bold cyan]You[/bold cyan]").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "context on":
            show_context = True
            console.print("Retrieved context will be shown.")
            continue
        if question.lower() == "context off":
            show_context = False
            console.print("Retrieved context will be hidden.")
            continue
        if not question:
            continue
        sources, _ = retriever.retrieve(question, corpus, top_k=TOP_K, use_hyde=True)
        result = answer_question(question, sources)
        console.print(f"\n[bold green]Assistant[/bold green]\n{result['answer']}")
        if not result["sufficient"]:
            console.print("[yellow]I could not find enough evidence in the corpus.[/yellow]")
        if show_context:
            for i, source in enumerate(sources, start=1):
                console.print(f"\n[S{i}] {source['doc_id']}\n{source['indexed_text'][:2500]}")


@app.command("eval-retrieval")
def eval_retrieval(
    split: str = typer.Option("dev", "--split", help="Evaluation split: dev or test"),
) -> None:
    """Run qrels-based retrieval metrics for BM25, dense, hybrid and HyDE."""
    _require_models(EMBED_MODEL, GEN_MODEL)
    result = run_retrieval(split)
    console.print_json(json.dumps(result, ensure_ascii=False))


@app.command("eval-bm25")
def eval_bm25(
    split: str = typer.Option("dev", "--split", help="Evaluation split: dev or test"),
) -> None:
    """Run the offline BM25 qrels evaluation without calling a model API."""
    result = run_bm25_only(split)
    console.print_json(json.dumps(result, ensure_ascii=False))


@app.command("eval-answers")
def eval_answers(
    split: str = typer.Option("dev", "--split", help="Evaluation split: dev or test"),
    retrieval: str = typer.Option("hybrid", "--retrieval", help="Retrieval variant: hybrid"),
    top_k: int = typer.Option(TOP_K, "--top-k", min=1, max=100),
    out_of_scope: bool = typer.Option(False, "--out-of-scope", help="Also test handwritten out-of-scope questions"),
) -> None:
    """Run the answer and citation evaluation using the frozen prompt v2 configuration."""
    if retrieval != "hybrid" or top_k != TOP_K:
        raise typer.BadParameter("The frozen evaluation uses hybrid+HyDE and exactly 15 chunks.")
    _require_models(EMBED_MODEL, GEN_MODEL, JUDGE_MODEL)
    result = run_answers(split)
    console.print_json(json.dumps(result, ensure_ascii=False))
    if out_of_scope:
        scope_result = run_out_of_scope()
        console.print_json(json.dumps(scope_result, ensure_ascii=False))


if __name__ == "__main__":
    app()
