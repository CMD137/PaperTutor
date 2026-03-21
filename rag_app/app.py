"""Command line interface for the paper reading tutor."""
from __future__ import annotations

from pathlib import Path
from typing import List

import typer

from .config import RagSettings
from .ingestion import ingest
from .chatbot import ChatPaperTutor

# Typer 让我们只用装饰器就能声明命令，初学者可用 `python -m rag_app.app --help` 查看提示。
app = typer.Typer(help="Educational paper reading assistant built with LangChain + Milvus")


@app.command()
def ingest_papers(
    pdfs: List[Path] = typer.Argument(..., help="One or more PDF files to ingest")
):
    """Chunk and store PDFs in Milvus."""
    settings = RagSettings.from_env()
    count = ingest([str(path) for path in pdfs], settings)
    typer.echo(f"Stored {count} chunks inside collection {settings.milvus.collection}.")


@app.command()
def chat():
    """Start an interactive teaching session."""
    settings = RagSettings.from_env()
    tutor = ChatPaperTutor(settings)
    typer.echo("Paper tutor ready. Type 'exit' to stop.\n")
    while True:
        question = typer.prompt("You")
        if question.strip().lower() in {"exit", "quit"}:
            break
        answer = tutor.ask(question)
        typer.echo("\nTutor:\n" + answer + "\n")


if __name__ == "__main__":
    app()
