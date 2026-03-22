"""Command line interface for the paper reading tutor.

这个文件展示了一个最小可运行 RAG 项目的入口层。
CLI 不负责复杂业务，只负责把用户命令分发给底层模块：
- ingest_papers -> 建库
- chat -> 问答
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import typer

from .chatbot import ChatPaperTutor
from .config import RagSettings
from .ingestion import ingest

# Typer 适合这种实验项目：语法直观，自动带 help，能快速搭出 CLI 入口。
app = typer.Typer(help="Educational paper reading assistant built with LangChain + Milvus")


@app.command()
def ingest_papers(
    pdfs: List[Path] = typer.Argument(..., help="One or more PDF files to ingest")
):
    """Chunk and store PDFs in Milvus."""
    # 入口层保持薄，只做参数收集和流程转发。
    settings = RagSettings.from_env()
    count = ingest([str(path) for path in pdfs], settings)
    typer.echo(f"Stored {count} chunks inside collection {settings.milvus.collection}.")


@app.command()
def chat():
    """Start an interactive teaching session."""
    settings = RagSettings.from_env()
    tutor = ChatPaperTutor(settings)
    # 这是最简单的 REPL 交互壳，便于你直接观察 RAG 问答效果。
    typer.echo("Paper tutor ready. Type 'exit' to stop.\n")
    while True:
        question = typer.prompt("You")
        if question.strip().lower() in {"exit", "quit"}:
            break
        answer = tutor.ask(question)
        typer.echo("\nTutor:\n" + answer + "\n")


if __name__ == "__main__":
    app()
