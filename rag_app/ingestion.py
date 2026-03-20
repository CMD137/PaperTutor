"""PDF ingestion pipeline for the paper tutor."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings

from .config import RagSettings
from .milvus_store import get_vector_store


def load_documents(paths: Iterable[Path]):
    for pdf_path in paths:
        loader = PyPDFLoader(str(pdf_path))
        for doc in loader.load():
            doc.metadata.setdefault("source", pdf_path.name)
            yield doc


def split_documents(documents, settings: RagSettings):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " "],
    )
    return splitter.split_documents(list(documents))


def ingest(paths: List[str], settings: RagSettings) -> int:
    """Vectorize PDFs into Milvus and return number of chunks."""
    resolved = [Path(path).expanduser() for path in paths]
    docs = list(load_documents(resolved))
    if not docs:
        raise FileNotFoundError("No PDF documents were loaded. Check your paths.")

    chunks = split_documents(docs, settings)
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        base_url=settings.base_url,
    )
    vector_store = get_vector_store(embeddings, settings)
    vector_store.add_documents(chunks)
    return len(chunks)
