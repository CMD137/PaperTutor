"""PDF ingestion pipeline for the paper tutor.

这个分支里，建库流程改为通过 `langchain-milvus` 直接写入 `Document`，
这样可以更直接体验 LangChain 的向量库抽象。
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import RagSettings
from .dashscope_embeddings import ConfigurableDashScopeEmbeddings
from .milvus_store import ensure_collection_schema, get_vector_store


def load_documents(paths: Iterable[Path]):
    """Load PDF pages as LangChain documents with source metadata."""
    for pdf_path in paths:
        print(f"Loading PDF: {pdf_path}")
        loader = PyPDFLoader(str(pdf_path))
        docs = []
        for doc in loader.load():
            doc.metadata.setdefault("source", pdf_path.name)
            docs.append(doc)
        print(f"Loaded {len(docs)} pages from {pdf_path}")
        yield from docs


def split_documents(documents, settings: RagSettings):
    """Split documents into overlapping chunks for embedding and storage."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " "],
    )
    return splitter.split_documents(list(documents))


def ingest(paths: List[str], settings: RagSettings) -> int:
    """Vectorize PDFs into Milvus and return the number of chunks."""
    print("Starting ingestion...")
    resolved = [Path(path).expanduser() for path in paths]
    print(f"Resolved input paths: {resolved}")

    docs = list(load_documents(resolved))
    if not docs:
        raise FileNotFoundError("No PDF documents were loaded. Check your paths.")
    print(f"Loaded {len(docs)} source pages")

    chunks = split_documents(docs, settings)
    print(f"Split into {len(chunks)} chunks")

    embeddings = ConfigurableDashScopeEmbeddings(
        model=settings.embedding_model,
        dashscope_api_key=settings.tongyi_api_key,
        dimensions=settings.embedding_dimensions,
    )
    print(
        "Embedding config:",
        {
            "model": settings.embedding_model,
            "configured_dim": settings.embedding_dimensions,
            "embedding_object_dim": getattr(embeddings, "dimensions", None),
        },
    )

    vector_store = get_vector_store(embeddings, settings)
    ensure_collection_schema(vector_store)

    if chunks:
        probe_vector = embeddings.embed_documents([chunks[0].page_content])[0]
        print(f"Probe document embedding dimension: {len(probe_vector)}")

    print("Adding chunk documents through langchain-milvus...")
    vector_store.add_documents(chunks)
    print(f"Stored {len(chunks)} chunks into {settings.milvus.collection}")
    return len(chunks)
