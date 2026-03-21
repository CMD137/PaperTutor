"""PDF ingestion pipeline for the paper tutor."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from .config import RagSettings
from .dashscope_embeddings import ConfigurableDashScopeEmbeddings
from .milvus_store import get_vector_store


def load_documents(paths: Iterable[Path]):
    """Load PDF pages as LangChain Document objects with来源 metadata."""
    for pdf_path in paths:
        loader = PyPDFLoader(str(pdf_path))
        for doc in loader.load():
            doc.metadata.setdefault("source", pdf_path.name)
            yield doc


def split_documents(documents, settings: RagSettings):
    """Split documents into overlapping chunks so Milvus 可以储存更短的语义片段。"""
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

    # 切分、生成 embedding，再写入 Milvus，形成典型 “Load → Split → Embed → Store” pipeline。
    chunks = split_documents(docs, settings)
    embeddings = ConfigurableDashScopeEmbeddings(
        model=settings.embedding_model,
        dashscope_api_key=settings.tongyi_api_key,
        dimensions=settings.embedding_dimensions,
    )
    vector_store = get_vector_store(embeddings, settings)
    # LangChain 会自动在集合里写入以下字段：
    # - text: chunk 内容
    # - vector: embedding 数组（dim 由模型决定）
    # - metadata: source/page/loc 等 -> 在检索结果中可直接引用
    vector_store.add_documents(chunks)
    return len(chunks)
