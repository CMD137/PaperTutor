"""PDF ingestion pipeline for the paper tutor.

这是 RAG 的“建库阶段”：
PDF -> LangChain Document -> 文本切块 -> embedding -> 写入 Milvus

很多同学会把注意力都放在聊天阶段，但实际项目里，ingest 质量常常决定了
后面检索和回答的上限。
"""
from __future__ import annotations

import time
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
        # `PyPDFLoader` 会把 PDF 解析成 LangChain `Document`。
        # `Document` 是 LangChain 中很核心的数据结构：
        # - `page_content` 保存正文
        # - `metadata` 保存页码、来源等附加信息
        loader = PyPDFLoader(str(pdf_path))
        docs = []
        for doc in loader.load():
            # `source` 不是向量检索必须字段，但对后续“可解释回答”很重要。
            # 没有它，模型就难以把答案引用回具体文件。
            doc.metadata.setdefault("source", pdf_path.name)
            docs.append(doc)
        print(f"Loaded {len(docs)} pages from {pdf_path}")
        yield from docs


def split_documents(documents, settings: RagSettings):
    """Split documents into overlapping chunks for embedding and storage."""
    # `RecursiveCharacterTextSplitter` 会优先按段落、换行等较自然的边界切分。
    # 这比简单“每 N 个字符硬切一刀”更适合论文和技术文档。
    #
    # `chunk_overlap` 的作用是减少边界信息丢失：
    # 某个概念可能在 chunk 结尾定义，在下一个 chunk 才展开说明。
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " "],
    )
    return splitter.split_documents(list(documents))


def ingest(paths: List[str], settings: RagSettings) -> int:
    """Vectorize PDFs into Milvus and return the number of chunks."""
    print("Starting ingestion...")
    # 把用户输入统一转成 `Path`，便于处理相对路径和 `~`。
    resolved = [Path(path).expanduser() for path in paths]
    print(f"Resolved input paths: {resolved}")

    docs = list(load_documents(resolved))
    if not docs:
        raise FileNotFoundError("No PDF documents were loaded. Check your paths.")
    print(f"Loaded {len(docs)} source pages")

    chunks = split_documents(docs, settings)
    print(f"Split into {len(chunks)} chunks")

    # 这里构造的是“embedding 客户端对象”，后面既可用于批量文档向量化，
    # 也可用于单条 query 向量化。
    embeddings = ConfigurableDashScopeEmbeddings(
        model=settings.embedding_model,
        dashscope_api_key=settings.tongyi_api_key,
        dimensions=settings.embedding_dimensions,
    )

    # 当前项目直接拿到底层 `Collection`，这样更利于学习 Milvus 的原生概念。
    vector_store = get_vector_store(embeddings, settings)
    ensure_collection_schema(vector_store)

    print("Embedding chunks and inserting into Milvus...")
    start_time = time.time()

    texts = [chunk.page_content for chunk in chunks]
    # 先把所有 chunk 文本变成向量，再组织成待插入的行。
    vectors = embeddings.embed_documents(texts)
    rows = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        raw_page = chunk.metadata.get("page", -1)
        page = int(raw_page) if isinstance(raw_page, int) else -1
        # 这里的 key 名必须和 Milvus schema 完全一致。
        rows.append(
            {
                "text": chunk.page_content,
                "source": str(chunk.metadata.get("source", "unknown"))[:512],
                "page": page,
                "vector": vector,
            }
        )

    try:
        # `insert` 负责真正写入数据；`partition_name` 为空时写默认分区。
        result = vector_store.insert(rows, partition_name=settings.milvus.partition)
        # `flush` 可以理解为把写入尽快持久化，方便随后立刻检索。
        vector_store.flush()
    except Exception as exc:
        print(f"Failed to insert documents into Milvus: {exc}")
        raise

    print(
        f"Inserted {result.insert_count} chunks into "
        f"{settings.milvus.collection} in {time.time() - start_time:.2f}s"
    )
    return len(chunks)
