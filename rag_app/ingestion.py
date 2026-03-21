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
        print(f"正在加载PDF文件: {pdf_path}")
        loader = PyPDFLoader(str(pdf_path))
        docs = []
        for doc in loader.load():
            doc.metadata.setdefault("source", pdf_path.name)
            docs.append(doc)
        print(f"已加载 {len(docs)} 页文档 from {pdf_path}")
        yield from docs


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
    print("开始处理文件...")
    resolved = [Path(path).expanduser() for path in paths]
    print(f"解析后的文件路径: {resolved}")
    
    docs = list(load_documents(resolved))
    if not docs:
        raise FileNotFoundError("No PDF documents were loaded. Check your paths.")
    print(f"总共加载了 {len(docs)} 个文档")
    
    # 切分、生成 embedding，再写入 Milvus，形成典型 “Load → Split → Embed → Store” pipeline。
    print("开始分割文档...")
    chunks = split_documents(docs, settings)
    print(f"文档已分割为 {len(chunks)} 个chunks")
    
    print("初始化嵌入模型...")
    embeddings = ConfigurableDashScopeEmbeddings(
        model=settings.embedding_model,
        dashscope_api_key=settings.tongyi_api_key,
        dimensions=settings.embedding_dimensions,
    )
    
    print("创建向量存储...")
    vector_store = get_vector_store(embeddings, settings)
    
    print("正在检查向量数据库连接状态...")
    from .milvus_store import ensure_collection_schema
    ensure_collection_schema(vector_store)
    print("向量数据库连接正常")
    
    print("开始将文档添加到Milvus...")
    try:
        # 设置操作超时
        import time
        start_time = time.time()
        vector_store.add_documents(chunks, timeout=30)
        print(f"文档添加完成，耗时{time.time() - start_time:.2f}秒")
    except Exception as e:
        print(f"添加文档时发生错误: {str(e)}")
        raise
    print("文档已成功添加到Milvus")
    
    return len(chunks)
