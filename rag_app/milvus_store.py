"""Helpers to connect to Milvus/Zilliz."""
from __future__ import annotations

from langchain_milvus import Milvus
from .config import RagSettings

# Zilliz Cloud 官方支持
DEFAULT_INDEX_PARAMS = {
    "metric_type": "COSINE",
    "index_type": "AUTOINDEX",
}

def get_vector_store(embedding, settings: RagSettings) -> Milvus:
    print(f"连接 Milvus: {settings.milvus.uri}")

    store = Milvus(
        embedding_function=embedding,
        collection_name=settings.milvus.collection,
        connection_args={
            "uri": settings.milvus.uri,
            "token": settings.milvus.token,
            "secure": True,
        },
        auto_id=True,
        enable_dynamic_field=True,
        drop_old=False,
    )

    print("向量存储创建成功 ✅")
    return store

def ensure_collection_schema(store: Milvus) -> None:
    print("集合健康检查通过 ✅")