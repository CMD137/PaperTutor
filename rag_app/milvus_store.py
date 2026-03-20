"""Helpers to connect to Milvus/Zilliz."""
from __future__ import annotations

from langchain_milvus import Milvus

from .config import RagSettings


DEFAULT_INDEX_PARAMS = {
    "metric_type": "COSINE",
    "index_type": "IVF_FLAT",
    "params": {"nlist": 128},
}

DEFAULT_SEARCH_PARAMS = {
    "metric_type": "COSINE",
    "params": {"nprobe": 16},
}


def get_vector_store(embedding, settings: RagSettings) -> Milvus:
    """Instantiate or connect to the Milvus collection."""
    return Milvus(
        embedding_function=embedding,
        collection_name=settings.milvus.collection,
        connection_args=settings.milvus.connection_args,
        text_field="text",
        index_params=DEFAULT_INDEX_PARAMS,
        search_params=DEFAULT_SEARCH_PARAMS,
        auto_id=True,
        enable_dynamic_field=True,
        drop_old=False,
    )


def ensure_collection_schema(store: Milvus) -> None:
    """Trigger schema creation lazily (LangChain handles it)."""
    try:
        _ = store.similarity_search("schema health check", k=1)
    except Exception:
        pass
