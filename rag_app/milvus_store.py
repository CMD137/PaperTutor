"""Helpers to connect to Milvus/Zilliz through `langchain-milvus`.

这个分支的目标不是证明 `langchain-milvus` 一定更好，而是把它作为一套
可对照的实现放进项目里，方便和原生 `pymilvus` 方案比较。

这里采用一个折中方案：
- 对外：返回 LangChain 的 `Milvus` VectorStore，方便直接 `add_documents`
  和 `as_retriever`
- 对内：保留少量原生 `pymilvus` 预检查，用来提前发现向量维度冲突
- 额外补一层连接桥接，修复 `langchain-milvus` 与 pymilvus ORM alias
  机制之间的衔接问题
"""
from __future__ import annotations

from typing import Optional

from langchain_milvus import Milvus
from pymilvus import Collection, MilvusClient, connections, utility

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


def _resolve_embedding_dim(embedding, settings: RagSettings) -> int:
    """推断当前 embedding 的向量维度。"""
    if settings.embedding_dimensions is not None:
        return settings.embedding_dimensions
    if getattr(embedding, "dimensions", None) is not None:
        return int(embedding.dimensions)
    raise RuntimeError(
        "Embedding dimension is unknown. Set EMBEDDING_DIM in .env before ingesting."
    )


def _connect_native(settings: RagSettings) -> None:
    """建立一条原生连接，专门用于 schema 预检查。"""
    connections.connect(alias="langchain_precheck", **settings.milvus.connection_args)


def _get_existing_vector_dim(settings: RagSettings) -> Optional[int]:
    """读取现有 collection 的向量维度。"""
    _connect_native(settings)
    if not utility.has_collection(
        settings.milvus.collection,
        using="langchain_precheck",
    ):
        return None

    collection = Collection(
        settings.milvus.collection,
        using="langchain_precheck",
    )
    for field in collection.schema.fields:
        if field.name in {"vector", "pk_vector"}:
            return int(field.params["dim"])
    return None


def _align_existing_collection_dim(embedding, settings: RagSettings) -> None:
    """如果 collection 已存在，就让当前 embedding 维度和它对齐。"""
    expected_dim = _resolve_embedding_dim(embedding, settings)
    existing_dim = _get_existing_vector_dim(settings)
    if existing_dim is not None and existing_dim != expected_dim:
        settings.embedding_dimensions = existing_dim
        if hasattr(embedding, "dimensions"):
            embedding.dimensions = existing_dim


def _bridge_langchain_alias(settings: RagSettings) -> None:
    """把 `MilvusClient` 的连接 handler 显式注册到 ORM alias 表里。

    `langchain-milvus` 当前内部会：
    1. 创建 `MilvusClient`
    2. 从 `MilvusClient._using` 取 alias
    3. 再用这个 alias 调 `utility.has_collection`

    但 `MilvusClient` 的连接管理和 ORM `connections` 的 alias 注册并不是完全同一套。
    结果就是 alias 存在于 client 内部，却不一定存在于 ORM 层，最终报
    `ConnectionNotExistException: should create connection first.`

    这里通过预先创建同配置的 `MilvusClient`，再把它的 handler 显式桥接到
    ORM alias 表中，修复这层不一致。
    """
    client = MilvusClient(**settings.milvus.connection_args)
    alias = client._using
    if not connections.has_connection(alias):
        connections._alias_handlers[alias] = client._handler
        connections._alias_config[alias] = settings.milvus.connection_args.copy()


def get_vector_store(embedding, settings: RagSettings) -> Milvus:
    """Get or create a LangChain Milvus vector store."""
    _align_existing_collection_dim(embedding, settings)
    _bridge_langchain_alias(settings)
    vector_schema = None
    if settings.embedding_dimensions is not None:
        # 不再让 `langchain-milvus` 仅靠“第一次 embedding 的返回长度”推断维度，
        # 而是把配置里的维度显式传进去。这样 `.env` 中写 768，就按 768 建表。
        vector_schema = {"dim": settings.embedding_dimensions}
    return Milvus(
        embedding_function=embedding,
        collection_name=settings.milvus.collection,
        connection_args=settings.milvus.connection_args,
        text_field="text",
        vector_field="vector",
        index_params=DEFAULT_INDEX_PARAMS,
        search_params=DEFAULT_SEARCH_PARAMS,
        auto_id=True,
        enable_dynamic_field=True,
        vector_schema=vector_schema,
        drop_old=False,
    )


def ensure_collection_schema(store: Milvus) -> None:
    """触发 LangChain 侧的 collection 初始化。"""
    try:
        _ = store.similarity_search("schema health check", k=1)
    except Exception:
        # 首次建库前 collection 可能还不存在，这里允许它静默通过。
        pass
