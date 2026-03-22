"""Helpers to connect to Milvus/Zilliz using native pymilvus.

这个模块很适合拿来理解 Milvus 的几个基本概念：
- connection：怎么连上 Milvus / Zilliz
- collection：向量数据表
- schema：字段定义，尤其是向量字段的维度
- index：向量检索加速结构

项目没有继续使用 `langchain-milvus`，而是直接使用 `pymilvus`。
这样做的教学价值在于：你能直接看到底层 schema、索引和查询参数。
"""
from __future__ import annotations

import logging
from typing import Optional

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from .config import RagSettings

DEFAULT_INDEX_PARAMS = {
    # 文本 embedding 常用余弦相似度。
    # `AUTOINDEX` 适合实验项目，省掉手工挑索引类型的复杂度。
    "metric_type": "COSINE",
    "index_type": "AUTOINDEX",
}


def _resolve_embedding_dim(embedding, settings: RagSettings) -> int:
    """决定当前 collection 应使用的向量维度。"""
    if settings.embedding_dimensions is not None:
        return settings.embedding_dimensions
    if getattr(embedding, "dimensions", None) is not None:
        return int(embedding.dimensions)
    raise RuntimeError(
        "Embedding dimension is unknown. Set EMBEDDING_DIM in .env before ingesting."
    )


def _create_schema(vector_dim: int) -> CollectionSchema:
    """定义 Milvus collection 的字段结构。

    可以把它类比为关系型数据库里的建表语句。
    不同点在于这里多了一个 `FLOAT_VECTOR` 字段，它才是向量检索的核心。
    """
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="page", dtype=DataType.INT64),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=vector_dim),
    ]
    return CollectionSchema(fields, description="Paper chunks collection")


def _connect(settings: RagSettings) -> None:
    """建立到 Milvus / Zilliz 的连接。"""
    kwargs: dict[str, object] = {"alias": "default"}
    if settings.milvus.uri:
        kwargs["uri"] = settings.milvus.uri
        if settings.milvus.token:
            kwargs["token"] = settings.milvus.token
    else:
        kwargs["host"] = settings.milvus.host
        kwargs["port"] = settings.milvus.port
        kwargs["user"] = settings.milvus.user
        kwargs["password"] = settings.milvus.password

    if settings.milvus.database:
        kwargs["db_name"] = settings.milvus.database

    connections.connect(**kwargs)


def _get_vector_field_dim(collection: Collection) -> Optional[int]:
    """从已有 collection schema 中读取向量维度。"""
    for field in collection.schema.fields:
        if field.name == "vector":
            return int(field.params["dim"])
    return None


def get_vector_store(embedding, settings: RagSettings) -> Collection:
    """Get or create a Milvus collection using native pymilvus."""
    _connect(settings)
    collection_name = settings.milvus.collection
    expected_dim = _resolve_embedding_dim(embedding, settings)

    if not utility.has_collection(collection_name, using="default"):
        # collection 不存在时，按当前 embedding 维度创建 schema。
        collection = Collection(
            name=collection_name,
            schema=_create_schema(expected_dim),
            using="default",
        )
        # 建索引的目标不是“改变数据”，而是提升后续 search 的可用性和性能。
        collection.create_index(
            field_name="vector",
            index_params=DEFAULT_INDEX_PARAMS,
        )
        collection.flush()
    else:
        # 复用已有 collection 时，最关键的是检查向量维度是否兼容。
        collection = Collection(collection_name, using="default")
        existing_dim = _get_vector_field_dim(collection)
        if existing_dim is not None and existing_dim != expected_dim:
            # 这里选择“自动对齐到已有 collection 的维度”。
            # 这是为了让实验项目更容易继续复用旧数据，而不是每次都重建 collection。
            logging.warning(
                "Collection '%s' uses dim=%s but config requested dim=%s; "
                "reusing the collection dimension for compatibility.",
                collection_name,
                existing_dim,
                expected_dim,
            )
            settings.embedding_dimensions = existing_dim
            if hasattr(embedding, "dimensions"):
                embedding.dimensions = existing_dim
        if not collection.indexes:
            # 老 collection 没有索引时补建，避免 search 性能和行为不稳定。
            collection.create_index(
                field_name="vector",
                index_params=DEFAULT_INDEX_PARAMS,
            )
            collection.flush()

    # 这里把 embedding 函数挂回 collection 对象，属于项目内部约定。
    # 好处是聊天阶段拿到 collection 后还能继续用同一套 embedding 做 query。
    collection._embedding_function = embedding

    logging.info("Connected to collection '%s'", collection_name)
    return collection


def ensure_collection_schema(collection: Collection) -> None:
    """Verify the collection is reachable."""
    try:
        # `num_entities` 常被拿来做一个轻量健康检查。
        count = collection.num_entities
        logging.info("Collection health check passed. Entities count: %s", count)
    except Exception:
        logging.exception("Collection health check failed.")
        raise
