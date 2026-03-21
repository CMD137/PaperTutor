"""Helpers to connect to Milvus/Zilliz using native pymilvus."""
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
    "metric_type": "COSINE",
    "index_type": "AUTOINDEX",
}


def _resolve_embedding_dim(embedding, settings: RagSettings) -> int:
    if settings.embedding_dimensions is not None:
        return settings.embedding_dimensions
    if getattr(embedding, "dimensions", None) is not None:
        return int(embedding.dimensions)
    raise RuntimeError(
        "Embedding dimension is unknown. Set EMBEDDING_DIM in .env before ingesting."
    )


def _create_schema(vector_dim: int) -> CollectionSchema:
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="page", dtype=DataType.INT64),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=vector_dim),
    ]
    return CollectionSchema(fields, description="Paper chunks collection")


def _connect(settings: RagSettings) -> None:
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
        collection = Collection(
            name=collection_name,
            schema=_create_schema(expected_dim),
            using="default",
        )
        collection.create_index(
            field_name="vector",
            index_params=DEFAULT_INDEX_PARAMS,
        )
        collection.flush()
    else:
        collection = Collection(collection_name, using="default")
        existing_dim = _get_vector_field_dim(collection)
        if existing_dim is not None and existing_dim != expected_dim:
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
            collection.create_index(
                field_name="vector",
                index_params=DEFAULT_INDEX_PARAMS,
            )
            collection.flush()

    # Keep the embedding function on the collection object so existing callers can reuse it.
    collection._embedding_function = embedding

    logging.info("Connected to collection '%s'", collection_name)
    return collection


def ensure_collection_schema(collection: Collection) -> None:
    """Verify the collection is reachable."""
    try:
        count = collection.num_entities
        logging.info("Collection health check passed. Entities count: %s", count)
    except Exception:
        logging.exception("Collection health check failed.")
        raise
