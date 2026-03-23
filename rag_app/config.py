"""Configuration helpers for the LangChain RAG tutor.

这里把运行参数集中起来，避免每个模块自己到处读环境变量。
对于向量库项目，这一点尤其重要，因为 embedding 模型、向量维度、
collection 名称这几项必须保持一致。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class MilvusSettings:
    """Milvus / Zilliz 连接参数。"""

    uri: Optional[str]
    host: Optional[str]
    port: Optional[str]
    user: Optional[str]
    password: Optional[str]
    token: Optional[str]
    database: str
    collection: str
    partition: Optional[str]

    @property
    def connection_args(self) -> dict:
        """把配置整理成 LangChain / pymilvus 都容易复用的连接参数。

        注意：即使使用 `uri` 方式连接，`db_name` 仍然应该保留下来，
        否则多数据库场景下容易落到默认 database。
        """
        args: dict[str, str] = {}
        if self.uri:
            args["uri"] = self.uri
            if self.token:
                args["token"] = self.token
        else:
            if self.host:
                args["host"] = self.host
            if self.port:
                args["port"] = self.port
            if self.user:
                args["user"] = self.user
            if self.password:
                args["password"] = self.password

        if self.database:
            args["db_name"] = self.database
        return args


@dataclass
class RagSettings:
    """项目统一配置对象。"""

    tongyi_model: str
    tongyi_temperature: float
    base_url: Optional[str]
    tongyi_api_key: str
    embedding_model: str
    embedding_dimensions: Optional[int]
    chunk_size: int
    chunk_overlap: int
    k: int
    milvus: MilvusSettings

    @classmethod
    def from_env(cls) -> "RagSettings":
        """从环境变量构造完整配置。"""
        embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
        raw_dim = os.getenv("EMBEDDING_DIM")
        return cls(
            tongyi_model=os.getenv("TONGYI_MODEL", "qwen-max"),
            tongyi_temperature=float(os.getenv("TONGYI_TEMPERATURE", 0.2)),
            base_url=os.getenv("BASE_URL"),
            tongyi_api_key=ensure_env("DASHSCOPE_API_KEY"),
            embedding_model=embedding_model,
            embedding_dimensions=(
                int(raw_dim)
                if raw_dim
                else 1024 if embedding_model == "text-embedding-v4" else None
            ),
            chunk_size=int(os.getenv("CHUNK_SIZE", 900)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 150)),
            k=int(os.getenv("TOP_K", 4)),
            milvus=MilvusSettings(
                uri=os.getenv("MILVUS_URI"),
                host=os.getenv("MILVUS_HOST"),
                port=os.getenv("MILVUS_PORT"),
                user=os.getenv("MILVUS_USER"),
                password=os.getenv("MILVUS_PASSWORD"),
                token=os.getenv("MILVUS_TOKEN"),
                database=os.getenv("MILVUS_DB", "paper_rag"),
                collection=os.getenv("MILVUS_COLLECTION", "paper_chunks"),
                partition=os.getenv("MILVUS_PARTITION"),
            ),
        )


def ensure_env(var_name: str) -> str:
    """读取必填环境变量，并在缺失时尽早失败。"""
    value = os.getenv(var_name)
    if not value:
        raise RuntimeError(
            f"Environment variable {var_name} is required but missing."
        )
    return value
