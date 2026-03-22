"""Configuration helpers for the LangChain RAG tutor.

这个模块集中管理整个 RAG 项目的运行参数。

学习时可以重点关注两件事：
1. 为什么要把环境变量收拢成 dataclass。
2. 为什么 embedding 维度也必须成为显式配置。

RAG 项目里常见的参数包括：
- LLM 参数：模型名、温度、API Key、Base URL
- Embedding 参数：模型名、向量维度
- Chunk 参数：切分大小、重叠长度
- Milvus 参数：连接方式、database、collection、partition
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

# 在导入模块时自动加载 `.env`，这样 CLI 和脚本调用都能共享同一份配置。
load_dotenv()


@dataclass
class MilvusSettings:
    """Milvus / Zilliz 连接配置。

    `collection` 可以理解成向量数据库里最核心的一张“表”。
    这张表里既保存向量，也保存文本和 metadata。
    """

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
        """保留一个通用连接参数表达，方便后续接回其他封装层。

        当前项目主要走原生 `pymilvus`，但这个属性能帮助你理解：
        不管是否通过 LangChain，本质都需要同样的连接信息。
        """
        if self.uri:
            args: dict[str, str] = {"uri": self.uri}
            if self.token:
                args["token"] = self.token
            return args

        args = {}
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
    """项目统一配置对象。

    把所有运行参数收成一个对象的好处是：
    - 业务函数签名更简洁，不需要传一长串参数
    - 不同模块共享同一份配置语义，排查问题更容易
    """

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
        """从环境变量构造完整配置。

        embedding 维度在向量库里不是“可有可无”的小细节，而是 schema 的一部分。
        collection 一旦按某个维度建好，后续向量长度就必须保持一致。
        """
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
    """读取必填环境变量，并在缺失时尽早失败。

    这样报错会更接近根因，而不是等到真正发请求时才收到鉴权错误。
    """
    value = os.getenv(var_name)
    if not value:
        raise RuntimeError(
            f"Environment variable {var_name} is required but missing."
        )
    return value
