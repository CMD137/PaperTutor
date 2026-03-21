"""Configuration helpers for the LangChain RAG tutor."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

# 统一在模块导入时加载 .env，CLI 与脚本无需重复调用 load_dotenv。
load_dotenv()


@dataclass
class MilvusSettings:
    """All knobs required to让 Milvus 正常工作。

    - 对 Zilliz Cloud：只需 `MILVUS_URI` (https://xxx.api.xxx.zillizcloud.com) +
      `MILVUS_TOKEN`（访问密钥）。
    - 对自建 Milvus：提供 `MILVUS_HOST`、`MILVUS_PORT`、可选 `MILVUS_USER`/`MILVUS_PASSWORD`。
    - `MILVUS_DB`：逻辑 database（2.4+）；`MILVUS_COLLECTION`：本章知识点所在集合名。
    - `MILVUS_PARTITION`：可选，用于在课程中演示“将论文按章节/来源划分”。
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
        """Return the connection arguments expected by langchain_milvus."""
        # LangChain 的 Milvus 封装优先支持 URI 模式（Zilliz Cloud 默认提供）。
        # 使用 URI 时，LangChain 会自动解析出 gRPC/HTTP 入口并处理 TLS。
        if self.uri:
            args: dict[str, str] = {"uri": self.uri}
            if self.token:
                args["token"] = self.token
            return args

        # 否则退化为传统 host/port/user/password 组合，方便连接自建 Milvus。
        # 注意：如果想使用 TLS，需要在外层自行配置 milvus-sdk。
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
    tongyi_model: str
    tongyi_temperature: float
    base_url: Optional[str]
    tongyi_api_key: str
    embedding_model: str  # e.g. text-embedding-v4
    embedding_dimensions: Optional[int]  # 可选：当模型支持多维度输出时设定（如 768/1024）
    chunk_size: int
    chunk_overlap: int
    k: int
    milvus: MilvusSettings

    @classmethod
    def from_env(cls) -> "RagSettings":
        """Factory that converts纯文本环境变量 -> 受类型检查保护的 dataclass."""
        return cls(
            tongyi_model=os.getenv("TONGYI_MODEL", "qwen-max"),
            tongyi_temperature=float(os.getenv("TONGYI_TEMPERATURE", 0.2)),
            base_url=os.getenv("BASE_URL"),
            tongyi_api_key=ensure_env("DASHSCOPE_API_KEY"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
            embedding_dimensions=(
                int(dim) if (dim := os.getenv("EMBEDDING_DIM")) else None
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
    """Raise a readable error when a必填凭证缺失."""
    value = os.getenv(var_name)
    if not value:
        raise RuntimeError(
            f"Environment variable {var_name} is required but missing."
        )
    return value
