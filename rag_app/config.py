"""Configuration helpers for the LangChain RAG tutor."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


load_dotenv()


@dataclass
class MilvusSettings:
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
    tongyi_model: str
    tongyi_temperature: float
    base_url: Optional[str]
    tongyi_api_key: str
    embedding_model: str
    openai_api_key: str
    chunk_size: int
    chunk_overlap: int
    k: int
    milvus: MilvusSettings

    @classmethod
    def from_env(cls) -> "RagSettings":
        return cls(
            tongyi_model=os.getenv("TONGYI_MODEL", "qwen-max"),
            tongyi_temperature=float(os.getenv("TONGYI_TEMPERATURE", 0.2)),
            base_url=os.getenv("BASE_URL"),
            tongyi_api_key=ensure_env("DASHSCOPE_API_KEY"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
            openai_api_key=ensure_env("OPENAI_API_KEY"),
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
    value = os.getenv(var_name)
    if not value:
        raise RuntimeError(
            f"Environment variable {var_name} is required but missing."
        )
    return value
