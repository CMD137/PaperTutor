"""DashScope embedding wrapper with optional dimension control."""
from __future__ import annotations

from typing import List, Optional

from langchain_community.embeddings.dashscope import (
    DashScopeEmbeddings as _DashScopeEmbeddings,
    embed_with_retry,
)


class ConfigurableDashScopeEmbeddings(_DashScopeEmbeddings):
    """Allow specifying the output dimension supported by text-embedding-v4."""

    max_batch_size: int = 10
    dimensions: Optional[int] = None

    def _common_kwargs(self, text_type: str) -> dict:
        kwargs = {"text_type": text_type, "model": self.model}
        if self.dimensions is not None:
            kwargs["dimensions"] = self.dimensions
        return kwargs

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.max_batch_size):
            batch = texts[start : start + self.max_batch_size]
            embeddings = embed_with_retry(
                self,
                input=batch,
                **self._common_kwargs("document"),
            )
            vectors.extend(item["embedding"] for item in embeddings)
        return vectors

    def embed_query(self, text: str) -> List[float]:
        embedding = embed_with_retry(
            self,
            input=text,
            **self._common_kwargs("query"),
        )[0]["embedding"]
        return embedding
