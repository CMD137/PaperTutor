"""DashScope embedding wrapper with optional dimension control.

这个封装层主要解决两个学习和实验里很常见的问题：
1. 向量维度需要显式控制
2. 第三方 embedding 接口常常有单次 batch 上限

LangChain 提供的是通用封装；项目里自己再包一层，通常是为了适配
具体的向量库 schema 或接口限制。
"""
from __future__ import annotations

from typing import List, Optional

from langchain_community.embeddings.dashscope import (
    DashScopeEmbeddings as _DashScopeEmbeddings,
    embed_with_retry,
)


class ConfigurableDashScopeEmbeddings(_DashScopeEmbeddings):
    """Allow specifying the output dimension supported by text-embedding-v4."""

    # DashScope embedding 接口单次不能吃太大的 batch，所以这里手动分批。
    max_batch_size: int = 10
    dimensions: Optional[int] = None

    def _validate_vector_dimensions(self, vectors: List[List[float]]) -> None:
        """在配置了目标维度时，校验 DashScope 实际返回的向量长度。

        这里选择尽早失败，而不是默默继续：
        如果配置写的是 768，但接口实际返回 1024，再继续下去只会把错误维度
        的 collection 建出来，后面更难排查。
        """
        if self.dimensions is None or not vectors:
            return
        actual_dim = len(vectors[0])
        if actual_dim != self.dimensions:
            raise RuntimeError(
                "DashScope embedding dimension mismatch: "
                f"configured dimensions={self.dimensions}, "
                f"but API returned actual_dim={actual_dim}. "
                "This usually means the current DashScope SDK/API path does not "
                "support the requested dimensions override."
            )

    def _common_kwargs(self, text_type: str) -> dict:
        # `document` 和 `query` 在某些 embedding 服务中是不同场景，
        # 显式带上 `text_type` 会让意图更清晰。
        kwargs = {"text_type": text_type, "model": self.model}
        if self.dimensions is not None:
            # DashScope SDK 原生接口使用 `dimension`，不是 OpenAI 兼容接口里的
            # `dimensions`。这里走的是 `dashscope.TextEmbedding.call(...)` 路径，
            # 所以必须传单数参数名，否则会被静默忽略并回退到模型默认维度。
            kwargs["dimension"] = self.dimensions
        return kwargs

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量向量化文档 chunk。

        业务上我们希望“一次处理很多文本”，但接口上通常要“分批发送”。
        这就是 batching 的典型场景。
        """
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.max_batch_size):
            batch = texts[start : start + self.max_batch_size]
            embeddings = embed_with_retry(
                self,
                input=batch,
                **self._common_kwargs("document"),
            )
            vectors.extend(item["embedding"] for item in embeddings)
        self._validate_vector_dimensions(vectors)
        return vectors

    def embed_query(self, text: str) -> List[float]:
        # 检索时通常只对一条用户问题做向量化。
        embedding = embed_with_retry(
            self,
            input=text,
            **self._common_kwargs("query"),
        )[0]["embedding"]
        self._validate_vector_dimensions([embedding])
        return embedding
