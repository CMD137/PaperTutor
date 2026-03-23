"""Interactive teaching-oriented QA chain.

这是 RAG 的“在线问答”阶段：
问题 -> query embedding -> Milvus 检索 -> 拼接上下文 -> LLM 回答

如果说 `ingestion.py` 负责“把知识放进 Milvus”，
那这里负责“把知识从 Milvus 取出来交给 LLM 使用”。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from langchain_community.chat_models import ChatTongyi
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableMap

from .config import RagSettings
from .dashscope_embeddings import ConfigurableDashScopeEmbeddings
from .milvus_store import get_vector_store
from .prompts import ANSWER_TEMPLATE, EDUCATOR_SYSTEM_PROMPT


def _format_docs(docs):
    """Pretty-print retrieved documents so answers can cite sources."""
    formatted_docs = []
    for idx, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "?")
        if isinstance(page, int) and page >= 0:
            # 存储时沿用 loader 的 0-based 页码；展示时转成更自然的 1-based。
            page = page + 1
        formatted_docs.append(
            f"[证据{idx}] [source: {doc.metadata.get('source', 'unknown')} p{page}]\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(formatted_docs)


@dataclass
class ChatPaperTutor:
    """把检索和生成封装成一个可复用对象。

    这里特意没有直接使用 LangChain 的高层 retriever 封装，而是手写了
    `_native_search`。这样学习时你能更清楚看到：
    - query 是怎么被向量化的
    - Milvus `search` 需要哪些参数
    - 返回结果如何重新包装成 LangChain `Document`
    """

    settings: RagSettings
    history: List = field(default_factory=list)

    def _extract_question(self, payload: dict) -> str:
        """从链路输入中取出用户问题。

        这里单独写成方法，而不是 `lambda x: x["question"]`，是为了让数据流更直观：
        `RunnableMap` 会把同一份输入同时交给多个子 runnable，这个方法只负责
        从原始输入里取出 `question` 字段。
        """
        return payload["question"]

    def _build_context(self, payload: dict) -> str:
        """根据用户问题构造可直接送入 prompt 的上下文字符串。

        拆开来看，它做了三步：
        1. 读取用户问题
        2. 去 Milvus 检索相关 chunk
        3. 把 chunk 格式化成 prompt 可消费的证据文本
        """
        question = self._extract_question(payload)
        documents = self._native_search(question)
        return _format_docs(documents)

    def _native_search(self, question: str):
        # 先把问题变成向量，Milvus 搜索时比对的是“query 向量”和“文档向量”。
        query_vector = self.vector_store._embedding_function.embed_query(question)
        # `anns_field` 指向向量字段；`limit` 就是常说的 top-k。
        results = self.vector_store.search(
            data=[query_vector],
            anns_field="vector",
            param={"metric_type": "COSINE", "params": {}},
            limit=self.settings.k,
            output_fields=["text", "source", "page"],
        )

        documents = []
        for result in results[0]:
            entity = result.entity
            # Milvus 返回的是命中行；这里再包装回 LangChain `Document`，
            # 方便继续走 prompt 组装和文档格式化逻辑。
            documents.append(
                Document(
                    page_content=entity.get("text"),
                    metadata={
                        "source": entity.get("source", "unknown"),
                        "page": entity.get("page", "?"),
                    },
                )
            )
        return documents

    def __post_init__(self) -> None:
        # 聊天阶段必须和 ingest 阶段使用同一 embedding 配置，否则 query 和文档
        # 不在同一个向量空间里，检索结果会失真。
        embeddings = ConfigurableDashScopeEmbeddings(
            model=self.settings.embedding_model,
            dashscope_api_key=self.settings.tongyi_api_key,
            dimensions=self.settings.embedding_dimensions,
        )
        self.vector_store = get_vector_store(embeddings, self.settings)
        # `load()` 用于把 collection 准备到可检索状态。
        self.vector_store.load()
        # LLM 在这里负责“阅读检索上下文并组织答案”，而不是负责检索本身。
        self.llm = ChatTongyi(
            model=self.settings.tongyi_model,
            api_key=self.settings.tongyi_api_key,
            temperature=self.settings.tongyi_temperature,
            base_url=self.settings.base_url,
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", EDUCATOR_SYSTEM_PROMPT),
                ("human", ANSWER_TEMPLATE),
            ]
        )
        self.chain = (
            RunnableMap(
                {
                    # `RunnableMap` 会把同一份输入拆成多个字段，组装成：
                    # {"question": ..., "context": ...}
                    # 然后交给后面的 prompt 模板。
                    "question": RunnableLambda(self._extract_question),
                    "context": RunnableLambda(self._build_context),
                }
            )
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def ask(self, question: str) -> str:
        # `invoke` 会真正执行整条 LangChain runnable 链。
        response = self.chain.invoke({"question": question})
        self.history.append((question, response))
        return response

    def pretty_history(self) -> str:
        # 主要用于调试或教学展示，观察多轮问答内容。
        lines = []
        for idx, (question, answer) in enumerate(self.history, start=1):
            lines.append(f"Q{idx}: {question}")
            lines.append(f"A{idx}: {answer}\n")
        return "\n".join(lines)
