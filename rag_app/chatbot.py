"""Interactive teaching-oriented QA chain.

这个分支使用 `VectorStore.as_retriever()` 来构造检索器。
好处是代码更短，也更贴近 LangChain 教程里的标准写法。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from langchain_community.chat_models import ChatTongyi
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
            page = page + 1
        formatted_docs.append(
            f"[证据{idx}] [source: {doc.metadata.get('source', 'unknown')} p{page}]\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(formatted_docs)


@dataclass
class ChatPaperTutor:
    """Use a LangChain retriever to fetch evidence chunks."""

    settings: RagSettings
    history: List = field(default_factory=list)

    def _extract_question(self, payload: dict) -> str:
        return payload["question"]

    def _build_context(self, payload: dict) -> str:
        question = self._extract_question(payload)
        documents = self.retriever.invoke(question)
        return _format_docs(documents)

    def __post_init__(self) -> None:
        embeddings = ConfigurableDashScopeEmbeddings(
            model=self.settings.embedding_model,
            dashscope_api_key=self.settings.tongyi_api_key,
            dimensions=self.settings.embedding_dimensions,
        )
        self.vector_store = get_vector_store(embeddings, self.settings)
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": self.settings.k}
        )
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
                    "question": RunnableLambda(self._extract_question),
                    "context": RunnableLambda(self._build_context),
                }
            )
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def ask_with_timing(self, question: str) -> Tuple[str, Dict[str, float]]:
        """Return answer together with stage timings.

        这里单独手写了一遍 `ask` 流程，而不是直接依赖整条 runnable 链，
        是为了把耗时拆到更细的阶段：
        - retrieval：Retriever 检索
        - context_format：把检索结果格式化成 prompt 上下文
        - llm_generation：Prompt -> LLM -> 文本输出
        - total：总耗时
        """
        total_start = time.perf_counter()

        retrieval_start = time.perf_counter()
        documents = self.retriever.invoke(question)
        retrieval_elapsed = time.perf_counter() - retrieval_start

        format_start = time.perf_counter()
        context = _format_docs(documents)
        format_elapsed = time.perf_counter() - format_start

        generation_start = time.perf_counter()
        messages = self.prompt.invoke({"question": question, "context": context})
        llm_result = self.llm.invoke(messages)
        response = StrOutputParser().invoke(llm_result)
        generation_elapsed = time.perf_counter() - generation_start

        total_elapsed = time.perf_counter() - total_start
        timings = {
            "retrieval": retrieval_elapsed,
            "context_format": format_elapsed,
            "llm_generation": generation_elapsed,
            "total": total_elapsed,
        }

        self.history.append((question, response))
        return response, timings

    def ask(self, question: str) -> str:
        response, _ = self.ask_with_timing(question)
        return response

    def pretty_history(self) -> str:
        lines = []
        for idx, (question, answer) in enumerate(self.history, start=1):
            lines.append(f"Q{idx}: {question}")
            lines.append(f"A{idx}: {answer}\n")
        return "\n".join(lines)
