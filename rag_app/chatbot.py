"""Interactive teaching-oriented QA chain."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableMap
from langchain_community.chat_models import ChatTongyi

from .config import RagSettings
from langchain_community.embeddings import DashScopeEmbeddings
from .milvus_store import get_vector_store
from .prompts import EDUCATOR_SYSTEM_PROMPT, GUIDELINE_BLOCK


def _format_docs(docs):
    """Pretty-print retrieved documents so回答能引用来源."""
    return "\n\n".join(
        f"[source: {doc.metadata.get('source', 'unknown')} p{doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in docs
    )


@dataclass
class ChatPaperTutor:
    settings: RagSettings
    history: List = field(default_factory=list)

    def __post_init__(self) -> None:
        """Wire up Embeddings -> Vector store -> Retriever -> LLM -> Prompt chain."""
        embeddings = DashScopeEmbeddings(
            model=self.settings.embedding_model,
            dashscope_api_key=self.settings.tongyi_api_key,
            dimensions=self.settings.embedding_dimensions,
        )
        self.vector_store = get_vector_store(embeddings, self.settings)
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": self.settings.k})
        self.llm = ChatTongyi(
            model=self.settings.tongyi_model,
            api_key=self.settings.tongyi_api_key,
            temperature=self.settings.tongyi_temperature,
            base_url=self.settings.base_url,
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", EDUCATOR_SYSTEM_PROMPT + "\n" + GUIDELINE_BLOCK),
                ("human", "{question}\n\nContext:\n{context}"),
            ]
        )
        # RunnableMap 让“检索上下文 + 人类问题”并行准备，再喂给同一个 prompt。
        self.chain = (
            RunnableMap(
                {
                    "question": lambda x: x["question"],
                    "context": RunnableLambda(
                        lambda x: _format_docs(
                            self.retriever.get_relevant_documents(x["question"])
                        )
                    ),
                }
            )
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def ask(self, question: str) -> str:
        response = self.chain.invoke({"question": question})
        # history 保存问答记录，便于后续展示或扩展为 message history。
        self.history.append((question, response))
        return response

    def pretty_history(self) -> str:
        lines = []
        for idx, (q, a) in enumerate(self.history, start=1):
            lines.append(f"Q{idx}: {q}")
            lines.append(f"A{idx}: {a}\n")
        return "\n".join(lines)
