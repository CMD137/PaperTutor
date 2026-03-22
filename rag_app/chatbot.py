"""Interactive teaching-oriented QA chain."""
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
            page = page + 1
        formatted_docs.append(
            f"[证据{idx}] [source: {doc.metadata.get('source', 'unknown')} p{page}]\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(formatted_docs)


@dataclass
class ChatPaperTutor:
    settings: RagSettings
    history: List = field(default_factory=list)

    def _native_search(self, question: str):
        query_vector = self.vector_store._embedding_function.embed_query(question)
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
        embeddings = ConfigurableDashScopeEmbeddings(
            model=self.settings.embedding_model,
            dashscope_api_key=self.settings.tongyi_api_key,
            dimensions=self.settings.embedding_dimensions,
        )
        self.vector_store = get_vector_store(embeddings, self.settings)
        self.vector_store.load()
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
                    "question": lambda x: x["question"],
                    "context": RunnableLambda(
                        lambda x: _format_docs(self._native_search(x["question"]))
                    ),
                }
            )
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def ask(self, question: str) -> str:
        response = self.chain.invoke({"question": question})
        self.history.append((question, response))
        return response

    def pretty_history(self) -> str:
        lines = []
        for idx, (question, answer) in enumerate(self.history, start=1):
            lines.append(f"Q{idx}: {question}")
            lines.append(f"A{idx}: {answer}\n")
        return "\n".join(lines)
