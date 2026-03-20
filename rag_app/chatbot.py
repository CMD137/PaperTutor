"""Interactive teaching-oriented QA chain."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableMap
from langchain_community.chat_models import ChatTongyi
from langchain_openai import OpenAIEmbeddings

from .config import RagSettings
from .milvus_store import get_vector_store
from .prompts import EDUCATOR_SYSTEM_PROMPT, GUIDELINE_BLOCK


def _format_docs(docs):
    return "\n\n".join(
        f"[source: {doc.metadata.get('source', 'unknown')} p{doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in docs
    )


@dataclass
class ChatPaperTutor:
    settings: RagSettings
    history: List = field(default_factory=list)

    def __post_init__(self) -> None:
        embeddings = OpenAIEmbeddings(
            model=self.settings.embedding_model,
            api_key=self.settings.openai_api_key,
            base_url=self.settings.base_url,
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
        self.history.append((question, response))
        return response

    def pretty_history(self) -> str:
        lines = []
        for idx, (q, a) in enumerate(self.history, start=1):
            lines.append(f"Q{idx}: {q}")
            lines.append(f"A{idx}: {a}\n")
        return "\n".join(lines)
