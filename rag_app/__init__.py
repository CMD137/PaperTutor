"""Convenience exports."""
from .config import RagSettings
from .chatbot import ChatPaperTutor

# 让外部模块可以 from rag_app import ChatPaperTutor，避免深入子模块路径。
__all__ = ["RagSettings", "ChatPaperTutor"]
