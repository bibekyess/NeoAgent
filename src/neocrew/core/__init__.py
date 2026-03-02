"""
Core abstractions for the neocrew library.

This module contains the base classes and interfaces that define how
neocrew components interact. These are abstract base classes (ABCs) that
provide a common interface for different implementations.

Design principle: Core abstractions should be minimal and focused.
Each class should have a single, clear responsibility.
"""

from neocrew.core.llm import LLMProvider, ChatMessage, ToolCall, ToolDefinition
from neocrew.core.tool import Tool, ToolRegistry
from neocrew.core.memory import Memory, InMemoryStorage

__all__ = [
    # LLM abstractions
    "LLMProvider",
    "ChatMessage",
    "ToolCall",
    "ToolDefinition",
    # Tool abstractions
    "Tool",
    "ToolRegistry",
    # Memory abstractions
    "Memory",
    "InMemoryStorage",
]
