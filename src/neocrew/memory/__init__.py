"""
Memory implementations for neocrew.

This package provides different storage backends for conversation history.
Choose the implementation that fits your use case:

- InMemoryStorage: Fast, ephemeral storage (default, good for simple scripts)
- FileMemory: Persistent storage to disk (good for long-running agents)
"""

from neocrew.core.memory import InMemoryStorage

__all__ = ["InMemoryStorage"]
