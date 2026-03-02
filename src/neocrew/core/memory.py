"""
Memory Abstractions

This module defines how conversation history is stored and retrieved.
Different use cases need different storage strategies:
- InMemoryStorage: Fast, ephemeral (good for simple scripts)
- FileMemory: Persistent across restarts (good for long-running agents)
- RedisMemory: Distributed, scalable (good for production)

The Memory interface abstracts these differences so the Agent doesn't care
where messages are stored.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from neocrew.core.llm import ChatMessage


@dataclass
class MemoryEntry:
    """
    A single entry in the conversation memory.

    This extends ChatMessage with metadata like timestamps,
    which is useful for debugging and analytics.

    Attributes:
        message: The actual chat message
        timestamp: When the message was added (Unix timestamp)
        metadata: Optional additional data (token count, latency, etc.)
    """

    message: ChatMessage
    timestamp: float = field(default_factory=lambda: __import__("time").time())
    metadata: dict[str, Any] = field(default_factory=dict)


class Memory(ABC):
    """
    Abstract base class for conversation memory storage.

    The Memory class is responsible for storing and retrieving conversation
    history. It provides a simple interface that works regardless of the
    underlying storage mechanism.

    Why abstract this?
    - Users can choose their storage strategy (memory, file, database)
    - Easy to add new storage backends without changing agent code
    - Testing is easier with in-memory implementations

    Usage:
        memory = InMemoryStorage()
        memory.add_message(role="user", content="Hello!")
        messages = memory.get_messages()
    """

    @abstractmethod
    def add_message(
        self,
        role: str,
        content: str,
        name: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Add a message to the conversation history.

        Args:
            role: Who sent the message (system, user, assistant, tool)
            content: The message content
            name: Optional name identifier
            tool_calls: Optional tool calls from assistant
            tool_call_id: Optional ID for tool responses
            metadata: Optional additional data to store
        """
        pass

    @abstractmethod
    def get_messages(self, limit: int | None = None) -> list[ChatMessage]:
        """
        Retrieve messages from memory.

        Args:
            limit: Maximum number of messages to return (None = all)

        Returns:
            List of messages in chronological order
        """
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all messages from memory."""
        pass

    @abstractmethod
    def get_last_message(self) -> ChatMessage | None:
        """Get the most recent message, or None if memory is empty."""
        pass


class InMemoryStorage(Memory):
    """
    Simple in-memory storage for conversation history.

    This is the default memory implementation. It stores all messages
    in a Python list, which means:
    - Very fast access
    - Lost when the program exits
    - Good for simple scripts and testing

    For production use, consider FileMemory or database-backed storage.
    """

    def __init__(self) -> None:
        """Initialize empty in-memory storage."""
        # Store entries internally, but expose messages externally
        self._entries: list[MemoryEntry] = []

    def add_message(
        self,
        role: str,
        content: str,
        name: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a message to the in-memory store."""
        message = ChatMessage(
            role=role,  # type: ignore
            content=content,
            name=name,
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
        )
        entry = MemoryEntry(
            message=message,
            metadata=metadata or {},
        )
        self._entries.append(entry)

    def get_messages(self, limit: int | None = None) -> list[ChatMessage]:
        """
        Retrieve messages from memory.

        Args:
            limit: Maximum number of most recent messages to return

        Returns:
            List of ChatMessage objects
        """
        messages = [entry.message for entry in self._entries]
        if limit is not None:
            return messages[-limit:]
        return messages

    def clear(self) -> None:
        """Clear all messages."""
        self._entries.clear()

    def get_last_message(self) -> ChatMessage | None:
        """Get the most recent message."""
        if not self._entries:
            return None
        return self._entries[-1].message

    def __len__(self) -> int:
        """Return the number of messages in memory."""
        return len(self._entries)
