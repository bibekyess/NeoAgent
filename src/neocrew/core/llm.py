"""
LLM Provider Abstractions

This module defines the abstract base class for LLM providers and related
data structures. The goal is to decouple the agent logic from any specific
LLM implementation (OpenAI, Anthropic, local models, etc.).

Why this abstraction matters:
- Users can swap LLM providers without changing their agent code
- We can support multiple providers simultaneously
- Testing becomes easier with mock implementations
- Each provider handles its own quirks internally
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal, Protocol


@dataclass
class ChatMessage:
    """
    Represents a single message in a conversation.

    This is a universal format that works across all LLM providers.
    Each provider implementation converts this to their native format.

    Attributes:
        role: Who sent the message (system, user, assistant, or tool)
        content: The text content of the message
        name: Optional name identifier (used for tool responses in some APIs)
        tool_calls: Optional list of tool calls made by the assistant
        tool_call_id: Optional ID linking this message to a specific tool call
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format used by most LLM APIs."""
        result: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            result["name"] = self.name
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id
        return result


@dataclass
class ToolCall:
    """
    Represents a request from the LLM to call a tool/function.

    When an LLM decides to use a tool, it returns this structure containing
    the function name and arguments (as a JSON string).

    Attributes:
        id: Unique identifier for this tool call (used to match with results)
        name: Name of the function/tool to call
        arguments: JSON string containing the function arguments
    """

    id: str
    name: str
    arguments: str  # JSON string

    def parse_arguments(self) -> dict[str, Any]:
        """Parse the JSON arguments string into a Python dictionary."""
        import json

        return json.loads(self.arguments)


@dataclass
class ToolDefinition:
    """
    Schema definition for a tool that can be provided to an LLM.

    This follows the OpenAI function calling format but is designed to be
    provider-agnostic. Each provider converts this to their native schema.

    Attributes:
        name: Unique name of the tool/function
        description: Human-readable description of what the tool does
        parameters: JSON Schema object describing the parameters
    """

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema format

    def to_openai_format(self) -> dict[str, Any]:
        """Convert to OpenAI's standard tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class LLMResponse:
    """
    Standardized response from any LLM provider.

    This unifies the different response formats from various LLM APIs
    into a single, consistent structure.

    Attributes:
        content: The text response from the LLM (None if only tool calls)
        tool_calls: List of tool calls requested by the LLM
        raw_response: The original provider-specific response (for debugging)
    """

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_response: Any | None = None


# Type alias for streaming chunks
class StreamChunk(Protocol):
    """Protocol for streaming response chunks."""

    content: str
    is_tool_call: bool = False
    tool_call: ToolCall | None = None


class LLMProvider(ABC):
    """
    Abstract base class for LLM providers.

    This class defines the interface that all LLM providers must implement.
    By coding to this interface, the Agent class can work with any LLM
    without knowing the specific implementation details.

    Example implementations:
    - OpenAIProvider: For OpenAI, OpenRouter, vLLM, etc.
    - AnthropicProvider: For Claude (future)
    - MockProvider: For testing

    Usage:
        provider = OpenAIProvider(client=openai_client, model="gpt-4")
        response = await provider.chat(messages=[...], tools=[...])
    """

    @abstractmethod
    async def chat(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        """
        Send a chat request to the LLM (non-streaming).

        This is the core method for getting a complete response from the LLM.
        It handles converting our universal format to the provider's native format,
        making the API call, and converting the response back.

        Args:
            messages: List of conversation messages
            tools: Optional list of tools the LLM can use

        Returns:
            An LLMResponse containing the complete response from the LLM.

        Raises:
            LLMError: If the API call fails or returns an error
        """
        pass

    @abstractmethod
    async def chat_stream(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition] | None = None,
    ) -> AsyncIterator[str | LLMResponse]:
        """
        Send a chat request to the LLM with streaming.

        This method streams the response token by token as they're generated
        by the LLM. It supports both text streaming and tool calling.

        For text responses, yields string chunks as they arrive.
        For tool calls, accumulates the tool call data and yields a complete
        LLMResponse when the tool call is fully received.

        Args:
            messages: List of conversation messages
            tools: Optional list of tools the LLM can use

        Yields:
            - str: Text chunks for regular responses
            - LLMResponse: Complete response containing tool calls

        Raises:
            LLMError: If the API call fails or returns an error
        """
        pass

    @abstractmethod
    def supports_tools(self) -> bool:
        """
        Check if this provider supports function/tool calling.

        Returns:
            True if the provider supports tools, False otherwise.
            This allows the Agent to gracefully degrade when tools
            aren't supported (e.g., falling back to prompting).
        """
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the name/identifier of the model being used."""
        pass


class LLMError(Exception):
    """Base exception for LLM-related errors."""

    pass


class LLMRateLimitError(LLMError):
    """Raised when the LLM provider rate limits the request."""

    pass


class LLMAuthenticationError(LLMError):
    """Raised when authentication with the LLM provider fails."""

    pass
