"""
Neocrew - A minimal but extensible agentic framework for Python.

Neocrew provides clean abstractions for building LLM-powered agents:
- LLM providers: Swap between OpenAI, Anthropic, local models, etc.
- Tools: Register Python functions as tools with auto-generated schemas
- Memory: Store conversation history with pluggable backends
- Async-first: Modern Python async/await support throughout

Quick start:
    from neocrew import Agent, OpenAIProvider, tool

    @tool
    def get_weather(city: str) -> str:
        return f"Weather in {city}: Sunny"

    agent = Agent(
        provider=OpenAIProvider(model="gpt-4"),
        tools=[get_weather]
    )

    response = await agent.run("What's the weather in Seoul?")
"""

# Core abstractions
from neocrew.core.llm import (
    LLMProvider,
    ChatMessage,
    ToolCall,
    ToolDefinition,
    LLMResponse,
    LLMError,
    LLMRateLimitError,
    LLMAuthenticationError,
)
from neocrew.core.tool import Tool, ToolRegistry, tool, is_tool_function
from neocrew.core.memory import Memory, InMemoryStorage

# Provider implementations
from neocrew.providers.openai_provider import OpenAIProvider

# Agent
from neocrew.core.agent import Agent

__version__ = "0.1.0"

# This is done to strictly control the public API surface
# These are auto-suggested in IDEs
__all__ = [
    # Core types
    "LLMProvider",
    "ChatMessage",
    "ToolCall",
    "ToolDefinition",
    "LLMResponse",
    "LLMError",
    "LLMRateLimitError",
    "LLMAuthenticationError",
    # Tool system
    "Tool",
    "ToolRegistry",
    "tool",
    "is_tool_function",
    # Memory
    "Memory",
    "InMemoryStorage",
    # Providers
    "OpenAIProvider",
    # Agent
    "Agent",
]
