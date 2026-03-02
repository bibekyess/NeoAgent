"""
LLM Provider implementations for neocrew.

This package contains concrete implementations of the LLMProvider interface
for different LLM services. Each provider handles the specifics of its API
while exposing a common interface to the Agent.

Available providers:
- OpenAIProvider: For OpenAI API and compatible services (OpenRouter, vLLM, etc.)
"""

from neocrew.providers.openai_provider import OpenAIProvider

__all__ = ["OpenAIProvider"]
