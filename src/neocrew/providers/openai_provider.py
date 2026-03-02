"""
OpenAI Provider Implementation

This module implements the LLMProvider interface for OpenAI's API and
compatible services like OpenRouter, vLLM, and other OpenAI-compatible endpoints.

The OpenAIProvider:
- Wraps the official openai client library
- Converts neocrew's universal types to OpenAI's format
- Handles tool calling with the OpenAI function calling API
- Supports both streaming and non-streaming responses

Why use this provider?
- Works with OpenAI's GPT models (GPT-4, GPT-3.5, etc.)
- Works with OpenRouter (access to many models via one API)
- Works with self-hosted vLLM instances
- Works with any OpenAI-compatible API
"""

from typing import Any, AsyncIterator

from openai import OpenAI, AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from neocrew.core.llm import (
    LLMProvider,
    ChatMessage,
    ToolDefinition,
    LLMResponse,
    ToolCall,
    LLMError,
    LLMRateLimitError,
    LLMAuthenticationError,
)


class OpenAIProvider(LLMProvider):
    """
    LLM provider for OpenAI and OpenAI-compatible APIs.

    This provider works with:
    - OpenAI's official API (GPT-4, GPT-3.5, etc.)
    - OpenRouter (aggregates many models)
    - vLLM (self-hosted OpenAI-compatible server)
    - Any other OpenAI-compatible endpoint

    Usage with OpenAI:
        client = OpenAI(api_key="your-key")
        provider = OpenAIProvider(client=client, model="gpt-4")

    Usage with OpenRouter:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key="your-openrouter-key"
        )
        provider = OpenAIProvider(client=client, model="anthropic/claude-3-opus")

    Usage with vLLM:
        client = OpenAI(
            base_url="http://localhost:8000/v1",
            api_key="not-needed"
        )
        provider = OpenAIProvider(client=client, model="your-model")

    Attributes:
        client: The OpenAI client instance
        model: The model identifier to use
        async_client: Optional async client for async operations
    """

    def __init__(
        self,
        client: OpenAI | None = None,
        async_client: AsyncOpenAI | None = None,
        model: str = "gpt-4",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        """
        Initialize the OpenAI provider.

        Args:
            client: Existing OpenAI client (sync). If not provided, one will be created.
            async_client: Existing OpenAI async client. If not provided, one will be created.
            model: The model identifier (e.g., "gpt-4", "gpt-3.5-turbo")
            api_key: API key (only used if client is not provided)
            base_url: Custom base URL for OpenAI-compatible APIs
        """
        self._model = model

        # Create sync client if not provided
        if client is not None:
            self._client = client
        else:
            kwargs: dict[str, Any] = {}
            if api_key:
                kwargs["api_key"] = api_key
            if base_url:
                kwargs["base_url"] = base_url
            self._client = OpenAI(**kwargs)

        # Create async client if not provided
        # If a sync client was passed, extract its config for the async client
        if async_client is not None:
            self._async_client = async_client
        elif client is not None:
            # Extract config from the provided sync client
            self._async_client = AsyncOpenAI(
                api_key=client.api_key,
                base_url=client.base_url,
                timeout=client.timeout,
                max_retries=client.max_retries,
            )
        else:
            kwargs: dict[str, Any] = {}
            if api_key:
                kwargs["api_key"] = api_key
            if base_url:
                kwargs["base_url"] = base_url
            self._async_client = AsyncOpenAI(**kwargs)

    @property
    def model_name(self) -> str:
        """Return the model identifier being used."""
        return self._model

    def supports_tools(self) -> bool:
        """
        Check if the current model supports tool calling.

        Most modern OpenAI models support tools, but some older ones
        or certain third-party models might not.

        For now, we assume tools are supported and let the API error
        if they're not. In the future, this could check a model list.
        """
        return True

    async def chat(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        """
        Send a chat request to the OpenAI API (non-streaming).

        This method:
        1. Converts neocrew messages to OpenAI format
        2. Converts tool definitions to OpenAI format
        3. Makes the API call
        4. Converts the response back to neocrew format

        Args:
            messages: List of conversation messages
            tools: Optional list of tools the model can use

        Returns:
            LLMResponse containing the model's response

        Raises:
            LLMError: If the API call fails
            LLMRateLimitError: If rate limited
            LLMAuthenticationError: If authentication fails
        """
        # Convert messages to OpenAI format
        openai_messages = [_convert_message_to_openai(m) for m in messages]

        # Convert tools to OpenAI format
        openai_tools = None
        if tools:
            openai_tools = [tool.to_openai_format() for tool in tools]

        try:
            # Make the API call
            response = await self._async_client.chat.completions.create(
                model=self._model,
                messages=openai_messages,
                tools=openai_tools,
                tool_choice="auto" if openai_tools else None,
            )

            # Convert response back to neocrew format
            return _convert_openai_response_to_neocrew(response)

        except Exception as e:
            # Convert OpenAI errors to our error types
            error_message = str(e).lower()
            if "rate limit" in error_message:
                raise LLMRateLimitError(f"Rate limited by OpenAI: {e}") from e
            elif "authentication" in error_message or "api key" in error_message:
                raise LLMAuthenticationError(f"Authentication failed: {e}") from e
            else:
                raise LLMError(f"OpenAI API error: {e}") from e

    async def chat_stream(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition] | None = None,
    ) -> AsyncIterator[str]:
        """
        Send a chat request to the OpenAI API with streaming.

        This method streams the response token by token as they're generated
        by the LLM. This is useful for real-time UIs where you want to show
        the response as it's being generated.

        Args:
            messages: List of conversation messages
            tools: Optional list of tools the model can use

        Yields:
            Text chunks (tokens) as they arrive from the LLM.

        Raises:
            LLMError: If the API call fails
            LLMRateLimitError: If rate limited
            LLMAuthenticationError: If authentication fails

        Note:
            Tool calls are not supported in streaming mode. If you need
            tool calling, use the non-streaming chat() method instead.
        """
        # Tool calls not supported in streaming mode
        if tools:
            raise NotImplementedError(
                "Tool calling is not supported in streaming mode. "
                "Use chat() instead if you need tool calling."
            )

        # Convert messages to OpenAI format
        openai_messages = [_convert_message_to_openai(m) for m in messages]

        try:
            # Make the streaming API call
            stream = await self._async_client.chat.completions.create(
                model=self._model,
                messages=openai_messages,
                stream=True,
            )

            # Yield each chunk as it arrives
            async for chunk in stream:
                # Extract the content from the chunk
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content

        except Exception as e:
            # Convert OpenAI errors to our error types
            error_message = str(e).lower()
            if "rate limit" in error_message:
                raise LLMRateLimitError(f"Rate limited by OpenAI: {e}") from e
            elif "authentication" in error_message or "api key" in error_message:
                raise LLMAuthenticationError(f"Authentication failed: {e}") from e
            else:
                raise LLMError(f"OpenAI API error: {e}") from e

    def chat_sync(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        """
        Synchronous version of chat() for convenience.

        This is useful when you're not in an async context and don't want
        to deal with asyncio.run() yourself.
        """
        # Convert messages to OpenAI format
        openai_messages = [_convert_message_to_openai(m) for m in messages]

        # Convert tools to OpenAI format
        openai_tools = None
        if tools:
            openai_tools = [tool.to_openai_format() for tool in tools]

        try:
            # Make the API call (sync version)
            response = self._client.chat.completions.create(
                model=self._model,
                messages=openai_messages,
                tools=openai_tools,
                tool_choice="auto" if openai_tools else None,
            )

            # Convert response back to neocrew format
            return _convert_openai_response_to_neocrew(response)

        except Exception as e:
            # Convert OpenAI errors to our error types
            error_message = str(e).lower()
            if "rate limit" in error_message:
                raise LLMRateLimitError(f"Rate limited by OpenAI: {e}") from e
            elif "authentication" in error_message or "api key" in error_message:
                raise LLMAuthenticationError(f"Authentication failed: {e}") from e
            else:
                raise LLMError(f"OpenAI API error: {e}") from e


def _convert_message_to_openai(message: ChatMessage) -> dict[str, Any]:
    """
    Convert a neocrew ChatMessage to OpenAI's message format.

    OpenAI's format varies slightly depending on the role:
    - System: {role: "system", content: "..."}
    - User: {role: "user", content: "..."}
    - Assistant: {role: "assistant", content: "...", tool_calls: [...]}
    - Tool: {role: "tool", content: "...", tool_call_id: "..."}
    """
    result: dict[str, Any] = {
        "role": message.role,
        "content": message.content,
    }

    if message.name:
        result["name"] = message.name

    if message.tool_calls:
        result["tool_calls"] = message.tool_calls

    if message.tool_call_id:
        result["tool_call_id"] = message.tool_call_id

    return result


def _convert_openai_response_to_neocrew(response: ChatCompletion) -> LLMResponse:
    """
    Convert an OpenAI ChatCompletion to neocrew's LLMResponse format.

    This extracts:
    - The text content (if any)
    - Any tool calls requested by the model
    - Preserves the raw response for debugging
    """
    message = response.choices[0].message

    # Extract tool calls if present
    tool_calls: list[ToolCall] = []
    if message.tool_calls:
        for tc in message.tool_calls:
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=tc.function.arguments,
                )
            )

    return LLMResponse(
        content=message.content,
        tool_calls=tool_calls,
        raw_response=response,
    )
