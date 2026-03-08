"""
Agent Implementation

This module contains the main Agent class that orchestrates LLM interactions,
tool execution, and memory management. It's the high-level interface that
users interact with.

The Agent class:
1. Manages conversation memory
2. Handles LLM provider interactions
3. Executes tools when requested by the LLM
4. Maintains the conversation loop until completion

Design philosophy:
- Async-first: All operations are async by default
- Composable: Mix and match providers, memory, and tools
- Observable: Event hooks for debugging and monitoring
- Simple: Easy to understand and extend
"""

import asyncio
from typing import Any, AsyncIterator, Callable

from neocrew.core.llm import (
    LLMProvider,
    ChatMessage,
    ToolCall,
    LLMResponse,
    LLMError,
)
from neocrew.core.tool import Tool, ToolRegistry, is_tool_function
from neocrew.core.memory import Memory, InMemoryStorage


class Agent:
    """
    An LLM-powered agent that can use tools and maintain conversation history.

    The Agent is the main interface for interacting with LLMs in neocrew.
    It handles the entire conversation flow:
    1. Receives user input
    2. Sends to LLM with conversation history
    3. Handles tool calls if the LLM requests them
    4. Returns the final response

    Why use Agent instead of calling the LLM directly?
    - Automatic tool execution loop
    - Conversation memory management
    - Clean separation of concerns
    - Easy to extend with new capabilities

    Example usage:
        from neocrew import Agent, OpenAIProvider, tool

        @tool
        def get_weather(city: str) -> str:
            return f"Sunny in {city}"

        agent = Agent(
            provider=OpenAIProvider(model="gpt-4"),
            tools=[get_weather],
            system="You are a helpful assistant."
        )

        response = await agent.run("What's the weather in Seoul?")
        print(response)

    Attributes:
        provider: The LLM provider to use (OpenAI, Anthropic, etc.)
        memory: Storage for conversation history
        tool_registry: Registry of available tools
        system_message: Optional system prompt
    """

    def __init__(
        self,
        provider: LLMProvider,
        memory: Memory | None = None,
        tools: list[Callable[..., Any]] | None = None,
        system: str | None = None,
    ) -> None:
        """
        Initialize the Agent.

        Args:
            provider: The LLM provider (required)
            memory: Storage for conversation history (defaults to InMemoryStorage)
            tools: List of functions to register as tools
            system: Optional system message to set the agent's behavior
        """
        self.provider = provider
        self.memory = memory or InMemoryStorage()
        self.tool_registry = ToolRegistry()
        self.system_message = system

        # Register system message if provided
        if system:
            self.memory.add_message(role="system", content=system)

        # Register tools
        if tools:
            for tool_func in tools:
                if is_tool_function(tool_func):
                    self.tool_registry.register(tool_func)
                else:
                    # Auto-wrap functions that aren't decorated with @tool
                    # Show warning to encourage best practices
                    import warnings

                    warnings.warn(
                        f"Function '{tool_func.__name__}' is not decorated with @tool. "
                        f"Consider adding '@tool' decorator for clarity. "
                        f"Example:\n"
                        f"    @tool\n"
                        f"    def {tool_func.__name__}(...):\n"
                        f"        ...",
                        UserWarning,
                        stacklevel=2,
                    )
                    self.tool_registry.register(tool_func)

    async def run(self, message: str) -> str:
        """
        Run the agent with a user message.

        This is the main entry point for interacting with the agent.
        It handles the full conversation loop:
        1. Adds user message to memory
        2. Calls LLM with conversation history
        3. If LLM requests tool calls, executes them and loops
        4. Returns the final text response

        Args:
            message: The user's input message

        Returns:
            The agent's response as a string

        Example:
            response = await agent.run("What's the weather in Seoul?")
            print(response)  # "The weather in Seoul is 2°C."
        """
        # Add user message to memory
        self.memory.add_message(role="user", content=message)

        # Execute the conversation loop
        return await self._execute_loop()

    async def run_stream(self, message: str) -> AsyncIterator[str]:
        """
        Run the agent with streaming response.

        This method streams the response token by token as they're generated
        by the LLM. It also supports tool calling - if the LLM decides to
        call tools, they will be executed and the final response will be streamed.

        The streaming flow:
        1. Stream text tokens as they arrive
        2. If tool calls are detected, accumulate them
        3. Execute the tools
        4. Stream the final response after tool execution

        Args:
            message: The user's input message

        Yields:
            Text chunks (tokens) as they arrive from the LLM.

        Example:
            async for chunk in agent.run_stream("What's the weather in Seoul?"):
                print(chunk, end="", flush=True)
        """
        # Add user message to memory
        self.memory.add_message(role="user", content=message)

        # Execute the streaming conversation loop
        async for chunk in self._execute_stream_loop():
            yield chunk

    async def _execute_stream_loop(self) -> AsyncIterator[str]:
        """
        Core streaming execution loop with tool support.

        This method handles the complexity of streaming with potential tool calls:
        - Streams text responses token by token
        - Detects and handles tool calls
        - Executes tools and continues streaming the final response
        """
        while True:
            # Get conversation history
            messages = self.memory.get_messages()

            # Get available tools
            tools = self.tool_registry.get_tool_definitions()
            if not self.provider.supports_tools():
                tools = []

            # Stream the response
            full_content = ""
            tool_calls: list[ToolCall] = []

            try:
                async for event in self.provider.chat_stream(
                    messages=messages,
                    tools=tools if tools else None,
                ):
                    if isinstance(event, str):
                        # Text chunk - yield it immediately
                        full_content += event
                        yield event
                    elif isinstance(event, LLMResponse):
                        # Complete response with potential tool calls
                        if event.content:
                            full_content = event.content
                        tool_calls = event.tool_calls

            except LLMError as e:
                # Handle LLM errors gracefully
                error_msg = f"I encountered an error: {e}"
                self.memory.add_message(role="assistant", content=error_msg)
                yield error_msg
                return

            # Handle tool calls if any
            if tool_calls:
                # Add the assistant's message with tool calls to memory
                tool_calls_data = []
                for tc in tool_calls:
                    tool_calls_data.append(
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            },
                        }
                    )

                self.memory.add_message(
                    role="assistant",
                    content=full_content or "",
                    tool_calls=tool_calls_data,
                )

                # Execute each tool call
                for tool_call in tool_calls:
                    await self._execute_tool_call(tool_call)

                # Continue the loop to get the final response after tool execution
                # The next iteration will send the tool results to the LLM
                continue

            # No tool calls - we're done
            if full_content:
                self.memory.add_message(role="assistant", content=full_content)
            return

    async def _execute_loop(self) -> str:
        """
        The core conversation execution loop.

        This method:
        1. Sends the conversation to the LLM
        2. Checks if the LLM wants to call tools
        3. If so, executes the tools and sends results back
        4. Repeats until the LLM returns a text response

        This loop is what enables multi-step reasoning with tools.
        For example, an agent might:
        1. Call "search" tool to find information
        2. Call "calculate" tool to process the results
        3. Finally return a synthesized answer

        Returns:
            The final text response from the LLM
        """
        while True:
            # Get conversation history
            messages = self.memory.get_messages()

            # Get available tools
            tools = self.tool_registry.get_tool_definitions()
            if not self.provider.supports_tools():
                tools = []

            # Call the LLM
            try:
                response = await self.provider.chat(
                    messages=messages,
                    tools=tools if tools else None,
                )
            except LLMError as e:
                # Handle LLM errors gracefully
                error_msg = f"I encountered an error: {e}"
                self.memory.add_message(role="assistant", content=error_msg)
                return error_msg

            # Handle the response
            if isinstance(response, LLMResponse):
                # Check if the LLM wants to call tools
                if response.tool_calls:
                    # Add the assistant's tool call request to memory
                    # We need to include the tool_calls in the message
                    tool_calls_data = []
                    for tc in response.tool_calls:
                        tool_calls_data.append(
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                },
                            }
                        )

                    self.memory.add_message(
                        role="assistant",
                        content=response.content or "",
                        tool_calls=tool_calls_data,
                    )

                    # Execute each tool call
                    for tool_call in response.tool_calls:
                        await self._execute_tool_call(tool_call)

                    # Continue the loop to send tool results to LLM
                    continue

                # No tool calls - return the content
                if response.content:
                    self.memory.add_message(
                        role="assistant",
                        content=response.content,
                    )
                    return response.content
                else:
                    # Empty response
                    return ""
            else:
                # Streaming response (not yet implemented)
                raise NotImplementedError("Streaming responses not yet supported")

    async def _execute_tool_call(self, tool_call: ToolCall) -> None:
        """
        Execute a single tool call and add the result to memory.

        Args:
            tool_call: The tool call requested by the LLM
        """
        # Look up the tool
        tool = self.tool_registry.get(tool_call.name)

        if tool is None:
            # Tool not found - report error
            error_msg = f"Error: Tool '{tool_call.name}' not found."
            self.memory.add_message(
                role="tool",
                content=error_msg,
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )
            return

        # Parse arguments and execute
        try:
            args = tool_call.parse_arguments()
            result = await tool.execute(**args)
        except Exception as e:
            # Tool execution failed
            # Passing the error mesage for the next loop of LLM call, this helps to auto fix the errors
            result = f"Error executing tool '{tool_call.name}': {e}"

        # Add result to memory
        self.memory.add_message(
            role="tool",
            content=result,
            tool_call_id=tool_call.id,
            name=tool_call.name,
        )

    def run_sync(self, message: str) -> str:
        """
        Synchronous version of run() for convenience.

        This is useful when you're not in an async context and don't want
        to deal with asyncio.run() yourself.

        Example:
            response = agent.run_sync("Hello!")
            print(response)
        """
        return asyncio.run(self.run(message))

    def add_tool(self, func: Callable[..., Any]) -> None:
        """
        Add a new tool to the agent at runtime.

        Args:
            func: The function to register as a tool
        """
        self.tool_registry.register(func)

    def get_conversation_history(self) -> list[ChatMessage]:
        """
        Get the full conversation history.

        Returns:
            List of all messages in the conversation
        """
        return self.memory.get_messages()

    def clear_memory(self) -> None:
        """Clear the conversation history."""
        self.memory.clear()
        # Re-add system message if it exists
        if self.system_message:
            self.memory.add_message(role="system", content=self.system_message)
