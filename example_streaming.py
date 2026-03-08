"""
Example: Streaming responses with neocrew (with tool calling!)

This example demonstrates how to use streaming responses for real-time
output. Streaming is great for interactive UIs where you want to show
the response as it's being generated.

Now with tool calling support! When the LLM decides to call tools,
the tools are executed and the final response is streamed.
"""

import asyncio
import os
import sys
from dotenv import load_dotenv

from openai import OpenAI

from neocrew import Agent, OpenAIProvider, tool


# Define tools
@tool
def get_temperature(city: str) -> str:
    """Get the current temperature in a given city."""
    temperatures = {
        "seoul": "2°C",
        "kathmandu": "20°C",
        "tokyo": "15°C",
        "new york": "10°C",
        "london": "8°C",
    }
    return temperatures.get(city.lower(), "Unknown")


@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression."""
    try:
        allowed_names = {"__builtins__": {}}
        allowed_names.update(
            {
                "abs": abs,
                "round": round,
                "max": max,
                "min": min,
                "sum": sum,
                "pow": pow,
            }
        )
        result = eval(expression, allowed_names, {"__builtins__": {}})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


async def main():
    """Run the streaming example."""
    print("=" * 60)
    print("Neocrew Streaming with Tool Calling")
    print("=" * 60)
    print()
    print("This example shows streaming with tool calling support.")
    print("When tools are called, you'll see the final response stream.")
    print()

    # Load environment variables
    load_dotenv()

    # Configure the LLM provider
    api_key = os.getenv("OPEN_ROUTER_API_KEY", "")
    base_url = os.getenv("ONPREMISE_VLLM_URL", "https://openrouter.ai/api/v1")
    model = os.getenv("ONPREMISE_VLLM_MODEL", "gpt-3.5-turbo")

    if not api_key or api_key == "your-api-key-here":
        print("⚠️  No API key found. Set OPEN_ROUTER_API_KEY in your .env file.")
        print("This example will demonstrate the streaming structure.")
        print()

        # Create a mock provider for demonstration
        from neocrew.core.llm import LLMProvider, LLMResponse, ToolCall

        class MockProvider(LLMProvider):
            """Mock provider that simulates streaming with tool calling."""

            def __init__(self, model: str):
                self._model = model
                self._call_count = 0

            @property
            def model_name(self) -> str:
                return self._model

            def supports_tools(self) -> bool:
                return True

            async def chat(self, messages, tools=None):
                return LLMResponse(
                    content="This is a mock response.",
                    tool_calls=[],
                )

            async def chat_stream(self, messages, tools=None):
                """Simulate streaming with tool calling."""
                self._call_count += 1

                # First call - simulate tool call
                if self._call_count == 1 and tools:
                    yield LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCall(
                                id="call_123",
                                name="get_temperature",
                                arguments='{"city": "Seoul"}',
                            )
                        ],
                    )
                else:
                    # Second call - simulate final response
                    words = [
                        "The",
                        " temperature",
                        " in",
                        " Seoul",
                        " is",
                        " 2°C",
                        ".",
                    ]
                    for word in words:
                        await asyncio.sleep(0.05)
                        yield word

        provider = MockProvider(model=model)
    else:
        # Create the OpenAI client
        client = OpenAI(
            base_url=base_url,
            api_key=api_key,
        )

        # Create the provider
        provider = OpenAIProvider(
            client=client,
            model=model,
        )

    # Create the Agent with tools
    agent = Agent(
        provider=provider,
        tools=[get_temperature, calculate],
        system="You are a helpful assistant. Keep your responses concise.",
    )

    print(f"✅ Agent initialized with model: {provider.model_name}")
    print(f"   Tools: {agent.tool_registry.list_tools()}")
    print()

    # Example queries to demonstrate streaming with tool calling
    queries = [
        "What's the temperature in Seoul?",
        "What is 123 * 456?",
        "Explain what streaming is in 2 sentences.",
    ]

    for query in queries:
        print(f"User: {query}")
        print("-" * 60)
        print("Agent: ", end="", flush=True)

        # Stream the response
        try:
            async for chunk in agent.run_stream(query):
                print(chunk, end="", flush=True)
                # In a real UI, you would update the display here
        except Exception as e:
            print(f"\nError: {e}", file=sys.stderr)

        print()  # New line after response
        print("-" * 60)
        print()

    # Show conversation history
    print("=" * 60)
    print("Conversation History:")
    print("=" * 60)
    for msg in agent.get_conversation_history():
        if msg.role == "system":
            continue  # Skip system message
        prefix = f"[{msg.role.upper()}]"
        content = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
        print(f"{prefix:12} {content}")

    print()
    print("Key takeaways:")
    print("- Use agent.run_stream() for real-time token-by-token output")
    print("- Tool calling now works in streaming mode!")
    print("- Tools are executed transparently during streaming")
    print("- The final response is streamed after tool execution")


if __name__ == "__main__":
    asyncio.run(main())
