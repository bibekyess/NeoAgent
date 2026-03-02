"""
Example: Using the new neocrew Agent

This example demonstrates how to use the new Agent class with:
- The @tool decorator for automatic schema generation
- The OpenAIProvider for LLM interactions
- Async/await for modern Python patterns
"""

import asyncio
import os
from dotenv import load_dotenv

from openai import OpenAI

from neocrew import Agent, OpenAIProvider, tool


# Define tools using the @tool decorator
# The decorator marks the function, and the Agent will auto-generate the schema
@tool
def get_temperature(city: str) -> str:
    """Get the current temperature in a given city."""
    # This is a mock implementation - in real use, you'd call a weather API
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
    """Calculate the result of a mathematical expression."""
    try:
        # Safe evaluation - only allows basic math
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
    """Main example function."""
    print("=" * 60)
    print("Neocrew Agent Example")
    print("=" * 60)

    # Load environment variables
    load_dotenv()

    # Configure the LLM provider
    # You can use OpenAI, OpenRouter, or any OpenAI-compatible API
    api_key = os.getenv("OPEN_ROUTER_API_KEY", "")
    base_url = os.getenv("ONPREMISE_VLLM_URL", "https://openrouter.ai/api/v1")
    model = os.getenv("ONPREMISE_VLLM_MODEL", "gpt-3.5-turbo")

    if not api_key or api_key == "your-api-key-here":
        print("\n⚠️  No API key found. Set OPEN_ROUTER_API_KEY in your .env file.")
        print("This example will show the structure but won't make actual API calls.\n")

        # Demonstrate the Agent structure without API calls
        # We create a mock provider just to show the structure
        from neocrew.core.llm import LLMProvider, LLMResponse

        class MockProvider(LLMProvider):
            """Mock provider for demonstration without API calls."""

            def __init__(self, model: str):
                self._model = model

            @property
            def model_name(self) -> str:
                return self._model

            def supports_tools(self) -> bool:
                return True

            async def chat(self, messages, tools=None, stream=False):
                # Return a mock response
                return LLMResponse(
                    content="This is a mock response. Set your API key to get real responses.",
                    tool_calls=[],
                )

        provider = MockProvider(model=model)

        agent = Agent(
            provider=provider,
            tools=[get_temperature, calculate],
            system="You are a helpful assistant that can check weather and do math.",
        )

        print("✅ Agent created successfully!")
        print(f"   Model: {provider.model_name}")
        print(f"   Tools: {agent.tool_registry.list_tools()}")
        print(f"   Memory entries: {len(agent.memory)}")
        print("\nTo run this example with real API calls:")
        print("1. Set your OPEN_ROUTER_API_KEY in .env")
        print("2. Run this script again")
        return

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

    # Create the Agent
    agent = Agent(
        provider=provider,
        tools=[get_temperature, calculate],
        system="You are a helpful assistant that can check weather and do math.",
    )

    print("\n✅ Agent initialized")
    print(f"   Model: {provider.model_name}")
    print(f"   Tools: {agent.tool_registry.list_tools()}")

    # Example queries
    queries = [
        "What's the temperature in Seoul?",
        "What is 123 * 456?",
        "What's the weather in Tokyo and what is 15 + 27?",
    ]

    for query in queries:
        print(f"\n{'=' * 60}")
        print(f"User: {query}")
        print("-" * 60)

        try:
            response = await agent.run(query)
            print(f"Agent: {response}")
        except Exception as e:
            print(f"Error: {e}")

    # Show conversation history
    print(f"\n{'=' * 60}")
    print("Conversation History:")
    print("-" * 60)
    for msg in agent.get_conversation_history():
        content = msg.content[:50] + "..." if len(msg.content) > 50 else msg.content
        print(f"[{msg.role:10}] {content}")


if __name__ == "__main__":
    asyncio.run(main())
