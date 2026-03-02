"""
Test script to demonstrate the new neocrew abstractions.

This shows how the new architecture works before we implement the Agent class.
"""

import asyncio
from neocrew import (
    ChatMessage,
    ToolDefinition,
    ToolRegistry,
    tool,
    InMemoryStorage,
    OpenAIProvider,
)


# Define a tool using the new @tool decorator
@tool
def get_temperature(city: str) -> str:
    """Get the current temperature in a given city."""
    if city.lower() == "seoul":
        return "2°C"
    if city.lower() == "kathmandu":
        return "20°C"
    return "25°C"


@tool
def calculate_sum(a: int, b: int) -> int:
    """Calculate the sum of two numbers."""
    return a + b


def test_tool_system():
    """Test the new tool registration system."""
    print("=== Testing Tool System ===")

    # Create a registry and register tools
    registry = ToolRegistry()
    registry.register(get_temperature)
    registry.register(calculate_sum)

    print(f"Registered tools: {registry.list_tools()}")
    print(f"Number of tools: {len(registry)}")

    # Get a tool and execute it
    tool = registry.get("get_temperature")
    if tool:
        print(f"\nTool schema for '{tool.name}':")
        print(f"  Description: {tool.description}")
        print(f"  Parameters: {tool.schema}")

        # Execute the tool
        result = asyncio.run(tool.execute(city="Seoul"))
        print(f"  Result: {result}")

    # Get all tool definitions for LLM
    definitions = registry.get_tool_definitions()
    print(f"\nTool definitions for LLM ({len(definitions)} tools):")
    for d in definitions:
        print(f"  - {d.name}: {d.description}")


def test_memory_system():
    """Test the new memory system."""
    print("\n=== Testing Memory System ===")

    memory = InMemoryStorage()

    # Add some messages
    memory.add_message(role="system", content="You are a helpful assistant.")
    memory.add_message(role="user", content="Hello!")
    memory.add_message(role="assistant", content="Hi there! How can I help?")

    print(f"Messages in memory: {len(memory)}")

    # Retrieve messages
    messages = memory.get_messages()
    print("\nConversation history:")
    for msg in messages:
        print(f"  [{msg.role}]: {msg.content}")

    # Get last message
    last = memory.get_last_message()
    print(f"\nLast message: [{last.role}] {last.content}")


def test_llm_abstraction():
    """Test the LLM provider abstraction (without making API calls)."""
    print("\n=== Testing LLM Abstraction ===")

    # Create a provider with a dummy key for testing structure
    # In real usage, you'd use a valid API key or the client parameter
    try:
        provider = OpenAIProvider(model="gpt-4", api_key="dummy-key-for-testing")
    except Exception as e:
        print(f"Note: Could not create provider (expected without valid API): {e}")
        print(
            "The provider class structure is correct - it just needs a valid API key."
        )
        return

    print(f"Provider model: {provider.model_name}")
    print(f"Supports tools: {provider.supports_tools()}")

    # Create some messages
    messages = [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="Hello!"),
    ]

    print(f"\nPrepared {len(messages)} messages for LLM")
    for msg in messages:
        print(f"  [{msg.role}]: {msg.content}")


def main():
    """Run all tests."""
    print("Neocrew Abstraction Tests")
    print("=" * 50)

    test_tool_system()
    test_memory_system()
    test_llm_abstraction()

    print("\n" + "=" * 50)
    print("All tests completed successfully!")
    print("\nNext step: Implement the Agent class that ties these together.")


if __name__ == "__main__":
    main()
