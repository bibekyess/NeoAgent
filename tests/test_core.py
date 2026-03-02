"""Tests for tool registry and tool system functionality."""

import pytest

from neocrew import (
    ChatMessage,
    InMemoryStorage,
    OpenAIProvider,
    ToolRegistry,
)


class TestToolSystem:
    """Tests for the tool registration and execution system."""

    def test_tool_registration(self, tool_registry: ToolRegistry):
        """Test that tools are registered correctly."""
        assert len(tool_registry) == 3
        assert "get_temperature" in tool_registry.list_tools()
        assert "calculate_sum" in tool_registry.list_tools()
        assert "greet" in tool_registry.list_tools()

    def test_get_tool(self, tool_registry: ToolRegistry):
        """Test retrieving a tool from the registry."""
        tool = tool_registry.get("get_temperature")
        assert tool is not None
        assert tool.name == "get_temperature"

    def test_get_nonexistent_tool(self, tool_registry: ToolRegistry):
        """Test retrieving a tool that doesn't exist."""
        tool = tool_registry.get("nonexistent_tool")
        assert tool is None

    def test_tool_schema(self, temperature_tool):
        """Test that tool schema is generated correctly."""
        assert (
            temperature_tool.description
            == "Get the current temperature in a given city."
        )
        assert "properties" in temperature_tool.schema
        assert "city" in temperature_tool.schema["properties"]

    async def test_tool_execution(self, temperature_tool):
        """Test executing a tool."""
        result = await temperature_tool.execute(city="Seoul")
        assert result == "2°C"

    async def test_tool_execution_default_city(self, temperature_tool):
        """Test executing tool with different cities."""
        result = await temperature_tool.execute(city="Kathmandu")
        assert result == "20°C"

        result = await temperature_tool.execute(city="Unknown")
        assert result == "25°C"

    def test_tool_definitions(self, tool_registry: ToolRegistry):
        """Test getting tool definitions for LLM."""
        definitions = tool_registry.get_tool_definitions()
        assert len(definitions) == 3

        names = [d.name for d in definitions]
        assert "get_temperature" in names
        assert "calculate_sum" in names
        assert "greet" in names


class TestMemorySystem:
    """Tests for the memory storage system."""

    def test_add_and_retrieve_messages(self):
        """Test adding and retrieving messages from memory."""
        memory = InMemoryStorage()

        memory.add_message(role="system", content="You are a helpful assistant.")
        memory.add_message(role="user", content="Hello!")
        memory.add_message(role="assistant", content="Hi there! How can I help?")

        assert len(memory) == 3

    def test_get_messages(self):
        """Test getting all messages."""
        memory = InMemoryStorage()
        memory.add_message(role="system", content="System prompt")
        memory.add_message(role="user", content="User message")

        messages = memory.get_messages()
        assert len(messages) == 2
        assert messages[0].role == "system"
        assert messages[1].role == "user"

    def test_get_last_message(self):
        """Test getting the last message."""
        memory = InMemoryStorage()
        memory.add_message(role="user", content="First")
        memory.add_message(role="assistant", content="Last")

        last = memory.get_last_message()
        assert last is not None
        assert last.role == "assistant"
        assert last.content == "Last"

    def test_message_order(self):
        """Test that messages maintain insertion order."""
        memory = InMemoryStorage()
        for i in range(5):
            memory.add_message(role="user", content=f"Message {i}")

        messages = memory.get_messages()
        for i, msg in enumerate(messages):
            assert msg.content == f"Message {i}"


class TestLLMAbstraction:
    """Tests for LLM provider abstraction."""

    def test_chat_message_creation(self):
        """Test creating chat messages."""
        msg = ChatMessage(role="user", content="Hello!")
        assert msg.role == "user"
        assert msg.content == "Hello!"

    def test_openai_provider_creation(self):
        """Test OpenAI provider can be instantiated with dummy key."""
        provider = OpenAIProvider(model="gpt-4", api_key="test-key")
        assert provider.model_name == "gpt-4"
        assert provider.supports_tools() is True

    def test_openai_provider_model_name(self):
        """Test provider model name property."""
        provider = OpenAIProvider(model="gpt-3.5-turbo", api_key="test-key")
        assert provider.model_name == "gpt-3.5-turbo"

    # ignore this test - requires API key
    # @pytest.mark.requires_api_key
    # async def test_openai_chat_completion(self):
    #     """Actually calls OpenAI API - requires OPENAI_API_KEY env var."""
    #     provider = OpenAIProvider(model="gpt-4o-mini")
    #     messages = [
    #         ChatMessage(role="user", content="Reply with exactly: PONG"),
    #     ]
    #     response = await provider.chat(messages)
    #     assert response is not None
    #     assert response.content is not None
    #     assert "PONG" in response.content
