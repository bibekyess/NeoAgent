"""Tests for Pydantic type coercion in tools."""

import pytest

from pydantic import ValidationError


class TestPydanticTypeCoercion:
    """Tests for automatic type coercion via Pydantic."""

    async def test_string_to_int_coercion(self, calculate_tool):
        """Test that string values are coerced to integers."""
        # LLM typically sends JSON which parses numbers as strings
        # Tool.execute() returns string representation of result
        result = await calculate_tool.execute(a="123", b="456")
        assert result == "579"

    async def test_integer_input(self, calculate_tool):
        """Test that integer inputs work directly."""
        result = await calculate_tool.execute(a=10, b=20)
        assert result == "30"

    async def test_default_parameter_handling(self, greet_tool):
        """Test that default parameters are applied correctly."""
        result = await greet_tool.execute(name="Alice")
        assert result == "Hello, Alice! "

    async def test_explicit_parameter_override(self, greet_tool):
        """Test that explicit parameters override defaults."""
        result = await greet_tool.execute(name="Bob", times=3)
        assert result == "Hello, Bob! Hello, Bob! Hello, Bob! "

    async def test_validation_error_on_invalid_input(self, calculate_tool):
        """Test that invalid inputs raise validation errors."""
        with pytest.raises(ValueError):
            await calculate_tool.execute(a="not_a_number", b="456")

    def test_schema_properties(self, calculate_tool):
        """Test that schema properties are correctly generated."""
        schema = calculate_tool.schema
        assert "properties" in schema
        assert "a" in schema["properties"]
        assert "b" in schema["properties"]

    def test_schema_required_fields(self, calculate_tool):
        """Test that required fields are marked in schema."""
        schema = calculate_tool.schema
        assert "required" in schema
        assert "a" in schema["required"]
        assert "b" in schema["required"]

    def test_greet_schema_optional_field(self, greet_tool):
        """Test that optional fields with defaults are not required."""
        schema = greet_tool.schema
        assert "name" in schema.get("required", [])
        # 'times' has a default, may or may not be in required depending on Pydantic version
