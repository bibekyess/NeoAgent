"""Shared pytest fixtures for neocrew tests."""

import pytest

from neocrew import ToolRegistry, tool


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


@tool
def greet(name: str, times: int = 1) -> str:
    """Greet someone multiple times."""
    return f"Hello, {name}! " * times


@pytest.fixture
def tool_registry() -> ToolRegistry:
    """Create a ToolRegistry with common test tools."""
    registry = ToolRegistry()
    registry.register(get_temperature)
    registry.register(calculate_sum)
    registry.register(greet)
    return registry


@pytest.fixture
def temperature_tool(tool_registry: ToolRegistry):
    """Get the temperature tool from the registry."""
    return tool_registry.get("get_temperature")


@pytest.fixture
def calculate_tool(tool_registry: ToolRegistry):
    """Get the calculate_sum tool from the registry."""
    return tool_registry.get("calculate_sum")


@pytest.fixture
def greet_tool(tool_registry: ToolRegistry):
    """Get the greet tool from the registry."""
    return tool_registry.get("greet")
