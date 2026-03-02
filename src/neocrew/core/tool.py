"""
Tool System

This module provides the infrastructure for registering and executing tools
that LLMs can call. The key innovation is automatic schema generation from
Python function signatures, eliminating the need to manually write JSON schemas.

Key concepts:
- Tool: A wrapper around a Python function with auto-generated schema
- ToolRegistry: A registry for looking up tools by name
- @tool decorator: Marks a function as a tool and auto-generates its schema
"""

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from neocrew.core.llm import ToolDefinition


# Type variable for generic function types
F = TypeVar("F", bound=Callable[..., Any])


@dataclass
class Tool:
    """
    Represents a callable tool with its schema definition.

    A Tool wraps a Python function and provides:
    1. The callable function itself
    2. A JSON schema describing its parameters (for the LLM)
    3. Metadata like name and description

    The schema is automatically generated from the function's type hints
    and docstring, following the OpenAI function calling format.

    Attributes:
        name: Unique identifier for the tool
        description: What the tool does (extracted from docstring)
        function: The actual Python function to call
        schema: JSON Schema describing the parameters
        is_async: Whether the function is async (coroutine)
    """

    name: str
    description: str
    function: Callable[..., Any]
    schema: dict[str, Any]
    is_async: bool = False

    def to_tool_definition(self) -> ToolDefinition:
        """Convert to the format expected by LLM providers."""
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.schema,
        )

    async def execute(self, **kwargs: Any) -> str:
        """
        Execute the tool with the given arguments.

        This method handles both sync and async functions automatically.
        The result is always converted to a string for the LLM.

        Args:
            **kwargs: The arguments to pass to the function

        Returns:
            String representation of the function result
        """
        if self.is_async:
            result = await self.function(**kwargs)
        else:
            result = self.function(**kwargs)
        return str(result)


class ToolRegistry:
    """
    Registry for managing and looking up tools by name.

    Tools are explicitly registered, making the system more predictable and
    easier to test.

    Usage:
        registry = ToolRegistry()
        registry.register(get_weather)

        # Later, when LLM requests a tool call:
        tool = registry.get("get_weather")
        result = await tool.execute(city="Seoul")
    """

    def __init__(self) -> None:
        """Initialize an empty tool registry."""
        # Dictionary mapping tool names to Tool instances
        self._tools: dict[str, Tool] = {}

    def register(self, func: Callable[..., Any]) -> Tool:
        """
        Register a function as a tool.

        This method:
        1. Extracts the function name and docstring
        2. Inspects type hints to build a JSON schema
        3. Creates a Tool instance
        4. Stores it in the registry

        Args:
            func: The function to register. Must have type hints for parameters.

        Returns:
            The created Tool instance

        Raises:
            ValueError: If a tool with this name is already registered
        """
        tool = _create_tool_from_function(func)

        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")

        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        """
        Look up a tool by name.

        Args:
            name: The name of the tool to find

        Returns:
            The Tool if found, None otherwise
        """
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        """Return a list of all registered tool names."""
        return list(self._tools.keys())

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """
        Get all tools in the format expected by LLM providers.

        This is used when sending the available tools to the LLM.
        """
        return [tool.to_tool_definition() for tool in self._tools.values()]

    def __contains__(self, name: str) -> bool:
        """Check if a tool is registered (enables 'name in registry' syntax)."""
        return name in self._tools

    def __len__(self) -> int:
        """Return the number of registered tools."""
        return len(self._tools)


def _create_tool_from_function(func: Callable[..., Any]) -> Tool:
    """
    Create a Tool instance from a Python function.

    This function uses Python's inspect module to:
    1. Get the function name
    2. Extract the docstring as description
    3. Analyze type hints to build a JSON schema
    4. Detect if the function is async

    Args:
        func: The function to convert

    Returns:
        A Tool instance with auto-generated schema
    """
    # Get function metadata
    name = func.__name__
    description = (func.__doc__ or "").strip()
    is_async = inspect.iscoroutinefunction(func)

    # Build JSON schema from type hints
    signature = inspect.signature(func)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in signature.parameters.items():
        # Skip 'self' and 'cls' for methods
        if param_name in ("self", "cls"):
            continue

        # Get the parameter's type annotation
        param_type = param.annotation

        # Convert Python types to JSON schema types
        json_type = _python_type_to_json_schema(param_type)

        # Add to properties
        properties[param_name] = json_type

        # If no default value, it's required
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    schema = {
        "type": "object",
        "properties": properties,
        "required": required,
    }

    return Tool(
        name=name,
        description=description,
        function=func,
        schema=schema,
        is_async=is_async,
    )


def _python_type_to_json_schema(py_type: Any) -> dict[str, Any]:
    """
    Convert a Python type annotation to a JSON Schema type definition.

    This is a simplified mapping that handles common types.
    For production use, you might want to use a library like pydantic.

    Args:
        py_type: A Python type annotation

    Returns:
        A JSON Schema type definition dictionary
    """
    # Handle string types
    if py_type is str:
        return {"type": "string"}

    # Handle integer types
    if py_type is int:
        return {"type": "integer"}

    # Handle float types
    if py_type is float:
        return {"type": "number"}

    # Handle boolean types
    if py_type is bool:
        return {"type": "boolean"}

    # Handle list/array types
    origin = getattr(py_type, "__origin__", None)
    if origin is list:
        return {"type": "array"}

    # Handle Optional types (Union with None)
    if origin is not None:
        args = getattr(py_type, "__args__", ())
        if type(None) in args:
            # It's an Optional type - use the non-None type
            non_none = [a for a in args if a is not type(None)]
            if non_none:
                return _python_type_to_json_schema(non_none[0])

    # Default to string for unknown types
    return {"type": "string"}


def tool(func: F) -> F:
    """
    Decorator to mark a function as a tool.

    This decorator doesn't modify the function - it just marks it
    so that the Agent knows it can be registered as a tool.

    Usage:
        @tool
        def get_weather(city: str) -> str:
            return f"Weather in {city}: Sunny"

    Args:
        func: The function to mark as a tool

    Returns:
        The original function (unmodified)
    """
    # We attach a marker attribute so we can detect tool functions
    setattr(func, "_is_neocrew_tool", True)
    return func


def is_tool_function(func: Callable[..., Any]) -> bool:
    """Check if a function has been marked with the @tool decorator."""
    return getattr(func, "_is_neocrew_tool", False)
