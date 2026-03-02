"""
Tool System

This module provides the infrastructure for registering and executing tools
that LLMs can call. The key innovation is automatic schema generation from
Python function signatures using Pydantic, eliminating the need to manually
write JSON schemas while providing robust type coercion and validation.

Key concepts:
- Tool: A wrapper around a Python function with auto-generated Pydantic model
- ToolRegistry: A registry for looking up tools by name
- @tool decorator: Marks a function as a tool and auto-generates its schema

Why Pydantic?
- Automatic type coercion (e.g., "123" -> 123 for int params)
- Validation with clear error messages
- JSON Schema generation for LLM compatibility
- Serialization/deserialization handling
"""

import inspect
from typing import Any, Callable, TypeVar
from pydantic import BaseModel, Field, create_model
from neocrew.core.llm import ToolDefinition


# Type variable for generic function types
F = TypeVar("F", bound=Callable[..., Any])


class Tool:
    """
    Represents a callable tool with its Pydantic-powered schema definition.

    A Tool wraps a Python function and provides:
    1. The callable function itself
    2. A Pydantic model for parameter validation and coercion
    3. JSON Schema for LLM compatibility
    4. Metadata like name and description

    The schema is automatically generated from the function's type hints
    and docstring using Pydantic, ensuring type safety and validation.

    Attributes:
        name: Unique identifier for the tool
        description: What the tool does (extracted from docstring)
        function: The actual Python function to call
        param_model: Pydantic model for parameter validation
        is_async: Whether the function is async (coroutine)
    """

    def __init__(
        self,
        name: str,
        description: str,
        function: Callable[..., Any],
        param_model: type[BaseModel],
        is_async: bool = False,
    ) -> None:
        """
        Initialize a Tool instance.

        Args:
            name: Unique identifier for the tool
            description: What the tool does
            function: The Python function to call
            param_model: Pydantic model for parameter validation
            is_async: Whether the function is async
        """
        self.name = name
        self.description = description
        self.function = function
        self.param_model = param_model
        self.is_async = is_async

    @property
    def schema(self) -> dict[str, Any]:
        """
        Get the JSON Schema for this tool's parameters.

        This is generated from the Pydantic model and is compatible
        with OpenAI's function calling format.
        """
        return self.param_model.model_json_schema()

    def to_tool_definition(self) -> ToolDefinition:
        """Convert to the format expected by LLM providers."""
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.schema,
        )

    def validate_and_coerce(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """
        Validate and coerce arguments using Pydantic.

        This ensures:
        - Type coercion (e.g., "123" -> 123 for int params)
        - Validation (e.g., required fields are present)
        - Clear error messages for invalid inputs

        Args:
            arguments: Raw arguments from LLM (usually parsed JSON)

        Returns:
            Validated and coerced arguments

        Raises:
            ValueError: If validation fails (with clear error message)
        """
        try:
            validated = self.param_model(**arguments)
            return validated.model_dump()
        except Exception as e:
            raise ValueError(f"Invalid arguments for tool '{self.name}': {e}") from e

    async def execute(self, **kwargs: Any) -> str:
        """
        Execute the tool with the given arguments.

        This method:
        1. Validates and coerces arguments using Pydantic
        2. Calls the function (sync or async)
        3. Returns the result as a string

        Args:
            **kwargs: The arguments to pass to the function

        Returns:
            String representation of the function result
        """
        # Validate and coerce arguments
        validated_kwargs = self.validate_and_coerce(kwargs)

        # Execute the function
        if self.is_async:
            result = await self.function(**validated_kwargs)
        else:
            result = self.function(**validated_kwargs)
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
    Create a Tool instance from a Python function using Pydantic.

    This function:
    1. Gets the function name and docstring
    2. Creates a Pydantic model from the function's signature
    3. Detects if the function is async

    The Pydantic model provides:
    - Automatic type coercion
    - Validation with clear error messages
    - JSON Schema generation for LLM compatibility

    Args:
        func: The function to convert

    Returns:
        A Tool instance with Pydantic-powered validation
    """
    # Get function metadata
    name = func.__name__
    description = (func.__doc__ or "").strip()
    is_async = inspect.iscoroutinefunction(func)

    # Build Pydantic model fields from function signature
    signature = inspect.signature(func)
    fields: dict[str, Any] = {}

    for param_name, param in signature.parameters.items():
        # Skip 'self' and 'cls' for methods
        if param_name in ("self", "cls"):
            continue

        # Get the parameter's type annotation
        param_type = param.annotation
        if param_type is inspect.Parameter.empty:
            # No type hint - default to Any
            param_type = Any

        # Handle default values
        if param.default is not inspect.Parameter.empty:
            # Parameter has a default value
            fields[param_name] = (param_type, param.default)
        else:
            # Required parameter
            fields[param_name] = (param_type, ...)

    # Create the Pydantic model dynamically
    # This model will be used for validation and schema generation
    param_model = create_model(
        f"{name}_params",  # Model name
        __doc__=f"Parameters for {name} tool",
        **fields,
    )

    return Tool(
        name=name,
        description=description,
        function=func,
        param_model=param_model,
        is_async=is_async,
    )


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
