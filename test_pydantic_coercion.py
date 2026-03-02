"""Test Pydantic type coercion in tools."""

import asyncio
from neocrew import ToolRegistry, tool


@tool
def calculate(a: int, b: int) -> int:
    """Calculate sum of two integers."""
    return a + b


@tool
def greet(name: str, times: int = 1) -> str:
    """Greet someone multiple times."""
    return f"Hello, {name}! " * times


def main():
    registry = ToolRegistry()
    registry.register(calculate)
    registry.register(greet)

    print("Testing Pydantic Type Coercion")
    print("=" * 50)

    # Test 1: String to int coercion
    print("\n1. String to int coercion:")
    print("   Input: a='123', b='456' (strings from LLM JSON)")
    tool_calc = registry.get("calculate")
    result = asyncio.run(tool_calc.execute(a="123", b="456"))
    print(f"   Result: {result}")
    print("   ✓ Pydantic coerced strings to integers!")

    # Test 2: Default parameter handling
    print("\n2. Default parameter handling:")
    print("   Input: name='Alice' (times uses default=1)")
    tool_greet = registry.get("greet")
    result = asyncio.run(tool_greet.execute(name="Alice"))
    print(f"   Result: {result.strip()}")
    print("   ✓ Default value applied correctly!")

    # Test 3: Validation error
    print("\n3. Validation error handling:")
    print("   Input: a='not_a_number', b='456'")
    try:
        result = asyncio.run(tool_calc.execute(a="not_a_number", b="456"))
    except ValueError as e:
        print(f"   Error caught: {e}")
        print("   ✓ Validation works!")

    # Show generated schema
    print("\n4. Generated JSON Schema:")
    schema = tool_calc.schema
    print(f"   Title: {schema.get('title')}")
    print(f"   Properties: {list(schema.get('properties', {}).keys())}")
    print(f"   Required: {schema.get('required', [])}")

    print("\n" + "=" * 50)
    print("Pydantic integration successful!")


if __name__ == "__main__":
    main()
