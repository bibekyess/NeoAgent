# Neocrew Library Architecture Plan

## Design Philosophy
Build a minimal but extensible core with clean abstractions. Users should be able to understand the entire codebase and extend it easily. Every module should have clear comments explaining the "why" behind design decisions.

## Proposed Package Structure

```
src/neocrew/
├── __init__.py              # Public API exports - what users import
├── core/                    # Core abstractions (the heart of the library)
│   ├── __init__.py
│   ├── agent.py             # Base Agent class with async support
│   ├── llm.py               # LLM provider abstractions
│   ├── tool.py              # Tool registration & execution
│   └── memory.py            # Memory/persistence abstractions
├── providers/               # LLM provider implementations
│   ├── __init__.py
│   ├── openai_provider.py   # OpenAI-compatible (OpenRouter, vLLM, etc.)
│   └── anthropic_provider.py # Anthropic Claude (future)
├── memory/                  # Memory implementations
│   ├── __init__.py
│   ├── in_memory.py         # Simple in-memory storage
│   └── file_memory.py       # File-based persistence (future)
└── utils/                   # Utilities
    ├── __init__.py
    └── streaming.py         # Streaming helpers (future)
```

## Phase 1: Core Abstractions (Foundation)

### 1.1 LLM Provider Abstraction
- Create abstract base class `LLMProvider` with methods:
  - `chat(messages, tools, stream)` -> `Response | AsyncIterator[Chunk]`
  - `supports_tools()` -> bool
- Implement `OpenAIProvider` wrapping current logic
- This allows users to swap LLMs without changing agent code

### 1.2 Tool System Refactor
- Replace `globals()` lookup with explicit tool registry
- Auto-generate JSON schemas from Python function signatures using `inspect`
- Support both sync and async tool functions
- Type-safe tool definitions with generics

### 1.3 Memory Abstraction
- Create `Memory` base class with:
  - `add_message(role, content, metadata)`
  - `get_messages(limit)` -> list
  - `clear()`
- Implement `InMemoryMemory` (current behavior)
- Implement `FileMemory` for persistence

### 1.4 Async-First Agent
- Rewrite `NeoAgent` to be async-first
- Provide sync wrapper for convenience
- Proper async tool execution

## Phase 2: Enhanced Features

### 2.1 Streaming Support
- Add streaming option to LLM providers
- Streaming tool call detection
- Async iterators for real-time responses

### 2.2 Event System (Observability)
- Add event hooks: `on_tool_start`, `on_tool_end`, `on_llm_call`, `on_error`
- Enable logging, monitoring, debugging

### 2.3 Error Handling & Retries
- Exponential backoff for LLM calls
- Tool execution error handling
- Graceful degradation

## Phase 3: Developer Experience

### 3.1 Clean Public API
```python
from neocrew import Agent, OpenAIProvider, tool

@tool
def get_weather(city: str) -> str:
    return f"Weather in {city}: Sunny"

agent = Agent(
    provider=OpenAIProvider(model="gpt-4"),
    tools=[get_weather]
)

response = await agent.run("What's the weather in Seoul?")
```

### 3.2 Configuration Support
- Pydantic-based config classes
- Environment variable integration
- YAML/JSON config loading

### 3.3 Type Safety
- Full mypy compatibility
- Generic types for tool inputs/outputs
- Response type hints

## Implementation Order

1. **LLM Abstraction** - Decouple from OpenAI
2. **Tool Registry** - Replace globals() with proper registry
3. **Memory Interface** - Abstract conversation storage
4. **Async Agent** - Rewrite with async support
5. **Streaming** - Add real-time response support
6. **Events** - Add observability hooks
7. **Public API Cleanup** - Make imports clean and intuitive

## Key Design Decisions

- **No external dependencies beyond what's necessary** (keep it lightweight)
- **Explicit over implicit** - Users should see what's happening
- **Composition over inheritance** - Mix and match components
- **Type safety first** - Full mypy support
- **Async-first, sync convenience** - Modern Python patterns

## Migration Path for Current Code

Current `NeoAgent` becomes:
```python
agent = Agent(
    provider=OpenAIProvider(client=client, model=model),
    system="You are helpful",
    tools=[get_temperature],
    memory=InMemoryMemory()
)
```

This maintains the simplicity while adding extensibility.
