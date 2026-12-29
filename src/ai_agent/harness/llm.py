"""The interface every LLM provider must implement, plus a fake one."""

from dataclasses import dataclass, field
from typing import Any, Protocol

from ai_agent.harness.tool import Tool


@dataclass
class ToolCall:
    id: str  # links the call to its result
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = Usage()


@dataclass
class Message:
    role: str  # "user", "assistant" or "tool"
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)  # assistant only
    tool_call_id: str | None = None  # tool only: the call this answers
    is_error: bool = False  # tool only


class LLM(Protocol):
    def complete(self, messages: list[Message], tools: list[Tool]) -> Reply: ...


class FakeLLM:
    """Calls get_order once, then answers with what the tool returned."""

    def complete(self, messages: list[Message], tools: list[Tool]) -> Reply:
        last = messages[-1]
        if last.role == "tool":
            return Reply(text=f"Result: {last.content}")
        return Reply(tool_calls=[ToolCall("call_1", "get_order", {"order_id": "A42"})])
