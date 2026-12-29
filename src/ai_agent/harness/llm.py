"""The interface every LLM provider must implement, plus a fake one."""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    name: str
    args: dict[str, str]


@dataclass
class Reply:
    text: str = ""
    tool_call: ToolCall | None = None


@dataclass
class Message:
    role: str  # "user", "assistant" or "tool"
    content: str
    tool_call: ToolCall | None = field(default=None)


class LLM(Protocol):
    def complete(self, messages: list[Message]) -> Reply: ...


class FakeLLM:
    """Calls get_order once, then answers with what the tool returned."""

    def complete(self, messages: list[Message]) -> Reply:
        last = messages[-1]
        if last.role == "tool":
            return Reply(text=f"Result: {last.content}")
        return Reply(tool_call=ToolCall("get_order", {"order_id": "A42"}))
