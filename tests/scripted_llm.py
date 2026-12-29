from dataclasses import dataclass

from ai_agent.controller import controller
from ai_agent.harness.llm import Message
from ai_agent.harness.tool import Tool
from ai_agent.rag.chunks import Chunk


@dataclass
class Request:
    messages: list[Message]
    tools: list[Tool]
    instructions: str

    @property
    def tool_names(self):
        return [tool.name for tool in self.tools]


class ScriptedLLM:
    """Returns the given replies in order and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, messages, tools, instructions=""):
        self.requests.append(Request(list(messages), tools, instructions))
        return self.replies.pop(0)


class FakeDocs:
    def search(self, question):
        return [Chunk("refunds.md", "Refunds > Window", "Within 30 days.")]


def handle_request(*args, **kwargs):
    """The real controller, with fake documents unless a test gives its own."""
    return controller.handle_request(*args, **{"docs": FakeDocs(), **kwargs})
