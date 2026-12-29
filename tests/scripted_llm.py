from dataclasses import dataclass

from ai_agent.harness.llm import Message
from ai_agent.harness.tool import Tool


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
