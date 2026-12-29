"""LLM client for the OpenAI Responses API."""

import json
from typing import Any

from openai import OpenAI

from ai_agent.harness.llm import Message, Reply, ToolCall, Usage
from ai_agent.harness.tool import Tool


class OpenAILLM:
    def __init__(self, client: OpenAI, model: str) -> None:
        self._client = client
        self._model = model

    def complete(
        self, messages: list[Message], tools: list[Tool], instructions: str = ""
    ) -> Reply:
        response = self._client.responses.create(
            model=self._model,
            instructions=instructions or None,
            input=[item for message in messages for item in _to_items(message)],
            tools=[_to_tool(tool) for tool in tools],
            store=False,  # we resend the full history, so OpenAI need not keep it
        )
        if response.status != "completed":
            raise RuntimeError(f"OpenAI response ended as {response.status}")
        calls = [
            ToolCall(item.call_id, item.name, json.loads(item.arguments))
            for item in response.output
            if item.type == "function_call"
        ]
        usage = Usage()
        if response.usage:
            usage = Usage(response.usage.input_tokens, response.usage.output_tokens)
        return Reply(text=response.output_text, tool_calls=calls, usage=usage)


def _to_items(message: Message) -> list[dict[str, Any]]:
    if message.role == "tool":
        # The API has no error flag here, so say it in the text.
        prefix = "Error: " if message.is_error else ""
        return [
            {
                "type": "function_call_output",
                "call_id": message.tool_call_id,
                "output": prefix + message.content,
            }
        ]
    items: list[dict[str, Any]] = []
    if message.content:
        items.append({"role": message.role, "content": message.content})
    for call in message.tool_calls:
        items.append(
            {
                "type": "function_call",
                "call_id": call.id,
                "name": call.name,
                "arguments": json.dumps(call.args),
            }
        )
    return items


def _to_tool(tool: Tool) -> dict[str, Any]:
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
        "strict": True,  # OpenAI guarantees arguments match the schema
    }
