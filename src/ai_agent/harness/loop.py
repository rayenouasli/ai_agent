"""ReAct loop: ask the model, run the tools it chooses, feed the results back."""

import logging
from collections.abc import Sequence

from ai_agent.harness.budget import BudgetExceededError
from ai_agent.harness.llm import LLM, Message, ToolCall, Usage
from ai_agent.harness.tool import Tool

log = logging.getLogger(__name__)
MAX_LOGGED_CHARS = 200


class StepLimitError(RuntimeError):
    pass


def run_loop(
    llm: LLM,
    tools: list[Tool],
    task: str,
    *,
    name: str = "agent",
    instructions: str = "",
    history: Sequence[Message] = (),
    max_steps: int = 5,
) -> str:
    tools_by_name = {tool.name: tool for tool in tools}
    messages = [*history, Message("user", task)]
    total = Usage()
    for step in range(1, max_steps + 1):
        reply = llm.complete(messages, tools, instructions)
        total += reply.usage
        log.info(
            "[%s] step %d: %d tool call(s), tokens in=%d out=%d",
            name,
            step,
            len(reply.tool_calls),
            reply.usage.input_tokens,
            reply.usage.output_tokens,
        )
        if not reply.tool_calls:
            log.info(
                "[%s] done in %d step(s), total tokens in=%d out=%d",
                name,
                step,
                total.input_tokens,
                total.output_tokens,
            )
            return reply.text
        messages.append(Message("assistant", reply.text, tool_calls=reply.tool_calls))
        for call in reply.tool_calls:
            result = _run_tool(tools_by_name, call)
            log.info(
                "[%s]   %s(%s) -> %s%s",
                name,
                call.name,
                _short(call.args),
                "ERROR " if result.is_error else "",
                _short(result.content),
            )
            messages.append(result)
    log.warning(
        "[%s] stopped at the step limit (%d), total tokens in=%d out=%d",
        name,
        max_steps,
        total.input_tokens,
        total.output_tokens,
    )
    raise StepLimitError(f"No answer after {max_steps} steps")


def _short(value: object) -> str:
    text = str(value).replace("\n", " ")
    if len(text) <= MAX_LOGGED_CHARS:
        return text
    return text[:MAX_LOGGED_CHARS] + "..."


def _run_tool(tools_by_name: dict[str, Tool], call: ToolCall) -> Message:
    tool = tools_by_name.get(call.name)  # only registered tools can run
    if tool is None:
        return Message(
            "tool", f"Unknown tool: {call.name}", tool_call_id=call.id, is_error=True
        )
    try:
        result = tool.run(**call.args)
    except BudgetExceededError:  # raised inside a subagent: stop everything
        raise
    except Exception as error:  # let the model see the failure and recover
        return Message("tool", str(error), tool_call_id=call.id, is_error=True)
    return Message("tool", result, tool_call_id=call.id)
