"""ReAct loop: ask the model, run the tools it chooses, feed the results back."""

from ai_agent.harness.llm import LLM, Message, ToolCall
from ai_agent.harness.tool import Tool


class StepLimitError(RuntimeError):
    pass


def run_loop(llm: LLM, tools: list[Tool], task: str, max_steps: int = 5) -> str:
    tools_by_name = {tool.name: tool for tool in tools}
    messages = [Message("user", task)]
    for _ in range(max_steps):
        reply = llm.complete(messages, tools)
        if not reply.tool_calls:
            return reply.text
        messages.append(Message("assistant", reply.text, tool_calls=reply.tool_calls))
        for call in reply.tool_calls:
            messages.append(_run_tool(tools_by_name, call))
    raise StepLimitError(f"No answer after {max_steps} steps")


def _run_tool(tools_by_name: dict[str, Tool], call: ToolCall) -> Message:
    tool = tools_by_name.get(call.name)  # only registered tools can run
    if tool is None:
        return Message(
            "tool", f"Unknown tool: {call.name}", tool_call_id=call.id, is_error=True
        )
    try:
        result = tool.run(**call.args)
    except Exception as error:  # let the model see the failure and recover
        return Message("tool", str(error), tool_call_id=call.id, is_error=True)
    return Message("tool", result, tool_call_id=call.id)
