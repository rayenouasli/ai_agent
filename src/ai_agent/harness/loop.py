"""ReAct loop: ask the model, run the tool it chooses, feed the result back."""

from collections.abc import Callable

from ai_agent.harness.llm import LLM, Message

Tool = Callable[..., str]


class StepLimitError(RuntimeError):
    pass


def run_loop(llm: LLM, tools: dict[str, Tool], task: str, max_steps: int = 5) -> str:
    messages = [Message("user", task)]
    for _ in range(max_steps):
        reply = llm.complete(messages)
        call = reply.tool_call
        if call is None:
            return reply.text
        messages.append(Message("assistant", reply.text, call))
        tool = tools.get(call.name)  # only registered tools can run
        if tool is None:
            result = f"Error: unknown tool {call.name}"
        else:
            try:
                result = tool(**call.args)
            except Exception as error:  # let the model see the failure
                result = f"Error: {error}"
        messages.append(Message("tool", result))
    raise StepLimitError(f"No answer after {max_steps} steps")
