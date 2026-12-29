"""Support supervisor: a ReAct loop whose tools are the subagents."""

from collections.abc import Callable, Sequence

from ai_agent.harness.llm import LLM, Message
from ai_agent.harness.loop import run_loop
from ai_agent.harness.tool import Tool
from ai_agent.subagents.orders import order_subagent
from ai_agent.subagents.refunds import refund_subagent

INSTRUCTIONS = (
    "You are a customer support supervisor. Delegate to your specialists and "
    "combine their answers into one short reply to the customer. "
    "Use only the specialists you need, and ask them one after the other when "
    "one answer affects the next question. Never invent order details or policy. "
    "If no specialist can help, say so."
)


def support_supervisor(
    llm: LLM, goal: str, history: Sequence[Message] = ()
) -> str:
    specialists = [
        _as_tool(
            llm, order_subagent, "ask_orders", "Ask about the status of an order."
        ),
        _as_tool(
            llm,
            refund_subagent,
            "ask_refunds",
            "Ask whether a refund is possible. Does not have access to orders.",
        ),
    ]
    return run_loop(
        llm,
        specialists,
        goal,
        name="supervisor",
        instructions=INSTRUCTIONS,
        history=history,
    )


def _as_tool(
    llm: LLM, subagent: Callable[[LLM, str], str], name: str, description: str
) -> Tool:
    def run(task: str) -> str:
        return subagent(llm, task)

    return Tool(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The question, with every detail it needs. "
                    "The specialist cannot see this conversation.",
                },
            },
            "required": ["task"],
            "additionalProperties": False,
        },
        run=run,
    )
