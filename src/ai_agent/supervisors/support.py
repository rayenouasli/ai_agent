"""Support supervisor: a ReAct loop whose tools are the subagents."""

from collections.abc import Callable, Sequence

from ai_agent.harness.llm import LLM, Message
from ai_agent.harness.loop import run_loop
from ai_agent.harness.tool import Tool
from ai_agent.rag.index import DocumentSearch
from ai_agent.subagents.orders import order_subagent
from ai_agent.subagents.refunds import refund_subagent

INSTRUCTIONS = (
    "You are a customer support supervisor. Delegate to your specialists and "
    "combine their answers into one short reply to the customer. "
    "Use only the specialists you need, and ask them one after the other when "
    "one answer affects the next question. Never invent order details or policy. "
    "Keep the sources they cite, e.g. [refunds.md]. "
    "If no specialist can help, say so."
)


def support_supervisor(
    llm: LLM, goal: str, docs: DocumentSearch, history: Sequence[Message] = ()
) -> str:
    def ask_refunds(llm: LLM, task: str) -> str:
        return refund_subagent(llm, task, docs)

    specialists = [
        _as_tool(
            llm, order_subagent, "ask_orders", "Ask about the status of an order."
        ),
        _as_tool(
            llm,
            ask_refunds,
            "ask_refunds",
            "Ask about refund and cancellation rules. Cannot look up orders.",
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
