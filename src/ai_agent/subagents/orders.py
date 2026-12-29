from ai_agent.harness.llm import LLM
from ai_agent.harness.loop import run_loop
from ai_agent.tools.orders import GET_ORDER

INSTRUCTIONS = (
    "You look up orders. Always use your tool and never guess a status. "
    "If the order ID is missing, say that you need it. "
    "Reply in one or two sentences."
)


def order_subagent(llm: LLM, task: str) -> str:
    return run_loop(llm, [GET_ORDER], task, name="orders", instructions=INSTRUCTIONS)
