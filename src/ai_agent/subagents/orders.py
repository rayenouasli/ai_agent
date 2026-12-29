from ai_agent.harness.llm import LLM
from ai_agent.harness.loop import run_loop
from ai_agent.tools.orders import get_order


def order_subagent(llm: LLM, task: str) -> str:
    return run_loop(llm, {"get_order": get_order}, task)
