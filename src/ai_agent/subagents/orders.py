from ai_agent.harness.llm import LLM
from ai_agent.harness.loop import run_loop
from ai_agent.tools.orders import GET_ORDER


def order_subagent(llm: LLM, task: str) -> str:
    return run_loop(llm, [GET_ORDER], task)
