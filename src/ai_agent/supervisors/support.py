from ai_agent.harness.llm import LLM
from ai_agent.subagents.orders import order_subagent


def support_supervisor(llm: LLM, goal: str) -> str:
    # One subagent for now; planning and routing come with the architecture.
    return order_subagent(llm, goal)
