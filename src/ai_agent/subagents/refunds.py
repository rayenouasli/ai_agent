from ai_agent.harness.llm import LLM
from ai_agent.harness.loop import run_loop
from ai_agent.tools.refunds import GET_REFUND_POLICY

INSTRUCTIONS = (
    "You answer questions about refunds. Always read the policy with your tool "
    "and rely only on it. If the policy does not cover the case, say so. "
    "Reply in one or two sentences."
)


def refund_subagent(llm: LLM, task: str) -> str:
    return run_loop(
        llm, [GET_REFUND_POLICY], task, name="refunds", instructions=INSTRUCTIONS
    )
