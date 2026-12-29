import logging

from ai_agent.harness.budget import BudgetedLLM, Limits
from ai_agent.harness.llm import LLM
from ai_agent.supervisors.support import support_supervisor

log = logging.getLogger(__name__)


def handle_request(llm: LLM, request: str, limits: Limits = Limits()) -> str:
    if not request.strip():
        raise ValueError("Empty request")
    budget = BudgetedLLM(llm, limits)  # a fresh budget for every request
    try:
        return support_supervisor(budget, request)
    finally:  # also logged when the request fails
        log.info(
            "[request] %d LLM call(s), %d tokens, %.1fs",
            budget.calls,
            budget.tokens,
            budget.seconds,
        )
