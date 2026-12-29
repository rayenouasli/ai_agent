import logging

from redis import RedisError

from ai_agent.harness.budget import BudgetedLLM, Limits
from ai_agent.harness.llm import LLM
from ai_agent.memory.session import Session
from ai_agent.supervisors.support import support_supervisor

log = logging.getLogger(__name__)


def handle_request(
    llm: LLM,
    request: str,
    limits: Limits = Limits(),
    session: Session | None = None,
) -> str:
    if not request.strip():
        raise ValueError("Empty request")
    history = session.load() if session else []
    budget = BudgetedLLM(llm, limits)  # a fresh budget for every request
    try:
        answer = support_supervisor(budget, request, history)
    finally:  # also logged when the request fails
        log.info(
            "[request] %d LLM call(s), %d tokens, %.1fs",
            budget.calls,
            budget.tokens,
            budget.seconds,
        )
    if session:
        try:
            session.save(request, answer)
        except RedisError as error:  # the answer is paid for: still return it
            log.warning("[request] answer not saved to the session: %s", error)
    return answer
