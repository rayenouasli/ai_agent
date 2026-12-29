from ai_agent.harness.llm import LLM
from ai_agent.supervisors.support import support_supervisor


def handle_request(llm: LLM, request: str) -> str:
    if not request.strip():
        raise ValueError("Empty request")
    return support_supervisor(llm, request)
