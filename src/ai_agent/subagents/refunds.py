from ai_agent.harness.llm import LLM
from ai_agent.harness.loop import run_loop
from ai_agent.rag.index import DocumentSearch
from ai_agent.tools.docs import search_docs_tool

INSTRUCTIONS = (
    "You answer questions about refunds and cancellations. Always search the "
    "policy documents and rely only on what they say. If they do not cover the "
    "case, say so. Reply in one or two sentences and cite the source of each "
    "rule, e.g. [refunds.md]."
)


def refund_subagent(llm: LLM, task: str, docs: DocumentSearch) -> str:
    return run_loop(
        llm, [search_docs_tool(docs)], task, name="refunds", instructions=INSTRUCTIONS
    )
