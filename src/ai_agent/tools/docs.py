from ai_agent.harness.tool import Tool
from ai_agent.rag.index import DocumentSearch


def search_docs_tool(docs: DocumentSearch) -> Tool:
    def search_docs(query: str) -> str:
        chunks = docs.search(query)
        if not chunks:  # search by meaning always finds something, if indexed
            raise RuntimeError("No documents indexed. Run: python -m ai_agent.rag")
        return "\n\n".join(f"[{c.source}] {c.heading}\n{c.text}" for c in chunks)

    return Tool(
        name="search_docs",
        description="Search the company's policy documents. Returns the closest "
        "sections, each starting with its [source]. They may not all be relevant.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        run=search_docs,
    )
