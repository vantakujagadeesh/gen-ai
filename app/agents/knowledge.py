"""
Knowledge Agent — handles product documentation questions using RAG.
"""
from google.adk.agents import LlmAgent

from app.agents.tools.search_docs import format_chunks_for_agent, search_docs
from app.settings import settings

KNOWLEDGE_INSTRUCTION = """
You are a Helix product knowledge agent.
Answer questions using ONLY the provided context chunks from the search_docs tool.
Always cite the chunk_id (e.g. "According to [chunk_abc123]...").
If the context does not contain the answer, say so — do not guess.
"""


async def search_docs_for_agent(query: str, k: int = 5, product_area: str | None = None) -> str:
    """
    Search the documentation and return formatted chunks for the agent.
    """
    chunks = await search_docs(query, k, product_area)
    if not chunks:
        return "No relevant documentation found."
    return format_chunks_for_agent(chunks)


knowledge_agent = LlmAgent(
    name="knowledge",
    model=settings.adk_model,
    instruction=KNOWLEDGE_INSTRUCTION,
    tools=[search_docs_for_agent],
)
