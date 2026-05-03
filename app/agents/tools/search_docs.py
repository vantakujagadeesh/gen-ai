"""
search_docs tool — used by KnowledgeAgent.

Queries the vector store for relevant documentation chunks.
Returns chunk IDs, scores, and content so the agent can cite sources.
"""
from dataclasses import dataclass

import chromadb
import google.generativeai as genai

from app.settings import settings


@dataclass
class DocChunk:
    chunk_id: str
    score: float
    content: str
    metadata: dict  # e.g. {"product_area": "security", "source": "deploy-keys.md"}


def embed_query(query: str) -> list[float]:
    """Embed a query using Google's text-embedding-004 model."""
    genai.configure(api_key=settings.google_api_key)
    result = genai.embed_content(
        model="models/text-embedding-004",
        content=query,
        task_type="retrieval_query",
    )
    return result["embedding"]


async def search_docs(query: str, k: int = 5, product_area: str | None = None) -> list[DocChunk]:
    """
    Search the vector store for top-k relevant chunks.

    Args:
        query: natural language query from the user
        k: number of chunks to return
        product_area: optional metadata filter (e.g. "security", "ci-cd")

    Returns:
        List of DocChunk ordered by descending similarity score.
    """
    query_embedding = embed_query(query)

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    collection = client.get_collection(name="helix_docs")

    where = {"product_area": product_area} if product_area else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        where=where,
    )

    chunks = []
    for chunk_id, distance, doc, meta in zip(
        results["ids"][0],
        results["distances"][0],
        results["documents"][0],
        results["metadatas"][0],
    ):
        chunks.append(DocChunk(
            chunk_id=chunk_id,
            score=round(1 - distance, 4),
            content=doc,
            metadata=meta,
        ))

    return sorted(chunks, key=lambda c: c.score, reverse=True)


def format_chunks_for_agent(chunks: list[DocChunk]) -> str:
    """Format chunks for the agent with citations."""
    parts = []
    for chunk in chunks:
        parts.append(
            f"[{chunk.chunk_id}] (score: {chunk.score:.2f}, source: {chunk.metadata.get('source')})\n"
            f"{chunk.content}"
        )
    return "\n\n---\n\n".join(parts)
