"""
RAG ingest CLI.

Usage:
    python -m app.rag.ingest --path docs/
    python -m app.rag.ingest --path docs/ --chunk-size 512 --chunk-overlap 64

Reads markdown files, chunks them, embeds, and writes to the vector store.
"""
import argparse
import asyncio
import hashlib
import re
from pathlib import Path

import chromadb
import google.generativeai as genai
import yaml

from app.settings import settings


def chunk_markdown(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """
    Split markdown text into overlapping chunks using heading-aware strategy.
    First splits on ##/### headings, then sub-chunks long sections by sentence.
    """
    def chunk_sentences(text: str, max_chars: int = chunk_size, overlap_sentences: int = 1) -> list[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks, current, current_len = [], [], 0
        for sentence in sentences:
            if current_len + len(sentence) > max_chars and current:
                chunks.append(" ".join(current))
                current = current[-overlap_sentences:]
                current_len = sum(len(s) for s in current)
            current.append(sentence)
            current_len += len(sentence)
        if current:
            chunks.append(" ".join(current))
        return chunks

    sections = re.split(r'\n(?=#{2,3} )', text)
    chunks = []
    for section in sections:
        if len(section.strip()) <= chunk_size:
            chunks.append(section.strip())
        else:
            chunks.extend(chunk_sentences(section, max_chars=chunk_size))
    return [c for c in chunks if c.strip()]


def extract_metadata(file_path: Path, text: str) -> tuple[dict, str]:
    """
    Extract metadata from a markdown file's frontmatter.
    Returns (metadata_dict, body_without_frontmatter).
    """
    match = re.match(r'^---\n(.*?)\n---\n', text, re.DOTALL)
    if not match:
        return {}, text
    metadata = yaml.safe_load(match.group(1)) or {}
    metadata["source"] = file_path.name
    body = text[match.end():]
    return metadata, body


def make_chunk_id(file_path: str, chunk_index: int) -> str:
    """Generate a stable, deterministic chunk ID."""
    raw = f"{file_path}::{chunk_index}"
    return "chunk_" + hashlib.sha256(raw.encode()).hexdigest()[:16]


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using Google's text-embedding-004 model."""
    genai.configure(api_key=settings.google_api_key)
    result = genai.embed_content(
        model="models/text-embedding-004",
        content=texts,
        task_type="retrieval_document",
    )
    return result["embedding"]


async def ingest_directory(docs_path: Path, chunk_size: int, chunk_overlap: int) -> None:
    """Walk docs_path, chunk and embed every .md file, upsert into ChromaDB."""
    md_files = list(docs_path.rglob("*.md"))
    print(f"Found {len(md_files)} markdown files in {docs_path}")

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    collection = client.get_or_create_collection(
        name="helix_docs",
        metadata={"hnsw:space": "cosine"},
    )

    all_ids = []
    all_embeddings = []
    all_documents = []
    all_metadatas = []

    for file_path in md_files:
        text = file_path.read_text(encoding="utf-8")
        metadata, body = extract_metadata(file_path, text)
        chunks = chunk_markdown(body, chunk_size, chunk_overlap)
        print(f"  {file_path.name}: {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            chunk_id = make_chunk_id(str(file_path), i)
            all_ids.append(chunk_id)
            all_documents.append(chunk)
            all_metadatas.append(metadata)

    if all_documents:
        print(f"Embedding {len(all_documents)} chunks...")
        embeddings = embed_texts(all_documents)
        all_embeddings.extend(embeddings)

        print("Upserting into ChromaDB...")
        collection.upsert(
            ids=all_ids,
            embeddings=all_embeddings,
            documents=all_documents,
            metadatas=all_metadatas,
        )

    print("Ingest complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest docs into the vector store")
    parser.add_argument("--path", type=Path, required=True, help="Directory containing .md files")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    args = parser.parse_args()

    asyncio.run(ingest_directory(args.path, args.chunk_size, args.chunk_overlap))


if __name__ == "__main__":
    main()
