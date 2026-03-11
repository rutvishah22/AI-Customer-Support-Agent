"""
RAG pipeline: document ingestion, chunking, embedding & retrieval via ChromaDB.
"""
import os
import re
from pathlib import Path
from typing import List

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from core.config import settings


class RAGService:
    """Manages the knowledge-base vector store."""

    def __init__(self):
        self._client: chromadb.ClientAPI | None = None
        self._collection = None
        self._embedding_fn = None

    # ── Startup initialisation ───────────────────────────────────────────
    def initialize(self):
        """Load markdown docs, chunk, embed and store in ChromaDB (in-memory)."""
        print("[RAG] Initialising embedding model …")
        self._embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=settings.EMBEDDING_MODEL,
        )

        self._client = chromadb.Client()            # ephemeral in-memory store
        self._collection = self._client.get_or_create_collection(
            name="knowledge_base",
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        docs, metas, ids = self._load_and_chunk()
        if docs:
            self._collection.add(documents=docs, metadatas=metas, ids=ids)
        print(f"[RAG] Indexed {len(docs)} chunks from knowledge base.")

    # ── Query ────────────────────────────────────────────────────────────
    def query(self, text: str) -> dict:
        """Return top-K relevant chunks with a confidence score."""
        results = self._collection.query(
            query_texts=[text],
            n_results=settings.TOP_K,
        )

        documents: list[dict] = []
        distances = results.get("distances", [[]])[0]
        contents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        for content, meta, dist in zip(contents, metadatas, distances):
            # ChromaDB cosine distance ∈ [0, 2]; convert to similarity
            similarity = 1 - (dist / 2)
            documents.append({
                "content": content,
                "source": meta.get("source", "unknown"),
                "similarity": round(similarity, 3),
            })

        avg_confidence = (
            round(sum(d["similarity"] for d in documents) / len(documents), 3)
            if documents
            else 0.0
        )

        return {"documents": documents, "confidence": avg_confidence}

    # ── Internal helpers ─────────────────────────────────────────────────
    def _load_and_chunk(self) -> tuple[List[str], List[dict], List[str]]:
        """Read every .md file in the knowledge base dir and split into chunks."""
        kb_dir = settings.KNOWLEDGE_BASE_DIR
        if not kb_dir.exists():
            print(f"[RAG] WARNING – knowledge base directory not found: {kb_dir}")
            return [], [], []

        all_docs, all_metas, all_ids = [], [], []
        chunk_id = 0

        for md_file in sorted(kb_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            source_name = md_file.name
            chunks = self._split_into_chunks(text)

            for chunk in chunks:
                chunk = chunk.strip()
                if len(chunk) < 20:          # skip trivially short fragments
                    continue
                all_docs.append(chunk)
                all_metas.append({"source": source_name})
                all_ids.append(f"chunk_{chunk_id}")
                chunk_id += 1

        return all_docs, all_metas, all_ids

    @staticmethod
    def _split_into_chunks(text: str) -> List[str]:
        """Split markdown text by headers first, then by character length."""
        # Split on markdown headers (## or ###)
        sections = re.split(r"\n(?=#{1,3}\s)", text)
        chunks: List[str] = []

        for section in sections:
            section = section.strip()
            if not section:
                continue
            # If section is short enough, keep it whole
            if len(section) <= settings.CHUNK_SIZE:
                chunks.append(section)
            else:
                # Further split long sections by fixed window
                start = 0
                while start < len(section):
                    end = start + settings.CHUNK_SIZE
                    chunks.append(section[start:end])
                    start = end - settings.CHUNK_OVERLAP
        return chunks
