from __future__ import annotations

from typing import Any, Callable

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document

import math

def _cosine(a: list[float], b: list[float]) -> float:
    mag_a = math.sqrt(_dot(a, a))
    mag_b = math.sqrt(_dot(b, b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return _dot(a, b) / (mag_a * mag_b)


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        # --- Switch to OpenAI embeddings ---
        # from .embeddings import OpenAIEmbedder
        # self._embedding_fn = embedding_fn or OpenAIEmbedder()
        
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        try:
            import chromadb  # noqa: F401

            # TODO: initialize chromadb client + collection
            self._use_chroma = True
        except Exception:
            self._use_chroma = False
            self._collection = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        # TODO: build a normalized stored record for one document
        return {
            "id": doc.id,
            "content": doc.content,
            "embedding": self._embedding_fn(doc.content),
            "metadata": dict(doc.metadata),
        }
    
    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        # TODO: run in-memory similarity search over provided records
        query_vec = self._embedding_fn(query)
        scored = [
            (_cosine(query_vec, rec["embedding"]), rec)
            for rec in records
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "id": rec["id"],
                "content": rec["content"],
                "score": score,
                "metadata": rec["metadata"],
            }
            for score, rec in scored[:top_k]
        ]

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        For ChromaDB: use collection.add(ids=[...], documents=[...], embeddings=[...])
        For in-memory: append dicts to self._store
        """
        # TODO: embed each doc and add to store
        if self._use_chroma:
            # self._collection.add(
            #     ids=[doc.id for doc in docs],
            #     documents=[doc.content for doc in docs],
            #     embeddings=[self._embedding_fn(doc.content) for doc in docs],
            #     metadatas=[dict(doc.metadata) for doc in docs],
            # )
            pass
        else:
            for doc in docs:
                self._store.append(self._make_record(doc))

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.

        For in-memory: compute dot product of query embedding vs all stored embeddings.
        """
        # TODO: embed query, compute similarities, return top_k
        if self._use_chroma:
            # query_vec = self._embedding_fn(query)
            # results = self._collection.query(
            #     query_embeddings=[query_vec],
            #     n_results=min(top_k, self._collection.count()),
            #     include=["documents", "distances", "metadatas"],
            # )
            # return [
            #     {
            #         "id": doc_id,
            #         "content": results["documents"][0][i],
            #         "score": 1.0 - results["distances"][0][i],
            #         "metadata": results["metadatas"][0][i] or {},
            #     }
            #     for i, doc_id in enumerate(results["ids"][0])
            # ]
            pass
 
        return self._search_records(query, self._store, top_k)

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        # TODO
        if self._use_chroma:
            # return self._collection.count()
            pass
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        # TODO: filter by metadata, then search among filtered chunks
        if metadata_filter is None:
            return self.search(query, top_k=top_k)
 
        if self._use_chroma:
            # query_vec = self._embedding_fn(query)
            # results = self._collection.query(
            #     query_embeddings=[query_vec],
            #     n_results=min(top_k, self._collection.count()),
            #     where=metadata_filter,
            #     include=["documents", "distances", "metadatas"],
            # )
            # return [
            #     {
            #         "id": doc_id,
            #         "content": results["documents"][0][i],
            #         "score": 1.0 - results["distances"][0][i],
            #         "metadata": results["metadatas"][0][i] or {},
            #     }
            #     for i, doc_id in enumerate(results["ids"][0])
            # ]
            pass
 
        filtered = [
            rec for rec in self._store
            if all(rec["metadata"].get(k) == v for k, v in metadata_filter.items())
        ]
        return self._search_records(query, filtered, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        # TODO: remove all stored chunks where metadata['doc_id'] == doc_id
        if self._use_chroma:
            # self._collection.delete(ids=[doc_id])
            # return True
            pass
 
        before = len(self._store)
        self._store = [rec for rec in self._store if rec["id"] != doc_id]
        return len(self._store) < before
