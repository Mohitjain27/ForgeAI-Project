"""End-to-end RAG indexing and retrieval pipeline.

Render/memory safety:
  - RAGPipeline.__init__ does NOT create an EmbeddingEngine at construction time.
  - The EmbeddingEngine (and therefore fastembed/ONNX) is instantiated only when
    build_from_documents() or load_existing() is actually called.
  - A single shared EmbeddingEngine is reused across build and retrieval calls.
"""
from pathlib import Path
from typing import List, Optional

from documents.base import LoadedDocument
from rag.chunker import chunk_document
from utils.logging_setup import logger


class RAGPipeline:
    """Coordinates document chunking, embedding, vector storage, and retriever construction."""

    def __init__(self, embedding_engine=None):
        # Store the engine reference if provided; otherwise defer creation until needed.
        # This avoids instantiating EmbeddingEngine (and loading the pickle cache) at
        # import/startup time on Render.
        self._embedding_engine = embedding_engine

    @property
    def embedding_engine(self):
        """Return the shared EmbeddingEngine, creating it lazily on first access."""
        if self._embedding_engine is None:
            # Local import keeps this off the module-load critical path.
            from rag.embeddings import EmbeddingEngine  # noqa: PLC0415
            logger.info("[RENDER] Creating EmbeddingEngine (first pipeline use).")
            self._embedding_engine = EmbeddingEngine()
        return self._embedding_engine

    def build_from_documents(
        self,
        docs: List[LoadedDocument],
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        output_dir: Optional[Path] = None,
        top_k: int = 4,
        similarity_threshold: float = 0.5,
    ):
        """Chunk, embed, and index documents. Optionally persist to disk."""
        # Local imports so FAISSVectorStore / numpy / faiss stay unloaded until here.
        from rag.vector_store import FAISSVectorStore  # noqa: PLC0415
        from rag.retriever import Retriever  # noqa: PLC0415

        all_chunks = []
        for doc in docs:
            chunks = chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            all_chunks.extend(chunks)

        logger.info(f"[INFO] Chunked {len(docs)} documents into {len(all_chunks)} chunks.")

        if not all_chunks:
            logger.warning("[WARNING] No chunks generated from provided documents.")
            vector_store = FAISSVectorStore(dimension=384)
            if output_dir:
                vector_store.save(output_dir)
            return Retriever(
                vector_store=vector_store,
                embedding_engine=self.embedding_engine,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )

        texts = [c.text for c in all_chunks]
        embeddings = self.embedding_engine.embed_texts(texts)

        vector_store = FAISSVectorStore(dimension=embeddings.shape[1])
        vector_store.add(all_chunks, embeddings)

        if output_dir:
            vector_store.save(output_dir)

        # Release raw text strings and embedding arrays immediately
        del texts, embeddings
        import gc
        gc.collect()

        return Retriever(
            vector_store=vector_store,
            embedding_engine=self.embedding_engine,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

    def load_existing(
        self,
        kb_dir: Path,
        top_k: int = 4,
        similarity_threshold: float = 0.5,
    ):
        """Load an existing FAISS knowledge base from disk."""
        from rag.vector_store import FAISSVectorStore  # noqa: PLC0415
        from rag.retriever import Retriever  # noqa: PLC0415

        vector_store = FAISSVectorStore.load(kb_dir)
        return Retriever(
            vector_store=vector_store,
            embedding_engine=self.embedding_engine,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

