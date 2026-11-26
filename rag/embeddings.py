"""Embedding generator backed by fastembed (ONNX, no PyTorch) with persistent disk caching.

Memory footprint: ~80 MB total vs ~500 MB for sentence-transformers+torch.
Public API (embed_texts / embed_query) is identical to the old implementation.

Render/memory safety:
  - fastembed and numpy are imported lazily – only when embeddings are first requested.
  - _GLOBAL_MODELS enforces a single TextEmbedding instance per model name so the
    ONNX runtime is never loaded more than once per process.
  - EmbeddingEngine.__init__ does NO heavy work: it only resolves path strings and
    loads the tiny pickle cache from disk. The ONNX model stays unloaded until the
    first call to embed_texts() or embed_query().
"""
import hashlib
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

# numpy is imported lazily inside methods to avoid ~20 MB RSS at import time on Render.
# Type-checking stub so IDEs still understand return types.
if TYPE_CHECKING:
    import numpy as np

from config import EMBEDDING_MODEL, BASE_DIR
from utils.logging_setup import logger

# ---------------------------------------------------------------------------
# Global single-instance model registry
# ---------------------------------------------------------------------------
# Keyed by model_name string -> fastembed.TextEmbedding instance.
# Only one instance per model is ever created across the whole process lifetime,
# even if multiple EmbeddingEngine objects are constructed (e.g. pipeline + retriever).
_GLOBAL_MODELS: Dict[str, object] = {}


def _get_numpy():
    """Return numpy, importing it on first call (lazy)."""
    import numpy as _np  # noqa: PLC0415
    return _np


class EmbeddingEngine:
    """
    Manages fastembed ONNX embedding generation and persistent disk caching.

    Heavy objects (numpy arrays, ONNX model) are created only on first use,
    not at construction time, keeping Render's idle RSS well below 512 MB.
    """

    # Map HuggingFace model names -> fastembed model identifiers
    _MODEL_MAP: Dict[str, str] = {
        "all-MiniLM-L6-v2": "BAAI/bge-small-en-v1.5",  # 384-dim, ~24 MB ONNX
        "BAAI/bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
    }

    def __init__(self, model_name: str = EMBEDDING_MODEL, cache_dir: Optional[Path] = None):
        # ── Lightweight init only ──────────────────────────────────────────
        # No numpy, no fastembed, no ONNX runtime loaded here.
        self.model_name = model_name
        self.cache_dir = cache_dir or (BASE_DIR / ".cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / f"embeddings_cache_{self._sanitize_name(model_name)}.pkl"
        # Disk cache is a small dict of sha256 -> float32 vector; loaded eagerly
        # because it is just a pickle read – no ML libraries involved.
        self._cache: dict = self._load_cache()

    def _sanitize_name(self, name: str) -> str:
        return name.replace("/", "_").replace(":", "_").replace("-", "_")

    def _load_cache(self) -> dict:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                logger.warning(f"[WARNING] Failed to load embeddings cache: {e}. Starting fresh.")
        return {}

    def _save_cache(self) -> None:
        try:
            with open(self.cache_file, "wb") as f:
                pickle.dump(self._cache, f)
        except Exception as e:
            logger.warning(f"[WARNING] Failed to write embeddings cache: {e}")

    @property
    def model(self):
        """
        Lazy-load fastembed TextEmbedding on first access.

        Uses _GLOBAL_MODELS to guarantee only ONE instance per model name exists
        in the process, regardless of how many EmbeddingEngine objects are created.
        Logs clearly so Render logs show exactly when RAM consumption rises.
        """
        global _GLOBAL_MODELS
        if self.model_name not in _GLOBAL_MODELS:
            # Heavy import: ONNX runtime + fastembed (~80 MB RSS spike)
            fe_model_name = self._MODEL_MAP.get(self.model_name, self.model_name)
            try:
                from fastembed import TextEmbedding  # type: ignore  # noqa: PLC0415

                logger.info(
                    f"[RENDER] Loading fastembed ONNX model '{fe_model_name}' into memory "
                    f"(first use – this is the only load event)."
                )
                _GLOBAL_MODELS[self.model_name] = TextEmbedding(model_name=fe_model_name)
                logger.info(f"[RENDER] fastembed model '{fe_model_name}' loaded and cached globally.")
            except ImportError:
                # Local dev fallback only if fastembed is not installed in local venv
                logger.warning(
                    f"[WARNING] fastembed not found in environment; falling back to sentence-transformers for local dev."
                )
                from sentence_transformers import SentenceTransformer  # type: ignore  # noqa: PLC0415
                try:
                    _GLOBAL_MODELS[self.model_name] = SentenceTransformer(self.model_name, local_files_only=True)
                except Exception:
                    _GLOBAL_MODELS[self.model_name] = SentenceTransformer(self.model_name)
        return _GLOBAL_MODELS[self.model_name]

    def embed_texts(self, texts: List[str]):
        """Embed a list of texts, returning L2-normalised float32 vectors."""
        np = _get_numpy()

        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        results: List[Optional[object]] = [None] * len(texts)
        uncached_indices: List[int] = []
        uncached_texts: List[str] = []

        for idx, text in enumerate(texts):
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if text_hash in self._cache:
                results[idx] = self._cache[text_hash]
            else:
                uncached_indices.append(idx)
                uncached_texts.append(text)

        if uncached_texts:
            if hasattr(self.model, "embed"):
                # fastembed returns a generator of numpy arrays (already normalised)
                raw_embeddings = list(self.model.embed(uncached_texts))
                raw_array = np.array(raw_embeddings, dtype=np.float32)
                del raw_embeddings
            else:
                # SentenceTransformer fallback
                raw_array = np.array(self.model.encode(uncached_texts, normalize_embeddings=True), dtype=np.float32)

            for local_i, global_i in enumerate(uncached_indices):
                text_hash = hashlib.sha256(texts[global_i].encode("utf-8")).hexdigest()
                self._cache[text_hash] = raw_array[local_i]
                results[global_i] = raw_array[local_i]

            self._save_cache()
            del raw_array
            import gc
            gc.collect()

        stacked = np.vstack(results)
        return stacked

    def embed_query(self, query: str):
        """Embed a single search query, returning a 1D float32 normalised vector."""
        vectors = self.embed_texts([query])
        return vectors[0]

