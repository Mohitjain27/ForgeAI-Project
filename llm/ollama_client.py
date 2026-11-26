"""Ollama client implementation for local models."""
from typing import List, Optional
import httpx

from llm.base import LLMClient, Message, LLMError, LLMConnectionError, LLMTimeoutError
from utils.logging_setup import logger

class OllamaClient(LLMClient):
    """Ollama API client communicating over HTTP."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen2.5:7b-instruct", timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def is_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            with httpx.Client(timeout=5.0) as client:
                res = client.get(f"{self.base_url}/api/version")
                return res.status_code == 200
        except Exception:
            logger.warning(
                f"[WARNING] Ollama is not reachable at {self.base_url}. "
                f"Please ensure Ollama is installed and running ('ollama serve')."
            )
            return False

    def check_model_available(self, model: Optional[str] = None) -> bool:
        """Check if model exists in Ollama's local tags."""
        target_model = model or self.model
        try:
            with httpx.Client(timeout=5.0) as client:
                res = client.get(f"{self.base_url}/api/tags")
                if res.status_code == 200:
                    tags_data = res.json()
                    models = [m.get("name", "") for m in tags_data.get("models", [])]
                    # Check exact match or prefix match (e.g., qwen2.5:7b-instruct vs qwen2.5:7b-instruct:latest)
                    found = any(m == target_model or m.startswith(f"{target_model}:") or target_model.startswith(m) for m in models)
                    if not found:
                        logger.warning(
                            f"[WARNING] Model '{target_model}' not found in Ollama.\n"
                            f"To pull it, run: 'ollama pull {target_model}'"
                        )
                    return found
        except Exception as e:
            logger.warning(f"[WARNING] Failed to query Ollama models: {e}")
        return False

    def generate(self, messages: List[Message], temperature: float = 0.0, max_tokens: int = 2048) -> str:
        """Generate response from Ollama chat endpoint."""
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.post(url, json=payload)
                if res.status_code == 404:
                    raise LLMError(
                        f"Model '{self.model}' not found in Ollama.\n"
                        f"Execute: 'ollama pull {self.model}'"
                    )
                res.raise_for_status()
                data = res.json()
                content = data.get("message", {}).get("content", "")
                return content
        except httpx.ConnectError as e:
            raise LLMConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. Is Ollama running?\n"
                f"Start it with 'ollama serve' or check connection: {e}"
            ) from e
        except httpx.TimeoutException as e:
            raise LLMTimeoutError(
                f"Ollama request timed out after {self.timeout}s for model '{self.model}'."
            ) from e
        except LLMError:
            raise
        except Exception as e:
            raise LLMError(f"Unexpected error communicating with Ollama: {e}") from e

