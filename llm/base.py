"""Base interfaces and exceptions for LLM interactions."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class Message:
    role: str  # "system", "user", "assistant"
    content: str

class LLMError(Exception):
    """Base exception for all LLM errors."""
    pass

class LLMConnectionError(LLMError):
    """Raised when the LLM service is unreachable."""
    pass

class LLMTimeoutError(LLMError):
    """Raised when an LLM call times out."""
    pass

class StructuredOutputError(LLMError):
    """Raised when the LLM repeatedly fails to produce valid structured output."""
    pass

class LLMClient(ABC):
    """Abstract base class for provider-agnostic LLM clients."""

    @abstractmethod
    def generate(self, messages: List[Message], temperature: float = 0.0, max_tokens: int = 2048) -> str:
        """Generate a completion for the given message history."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the LLM backend is reachable."""
        pass

    @abstractmethod
    def check_model_available(self, model: Optional[str] = None) -> bool:
        """Check if a specific model is pulled and ready to serve."""
        pass

