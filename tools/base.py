"""Base interface for agent tools in ForgeAI."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List

class BaseTool(ABC):
    """Abstract base tool with metadata and strict schema validation."""

    name: str
    description: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    use_when: str
    keywords: List[str]

    @abstractmethod
    def execute(self, **kwargs: Any) -> Dict[str, Any]:
        """Execute tool logic and return JSON-serializable dictionary."""
        pass

