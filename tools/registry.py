"""Tool Registry: registration, deterministic pre-filtering, and validation."""
from typing import Dict, List, Optional
import pandas as pd

from documents.base import LoadedDocument
from tools.base import BaseTool
from tools.calculator import CalculatorTool
from tools.csv_lookup import CSVLookupTool
from tools.current_date import CurrentDateTool
from tools.weather import WeatherTool
from utils.logging_setup import logger

class ToolRegistry:
    """Manages available tools, validation, and deterministic pre-filtering."""

    def __init__(self, dataframes: Optional[Dict[str, pd.DataFrame]] = None):
        self._tools: Dict[str, BaseTool] = {}
        # Register standard default tools
        self.register(CalculatorTool())
        self.register(CSVLookupTool(dataframes=dataframes))
        self.register(CurrentDateTool())
        self.register(WeatherTool())

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_tools(self) -> List[BaseTool]:
        return list(self._tools.values())

    def validate_tool_selection(self, selected_names: List[str]) -> List[str]:
        """Validate that all selected tool names exist in the registry. Raises ValueError if unknown."""
        for name in selected_names:
            if name not in self._tools:
                raise ValueError(
                    f"Unknown tool '{name}' in selection. Registered tools: {list(self._tools.keys())}"
                )
        return selected_names

    def deterministic_prefilter(
        self,
        brief: str,
        must_answer: List[str],
        capabilities: List[str],
        documents: List[LoadedDocument],
    ) -> List[str]:
        """
        Deterministic pre-filter based on tool keywords, use_when triggers, and document types.
        Prevents attaching irrelevant tools (e.g. Weather to general queries).
        """
        context_text = f"{brief} {' '.join(must_answer)} {' '.join(capabilities)}".lower()
        candidates: List[str] = []

        # Check if CSV documents exist
        has_csv = any(d.document_type == "csv" for d in documents)

        for name, tool in self._tools.items():
            # CSV lookup triggers if CSV files exist and tabular terms mentioned
            if name == "csv_lookup":
                if has_csv or any(kw in context_text for kw in ["csv", "parts", "part number", "catalog", "table"]):
                    candidates.append(name)
                continue

            # Check keyword match
            if any(kw in context_text for kw in tool.keywords):
                candidates.append(name)

        logger.info(f"[INFO] Deterministic tool pre-filter selected candidates: {candidates}")
        return candidates
