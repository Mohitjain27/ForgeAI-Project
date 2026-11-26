"""CSV lookup tool for structured tabular queries on loaded DataFrames."""
from typing import Any, Dict, List, Optional
import pandas as pd

from tools.base import BaseTool

class CSVLookupTool(BaseTool):
    name = "csv_lookup"
    description = "Searches and filters structured CSV data tables by column and value with row capping."
    input_schema = {
        "type": "object",
        "properties": {
            "table_name": {"type": "string", "description": "Name of the CSV table file"},
            "filter_column": {"type": "string", "description": "Column name to filter on"},
            "filter_value": {"type": "string", "description": "Value or substring to match"},
            "columns": {"type": "array", "items": {"type": "string"}, "description": "Specific columns to return"},
            "limit": {"type": "integer", "description": "Maximum number of rows to return (max 50)", "default": 10}
        },
        "required": ["table_name"],
    }
    output_schema = {
        "type": "object",
        "properties": {
            "rows": {"type": "array", "items": {"type": "object"}},
            "total_matches": {"type": "integer"},
            "columns": {"type": "array", "items": {"type": "string"}},
            "error": {"type": ["string", "null"]}
        }
    }
    use_when = "Lookup structured records, inventories, parts, catalogues, pricing tables from CSV files."
    keywords = ["csv", "table", "catalog", "inventory", "lookup", "spare parts", "vendor records", "part number"]

    def __init__(self, dataframes: Optional[Dict[str, pd.DataFrame]] = None):
        self.dataframes = dataframes or {}

    def register_dataframe(self, name: str, df: pd.DataFrame) -> None:
        self.dataframes[name] = df

    def execute(
        self,
        table_name: str = "",
        filter_column: Optional[str] = None,
        filter_value: Optional[str] = None,
        columns: Optional[List[str]] = None,
        limit: int = 10,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # Locate table (exact match or basename)
        target_df: Optional[pd.DataFrame] = None
        for name, df in self.dataframes.items():
            if name == table_name or name.endswith(f"/{table_name}") or table_name in name:
                target_df = df
                break

        if target_df is None:
            available = list(self.dataframes.keys())
            return {
                "rows": [],
                "total_matches": 0,
                "columns": [],
                "error": f"Table '{table_name}' not found. Available tables: {available}",
            }

        filtered = target_df.copy()

        if filter_column and filter_value:
            if filter_column not in filtered.columns:
                return {
                    "rows": [],
                    "total_matches": 0,
                    "columns": list(filtered.columns),
                    "error": f"Column '{filter_column}' not found in table. Available columns: {list(filtered.columns)}",
                }
            val_str = str(filter_value).strip().lower()
            filtered = filtered[
                filtered[filter_column].astype(str).str.lower().str.contains(val_str, na=False)
            ]

        total_matches = len(filtered)
        limit = min(max(1, limit), 50)  # Row cap between 1 and 50
        sliced = filtered.head(limit)

        if columns:
            valid_cols = [c for c in columns if c in sliced.columns]
            if valid_cols:
                sliced = sliced[valid_cols]

        return {
            "rows": sliced.to_dict(orient="records"),
            "total_matches": total_matches,
            "columns": list(sliced.columns),
            "error": None,
        }
