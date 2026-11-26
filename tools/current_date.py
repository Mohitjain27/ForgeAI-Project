"""Current date and time tool."""
from datetime import datetime, timezone
from typing import Any, Dict
from tools.base import BaseTool

class CurrentDateTool(BaseTool):
    name = "current_date"
    description = "Provides the current date, time, and day of the week."
    input_schema = {
        "type": "object",
        "properties": {}
    }
    output_schema = {
        "type": "object",
        "properties": {
            "date": {"type": "string"},
            "time": {"type": "string"},
            "day_of_week": {"type": "string"},
            "iso": {"type": "string"},
            "error": {"type": ["string", "null"]}
        }
    }
    use_when = "Determine the current date, day, month, year, or verify if a policy/document is current or expired."
    keywords = ["today", "current date", "now", "calendar", "time", "date check", "expiration"]

    def execute(self, **kwargs: Any) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        return {
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S UTC"),
            "day_of_week": now.strftime("%A"),
            "iso": now.isoformat(),
            "error": None,
        }

