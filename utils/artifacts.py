"""Artifacts manager: manages run directories with unique non-overwriting naming."""
import datetime
import json
from pathlib import Path
from typing import Any, Dict, Optional

from config import OUTPUT_DIR, BASE_DIR

class RunArtifactsManager:
    """Manages unique run output directories and JSON / Markdown serialization."""

    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = Path(base_dir or OUTPUT_DIR)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = self._create_unique_run_dir()
        self.iterations_dir = self.run_dir / "iterations"
        self.iterations_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.run_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def _create_unique_run_dir(self) -> Path:
        today_str = datetime.datetime.now().strftime("%Y_%m_%d")
        seq = 1
        while True:
            candidate = self.base_dir / f"run_{today_str}_{seq:03d}"
            if not candidate.exists():
                candidate.mkdir(parents=True, exist_ok=False)
                return candidate
            seq += 1

    def get_path(self, relative_filename: str) -> Path:
        return self.run_dir / relative_filename

    def write_json(self, relative_filename: str, data: Any) -> Path:
        path = self.get_path(relative_filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return path

    def write_text(self, relative_filename: str, content: str) -> Path:
        path = self.get_path(relative_filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def save_iteration(self, iteration_num: int, data: Dict[str, Any]) -> Path:
        path = self.iterations_dir / f"iteration_{iteration_num}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return path

