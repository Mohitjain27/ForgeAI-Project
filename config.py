"""Configuration management for ForgeAI."""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

GENERATOR_MODEL: str = os.getenv("FORGE_GENERATOR_MODEL", "qwen2.5:7b-instruct")
JUDGE_MODEL: str = os.getenv("FORGE_JUDGE_MODEL", "llama3.1:8b")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

TEMPERATURE: float = float(os.getenv("FORGE_TEMPERATURE", "0.0"))
EVAL_GEN_TEMPERATURE: float = float(os.getenv("FORGE_EVAL_GEN_TEMPERATURE", "0.3"))
TIMEOUT: int = int(os.getenv("FORGE_TIMEOUT", "60"))

# Iteration semantics: iteration 0 = baseline evaluation, followed by up to 3 repair attempts (at most 4 full eval runs)
MAX_ITERATIONS: int = int(os.getenv("FORGE_MAX_ITERATIONS", "3"))
PASS_THRESHOLD: float = float(os.getenv("FORGE_PASS_THRESHOLD", "0.85"))

OUTPUT_DIR: Path = Path(os.getenv("FORGE_OUTPUT_DIR", str(BASE_DIR / "outputs")))
LOG_LEVEL: str = os.getenv("FORGE_LOG_LEVEL", "INFO")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

