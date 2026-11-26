"""Schemas for failure diagnosis, optimizer changes, and honest final reporting."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

class FailureCategory(str, Enum):
    RETRIEVAL_MISS = "RETRIEVAL_MISS"
    PROMPT_DEFECT = "PROMPT_DEFECT"
    HALLUCINATION = "HALLUCINATION"
    WRONG_REFUSAL = "WRONG_REFUSAL"

class FailureDiagnosis(BaseModel):
    eval_id: str
    category: FailureCategory
    subcategory: str
    rationale: str

class ChangeRecord(BaseModel):
    component: str  # e.g., "retrieval.top_k", "prompt_sections.grounding"
    old: Any
    new: Any
    reason: str
    addresses: List[str] = Field(default_factory=list)  # eval_ids targeted

class IterationLog(BaseModel):
    iteration: int
    score: float
    passed: int
    total: int
    category_scores: Dict[str, float]
    failure_counts: Dict[str, int]
    changes: List[ChangeRecord] = Field(default_factory=list)
    score_before: float
    accepted: bool
    note: str

class FinalReport(BaseModel):
    agent_name: str
    baseline_score: float
    final_score: float
    pass_rate: float
    passed: int
    total: int
    category_scores: Dict[str, float]
    failure_counts: Dict[str, int]
    iterations: List[IterationLog] = Field(default_factory=list)
    remaining_failures: List[Dict[str, Any]] = Field(default_factory=list)
    unsupported_requirements: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    generator_model: str
    judge_model: str
    duration_seconds: float
    # ── Stretch goal fields (optional — present only when feature is enabled) ──
    tournament_comparison: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Prompt tournament results: score comparison across candidate prompts",
    )
    tournament_winner: Optional[str] = Field(
        default=None,
        description="Label of the winning prompt variant",
    )
    budget_summary: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Token/latency budget enforcement summary",
    )

