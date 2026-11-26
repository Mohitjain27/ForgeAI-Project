"""Judge and evaluation result schemas."""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

class JudgeResult(BaseModel):
    eval_id: str
    correctness: float = Field(ge=0.0, le=1.0)
    groundedness: float = Field(ge=0.0, le=1.0)
    citation_valid: Optional[bool] = None
    refusal_correct: Optional[bool] = None
    overall_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    reason: str
    judge_error: bool = False

class Scorecard(BaseModel):
    run_id: str
    overall_score: float
    pass_rate: float
    passed_count: int
    total_count: int
    category_scores: Dict[str, float]
    results: List[JudgeResult]

