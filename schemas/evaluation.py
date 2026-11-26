"""Evaluation schemas for ForgeAI auto-generated eval suites."""
from enum import Enum
from typing import List
from pydantic import BaseModel, Field, model_validator

class EvalCategory(str, Enum):
    answerable = "answerable"
    out_of_scope = "out_of_scope"
    ambiguous_edge = "ambiguous_edge"
    multi_document = "multi_document"

class ExpectedBehavior(str, Enum):
    answer = "answer"
    refuse = "refuse"
    clarify = "clarify"

class Grounding(BaseModel):
    document: str
    page: int
    chunk_id: str

class EvalCase(BaseModel):
    id: str
    category: EvalCategory
    question: str
    expected_behavior: ExpectedBehavior
    expected_facts: List[str] = Field(default_factory=list)
    grounding: List[Grounding] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_answerable_case(self) -> "EvalCase":
        if self.expected_behavior == ExpectedBehavior.answer:
            if not self.expected_facts:
                raise ValueError(
                    f"EvalCase '{self.id}' with expected_behavior='answer' must provide at least one expected fact."
                )
            if not self.grounding:
                raise ValueError(
                    f"EvalCase '{self.id}' with expected_behavior='answer' must provide grounding references."
                )
        return self

class EvalSet(BaseModel):
    cases: List[EvalCase]

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "EvalSet":
        ids = [c.id for c in self.cases]
        if len(ids) != len(set(ids)):
            duplicates = [cid for cid in ids if ids.count(cid) > 1]
            raise ValueError(f"Duplicate eval case IDs detected in EvalSet: {set(duplicates)}")
        return self

