"""Requirements schema for ForgeAI intake."""
from typing import List
from pydantic import BaseModel, Field, field_validator

class ClarificationItem(BaseModel):
    question: str
    answer: str

class Requirements(BaseModel):
    agent_name: str
    purpose: str
    audience: List[str] = Field(default_factory=list)
    tone: str = "professional"
    scope: List[str] = Field(default_factory=list)
    must_answer: List[str] = Field(default_factory=list)
    must_refuse: List[str] = Field(default_factory=list)
    citation_required: bool = True
    required_capabilities: List[str] = Field(default_factory=list)
    clarifications: List[ClarificationItem] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)

    @field_validator("clarifications", mode="after")
    @classmethod
    def validate_clarifications_count(cls, v: List[ClarificationItem]) -> List[ClarificationItem]:
        # Enforce cap of at most 5 clarifications
        if len(v) > 5:
            return v[:5]
        return v

    @field_validator(
        "audience",
        "scope",
        "must_answer",
        "must_refuse",
        "required_capabilities",
        "assumptions",
        mode="after"
    )
    @classmethod
    def strip_blank_items(cls, v: List[str]) -> List[str]:
        """Strip blank or whitespace-only list items."""
        return [item.strip() for item in v if item and item.strip()]
