"""Groundability assessment schemas."""
from enum import Enum
from typing import List
from pydantic import BaseModel, Field

class SupportStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"

class Evidence(BaseModel):
    document: str
    page: int
    chunk_id: str
    snippet: str

class TopicGroundability(BaseModel):
    topic: str
    status: SupportStatus
    evidence: List[Evidence] = Field(default_factory=list)
    reason: str
    recommendation: str

class GroundabilityReport(BaseModel):
    topics: List[TopicGroundability]
    supported_count: int = 0
    partially_supported_count: int = 0
    unsupported_count: int = 0
    overall_groundability_score: float = 0.0

    @classmethod
    def from_topics(cls, topics: List[TopicGroundability]) -> "GroundabilityReport":
        total = len(topics)
        if total == 0:
            return cls(topics=[], supported_count=0, partially_supported_count=0, unsupported_count=0, overall_groundability_score=1.0)
        
        supported = sum(1 for t in topics if t.status == SupportStatus.SUPPORTED)
        partially = sum(1 for t in topics if t.status == SupportStatus.PARTIALLY_SUPPORTED)
        unsupported = sum(1 for t in topics if t.status == SupportStatus.UNSUPPORTED)
        
        score = (supported * 1.0 + partially * 0.5) / total
        return cls(
            topics=topics,
            supported_count=supported,
            partially_supported_count=partially,
            unsupported_count=unsupported,
            overall_groundability_score=round(score, 3),
        )

