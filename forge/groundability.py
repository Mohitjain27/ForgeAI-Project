"""Groundability guard: assesses whether must-answer topics are grounded in evidence."""
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field

from config import BASE_DIR
from llm.base import LLMClient
from llm.structured import generate_structured
from rag.retriever import Retriever
from schemas.groundability import (
    Evidence,
    SupportStatus,
    TopicGroundability,
    GroundabilityReport,
)
from schemas.requirements import Requirements
from utils.logging_setup import logger

class TopicLLMVerdict(BaseModel):
    status: SupportStatus
    evidence: List[Evidence] = Field(default_factory=list)
    reason: str
    recommendation: str

def _load_groundability_prompt() -> str:
    prompt_path = BASE_DIR / "prompts" / "groundability.txt"
    if prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8").strip()
    return (
        "You are an expert AI Groundability Engineer. Assess whether the topic is substantiated "
        "by the retrieved evidence chunks. Output valid TopicLLMVerdict JSON."
    )

def assess_groundability(
    requirements: Requirements,
    retriever: Retriever,
    llm: LLMClient,
    output_file: Optional[Path] = None,
) -> GroundabilityReport:
    """
    Verify every must-answer topic against the knowledge base.
    Retrieval scores are the deterministic first signal; LLM verdict is second.
    Deterministic UNSUPPORTED cannot be upgraded without valid retrieved evidence.
    Unsupported topics are flagged and returned.
    """
    system_prompt = _load_groundability_prompt()
    topics_results: List[TopicGroundability] = []

    for topic in requirements.must_answer:
        # Step 1: Deterministic retrieval signal
        hits = retriever.retrieve(topic, top_k=4, similarity_threshold=0.0)

        max_score = hits[0][1] if hits else 0.0
        has_hits = len(hits) > 0

        # Step 2: Format evidence blocks
        evidence_blocks: List[str] = []
        for chunk, score in hits:
            evidence_blocks.append(
                f'<evidence document="{chunk.document}" page="{chunk.page}" '
                f'chunk_id="{chunk.chunk_id}" similarity="{score:.3f}">\n'
                f'{chunk.text}\n'
                f'</evidence>'
            )
        evidence_context = "\n\n".join(evidence_blocks) if evidence_blocks else "No evidence retrieved."

        # Step 3: LLM Evaluation
        user_prompt = (
            f"CANDIDATE TOPIC: {topic}\n"
            f"RETRIEVAL MAX SIMILARITY: {max_score:.3f}\n\n"
            f"RETRIEVED EVIDENCE:\n{evidence_context}\n\n"
            f"Evaluate whether the topic is SUPPORTED, PARTIALLY_SUPPORTED, or UNSUPPORTED."
        )

        llm_verdict = generate_structured(llm, TopicLLMVerdict, system_prompt, user_prompt)

        # Step 4: Deterministic reconciliation gate
        # If no hits or similarity score is extremely low (< 0.25), cannot be SUPPORTED
        status = llm_verdict.status
        reason = llm_verdict.reason

        if not has_hits or max_score < 0.25:
            if status != SupportStatus.UNSUPPORTED:
                logger.warning(
                    f"[WARNING] Overriding LLM verdict for '{topic}' from {status} to UNSUPPORTED "
                    f"due to weak retrieval score ({max_score:.3f})."
                )
            status = SupportStatus.UNSUPPORTED
            reason = (
                f"Knowledge base lacks adequate evidence (max similarity {max_score:.3f}). "
                f"Original reason: {llm_verdict.reason}"
            )
        elif max_score < 0.40 and status == SupportStatus.SUPPORTED:
            # Downgrade to partially supported if score is marginal
            status = SupportStatus.PARTIALLY_SUPPORTED
            reason = f"Marginal retrieval score ({max_score:.3f}); evidence only partially covers topic."

        # Filter evidence to only chunks that were actually retrieved
        valid_chunk_ids = {c.chunk_id for c, _ in hits}
        filtered_evidence = [ev for ev in llm_verdict.evidence if ev.chunk_id in valid_chunk_ids]

        topic_assessment = TopicGroundability(
            topic=topic,
            status=status,
            evidence=filtered_evidence,
            reason=reason,
            recommendation=llm_verdict.recommendation,
        )
        topics_results.append(topic_assessment)

        if status == SupportStatus.UNSUPPORTED:
            logger.warning(
                f"[WARNING] Topic '{topic}' is UNSUPPORTED. "
                f"Adding to agent refusal scope. Reason: {reason}"
            )

    report = GroundabilityReport.from_topics(topics_results)

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json(indent=2))
        logger.info(f"[INFO] Saved groundability report to {output_file}")

    return report

