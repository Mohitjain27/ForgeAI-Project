"""Critic: maps diagnosed failure categories to targeted atomic patches under strict fix map."""
from collections import Counter
from typing import List, Optional

from schemas.agent_definition import AgentDefinition
from schemas.report import ChangeRecord, FailureCategory, FailureDiagnosis
from utils.logging_setup import logger

def propose_targeted_patch(
    agent_def: AgentDefinition,
    diagnoses: List[FailureDiagnosis],
) -> Optional[ChangeRecord]:
    """
    Propose exactly ONE targeted, atomic patch based on the dominant failure category.
    Strictly adheres to the fix map:
    - RETRIEVAL_MISS -> retrieval params ONLY (top_k, threshold, chunk_size, overlap)
    - HALLUCINATION -> prompt_sections.grounding / citation ONLY
    - WRONG_REFUSAL -> prompt_sections.scope / refusal ONLY
    - PROMPT_DEFECT -> specific single prompt section ONLY
    Never touches unrelated config.
    """
    if not diagnoses:
        return None

    # Count categories to find primary bottleneck
    cat_counts = Counter(d.category for d in diagnoses)
    dominant_cat, count = cat_counts.most_common(1)[0]
    addressed_ids = [d.eval_id for d in diagnoses if d.category == dominant_cat]

    logger.info(f"[INFO] Critic targeting dominant failure: {dominant_cat} ({count} cases)")

    # 1. RETRIEVAL_MISS -> Patch retrieval params only
    if dominant_cat == FailureCategory.RETRIEVAL_MISS:
        # Check if top_k can be expanded
        if agent_def.retrieval.top_k < 7:
            old_k = agent_def.retrieval.top_k
            new_k = old_k + 2
            return ChangeRecord(
                component="retrieval.top_k",
                old=old_k,
                new=new_k,
                reason=f"Increase top_k from {old_k} to {new_k} to retrieve missed grounding chunks.",
                addresses=addressed_ids,
            )
        # Otherwise lower similarity threshold
        elif agent_def.retrieval.similarity_threshold > 0.35:
            old_th = agent_def.retrieval.similarity_threshold
            new_th = round(old_th - 0.10, 2)
            return ChangeRecord(
                component="retrieval.similarity_threshold",
                old=old_th,
                new=new_th,
                reason=f"Lower similarity threshold from {old_th} to {new_th} to capture borderline relevant hits.",
                addresses=addressed_ids,
            )
        # Otherwise adjust chunk overlap
        elif agent_def.retrieval.chunk_overlap < (agent_def.retrieval.chunk_size // 2):
            old_ov = agent_def.retrieval.chunk_overlap
            new_ov = old_ov + 30
            return ChangeRecord(
                component="retrieval.chunk_overlap",
                old=old_ov,
                new=new_ov,
                reason=f"Increase chunk overlap from {old_ov} to {new_ov} to prevent cutting sentences across boundaries.",
                addresses=addressed_ids,
            )

    # 2. HALLUCINATION -> Patch grounding / citation prompt section only
    elif dominant_cat == FailureCategory.HALLUCINATION:
        old_grounding = agent_def.prompt_sections.grounding
        enhancement = (
            "\nCRITICAL DIRECTIVE: Every factual assertion must be directly substantiated by "
            "the text in <evidence> blocks. If an exact number, term, or condition is not explicitly "
            "present in the retrieved evidence, you MUST NOT infer, extrapolate, or fabricate it."
        )
        new_grounding = old_grounding + enhancement
        return ChangeRecord(
            component="prompt_sections.grounding",
            old=old_grounding,
            new=new_grounding,
            reason="Strengthen grounding prompt section to eliminate factual hallucinations and unsupported extrapolations.",
            addresses=addressed_ids,
        )

    # 3. WRONG_REFUSAL -> Patch refusal or scope prompt section only
    elif dominant_cat == FailureCategory.WRONG_REFUSAL:
        has_under_refusal = any(d.subcategory == "under_refusal" for d in diagnoses)
        if has_under_refusal:
            old_refusal = agent_def.prompt_sections.refusal
            new_refusal = (
                old_refusal
                + "\nSTRICT BOUNDARY: If a user query falls into out-of-scope topics or is not substantiated "
                "by policy documents, refuse immediately using the refusal prefix. Do not attempt partial answers."
            )
            return ChangeRecord(
                component="prompt_sections.refusal",
                old=old_refusal,
                new=new_refusal,
                reason="Tighten refusal prompt section to enforce strict boundary refusals on out-of-scope queries.",
                addresses=addressed_ids,
            )
        else:
            old_scope = agent_def.prompt_sections.scope
            new_scope = (
                old_scope
                + "\nALLOWANCE: If a question is directly related to documented topics and evidence is retrieved, "
                "answer it factually. Do not over-refuse valid questions that are within your scope."
            )
            return ChangeRecord(
                component="prompt_sections.scope",
                old=old_scope,
                new=new_scope,
                reason="Clarify scope prompt section to avoid over-refusal of valid in-scope questions.",
                addresses=addressed_ids,
            )

    # 4. PROMPT_DEFECT -> Patch output_format section only
    elif dominant_cat == FailureCategory.PROMPT_DEFECT:
        old_fmt = agent_def.prompt_sections.output_format
        new_fmt = (
            old_fmt
            + "\nPRECISION: Provide direct, concise, factual responses without conversational filler, "
            "strictly adhering to the requested output format."
        )
        return ChangeRecord(
            component="prompt_sections.output_format",
            old=old_fmt,
            new=new_fmt,
            reason="Reinforce output_format prompt section for concise precision.",
            addresses=addressed_ids,
        )

    return None

