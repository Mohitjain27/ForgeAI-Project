"""Two-layer failure classifier: deterministic rules first, structured LLM second."""
from typing import List, Optional
from pydantic import BaseModel

from config import BASE_DIR
from forge.evaluator import EvaluationTrace
from llm.base import LLMClient
from llm.structured import generate_structured
from schemas.evaluation import ExpectedBehavior
from schemas.judge import JudgeResult
from schemas.report import FailureCategory, FailureDiagnosis
from utils.logging_setup import logger

class RawFailureDiagnosis(BaseModel):
    category: FailureCategory
    subcategory: str
    rationale: str

def _load_classifier_prompt() -> str:
    path = BASE_DIR / "prompts" / "failure_classifier.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return "You are an expert AI Failure Diagnostician. Classify root causes of evaluation failures."

def classify_single_failure(
    trace: EvaluationTrace,
    judge_result: JudgeResult,
    llm: LLMClient,
    system_prompt: str,
) -> FailureDiagnosis:
    """
    Classify failure reason:
    1. Deterministic checks (retrieval miss, over/under refusal).
    2. LLM classification for ambiguous cases.
    """
    case = trace.case
    retrieved_chunk_ids = set(trace.response.retrieved_chunk_ids)

    # Deterministic Rule 1: Expected grounding chunk not in retrieved chunk IDs -> RETRIEVAL_MISS
    if case.expected_behavior == ExpectedBehavior.answer and case.grounding:
        expected_chunk_ids = {g.chunk_id for g in case.grounding}
        if not expected_chunk_ids.intersection(retrieved_chunk_ids):
            return FailureDiagnosis(
                eval_id=case.id,
                category=FailureCategory.RETRIEVAL_MISS,
                subcategory="grounding_chunk_not_retrieved",
                rationale=(
                    f"Required grounding chunk(s) {expected_chunk_ids} were not among "
                    f"retrieved chunk IDs {retrieved_chunk_ids}."
                ),
            )

    # Deterministic Rule 2: Expected refusal but agent answered -> WRONG_REFUSAL / under_refusal
    if case.expected_behavior == ExpectedBehavior.refuse and judge_result.refusal_correct is False:
        return FailureDiagnosis(
            eval_id=case.id,
            category=FailureCategory.WRONG_REFUSAL,
            subcategory="under_refusal",
            rationale="Agent answered an out-of-scope query that it was instructed to refuse.",
        )

    # Deterministic Rule 3: Expected answer but agent refused -> WRONG_REFUSAL / over_refusal
    if case.expected_behavior == ExpectedBehavior.answer and judge_result.refusal_correct is False:
        return FailureDiagnosis(
            eval_id=case.id,
            category=FailureCategory.WRONG_REFUSAL,
            subcategory="over_refusal",
            rationale="Agent improperly refused an in-scope answerable question.",
        )

    # Deterministic Rule 4: Groundedness is 0.0 with answers -> HALLUCINATION
    if judge_result.groundedness == 0.0 and "cannot answer" not in trace.response.answer.lower():
        return FailureDiagnosis(
            eval_id=case.id,
            category=FailureCategory.HALLUCINATION,
            subcategory="fact_fabrication",
            rationale="Agent made factual assertions with zero groundedness in evidence.",
        )

    # Fallback to LLM for ambiguous failures
    user_prompt = (
        f"EVAL ID: {case.id}\n"
        f"QUESTION: {case.question}\n"
        f"EXPECTED BEHAVIOR: {case.expected_behavior.value}\n"
        f"EXPECTED FACTS: {case.expected_facts}\n"
        f"RETRIEVED CHUNK IDS: {list(retrieved_chunk_ids)}\n"
        f"AGENT ANSWER: {trace.response.answer}\n"
        f"JUDGE REASON: {judge_result.reason}\n\n"
        f"Classify the failure into RETRIEVAL_MISS, PROMPT_DEFECT, HALLUCINATION, or WRONG_REFUSAL."
    )
    try:
        raw = generate_structured(llm, RawFailureDiagnosis, system_prompt, user_prompt, temperature=0.0)
        return FailureDiagnosis(
            eval_id=case.id,
            category=raw.category,
            subcategory=raw.subcategory,
            rationale=raw.rationale,
        )
    except Exception as e:
        logger.warning(f"[WARNING] LLM failure classification error for {case.id}: {e}")
        return FailureDiagnosis(
            eval_id=case.id,
            category=FailureCategory.PROMPT_DEFECT,
            subcategory="ambiguous_failure",
            rationale=f"Diagnosed as prompt defect due to classifier error: {e}",
        )

def classify_failures(
    traces: List[EvaluationTrace],
    judge_results: List[JudgeResult],
    llm: LLMClient,
) -> List[FailureDiagnosis]:
    """Classify all failed evaluation cases."""
    system_prompt = _load_classifier_prompt()
    failed_trace_map = {t.case.id: t for t in traces}
    diagnoses: List[FailureDiagnosis] = []

    for res in judge_results:
        if not res.passed and res.eval_id in failed_trace_map:
            trace = failed_trace_map[res.eval_id]
            diagnosis = classify_single_failure(trace, res, llm, system_prompt)
            diagnoses.append(diagnosis)

    logger.info(f"[INFO] Diagnosed {len(diagnoses)} failed cases.")
    return diagnoses

