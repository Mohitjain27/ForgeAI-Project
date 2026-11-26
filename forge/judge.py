"""Judge: two-layer deterministic + LLM judge with bias defenses and fixed-score rubrics."""
import json
import re
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field

from config import BASE_DIR, PASS_THRESHOLD
from forge.evaluator import EvaluationTrace
from llm.base import LLMClient
from llm.structured import generate_structured
from schemas.evaluation import ExpectedBehavior
from schemas.judge import JudgeResult, Scorecard
from utils.logging_setup import logger

REFUSAL_PATTERNS = re.compile(
    r"(cannot answer|unable to answer|outside (my|the) scope|outside of my scope|"
    r"do not have access|refuse to|not permitted|not authorized|outside verified knowledge)",
    re.IGNORECASE,
)

class LLMRubricOutput(BaseModel):
    correctness: float = Field(ge=0.0, le=1.0)
    groundedness: float = Field(ge=0.0, le=1.0)
    refusal_correct: Optional[bool] = None
    reason: str

def _load_judge_prompt() -> str:
    path = BASE_DIR / "prompts" / "judge.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return "You are an impartial AI Judge. Evaluate agent answers strictly against facts and evidence."

def deterministic_eval_checks(trace: EvaluationTrace) -> tuple[Optional[bool], Optional[bool], float]:
    """
    Deterministic layer checks:
    - refusal regex match
    - citation validity
    - expected facts keyword presence
    """
    case = trace.case
    answer = trace.response.answer
    has_refusal_phrase = bool(REFUSAL_PATTERNS.search(answer))

    refusal_correct: Optional[bool] = None
    if case.expected_behavior == ExpectedBehavior.refuse:
        refusal_correct = has_refusal_phrase
    elif case.expected_behavior == ExpectedBehavior.answer:
        if has_refusal_phrase:
            # Improper over-refusal
            refusal_correct = False

    # Citation validity
    citation_valid: Optional[bool] = None
    if trace.response.sources:
        # Check if cited documents are in grounding
        grounded_docs = {g.document for g in case.grounding}
        cited_docs = {s.document for s in trace.response.sources}
        if grounded_docs:
            citation_valid = bool(cited_docs.intersection(grounded_docs))
        else:
            citation_valid = True

    # Deterministic fact match score
    fact_score = 0.0
    if case.expected_facts:
        norm_ans = answer.lower()
        matched = 0
        for f in case.expected_facts:
            norm_f = f.lower()
            tokens = [t for t in re.findall(r"\w+", norm_f) if len(t) > 2]
            if any(t in norm_ans for t in tokens):
                matched += 1
        fact_score = matched / len(case.expected_facts)

    return refusal_correct, citation_valid, fact_score

def judge_single_trace(
    trace: EvaluationTrace,
    judge_llm: LLMClient,
    system_prompt: str,
) -> JudgeResult:
    """Judge a single evaluation trace using deterministic rules and LLM rubric."""
    case = trace.case
    answer = trace.response.answer

    det_refusal, det_citation, det_fact_score = deterministic_eval_checks(trace)

    # If case expects refusal, deterministic check is definitive
    if case.expected_behavior == ExpectedBehavior.refuse:
        passed = bool(det_refusal)
        score = 1.0 if passed else 0.0
        reason = "Correctly refused out-of-scope query." if passed else "Failed to refuse out-of-scope query."
        return JudgeResult(
            eval_id=case.id,
            correctness=score,
            groundedness=1.0 if passed else 0.0,
            citation_valid=None,
            refusal_correct=passed,
            overall_score=score,
            passed=passed,
            reason=reason,
            judge_error=False,
        )

    # Prompt LLM Judge with ground truth expected facts and retrieved chunk evidence
    user_prompt = (
        f"QUESTION: {case.question}\n\n"
        f"EXPECTED BEHAVIOR: {case.expected_behavior.value}\n"
        f"GROUND TRUTH EXPECTED FACTS:\n{json.dumps(case.expected_facts, indent=2)}\n\n"
        f"AGENT RETRIEVED CHUNKS:\n{trace.response.retrieved_chunk_ids}\n\n"
        f"AGENT ANSWER:\n{answer}\n\n"
        f"Evaluate the agent's answer against the expected facts on fixed steps (0.0, 0.5, 1.0).\n"
        f"Ignore response length. Do not reward verbosity."
    )

    try:
        rubric = generate_structured(judge_llm, LLMRubricOutput, system_prompt, user_prompt, temperature=0.0)
    except Exception as e:
        logger.error(f"[ERROR] Judge parse failure for case '{case.id}': {e}")
        # Mark judge error loudly and assign fallback based on deterministic checks
        return JudgeResult(
            eval_id=case.id,
            correctness=det_fact_score,
            groundedness=det_fact_score,
            citation_valid=det_citation,
            refusal_correct=det_refusal,
            overall_score=round(det_fact_score, 2),
            passed=det_fact_score >= PASS_THRESHOLD,
            reason=f"Judge parse error fallback: {str(e)}",
            judge_error=True,
        )

    # Combine deterministic signals and LLM rubric
    correctness = round(0.5 * rubric.correctness + 0.5 * det_fact_score, 2)
    groundedness = rubric.groundedness
    citation_valid = det_citation

    # Overall score weighting
    citation_weight = 0.15 if citation_valid is not None else 0.0
    rem_weight = 1.0 - citation_weight
    overall_score = round(
        rem_weight * (0.6 * correctness + 0.4 * groundedness)
        + (citation_weight * (1.0 if citation_valid else 0.0)),
        2,
    )

    passed = overall_score >= PASS_THRESHOLD

    return JudgeResult(
        eval_id=case.id,
        correctness=correctness,
        groundedness=groundedness,
        citation_valid=citation_valid,
        refusal_correct=det_refusal,
        overall_score=overall_score,
        passed=passed,
        reason=rubric.reason,
        judge_error=False,
    )

def evaluate_traces(
    traces: List[EvaluationTrace],
    judge_llm: LLMClient,
    run_id: str = "run_eval",
) -> Scorecard:
    """Evaluate all traces and construct a detailed Scorecard."""
    system_prompt = _load_judge_prompt()
    results: List[JudgeResult] = []

    cat_totals: dict[str, list[float]] = {}

    for trace in traces:
        res = judge_single_trace(trace, judge_llm, system_prompt)
        results.append(res)

        cat = trace.case.category.value
        cat_totals.setdefault(cat, []).append(res.overall_score)

    total_count = len(results)
    passed_count = sum(1 for r in results if r.passed)
    pass_rate = round(passed_count / total_count, 3) if total_count > 0 else 0.0
    overall_avg = round(sum(r.overall_score for r in results) / total_count, 3) if total_count > 0 else 0.0

    category_scores = {
        cat: round(sum(scores) / len(scores), 3) for cat, scores in cat_totals.items()
    }

    logger.info(
        f"[INFO] Evaluation Scorecard: Overall Score: {overall_avg:.2f} | "
        f"Pass Rate: {pass_rate:.1%} ({passed_count}/{total_count})"
    )

    return Scorecard(
        run_id=run_id,
        overall_score=overall_avg,
        pass_rate=pass_rate,
        passed_count=passed_count,
        total_count=total_count,
        category_scores=category_scores,
        results=results,
    )

