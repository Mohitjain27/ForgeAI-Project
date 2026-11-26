"""Optimizer: applies targeted patches, executes full regression gate, and manages iteration logs."""
import copy
from typing import List, Optional, Tuple

from config import MAX_ITERATIONS, PASS_THRESHOLD
from forge.evaluator import run_evaluation_suite
from forge.judge import evaluate_traces
from runner.chat_runner import AgentRuntime
from schemas.agent_definition import AgentDefinition
from schemas.evaluation import EvalSet
from schemas.judge import Scorecard
from schemas.report import ChangeRecord, IterationLog
from utils.logging_setup import logger

def apply_patch_to_agent(agent_def: AgentDefinition, change: ChangeRecord) -> AgentDefinition:
    """Apply a validated atomic patch to a deep copy of AgentDefinition."""
    patched = agent_def.model_copy(deep=True)
    parts = change.component.split(".")

    target = patched
    for part in parts[:-1]:
        target = getattr(target, part)

    setattr(target, parts[-1], change.new)

    # Re-validate model
    return AgentDefinition.model_validate(patched.model_dump())

def regression_gate(
    base_scorecard: Scorecard,
    candidate_scorecard: Scorecard,
) -> Tuple[bool, str]:
    """
    Evaluate candidate scorecard against regression criteria:
    1. Overall score improves or stays equal with better pass rate.
    2. Out-of-scope refusal category does NOT regress (tolerance 0.0).
    3. Other category scores do not drop beyond tolerance (0.05).
    4. No net regression: previously passing cases that fail <= failing cases that pass.
    """
    # 1. Overall score check
    if candidate_scorecard.overall_score < base_scorecard.overall_score:
        return False, (
            f"Overall score regressed from {base_scorecard.overall_score:.3f} "
            f"to {candidate_scorecard.overall_score:.3f}"
        )

    # 2. Refusal category protection (tolerance = 0.0)
    base_refusal = base_scorecard.category_scores.get("out_of_scope")
    cand_refusal = candidate_scorecard.category_scores.get("out_of_scope")
    if base_refusal is not None and cand_refusal is not None:
        if cand_refusal < base_refusal:
            return False, f"Refusal category regressed: {base_refusal:.3f} -> {cand_refusal:.3f}"

    # 3. Per-category tolerance check (0.05)
    for cat, base_score in base_scorecard.category_scores.items():
        cand_score = candidate_scorecard.category_scores.get(cat, 0.0)
        if cand_score < (base_score - 0.05):
            return False, f"Category '{cat}' regressed beyond 0.05 tolerance: {base_score:.3f} -> {cand_score:.3f}"

    # 4. Net regression check on individual cases
    base_passed_ids = {r.eval_id for r in base_scorecard.results if r.passed}
    cand_passed_ids = {r.eval_id for r in candidate_scorecard.results if r.passed}

    newly_failing = len(base_passed_ids - cand_passed_ids)
    newly_passing = len(cand_passed_ids - base_passed_ids)

    if newly_failing > newly_passing:
        return False, f"Net case regression: {newly_failing} previously passing cases failed vs {newly_passing} improved."

    return True, "Passed all regression gate checks."

