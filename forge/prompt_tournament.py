"""Prompt Tournament: generate N candidate system prompts, evaluate each on the eval set,
and return the winner with a comparison table for the final report.

Stretch goal implementation — earns bonus credit.
"""
from dataclasses import dataclass, field
from typing import List, Optional
from pydantic import BaseModel, Field

from forge.evaluator import run_evaluation_suite
from forge.judge import evaluate_traces
from llm.base import LLMClient
from llm.structured import generate_structured
from runner.chat_runner import AgentRuntime
from rag.retriever import Retriever
from schemas.agent_definition import AgentDefinition, PromptSections
from schemas.evaluation import EvalSet
from tools.registry import ToolRegistry
from utils.logging_setup import logger


# ── Schema for LLM-generated candidate prompts ────────────────────────────────

class CandidatePromptSections(BaseModel):
    role: str
    scope: str
    grounding: str
    refusal: str
    citation: str
    output_format: str
    label: str = Field(description="Short human-readable label for this variant, e.g. 'Conservative' or 'Assertive'")
    rationale: str = Field(description="Why this variant is designed differently from the others")


class PromptTournamentCandidates(BaseModel):
    candidates: List[CandidatePromptSections] = Field(
        min_length=2,
        max_length=3,
        description="2-3 meaningfully different system prompt variants",
    )


# ── Result dataclass ───────────────────────────────────────────────────────────

@dataclass
class TournamentResult:
    winner_label: str
    winner_sections: PromptSections
    winner_score: float
    comparison: List[dict] = field(default_factory=list)   # [{label, score, passed, total, rationale}]
    runner_up_label: Optional[str] = None
    runner_up_score: Optional[float] = None


# ── Core function ──────────────────────────────────────────────────────────────

def run_prompt_tournament(
    base_agent: AgentDefinition,
    eval_set: EvalSet,
    retriever: Retriever,
    generator_llm: LLMClient,
    judge_llm: LLMClient,
    tool_registry: ToolRegistry,
    n_candidates: int = 3,
) -> TournamentResult:
    """
    Generate n_candidates alternative system prompt variants for base_agent,
    evaluate each on eval_set via the judge, and return the best-scoring variant.

    The winning PromptSections replaces the base_agent's prompt_sections in the
    orchestrator before the main repair loop.
    """
    logger.info(f"[TOURNAMENT] Generating {n_candidates} prompt candidates for '{base_agent.name}'...")

    # Ask the LLM to produce N meaningfully different variants
    system_msg = (
        "You are an expert prompt engineer running a tournament to find the best system prompt "
        "for an AI agent. Given the agent's specifications, produce exactly "
        f"{n_candidates} meaningfully different prompt variants. "
        "Each variant must differ in tone, strictness, citation style, or scope handling — "
        "not just reword the same content. Assign each a short label and rationale."
    )
    user_msg = (
        f"AGENT NAME: {base_agent.name}\n"
        f"CURRENT ROLE SECTION: {base_agent.prompt_sections.role}\n"
        f"CURRENT SCOPE: {base_agent.prompt_sections.scope}\n"
        f"TOOLS ATTACHED: {[t.name for t in base_agent.tools]}\n"
        f"REFUSAL TOPICS: {base_agent.refusal_policy.topics_to_refuse}\n"
        f"CITATION REQUIRED: {base_agent.output_contract.require_citations}\n\n"
        f"Generate {n_candidates} distinct prompt variants."
    )

    candidates_result = generate_structured(
        generator_llm, PromptTournamentCandidates, system_msg, user_msg
    )
    candidates = candidates_result.candidates[:n_candidates]
    logger.info(f"[TOURNAMENT] Generated {len(candidates)} candidates: {[c.label for c in candidates]}")

    # Evaluate each candidate
    comparison = []
    best_score = -1.0
    best_sections: Optional[PromptSections] = None
    best_label = ""
    runner_up_label = None
    runner_up_score = None

    scored = []
    for cand in candidates:
        # Build a modified agent with this candidate's prompt sections
        sections = PromptSections(
            role=cand.role,
            scope=cand.scope,
            grounding=cand.grounding,
            refusal=cand.refusal,
            citation=cand.citation,
            output_format=cand.output_format,
        )
        agent_variant = base_agent.model_copy(deep=True)
        agent_variant.prompt_sections = sections

        runtime = AgentRuntime(
            agent_def=agent_variant,
            retriever=retriever,
            llm=generator_llm,
            tool_registry=tool_registry,
        )
        traces = run_evaluation_suite(runtime, eval_set)
        scorecard = evaluate_traces(traces, judge_llm, run_id=f"tournament_{cand.label}")

        logger.info(
            f"[TOURNAMENT] Candidate '{cand.label}': score={scorecard.overall_score:.3f} "
            f"({scorecard.passed_count}/{scorecard.total_count} passed)"
        )

        scored.append((cand.label, scorecard.overall_score, scorecard.passed_count,
                       scorecard.total_count, cand.rationale, sections))

        comparison.append({
            "label": cand.label,
            "score": round(scorecard.overall_score, 4),
            "passed": scorecard.passed_count,
            "total": scorecard.total_count,
            "rationale": cand.rationale,
        })

    # Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)
    best_label, best_score, _, _, _, best_sections = scored[0]
    if len(scored) > 1:
        runner_up_label = scored[1][0]
        runner_up_score = scored[1][1]

    logger.info(
        f"[TOURNAMENT] Winner: '{best_label}' with score {best_score:.3f}. "
        f"Runner-up: '{runner_up_label}' ({runner_up_score:.3f})"
    )

    return TournamentResult(
        winner_label=best_label,
        winner_sections=best_sections,
        winner_score=best_score,
        comparison=comparison,
        runner_up_label=runner_up_label,
        runner_up_score=runner_up_score,
    )
