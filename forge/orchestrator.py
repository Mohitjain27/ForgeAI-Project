"""Master Orchestrator: executes the full end-to-end ForgeAI pipeline with exact iteration semantics."""
import time
from pathlib import Path
from typing import Optional, Tuple

from config import (
    BASE_DIR,
    GENERATOR_MODEL,
    JUDGE_MODEL,
    MAX_ITERATIONS,
    PASS_THRESHOLD,
)
from documents.loader import load_directory
from forge.agent_generator import generate_agent_definition
from forge.budget_enforcer import BudgetEnforcer, DEFAULT_TOKEN_BUDGET, DEFAULT_LATENCY_BUDGET, DEFAULT_MIN_GAIN
from forge.critic import propose_targeted_patch
from forge.eval_generator import generate_evaluation_suite
from forge.evaluator import run_evaluation_suite
from forge.failure_classifier import classify_failures
from forge.groundability import assess_groundability
from forge.intake import run_intake
from forge.judge import evaluate_traces
from forge.optimizer import apply_patch_to_agent, regression_gate
from forge.prompt_tournament import run_prompt_tournament
from forge.reporter import save_final_reports
from llm.base import LLMClient
from llm.ollama_client import OllamaClient
from rag.pipeline import RAGPipeline
from runner.chat_runner import AgentRuntime
from schemas.agent_definition import AgentDefinition
from schemas.report import ChangeRecord, FinalReport, IterationLog
from tools.registry import ToolRegistry
from utils.artifacts import RunArtifactsManager
from utils.logging_setup import logger

class ForgeOrchestrator:
    """
    Coordinates ForgeAI compiler stages:
    load/chunk/embed -> Intake -> Groundability -> Agent Generator ->
    [Prompt Tournament] -> Eval Generator -> Baseline (Iteration 0) ->
    Up to 3 Repair Attempts (with Budget Enforcement) -> Final Report.
    """

    def __init__(
        self,
        brief: str,
        docs_folder: Path,
        generator_llm: Optional[LLMClient] = None,
        judge_llm: Optional[LLMClient] = None,
        interactive: bool = False,
        approve_requirements: bool = False,
        max_iterations: int = MAX_ITERATIONS,
        pass_threshold: float = PASS_THRESHOLD,
        output_base_dir: Optional[Path] = None,
        existing_eval_set: Optional[Path] = None,
        eval_target_count: int = 20,
        # ── Stretch goal: Prompt Tournament ──────────────────────────────────
        enable_prompt_tournament: bool = False,
        tournament_candidates: int = 3,
        # ── Stretch goal: Budget Enforcement ─────────────────────────────────
        enable_budget: bool = False,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
        latency_budget: float = DEFAULT_LATENCY_BUDGET,
        min_gain: float = DEFAULT_MIN_GAIN,
        **kwargs,
    ):
        self.brief = brief
        self.docs_folder = Path(docs_folder)
        self.generator_llm = generator_llm or OllamaClient(model=GENERATOR_MODEL)
        self.judge_llm = judge_llm or OllamaClient(model=JUDGE_MODEL)
        self.interactive = interactive
        self.approve_requirements = approve_requirements
        self.max_iterations = max_iterations
        self.pass_threshold = pass_threshold
        self.output_base_dir = output_base_dir
        self.existing_eval_set = Path(existing_eval_set) if existing_eval_set else None
        self.eval_target_count = eval_target_count
        # Stretch goals
        self.enable_prompt_tournament = enable_prompt_tournament
        self.tournament_candidates = tournament_candidates
        self.enable_budget = enable_budget
        self.budget = BudgetEnforcer(
            token_budget=token_budget,
            latency_budget=latency_budget,
            min_gain=min_gain,
        ) if enable_budget else None

    def run(self) -> Tuple[AgentDefinition, FinalReport, Path]:
        start_time = time.time()
        artifacts = RunArtifactsManager(base_dir=self.output_base_dir)
        logger.info(f"[INFO] Initialized run directory: {artifacts.run_dir}")

        # Start budget timer
        if self.budget:
            self.budget.start()

        # 1. Load documents
        documents = load_directory(self.docs_folder)
        if not documents:
            raise ValueError(f"No valid documents found in {self.docs_folder}")

        # Retain DataFrames in tool registry
        dataframes = {d.filename: d.raw_dataframe for d in documents if d.raw_dataframe is not None}
        tool_registry = ToolRegistry(dataframes=dataframes)

        # 2. Build initial RAG Knowledge Base
        rag_pipeline = RAGPipeline()
        kb_path = artifacts.get_path("knowledge_base")
        retriever = rag_pipeline.build_from_documents(
            docs=documents,
            chunk_size=500,
            chunk_overlap=50,
            output_dir=kb_path,
        )

        # 3. Intake Interview
        requirements = run_intake(
            brief=self.brief,
            documents=documents,
            llm=self.generator_llm,
            interactive=self.interactive,
            approve_requirements=self.approve_requirements,
            output_file=artifacts.get_path("requirements.json"),
        )

        # 4. Groundability Guard
        groundability_report = assess_groundability(
            requirements=requirements,
            retriever=retriever,
            llm=self.generator_llm,
            output_file=artifacts.get_path("groundability_report.json"),
        )

        # 5. Agent Generator
        agent_def = generate_agent_definition(
            requirements=requirements,
            groundability=groundability_report,
            documents=documents,
            llm=self.generator_llm,
            tool_registry=tool_registry,
            output_file=artifacts.get_path("agent_definition.json"),
        )
        agent_def.knowledge_base_path = str(kb_path)

        # 6. Evaluation Suite (Load existing in regression mode or generate fresh)
        if self.existing_eval_set and self.existing_eval_set.exists():
            logger.info(f"[INFO] Regression Mode: Loading existing eval suite from {self.existing_eval_set}")
            from schemas.evaluation import EvalSet
            with open(self.existing_eval_set, "r", encoding="utf-8") as f:
                eval_set = EvalSet.model_validate_json(f.read())
            artifacts.write_json("evals.json", eval_set.model_dump())
        else:
            all_chunks = retriever.vector_store.chunks
            eval_set = generate_evaluation_suite(
                chunks=all_chunks,
                requirements=requirements,
                llm=self.generator_llm,
                target_count=self.eval_target_count,
                output_file=artifacts.get_path("evals.json"),
            )

        # 6b. STRETCH GOAL: Prompt Tournament
        tournament_result = None
        if self.enable_prompt_tournament:
            logger.info("[TOURNAMENT] Starting prompt tournament before main optimizer loop...")
            tournament_result = run_prompt_tournament(
                base_agent=agent_def,
                eval_set=eval_set,
                retriever=retriever,
                generator_llm=self.generator_llm,
                judge_llm=self.judge_llm,
                tool_registry=tool_registry,
                n_candidates=self.tournament_candidates,
            )
            # Promote the winning prompt into the agent definition
            agent_def.prompt_sections = tournament_result.winner_sections
            artifacts.write_json("tournament_results.json", {
                "winner": tournament_result.winner_label,
                "winner_score": tournament_result.winner_score,
                "runner_up": tournament_result.runner_up_label,
                "runner_up_score": tournament_result.runner_up_score,
                "comparison": tournament_result.comparison,
            })
            logger.info(
                f"[TOURNAMENT] Winner '{tournament_result.winner_label}' "
                f"(score: {tournament_result.winner_score:.3f}) applied to agent."
            )

        # 7. Optimizer Loop: Baseline (Iteration 0) + Up to 3 Repair Attempts
        best_agent = agent_def.model_copy(deep=True)
        iteration_logs: list[IterationLog] = []

        logger.info("[INFO] Starting Iteration 0: Baseline Evaluation...")
        current_runtime = AgentRuntime(
            agent_def=best_agent,
            retriever=retriever,
            llm=self.generator_llm,
            tool_registry=tool_registry,
        )

        baseline_traces = run_evaluation_suite(current_runtime, eval_set)
        best_scorecard = evaluate_traces(baseline_traces, self.judge_llm, run_id="iter_0_baseline")
        baseline_score = best_scorecard.overall_score

        # Save baseline iteration
        artifacts.save_iteration(0, {
            "scorecard": best_scorecard.model_dump(),
            "agent_definition": best_agent.model_dump(),
        })

        iter_0_log = IterationLog(
            iteration=0,
            score=best_scorecard.overall_score,
            passed=best_scorecard.passed_count,
            total=best_scorecard.total_count,
            category_scores=best_scorecard.category_scores,
            failure_counts={},
            changes=[],
            score_before=best_scorecard.overall_score,
            accepted=True,
            note="Baseline evaluation run.",
        )
        iteration_logs.append(iter_0_log)

        current_traces = baseline_traces
        current_scorecard = best_scorecard

        for attempt in range(1, self.max_iterations + 1):
            if current_scorecard.overall_score >= self.pass_threshold:
                logger.info(
                    f"[INFO] Score threshold {self.pass_threshold:.2f} reached "
                    f"({current_scorecard.overall_score:.2f}). Early stop."
                )
                break

            logger.info(f"\n[INFO] --- Starting Repair Iteration {attempt}/{self.max_iterations} ---")

            # Diagnose failures
            diagnoses = classify_failures(current_traces, current_scorecard.results, self.judge_llm)
            if not diagnoses:
                logger.info("[INFO] No failures diagnosed. Stopping iterations.")
                break

            fail_counts = {}
            for d in diagnoses:
                fail_counts[d.category.value] = fail_counts.get(d.category.value, 0) + 1

            # Critic proposes targeted atomic patch
            patch = propose_targeted_patch(best_agent, diagnoses)
            if not patch:
                logger.info("[INFO] Critic proposed no further patches.")
                break

            # Apply patch to candidate agent
            candidate_agent = apply_patch_to_agent(best_agent, patch)

            # Rebuild retriever if retrieval parameters changed
            cand_retriever = retriever
            if patch.component.startswith("retrieval."):
                cand_retriever = rag_pipeline.build_from_documents(
                    docs=documents,
                    chunk_size=candidate_agent.retrieval.chunk_size,
                    chunk_overlap=candidate_agent.retrieval.chunk_overlap,
                    top_k=candidate_agent.retrieval.top_k,
                    similarity_threshold=candidate_agent.retrieval.similarity_threshold,
                    output_dir=kb_path,
                )

            # Re-run COMPLETE evaluation set
            cand_runtime = AgentRuntime(
                agent_def=candidate_agent,
                retriever=cand_retriever,
                llm=self.generator_llm,
                tool_registry=tool_registry,
            )
            cand_traces = run_evaluation_suite(cand_runtime, eval_set)
            cand_scorecard = evaluate_traces(cand_traces, self.judge_llm, run_id=f"iter_{attempt}")

            # Regression Gate Check
            accepted, gate_reason = regression_gate(best_scorecard, cand_scorecard)

            # STRETCH GOAL: Budget Enforcement — stop if iteration doesn't pay for itself
            if self.budget and self.budget.should_stop(best_scorecard.overall_score, cand_scorecard.overall_score):
                gate_reason = f"Budget enforcer early stop: {self.budget.snapshot().stop_reason}"
                accepted = False
                logger.warning(f"[BUDGET] Halting optimizer loop: {gate_reason}")

            log_entry = IterationLog(
                iteration=attempt,
                score=cand_scorecard.overall_score,
                passed=cand_scorecard.passed_count,
                total=cand_scorecard.total_count,
                category_scores=cand_scorecard.category_scores,
                failure_counts=fail_counts,
                changes=[patch],
                score_before=best_scorecard.overall_score,
                accepted=accepted,
                note=gate_reason,
            )
            iteration_logs.append(log_entry)

            # Save iteration artifact
            artifacts.save_iteration(attempt, {
                "change": patch.model_dump(),
                "scorecard": cand_scorecard.model_dump(),
                "accepted": accepted,
                "note": gate_reason,
            })

            if accepted:
                logger.info(
                    f"[ACCEPTED] Patch {patch.component} improved score: "
                    f"{best_scorecard.overall_score:.3f} -> {cand_scorecard.overall_score:.3f}. {gate_reason}"
                )
                best_agent = candidate_agent
                best_scorecard = cand_scorecard
                current_traces = cand_traces
                current_scorecard = cand_scorecard
                retriever = cand_retriever
            else:
                logger.warning(
                    f"[REVERTED] Patch {patch.component} rejected: {gate_reason}. "
                    f"Reverting to best known configuration."
                )

            # Stop loop if budget says so (even after logging)
            if self.budget and self.budget.snapshot().stop_reason:
                break

        # Save final best agent definition and scorecard
        artifacts.write_json("agent_definition.json", best_agent.model_dump())
        artifacts.write_json("scorecard.json", best_scorecard.model_dump())

        # 8. Produce Final Honest Report
        remaining_failures = [
            {"eval_id": r.eval_id, "score": r.overall_score, "reason": r.reason}
            for r in best_scorecard.results
            if not r.passed
        ]

        unsupported_topics = [
            t.topic for t in groundability_report.topics if t.status.value == "UNSUPPORTED"
        ]

        final_report = FinalReport(
            agent_name=best_agent.name,
            baseline_score=baseline_score,
            final_score=best_scorecard.overall_score,
            pass_rate=best_scorecard.pass_rate,
            passed=best_scorecard.passed_count,
            total=best_scorecard.total_count,
            category_scores=best_scorecard.category_scores,
            failure_counts=iter_0_log.failure_counts,
            iterations=iteration_logs,
            remaining_failures=remaining_failures,
            unsupported_requirements=unsupported_topics,
            limitations=[
                "Local open-weights models may occasionally produce minor syntax variations in tool arguments.",
                "RAG retrieval accuracy is bounded by embedding model semantic resolution on technical vocabulary.",
                "Complex mathematical reasoning beyond AST grammar requires explicit external tool integration.",
            ],
            generator_model=self.generator_llm.model if hasattr(self.generator_llm, "model") else "custom",
            judge_model=self.judge_llm.model if hasattr(self.judge_llm, "model") else "custom",
            duration_seconds=round(time.time() - start_time, 2),
            # Stretch goal fields
            tournament_comparison=tournament_result.comparison if tournament_result else None,
            tournament_winner=tournament_result.winner_label if tournament_result else None,
            budget_summary=self.budget.summary_dict() if self.budget else None,
        )

        artifacts.write_json("final_report.json", final_report.model_dump())
        save_final_reports(final_report, artifacts.run_dir)
        logger.info(f"[SUCCESS] ForgeAI compilation complete in {final_report.duration_seconds}s!")

        return best_agent, final_report, artifacts.run_dir
