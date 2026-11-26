"""Tests for Phase 7 & 8: Critic-Optimizer loop, regression gating, and honest reporting."""
from pathlib import Path
import pytest

from forge.critic import propose_targeted_patch
from forge.optimizer import apply_patch_to_agent, regression_gate
from forge.reporter import generate_markdown_report
from schemas.agent_definition import AgentDefinition, PromptSections, RetrievalConfig
from schemas.judge import JudgeResult, Scorecard
from schemas.report import ChangeRecord, FailureCategory, FailureDiagnosis, FinalReport, IterationLog
from utils.artifacts import RunArtifactsManager

def create_mock_scorecard(overall: float, refusal_score: float, passed_ids: set[str], run_id: str = "test") -> Scorecard:
    results = []
    for i in range(1, 11):
        eid = f"eval_{i:02d}"
        passed = eid in passed_ids
        score = overall if passed else 0.2
        results.append(
            JudgeResult(
                eval_id=eid,
                correctness=score,
                groundedness=score,
                overall_score=score,
                passed=passed,
                reason="Mock result",
            )
        )
    return Scorecard(
        run_id=run_id,
        overall_score=overall,
        pass_rate=len(passed_ids) / 10.0,
        passed_count=len(passed_ids),
        total_count=10,
        category_scores={"answerable": overall, "out_of_scope": refusal_score},
        results=results,
    )

def test_regression_gate_reverts_on_refusal_drop():
    # Baseline: overall 0.70, refusal 1.0, passing evals {1, 2, 3, 4, 5, 6, 7}
    base = create_mock_scorecard(overall=0.70, refusal_score=1.0, passed_ids={"eval_01", "eval_02", "eval_03", "eval_04", "eval_05", "eval_06", "eval_07"})

    # Candidate: overall rises to 0.75, but refusal drops to 0.80
    cand = create_mock_scorecard(overall=0.75, refusal_score=0.80, passed_ids={"eval_01", "eval_02", "eval_03", "eval_04", "eval_05", "eval_08", "eval_09", "eval_10"})

    accepted, reason = regression_gate(base, cand)
    assert not accepted
    assert "Refusal category regressed" in reason

def test_regression_gate_reverts_on_net_case_regression():
    # Baseline: passing cases {1, 2, 3, 4, 5, 6}
    base = create_mock_scorecard(overall=0.70, refusal_score=0.90, passed_ids={"eval_01", "eval_02", "eval_03", "eval_04", "eval_05", "eval_06"})

    # Candidate: overall 0.70, but 3 previously passing cases now fail while only 1 new passes (net regression)
    cand = create_mock_scorecard(overall=0.70, refusal_score=0.90, passed_ids={"eval_01", "eval_02", "eval_03", "eval_07"})

    accepted, reason = regression_gate(base, cand)
    assert not accepted
    assert "Net case regression" in reason

def test_targeted_patch_application():
    sections = PromptSections(
        role="Base role", scope="Base scope", grounding="Base grounding",
        refusal="Base refusal", citation="Base citation", output_format="Base format",
    )
    agent = AgentDefinition(name="PatchTestAgent", prompt_sections=sections, retrieval=RetrievalConfig(top_k=4))

    # Test patch on retrieval.top_k
    change_top_k = ChangeRecord(
        component="retrieval.top_k", old=4, new=6, reason="Test top_k expansion", addresses=["eval_01"]
    )
    patched = apply_patch_to_agent(agent, change_top_k)
    assert patched.retrieval.top_k == 6
    assert agent.retrieval.top_k == 4  # Original unchanged

    # Test patch on prompt_sections.grounding
    change_grounding = ChangeRecord(
        component="prompt_sections.grounding", old=sections.grounding, new="Strict grounding only", reason="Hallucination fix", addresses=["eval_02"]
    )
    patched_grounding = apply_patch_to_agent(agent, change_grounding)
    assert patched_grounding.prompt_sections.grounding == "Strict grounding only"

def test_critic_targeted_fix_map():
    sections = PromptSections(
        role="r", scope="s", grounding="g", refusal="rf", citation="c", output_format="o"
    )
    agent = AgentDefinition(name="CriticAgent", prompt_sections=sections, retrieval=RetrievalConfig(top_k=4))

    # Dominant RETRIEVAL_MISS -> should patch retrieval
    diagnoses_retrieval = [
        FailureDiagnosis(eval_id="e1", category=FailureCategory.RETRIEVAL_MISS, subcategory="miss", rationale="r"),
        FailureDiagnosis(eval_id="e2", category=FailureCategory.RETRIEVAL_MISS, subcategory="miss", rationale="r"),
    ]
    patch_ret = propose_targeted_patch(agent, diagnoses_retrieval)
    assert patch_ret.component.startswith("retrieval.")

    # Dominant HALLUCINATION -> should patch grounding
    diagnoses_hallucination = [
        FailureDiagnosis(eval_id="e3", category=FailureCategory.HALLUCINATION, subcategory="fab", rationale="r"),
    ]
    patch_hal = propose_targeted_patch(agent, diagnoses_hallucination)
    assert patch_hal.component == "prompt_sections.grounding"

def test_artifacts_manager_no_overwrite(tmp_path: Path):
    mgr1 = RunArtifactsManager(base_dir=tmp_path)
    mgr2 = RunArtifactsManager(base_dir=tmp_path)

    # Must create unique non-overwriting directories
    assert mgr1.run_dir.exists()
    assert mgr2.run_dir.exists()
    assert mgr1.run_dir != mgr2.run_dir
    assert "run_" in mgr1.run_dir.name
    assert "run_" in mgr2.run_dir.name

def test_honest_report_generation():
    report = FinalReport(
        agent_name="HonestBot",
        baseline_score=0.68,
        final_score=0.78,
        pass_rate=0.80,
        passed=16,
        total=20,
        category_scores={"answerable": 0.85, "out_of_scope": 1.0, "multi_document": 0.50},
        failure_counts={"RETRIEVAL_MISS": 3, "HALLUCINATION": 1},
        iterations=[
            IterationLog(
                iteration=0, score=0.68, passed=13, total=20, category_scores={}, failure_counts={},
                changes=[], score_before=0.68, accepted=True, note="Baseline",
            ),
            IterationLog(
                iteration=1, score=0.78, passed=16, total=20, category_scores={}, failure_counts={},
                changes=[ChangeRecord(component="retrieval.top_k", old=4, new=6, reason="expand k", addresses=[])],
                score_before=0.68, accepted=True, note="Score improved",
            ),
        ],
        remaining_failures=[
            {"eval_id": "eval_19", "score": 0.40, "reason": "Multi-doc synthesis partially omitted secondary clause."},
        ],
        unsupported_requirements=["Dental coverage"],
        limitations=["Semantic resolution limited on fine-grained clauses."],
        generator_model="qwen2.5:7b-instruct",
        judge_model="llama3.1:8b",
        duration_seconds=45.2,
    )

    md = generate_markdown_report(report)
    assert "HonestBot" in md
    assert "78.0%" in md
    assert "Baseline: `68.0%`" in md
    assert "Dental coverage" in md
    assert "eval_19" in md
    assert "Multi-doc synthesis" in md

