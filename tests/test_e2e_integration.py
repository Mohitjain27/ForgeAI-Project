"""End-to-end integration test with MockLLMClient for full unattended pipeline verification."""
from pathlib import Path

from forge.orchestrator import ForgeOrchestrator
from llm.mock_client import MockLLMClient

def test_full_pipeline_e2e_integration(tmp_path: Path):
    # 1. Create temporary document
    docs_dir = tmp_path / "sample_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    sample_file = docs_dir / "compliance_manual.txt"
    sample_file.write_text(
        "Section 1: Data Encryption Standard. All data in transit must utilize TLS 1.3 encryption. "
        "Section 2: Access Control. Two-factor authentication is mandatory for all infrastructure.",
        encoding="utf-8",
    )

    mock_llm = MockLLMClient()
    out_base = tmp_path / "test_outputs"

    orchestrator = ForgeOrchestrator(
        brief="Build a compliance bot for infrastructure encryption and access control.",
        docs_folder=docs_dir,
        generator_llm=mock_llm,
        judge_llm=mock_llm,
        interactive=False,
        max_iterations=1,
        output_base_dir=out_base,
    )

    best_agent, final_report, run_dir = orchestrator.run()

    # Assertions on pipeline completion and output contracts
    assert best_agent.name is not None
    assert final_report.final_score > 0.0
    assert run_dir.exists()
    assert (run_dir / "agent_definition.json").exists()
    assert (run_dir / "requirements.json").exists()
    assert (run_dir / "groundability_report.json").exists()
    assert (run_dir / "evals.json").exists()
    assert (run_dir / "final_report.json").exists()
    assert (run_dir / "final_report.md").exists()
    assert (run_dir / "iterations" / "iteration_0.json").exists()
    assert (run_dir / "scorecard.json").exists()
