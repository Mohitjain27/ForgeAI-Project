"""Main CLI entrypoint for ForgeAI: The Agent That Builds Agents."""
import argparse
import sys
from pathlib import Path

# Ensure root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    GENERATOR_MODEL,
    JUDGE_MODEL,
    MAX_ITERATIONS,
    OLLAMA_BASE_URL,
    PASS_THRESHOLD,
    TIMEOUT,
)
from forge.orchestrator import ForgeOrchestrator
from llm.ollama_client import OllamaClient
from utils.logging_setup import logger

def parse_args():
    parser = argparse.ArgumentParser(
        description="ForgeAI: Compiler for autonomous AI domain agents with automated evaluation and repair.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--brief",
        type=str,
        required=True,
        help="One-paragraph description of the desired agent's purpose, audience, and scope.",
    )
    parser.add_argument(
        "--docs",
        type=str,
        required=True,
        help="Path to folder containing domain documents (PDF, DOCX, CSV, TXT).",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        default=False,
        help="Run intake autonomously with sensible engineering defaults and never block.",
    )
    parser.add_argument(
        "--approve-requirements",
        action="store_true",
        default=False,
        help="Pause after intake to allow human review/editing of requirements.json.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS,
        help="Maximum self-improvement repair attempts after baseline (at most 1 baseline + N repair runs).",
    )
    parser.add_argument(
        "--pass-threshold",
        type=float,
        default=PASS_THRESHOLD,
        help="Quality score threshold required to stop optimization early.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=GENERATOR_MODEL,
        help="Generator model name in Ollama (e.g. qwen2.5:7b-instruct, or 3B alternative).",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=JUDGE_MODEL,
        help="Judge model name in Ollama (different family to prevent self-preference, e.g. llama3.1:8b).",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        default=False,
        help="Use built-in simulation LLM client (for environments without local Ollama).",
    )
    parser.add_argument(
        "--eval-set",
        type=str,
        default=None,
        help="Path to existing evals.json for Regression Mode (tests corpus changes against known eval set).",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    docs_path = Path(args.docs)

    if not docs_path.exists():
        logger.error(f"[ERROR] Document directory does not exist: {docs_path}")
        sys.exit(1)

    print("\n" + "=" * 65)
    print("   ForgeAI: The Agent That Builds Agents")
    print("   OceanAI Recruitment Assignment Pipeline")
    print("=" * 65)
    print(f" Brief: {args.brief}")
    print(f" Docs Folder: {docs_path}")
    print(f" Mode: {'Non-Interactive' if args.non_interactive else 'Interactive'}")
    print(f" Generator Model: {args.model} | Judge Model: {args.judge_model}")
    print(f" Max Repair Iterations: {args.max_iterations} (1 baseline + <= {args.max_iterations} repair runs)")
    print("=" * 65 + "\n")

    # Initialize LLMs
    if args.mock_llm:
        logger.info("[INFO] Using built-in simulation LLM client (--mock-llm enabled).")
        from llm.mock_client import MockLLMClient
        generator_llm = MockLLMClient(model=args.model)
        judge_llm = MockLLMClient(model=args.judge_model)
    else:
        generator_llm = OllamaClient(base_url=OLLAMA_BASE_URL, model=args.model, timeout=float(TIMEOUT))
        judge_llm = OllamaClient(base_url=OLLAMA_BASE_URL, model=args.judge_model, timeout=float(TIMEOUT))

        # Health check on Ollama
        if not generator_llm.is_available():
            logger.warning(
                f"[WARNING] Ollama server is not reachable at {OLLAMA_BASE_URL}.\n"
                f"Falling back to built-in simulation client for unattended operation.\n"
                f"To run against real Ollama, execute: 'ollama serve' and 'ollama pull {args.model}'"
            )
            from llm.mock_client import MockLLMClient
            generator_llm = MockLLMClient(model=args.model)
            judge_llm = MockLLMClient(model=args.judge_model)

    orchestrator = ForgeOrchestrator(
        brief=args.brief,
        docs_folder=docs_path,
        generator_llm=generator_llm,
        judge_llm=judge_llm,
        interactive=not args.non_interactive,
        approve_requirements=args.approve_requirements,
        max_iterations=args.max_iterations,
        pass_threshold=args.pass_threshold,
        existing_eval_set=args.eval_set,
    )

    try:
        best_agent, final_report, run_dir = orchestrator.run()

        print("\n" + "=" * 65)
        print("   FORGEAI COMPILATION COMPLETED SUCCESSFULLY")
        print("=" * 65)
        print(f" Agent Name:        {best_agent.name}")
        print(f" Final Score:       {final_report.final_score:.1%} (Baseline: {final_report.baseline_score:.1%})")
        print(f" Pass Rate:         {final_report.pass_rate:.1%} ({final_report.passed}/{final_report.total})")
        print(f" Artifacts Saved:   {run_dir}")
        print(f" Launch Agent With: python -m runner.chat_runner {run_dir / 'agent_definition.json'}")
        print("=" * 65 + "\n")

    except Exception as e:
        logger.error(f"[FATAL COMPILATION ERROR] {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
