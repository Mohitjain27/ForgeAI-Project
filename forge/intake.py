"""Intake interviewer: produces validated Requirements with interactive and non-interactive modes."""
import json
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field

from config import BASE_DIR
from documents.base import LoadedDocument
from llm.base import LLMClient
from llm.structured import generate_structured
from schemas.requirements import Requirements, ClarificationItem
from utils.logging_setup import logger

class IntakeQuestions(BaseModel):
    questions: List[str] = Field(default_factory=list)

def _load_intake_prompt() -> str:
    prompt_path = BASE_DIR / "prompts" / "intake.txt"
    if prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8").strip()
    return (
        "You are an expert AI Requirements Engineer. Analyze the brief and document summaries "
        "and produce a structured Requirements specification conforming to the JSON schema."
    )

def _summarize_documents(docs: List[LoadedDocument]) -> str:
    if not docs:
        return "No documents provided."
    lines = []
    for d in docs:
        page_count = len(d.pages)
        snippet = d.pages[0][1][:200].replace("\n", " ") if d.pages else "Empty"
        lines.append(f"- File: {d.filename} ({d.document_type}, {page_count} pages). Preview: {snippet}...")
    return "\n".join(lines)

def run_intake(
    brief: str,
    documents: List[LoadedDocument],
    llm: LLMClient,
    interactive: bool = False,
    approve_requirements: bool = False,
    output_file: Optional[Path] = None,
) -> Requirements:
    """
    Execute the intake interview.
    In interactive mode, asks <=5 clarifying questions via CLI.
    In non-interactive mode, self-answers with sensible defaults recorded in assumptions.
    Never blocks on non-interactive mode.
    """
    system_prompt = _load_intake_prompt()
    doc_summary = _summarize_documents(documents)

    clarifications: List[ClarificationItem] = []
    assumptions: List[str] = []

    if interactive:
        logger.info("[INFO] Starting interactive intake interview...")
        q_system = (
            "Analyze the following agent brief and document summaries. "
            "Formulate AT MOST 5 clarifying questions that materially affect agent behavior. "
            "If no clarifications are needed, return an empty questions list."
        )
        q_user = f"AGENT BRIEF:\n{brief}\n\nDOCUMENT SUMMARIES:\n{doc_summary}"
        intake_q = generate_structured(llm, IntakeQuestions, q_system, q_user)

        questions = intake_q.questions[:5]
        for idx, q in enumerate(questions, 1):
            print(f"\n[Question {idx}/{len(questions)}] {q}")
            try:
                user_ans = input("Your answer (press Enter to use default assumption): ").strip()
            except (EOFError, KeyboardInterrupt):
                user_ans = ""

            if user_ans:
                clarifications.append(ClarificationItem(question=q, answer=user_ans))
            else:
                default_ans = "Default: proceed with standard industry best practices."
                clarifications.append(ClarificationItem(question=q, answer=default_ans))
                assumptions.append(f"For question '{q}', assumed: {default_ans}")

    user_prompt = (
        f"AGENT BRIEF:\n{brief}\n\n"
        f"AVAILABLE DOCUMENTS:\n{doc_summary}\n\n"
        f"INTERACTIVE CLARIFICATIONS PROVIDED:\n"
        f"{json.dumps([c.model_dump() for c in clarifications], indent=2) if clarifications else 'None'}\n"
    )

    requirements = generate_structured(llm, Requirements, system_prompt, user_prompt)

    # Enforce maximum 5 clarifications rule
    if len(requirements.clarifications) > 5:
        logger.warning("[WARNING] Trimming clarifications to the maximum allowable limit of 5.")
        requirements.clarifications = requirements.clarifications[:5]

    # Merge any interactive assumptions
    for a in assumptions:
        if a not in requirements.assumptions:
            requirements.assumptions.append(a)

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(requirements.model_dump_json(indent=2))
        logger.info(f"[INFO] Saved requirements specification to {output_file}")

    if approve_requirements:
        if interactive:
            print(f"\n[CHECKPOINT] Requirements saved to {output_file or 'requirements.json'}.")
            try:
                input("Review/edit requirements if needed. Press Enter to approve and continue...")
            except (EOFError, KeyboardInterrupt):
                pass
        else:
            logger.info("[INFO] Non-interactive mode: requirements auto-approved.")

    return requirements

