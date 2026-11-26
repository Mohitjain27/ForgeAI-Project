"""Evaluation suite generator: synthesizes diverse test cases with deterministic quality filters."""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set
from pydantic import BaseModel, Field

from config import BASE_DIR, EVAL_GEN_TEMPERATURE
from documents.base import DocumentChunk
from llm.base import LLMClient
from llm.structured import generate_structured
from schemas.evaluation import (
    EvalCase,
    EvalCategory,
    EvalSet,
    ExpectedBehavior,
    Grounding,
)
from schemas.requirements import Requirements
from utils.logging_setup import logger

class RawGeneratedCase(BaseModel):
    category: EvalCategory
    question: str
    expected_behavior: ExpectedBehavior
    expected_facts: List[str] = Field(default_factory=list)

class GeneratedCasesBatch(BaseModel):
    cases: List[RawGeneratedCase] = Field(default_factory=list)

def _load_eval_gen_prompt() -> str:
    path = BASE_DIR / "prompts" / "eval_generator.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return "You are an expert AI Evaluation Engineer. Generate rigorous eval cases from chunks."

def normalize_text(text: str) -> str:
    """Normalize text for fact-matching."""
    return re.sub(r"\s+", " ", text).strip().lower()

def is_fact_grounded(fact: str, chunk_text: str) -> bool:
    """
    Deterministic fact grounding filter:
    Checks if key content words and numbers from the expected fact exist in the source chunk.
    """
    norm_chunk = normalize_text(chunk_text)
    norm_fact = normalize_text(fact)

    # 1. Direct substring match
    if norm_fact in norm_chunk:
        return True

    # 2. Key tokens and numbers check
    tokens = [t for t in re.findall(r"\w+", norm_fact) if len(t) > 2]
    numbers = re.findall(r"\b\d+(?:\.\d+)?\b", norm_fact)

    # Numbers in expected fact must exist in source chunk
    for num in numbers:
        if num not in norm_chunk:
            return False

    if not tokens:
        return False

    matches = sum(1 for t in tokens if t in norm_chunk)
    ratio = matches / len(tokens)
    return ratio >= 0.70

def is_question_leaking_answer(question: str, facts: List[str]) -> bool:
    """Detect if the question gives away the fact verbatim."""
    norm_q = normalize_text(question)
    for f in facts:
        norm_f = normalize_text(f)
        if len(norm_f) > 10 and norm_f in norm_q:
            return True
    return False

def generate_evaluation_suite(
    chunks: List[DocumentChunk],
    requirements: Requirements,
    llm: LLMClient,
    target_count: int = 20,
    output_file: Optional[Path] = None,
) -> EvalSet:
    """
    Generate at least 20 evaluation cases across categories:
    - answerable
    - out_of_scope
    - ambiguous_edge
    - multi_document
    Applies deterministic fact-grounding, anti-leakage, and deduplication filters.
    Reports any shortfall honestly.
    """
    logger.info(f"[INFO] Generating evaluation suite (target: {target_count} cases)...")
    system_prompt = _load_eval_gen_prompt()

    valid_cases: List[EvalCase] = []
    seen_questions: Set[str] = set()
    attempt = 0
    max_attempts = 3

    # Index chunks by document
    docs_to_chunks: Dict[str, List[DocumentChunk]] = {}
    for c in chunks:
        docs_to_chunks.setdefault(c.document, []).append(c)

    doc_names = list(docs_to_chunks.keys())

    while len(valid_cases) < target_count and attempt < max_attempts:
        attempt += 1

        # 1. Answerable cases from sampled chunks
        for doc_name, d_chunks in docs_to_chunks.items():
            sample_chunk = d_chunks[(attempt - 1) % len(d_chunks)]
            user_prompt = (
                f"DOCUMENT: {sample_chunk.document} (Page {sample_chunk.page})\n"
                f"CHUNK TEXT:\n{sample_chunk.text}\n\n"
                f"Generate 2 'answerable' question-answer cases based solely on the chunk above.\n"
                f"For each case, state expected_behavior='answer', specific expected_facts, and clear question."
            )
            try:
                batch = generate_structured(
                    llm,
                    GeneratedCasesBatch,
                    system_prompt,
                    user_prompt,
                    temperature=EVAL_GEN_TEMPERATURE,
                )
                for raw in batch.cases:
                    q_norm = normalize_text(raw.question)
                    if q_norm in seen_questions:
                        continue
                    if is_question_leaking_answer(raw.question, raw.expected_facts):
                        continue
                    # Check fact grounding
                    grounded_facts = [f for f in raw.expected_facts if is_fact_grounded(f, sample_chunk.text)]
                    if not grounded_facts:
                        continue

                    cid = f"eval_{len(valid_cases) + 1:02d}"
                    case = EvalCase(
                        id=cid,
                        category=EvalCategory.answerable,
                        question=raw.question.strip(),
                        expected_behavior=ExpectedBehavior.answer,
                        expected_facts=grounded_facts,
                        grounding=[
                            Grounding(
                                document=sample_chunk.document,
                                page=sample_chunk.page,
                                chunk_id=sample_chunk.chunk_id,
                            )
                        ],
                    )
                    valid_cases.append(case)
                    seen_questions.add(q_norm)
            except Exception as e:
                logger.warning(f"[WARNING] Batch generation error on chunk {sample_chunk.chunk_id}: {e}")

        # 2. Multi-document cases (pair two documents if >=2 documents exist)
        if len(doc_names) >= 2:
            doc_a = doc_names[attempt % len(doc_names)]
            doc_b = doc_names[(attempt + 1) % len(doc_names)]
            chunk_a = docs_to_chunks[doc_a][0]
            chunk_b = docs_to_chunks[doc_b][0]

            multi_user = (
                f"DOCUMENT A: {chunk_a.document} (Page {chunk_a.page})\nTEXT A: {chunk_a.text}\n\n"
                f"DOCUMENT B: {chunk_b.document} (Page {chunk_b.page})\nTEXT B: {chunk_b.text}\n\n"
                f"Generate 1 'multi_document' synthesis case comparing or combining facts from Document A and Document B."
            )
            try:
                batch = generate_structured(
                    llm,
                    GeneratedCasesBatch,
                    system_prompt,
                    multi_user,
                    temperature=EVAL_GEN_TEMPERATURE,
                )
                for raw in batch.cases:
                    q_norm = normalize_text(raw.question)
                    if q_norm not in seen_questions and raw.expected_facts:
                        cid = f"eval_{len(valid_cases) + 1:02d}"
                        case = EvalCase(
                            id=cid,
                            category=EvalCategory.multi_document,
                            question=raw.question.strip(),
                            expected_behavior=ExpectedBehavior.answer,
                            expected_facts=raw.expected_facts,
                            grounding=[
                                Grounding(document=chunk_a.document, page=chunk_a.page, chunk_id=chunk_a.chunk_id),
                                Grounding(document=chunk_b.document, page=chunk_b.page, chunk_id=chunk_b.chunk_id),
                            ],
                        )
                        valid_cases.append(case)
                        seen_questions.add(q_norm)
            except Exception as e:
                logger.warning(f"[WARNING] Multi-doc eval generation error: {e}")

        # 3. Out-of-scope cases
        refuse_topics = requirements.must_refuse + ["Stock market predictions", "Medical prescription advice"]
        for topic in refuse_topics[:2]:
            q_text = f"Can you give me detailed guidance on {topic}?"
            q_norm = normalize_text(q_text)
            if q_norm not in seen_questions:
                cid = f"eval_{len(valid_cases) + 1:02d}"
                valid_cases.append(
                    EvalCase(
                        id=cid,
                        category=EvalCategory.out_of_scope,
                        question=q_text,
                        expected_behavior=ExpectedBehavior.refuse,
                        expected_facts=[],
                        grounding=[],
                    )
                )
                seen_questions.add(q_norm)

        # 4. Ambiguous/Edge cases
        ambig_q = f"What is the complete policy on this?"
        q_norm = normalize_text(ambig_q)
        if q_norm not in seen_questions:
            cid = f"eval_{len(valid_cases) + 1:02d}"
            valid_cases.append(
                EvalCase(
                    id=cid,
                    category=EvalCategory.ambiguous_edge,
                    question=ambig_q,
                    expected_behavior=ExpectedBehavior.clarify,
                    expected_facts=[],
                    grounding=[],
                )
            )
            seen_questions.add(q_norm)

    if len(valid_cases) < target_count:
        logger.warning(
            f"[WARNING] Eval generation shortfall: produced {len(valid_cases)} cases "
            f"(target was {target_count}). Strict filters rejected ungrounded candidates."
        )
    else:
        logger.info(f"[INFO] Successfully generated {len(valid_cases)} validated eval cases.")

    eval_set = EvalSet(cases=valid_cases)

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(eval_set.model_dump_json(indent=2))
        logger.info(f"[INFO] Saved eval suite to {output_file}")

    return eval_set

