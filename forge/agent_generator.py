"""Agent Generator: tool selection, calibrated retrieval parameters, and structured prompt generation."""
import json
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field

from config import BASE_DIR
from documents.base import LoadedDocument
from llm.base import LLMClient
from llm.structured import generate_structured
from schemas.agent_definition import (
    AgentDefinition,
    PromptSections,
    RetrievalConfig,
    ToolSelection,
    OutputContract,
    RefusalPolicy,
    CitationPolicy,
)
from schemas.groundability import GroundabilityReport, SupportStatus
from schemas.requirements import Requirements
from tools.registry import ToolRegistry
from utils.logging_setup import logger

class ToolConfirmationItem(BaseModel):
    name: str
    include: bool
    reason: str

class ToolConfirmationResult(BaseModel):
    confirmed_tools: List[ToolConfirmationItem] = Field(default_factory=list)

class PromptSectionsGeneration(BaseModel):
    role: str
    scope: str
    grounding: str
    refusal: str
    citation: str
    output_format: str

def _load_agent_gen_prompt() -> str:
    path = BASE_DIR / "prompts" / "agent_generator.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return "You are an expert AI Agent Architect. Generate prompt sections and policies."

def calibrate_retrieval_params(documents: List[LoadedDocument]) -> RetrievalConfig:
    """Calibrate chunk size, overlap, and top_k based on document characteristics."""
    total_pages = sum(len(d.pages) for d in documents)
    has_csv = any(d.document_type == "csv" for d in documents)

    if has_csv:
        # Tabular data benefits from compact chunks and higher top_k
        return RetrievalConfig(
            chunk_size=400,
            chunk_overlap=40,
            top_k=5,
            similarity_threshold=0.45,
        )
    elif total_pages > 20:
        return RetrievalConfig(
            chunk_size=600,
            chunk_overlap=60,
            top_k=4,
            similarity_threshold=0.50,
        )
    else:
        return RetrievalConfig(
            chunk_size=500,
            chunk_overlap=50,
            top_k=4,
            similarity_threshold=0.50,
        )

def generate_agent_definition(
    requirements: Requirements,
    groundability: GroundabilityReport,
    documents: List[LoadedDocument],
    llm: LLMClient,
    tool_registry: ToolRegistry,
    output_file: Optional[Path] = None,
) -> AgentDefinition:
    """
    Generate a complete, validated AgentDefinition.
    - Deterministic tool pre-filtering + LLM confirmation + registry validation.
    - Unsupported topics from groundability are integrated into refusal policy and prompt sections.
    - Retrieval parameters calibrated from document characteristics.
    """
    logger.info(f"[INFO] Generating AgentDefinition for '{requirements.agent_name}'...")

    # Step 1: Tool Selection
    candidate_tools = tool_registry.deterministic_prefilter(
        brief=requirements.purpose,
        must_answer=requirements.must_answer,
        capabilities=requirements.required_capabilities,
        documents=documents,
    )

    final_tools: List[ToolSelection] = []

    if candidate_tools:
        # LLM confirms candidate tools and provides justifications
        tool_details = [
            {"name": t.name, "description": t.description, "use_when": t.use_when}
            for t in tool_registry.list_tools()
            if t.name in candidate_tools
        ]
        conf_system = (
            "You are a strict tool attachment evaluator. "
            "Decide whether each candidate tool is strictly justified for the agent. "
            "If a tool is not needed, set include=false. Provide a concrete reason."
        )
        conf_user = (
            f"AGENT PURPOSE: {requirements.purpose}\n"
            f"MUST ANSWER: {requirements.must_answer}\n"
            f"CAPABILITIES: {requirements.required_capabilities}\n"
            f"CANDIDATE TOOLS: {json.dumps(tool_details, indent=2)}"
        )
        conf_result = generate_structured(llm, ToolConfirmationResult, conf_system, conf_user)

        for item in conf_result.confirmed_tools:
            if item.include and item.name in candidate_tools:
                final_tools.append(ToolSelection(name=item.name, reason=item.reason))
    else:
        logger.info("[INFO] Zero candidate tools identified. Agent will operate with no attached tools.")

    # Validate tool selection against registry
    tool_registry.validate_tool_selection([t.name for t in final_tools])

    # Step 2: Unpack unsupported topics from Groundability Report
    unsupported_topics = [
        t.topic for t in groundability.topics if t.status == SupportStatus.UNSUPPORTED
    ]
    refusal_list = list(set(requirements.must_refuse + unsupported_topics))

    # Step 3: Calibrate retrieval parameters
    retrieval_config = calibrate_retrieval_params(documents)

    # Step 4: Generate structured prompt sections
    gen_system = _load_agent_gen_prompt()
    gen_user = (
        f"AGENT NAME: {requirements.agent_name}\n"
        f"PURPOSE: {requirements.purpose}\n"
        f"AUDIENCE: {requirements.audience}\n"
        f"TONE: {requirements.tone}\n"
        f"ALLOWED SCOPE / MUST ANSWER: {requirements.must_answer}\n"
        f"MUST REFUSE TOPICS (including unsupported requirements): {refusal_list}\n"
        f"ATTACHED TOOLS: {[t.name for t in final_tools]}\n"
        f"CITATION REQUIRED: {requirements.citation_required}\n"
    )

    sections_data = generate_structured(llm, PromptSectionsGeneration, gen_system, gen_user)

    prompt_sections = PromptSections(
        role=sections_data.role,
        scope=sections_data.scope,
        grounding=sections_data.grounding,
        refusal=sections_data.refusal,
        citation=sections_data.citation,
        output_format=sections_data.output_format,
    )

    # Step 5: Construct complete validated AgentDefinition
    agent_def = AgentDefinition(
        name=requirements.agent_name,
        version="1.0.0",
        prompt_sections=prompt_sections,
        retrieval=retrieval_config,
        tools=final_tools,
        output_contract=OutputContract(
            format_type="markdown",
            require_citations=requirements.citation_required,
            refusal_prefix="I cannot answer this",
        ),
        refusal_policy=RefusalPolicy(
            topics_to_refuse=refusal_list,
            refusal_message="I cannot answer this question as it falls outside my verified scope or knowledge base.",
        ),
        citation_policy=CitationPolicy(
            style="[Doc: Page X]",
            enforce_validity=requirements.citation_required,
        ),
        knowledge_base_path="",
    )

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(agent_def.model_dump_json(indent=2))
        logger.info(f"[INFO] Saved agent definition to {output_file}")

    return agent_def

