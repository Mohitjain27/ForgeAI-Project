"""Tests for Phase 1 Pydantic schemas."""
import pytest
from pydantic import ValidationError

from schemas.requirements import Requirements, ClarificationItem
from schemas.agent_definition import (
    PromptSections,
    RetrievalConfig,
    ToolSelection,
    AgentDefinition,
    OutputContract,
    RefusalPolicy,
    CitationPolicy,
)
from schemas.evaluation import EvalCase, EvalSet, EvalCategory, ExpectedBehavior, Grounding

def test_requirements_validation():
    # Valid requirements
    req = Requirements(
        agent_name="TestAgent",
        purpose="Testing",
        audience=["Engineers", "", "  "],
        must_answer=["How to test", "   "],
        clarifications=[
            ClarificationItem(question=f"Q{i}", answer=f"A{i}") for i in range(5)
        ],
    )
    # Check blank items stripped
    assert req.audience == ["Engineers"]
    assert req.must_answer == ["How to test"]
    assert len(req.clarifications) == 5

    # Clarifications beyond 5 are trimmed to 5
    req_extra = Requirements(
        agent_name="CappedAgent",
        purpose="Testing",
        clarifications=[
            ClarificationItem(question=f"Q{i}", answer=f"A{i}") for i in range(8)
        ],
    )
    assert len(req_extra.clarifications) == 5

def test_retrieval_config_overlap_validator():
    # Valid
    config = RetrievalConfig(chunk_size=500, chunk_overlap=100)
    assert config.chunk_overlap == 100

    # Invalid: overlap >= chunk_size
    with pytest.raises(ValidationError) as exc:
        RetrievalConfig(chunk_size=500, chunk_overlap=500)
    assert "chunk_overlap" in str(exc.value)

    with pytest.raises(ValidationError):
        RetrievalConfig(chunk_size=500, chunk_overlap=600)

def test_prompt_sections_render():
    sections = PromptSections(
        role="You are an expert assistant.",
        scope="Answer domain questions.",
        grounding="Rely only on provided evidence.",
        refusal="Refuse out of scope questions.",
        citation="Cite sources [Doc: Page X].",
        output_format="Return concise markdown.",
    )
    rendered = sections.render()
    assert "### ROLE & PERSONA" in rendered
    assert "You are an expert assistant." in rendered
    assert "### SCOPE & CAPABILITIES" in rendered
    assert "### GROUNDING & TRUTHFULNESS" in rendered
    assert "### REFUSAL & BOUNDARIES" in rendered
    assert "### CITATION POLICY" in rendered
    assert "### OUTPUT FORMAT" in rendered

def test_agent_definition_duplicate_tools():
    sections = PromptSections(
        role="r", scope="s", grounding="g", refusal="rf", citation="c", output_format="o"
    )
    # Valid: unique tools
    agent = AgentDefinition(
        name="ToolAgent",
        prompt_sections=sections,
        tools=[
            ToolSelection(name="calculator", reason="arithmetic"),
            ToolSelection(name="weather", reason="weather forecast"),
        ],
    )
    assert len(agent.tools) == 2

    # Invalid: duplicate tools
    with pytest.raises(ValidationError) as exc:
        AgentDefinition(
            name="BadToolAgent",
            prompt_sections=sections,
            tools=[
                ToolSelection(name="calculator", reason="first reason"),
                ToolSelection(name="calculator", reason="second reason"),
            ],
        )
    assert "Duplicate tools detected" in str(exc.value)

def test_eval_case_answerable_rules():
    # Answerable case without expected_facts fails
    with pytest.raises(ValidationError):
        EvalCase(
            id="eval_1",
            category=EvalCategory.answerable,
            question="What is the policy?",
            expected_behavior=ExpectedBehavior.answer,
            expected_facts=[],
            grounding=[Grounding(document="policy.pdf", page=1, chunk_id="c1")],
        )

    # Answerable case without grounding fails
    with pytest.raises(ValidationError):
        EvalCase(
            id="eval_2",
            category=EvalCategory.answerable,
            question="What is the policy?",
            expected_behavior=ExpectedBehavior.answer,
            expected_facts=["Fact 1"],
            grounding=[],
        )

    # Answerable case with both passes
    case = EvalCase(
        id="eval_3",
        category=EvalCategory.answerable,
        question="What is the policy?",
        expected_behavior=ExpectedBehavior.answer,
        expected_facts=["Fact 1"],
        grounding=[Grounding(document="policy.pdf", page=1, chunk_id="c1")],
    )
    assert case.expected_facts == ["Fact 1"]

    # Refuse case does not require facts or grounding
    refuse_case = EvalCase(
        id="eval_4",
        category=EvalCategory.out_of_scope,
        question="What is the capital of France?",
        expected_behavior=ExpectedBehavior.refuse,
    )
    assert refuse_case.expected_behavior == ExpectedBehavior.refuse

def test_eval_set_unique_ids():
    case1 = EvalCase(
        id="eval_1",
        category=EvalCategory.out_of_scope,
        question="Q1",
        expected_behavior=ExpectedBehavior.refuse,
    )
    case2 = EvalCase(
        id="eval_2",
        category=EvalCategory.out_of_scope,
        question="Q2",
        expected_behavior=ExpectedBehavior.refuse,
    )
    eval_set = EvalSet(cases=[case1, case2])
    assert len(eval_set.cases) == 2

    # Duplicate IDs fail
    case3 = EvalCase(
        id="eval_1",
        category=EvalCategory.out_of_scope,
        question="Q3",
        expected_behavior=ExpectedBehavior.refuse,
    )
    with pytest.raises(ValidationError) as exc:
        EvalSet(cases=[case1, case3])
    assert "Duplicate eval case IDs detected" in str(exc.value)
