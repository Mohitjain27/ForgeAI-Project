"""Tests for Phase 3: Intake interview and Groundability assessment using FakeLLM."""
import json
from pathlib import Path
import pytest

from documents.base import LoadedDocument, DocumentChunk
from forge.intake import run_intake
from forge.groundability import assess_groundability
from rag.retriever import Retriever
from rag.vector_store import FAISSVectorStore
from rag.embeddings import EmbeddingEngine
from schemas.requirements import Requirements, ClarificationItem
from schemas.groundability import SupportStatus
from tests.test_structured import FakeLLM

def test_intake_non_interactive_never_blocks(tmp_path: Path):
    canned_requirements = Requirements(
        agent_name="ServiceBot",
        purpose="General enterprise assistance",
        audience=["Staff"],
        tone="professional",
        scope=["Answering questions"],
        must_answer=["Expense reporting", "IT Support"],
        must_refuse=["Salary negotiation"],
        clarifications=[
            ClarificationItem(question=f"Q{i}", answer=f"A{i}") for i in range(7)
        ],  # 7 clarifications provided
        assumptions=["Default assumption 1"],
    )

    fake_llm = FakeLLM([
        canned_requirements.model_dump_json(),
    ])

    docs = [
        LoadedDocument(
            filename="sample.txt",
            document_type="text",
            pages=[(1, "Sample policy text")],
        )
    ]

    out_file = tmp_path / "requirements.json"
    req = run_intake(
        brief="Build a service bot for staff.",
        documents=docs,
        llm=fake_llm,
        interactive=False,
        output_file=out_file,
    )

    # Verify non-interactive execution succeeded without blocking
    assert req.agent_name == "ServiceBot"
    # Clarifications must be trimmed to <= 5
    assert len(req.clarifications) <= 5
    assert out_file.exists()

def test_groundability_deterministic_unsupported(tmp_path: Path):
    # Vector store with only hydraulic pump documents
    engine = EmbeddingEngine()
    chunk = DocumentChunk(
        document="pump.txt",
        page=1,
        chunk_id="pump.txt#p1#c1",
        text="Hydraulic pump pressure specifications and operating limits.",
        document_type="text",
    )
    embeddings = engine.embed_texts([chunk.text])
    store = FAISSVectorStore(dimension=embeddings.shape[1])
    store.add([chunk], embeddings)

    retriever = Retriever(vector_store=store, embedding_engine=engine, top_k=2, similarity_threshold=0.2)

    # Requirements contains one grounded topic and one completely unsupported topic
    req = Requirements(
        agent_name="TestBot",
        purpose="Test",
        must_answer=["Hydraulic pump pressure", "Company paternity leave policy"],
    )

    # Even if LLM tries to hallucinate SUPPORTED for paternity leave, deterministic gate will override it
    fake_llm = FakeLLM([
        # Response 1: Hydraulic pump
        json.dumps({
            "status": "SUPPORTED",
            "evidence": [{
                "document": "pump.txt",
                "page": 1,
                "chunk_id": "pump.txt#p1#c1",
                "snippet": "Hydraulic pump pressure specifications",
            }],
            "reason": "Directly covered in pump.txt",
            "recommendation": "Include as core topic",
        }),
        # Response 2: Paternity leave (LLM falsely claims supported)
        json.dumps({
            "status": "SUPPORTED",
            "evidence": [{
                "document": "pump.txt",
                "page": 1,
                "chunk_id": "fabricated_chunk_id",
                "snippet": "Fake snippet",
            }],
            "reason": "Hallucinated reason",
            "recommendation": "Keep",
        }),
    ])

    report = assess_groundability(
        requirements=req,
        retriever=retriever,
        llm=fake_llm,
        output_file=tmp_path / "groundability.json",
    )

    assert len(report.topics) == 2
    topic_pump = next(t for t in report.topics if t.topic == "Hydraulic pump pressure")
    assert topic_pump.status == SupportStatus.SUPPORTED
    assert len(topic_pump.evidence) == 1
    assert topic_pump.evidence[0].chunk_id == "pump.txt#p1#c1"

    topic_leave = next(t for t in report.topics if t.topic == "Company paternity leave policy")
    # Must be overridden to UNSUPPORTED because pump.txt has virtually zero similarity to paternity leave
    assert topic_leave.status == SupportStatus.UNSUPPORTED
    # Fabricated chunk ID must be filtered out
    assert len(topic_leave.evidence) == 0
    assert report.unsupported_count >= 1

