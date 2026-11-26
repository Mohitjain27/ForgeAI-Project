"""Tests for Phase 2: Document loaders, chunking, embeddings, and RAG retrieval."""
from pathlib import Path
import pytest
import pandas as pd
import docx
from reportlab.pdfgen import canvas

from documents.base import LoadedDocument, DocumentChunk, UnsupportedFileTypeError
from documents.loader import load_directory, load_document
from rag.chunker import chunk_document
from rag.embeddings import EmbeddingEngine
from rag.vector_store import FAISSVectorStore
from rag.retriever import Retriever
from rag.pipeline import RAGPipeline

@pytest.fixture
def sample_docs_dir(tmp_path: Path) -> Path:
    """Create sample files of every supported type in a temp folder."""
    # 1. TXT
    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("Antigravity is an AI engine. It builds autonomous agent pipelines.", encoding="utf-8")

    # 2. CSV
    csv_file = tmp_path / "inventory.csv"
    df = pd.DataFrame([
        {"item": "Hydraulic Pump", "sku": "HP-101", "stock": 42},
        {"item": "Turbine Valve", "sku": "TV-202", "stock": 15},
    ])
    df.to_csv(csv_file, index=False)

    # 3. DOCX
    docx_file = tmp_path / "memo.docx"
    doc = docx.Document()
    doc.add_heading("Company Remote Policy", level=1)
    doc.add_paragraph("Remote employees may request home office equipment reimbursement up to $500.")
    doc.save(str(docx_file))

    # 4. PDF
    pdf_file = tmp_path / "report.pdf"
    c = canvas.Canvas(str(pdf_file))
    c.drawString(100, 750, "Annual Financial Report.")
    c.drawString(100, 730, "The operating revenue increased by 18 percent this fiscal year.")
    c.showPage()
    c.save()

    return tmp_path

def test_load_all_document_types(sample_docs_dir: Path):
    docs = load_directory(sample_docs_dir)
    assert len(docs) == 4
    filenames = {d.filename for d in docs}
    assert "sample.txt" in filenames
    assert "inventory.csv" in filenames
    assert "memo.docx" in filenames
    assert "report.pdf" in filenames

    # Check CSV dataframe retention
    csv_doc = next(d for d in docs if d.filename == "inventory.csv")
    assert csv_doc.raw_dataframe is not None
    assert len(csv_doc.raw_dataframe) == 2

def test_unsupported_file_type(tmp_path: Path):
    unsupported = tmp_path / "unknown.xyz"
    unsupported.write_text("Hello")
    with pytest.raises(UnsupportedFileTypeError):
        load_document(unsupported)

def test_chunk_metadata_and_overlap():
    text = (
        "First sentence of the document. Second sentence with important facts. "
        "Third sentence details more context. Fourth sentence finishes the paragraph."
    )
    doc = LoadedDocument(filename="test.txt", document_type="text", pages=[(1, text)])
    chunks = chunk_document(doc, chunk_size=70, chunk_overlap=25)

    assert len(chunks) >= 2
    for c in chunks:
        assert c.document == "test.txt"
        assert c.page == 1
        assert c.chunk_id.startswith("test.txt#p1#c")
        assert len(c.text) > 0
        assert c.document_type == "text"

def test_faiss_vector_store_persistence(tmp_path: Path):
    engine = EmbeddingEngine()
    chunks = [
        DocumentChunk(
            document="doc1.txt",
            page=1,
            chunk_id="doc1#p1#c1",
            text="Hydraulic pump maintenance instructions and safety guidelines.",
            document_type="text",
        ),
        DocumentChunk(
            document="doc2.txt",
            page=1,
            chunk_id="doc2#p1#c1",
            text="Standard vacation leave and sick time policy.",
            document_type="text",
        ),
    ]
    texts = [c.text for c in chunks]
    embeddings = engine.embed_texts(texts)

    store = FAISSVectorStore(dimension=embeddings.shape[1])
    store.add(chunks, embeddings)

    # Save and reload
    kb_dir = tmp_path / "kb"
    store.save(kb_dir)

    loaded_store = FAISSVectorStore.load(kb_dir)
    assert len(loaded_store.chunks) == 2
    assert loaded_store.chunks[0].chunk_id == "doc1#p1#c1"
    assert loaded_store.index.ntotal == 2

def test_retriever_query_and_threshold(tmp_path: Path):
    engine = EmbeddingEngine()
    pipeline = RAGPipeline(embedding_engine=engine)

    doc1 = LoadedDocument(
        filename="equipment.txt",
        document_type="text",
        pages=[(1, "The hydraulic pump pressure must never exceed 3000 PSI to avoid catastrophic failure.")],
    )
    doc2 = LoadedDocument(
        filename="leave.txt",
        document_type="text",
        pages=[(1, "Employees receive 20 days of paid annual vacation leave.")],
    )

    retriever = pipeline.build_from_documents(
        docs=[doc1, doc2],
        chunk_size=300,
        chunk_overlap=30,
        output_dir=tmp_path / "test_kb",
        top_k=2,
        similarity_threshold=0.3,
    )

    # Query matching equipment
    hits = retriever.retrieve("What is the maximum PSI for the hydraulic pump?")
    assert len(hits) >= 1
    best_chunk, best_score = hits[0]
    assert best_chunk.document == "equipment.txt"
    assert "hydraulic pump" in best_chunk.text.lower()
    assert best_score >= 0.3

    # Query with strict threshold should filter irrelevant
    strict_hits = retriever.retrieve("Completely unrelated astrophysical black holes", similarity_threshold=0.9)
    assert len(strict_hits) == 0

