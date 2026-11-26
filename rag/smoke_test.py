"""CLI smoke test script: indexes a folder and prints top-k retrieval results."""
import argparse
import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from documents.loader import load_directory
from rag.pipeline import RAGPipeline

def main():
    parser = argparse.ArgumentParser(description="ForgeAI RAG Smoke Test")
    parser.add_argument("--folder", type=str, required=True, help="Folder containing documents")
    parser.add_argument("--query", type=str, required=True, help="Search query to test")
    parser.add_argument("--top-k", type=int, default=3, help="Top K results")
    parser.add_argument("--threshold", type=float, default=0.2, help="Similarity threshold")
    args = parser.parse_args()

    docs = load_directory(Path(args.folder))
    pipeline = RAGPipeline()
    retriever = pipeline.build_from_documents(
        docs=docs,
        chunk_size=500,
        chunk_overlap=50,
        top_k=args.top_k,
        similarity_threshold=args.threshold,
    )

    results = retriever.retrieve(args.query)
    print(f"\nQuery: {args.query}")
    print(f"Retrieved {len(results)} hits above threshold {args.threshold}:\n")
    for idx, (chunk, score) in enumerate(results, start=1):
        print(f"[{idx}] Score: {score:.4f} | Source: {chunk.document} (p.{chunk.page}) | ID: {chunk.chunk_id}")
        print(f"     Text: {chunk.text[:150]}...\n")

if __name__ == "__main__":
    main()
