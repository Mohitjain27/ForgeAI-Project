"""Sentence-aware document chunker with parameterized size and overlap."""
import re
from typing import List
from documents.base import DocumentChunk, LoadedDocument

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences/phrases while preserving punctuation."""
    # Split by paragraph first
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    segments: List[str] = []
    
    sentence_endings = re.compile(r'(?<=[.?!;])\s+')
    for p in paragraphs:
        # Split paragraph into sentences
        sentences = sentence_endings.split(p)
        for s in sentences:
            s_clean = s.strip()
            if s_clean:
                segments.append(s_clean)
    return segments

def chunk_document(
    doc: LoadedDocument,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[DocumentChunk]:
    """
    Chunk document text with sentence-aware character boundaries.
    Ensures chunk_overlap < chunk_size.
    Every chunk records {document, page, chunk_id, text, document_type}.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})"
        )

    chunks: List[DocumentChunk] = []
    chunk_counter = 0

    for page_num, page_text in doc.pages:
        if not page_text or not page_text.strip():
            continue

        sentences = split_into_sentences(page_text)
        if not sentences:
            sentences = [page_text.strip()]

        current_chunk_sentences: List[str] = []
        current_len = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            # If adding this sentence exceeds chunk_size and we already have content
            if current_len + sentence_len + 1 > chunk_size and current_chunk_sentences:
                chunk_text = " ".join(current_chunk_sentences).strip()
                chunk_counter += 1
                chunk_id = f"{doc.filename}#p{page_num}#c{chunk_counter}"
                chunks.append(
                    DocumentChunk(
                        document=doc.filename,
                        page=page_num,
                        chunk_id=chunk_id,
                        text=chunk_text,
                        document_type=doc.document_type,
                    )
                )

                # Compute overlap for the next chunk
                overlap_text = ""
                overlap_sentences: List[str] = []
                # Walk backward to find sentences that fit in chunk_overlap
                for prev_s in reversed(current_chunk_sentences):
                    if len(overlap_text) + len(prev_s) <= chunk_overlap:
                        overlap_sentences.insert(0, prev_s)
                        overlap_text = " ".join(overlap_sentences)
                    else:
                        break

                current_chunk_sentences = list(overlap_sentences)
                current_len = len(overlap_text)

            current_chunk_sentences.append(sentence)
            current_len += sentence_len + 1

        # Emit trailing chunk for the page
        if current_chunk_sentences:
            chunk_text = " ".join(current_chunk_sentences).strip()
            if chunk_text:
                chunk_counter += 1
                chunk_id = f"{doc.filename}#p{page_num}#c{chunk_counter}"
                chunks.append(
                    DocumentChunk(
                        document=doc.filename,
                        page=page_num,
                        chunk_id=chunk_id,
                        text=chunk_text,
                        document_type=doc.document_type,
                    )
                )

    return chunks

