"""
document_processor.py
Ingestion pipeline using LLMGraphTransformer for graph extraction.
HuggingFace embeddings for vectors — no API rate limits on embedding.
"""
import uuid
import time
from typing import List, Dict, Callable, Optional
from pathlib import Path
import pypdf
from graph_builder import GraphBuilder
from vector_store import VectorStore


def recursive_chunk(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Pure Python recursive text splitter."""
    separators = ["\n\n", "\n", ". ", " ", ""]

    def split(text: str, seps: List[str]) -> List[str]:
        if len(text) <= chunk_size or not seps:
            return [text.strip()] if text.strip() else []
        sep = seps[0]
        parts = text.split(sep)
        chunks, current = [], ""
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())
                if len(part) > chunk_size:
                    chunks.extend(split(part, seps[1:]))
                    current = ""
                else:
                    current = part
        if current.strip():
            chunks.append(current.strip())
        return chunks

    raw_chunks = split(text, separators)

    # Apply overlap
    final_chunks = []
    for i, chunk in enumerate(raw_chunks):
        if i == 0:
            final_chunks.append(chunk)
        else:
            tail = raw_chunks[i-1][-overlap:] if len(raw_chunks[i-1]) > overlap else raw_chunks[i-1]
            final_chunks.append(tail + " " + chunk)
    return final_chunks


class DocumentProcessor:
    def __init__(self, graph_builder: GraphBuilder, vector_store: VectorStore):
        self.graph = graph_builder
        self.vector = vector_store

    def _extract_pdf(self, file_path: str) -> str:
        text = ""
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n--- Page {i+1} ---\n{page_text}"
        return text.strip()

    def _extract_txt(self, file_path: str) -> str:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def process_document(
        self,
        file_path: str,
        filename: str,
        progress_callback: Optional[Callable[[str], None]] = None
    ) -> Dict:
        doc_id = f"doc_{uuid.uuid4().hex[:12]}"

        def log(msg: str):
            print(f"[Processor] {msg}")
            if progress_callback:
                progress_callback(msg)

        # ── 1. Extract text ───────────────────────────────────────────────
        log("Extracting text from document...")
        ext = Path(filename).suffix.lower()
        try:
            text = self._extract_pdf(file_path) if ext == ".pdf" else self._extract_txt(file_path)
        except Exception as e:
            return {"error": f"Text extraction failed: {e}", "doc_id": doc_id, "status": "failed"}

        if not text or len(text.strip()) < 20:
            return {"error": "Document is empty or unreadable", "doc_id": doc_id, "status": "failed"}

        log(f"Extracted {len(text):,} characters")

        # ── 2. Chunk ──────────────────────────────────────────────────────
        log("Splitting into chunks...")
        chunks = recursive_chunk(text, chunk_size=1000, overlap=200)
        total_chunks = len(chunks)
        log(f"Created {total_chunks} chunks")

        # ── 3. Store document node ────────────────────────────────────────
        log("Creating document node in Neo4j...")
        try:
            self.graph.store_document(doc_id, filename, total_chunks)
        except Exception as e:
            log(f"Warning: {e}")

        # ── 4. Build chunk records ────────────────────────────────────────
        chunk_records = [
            {
                "id": f"{doc_id}_chunk_{i}",
                "text": chunk_text,
                "metadata": {"doc_id": doc_id, "filename": filename, "chunk_index": i}
            }
            for i, chunk_text in enumerate(chunks)
        ]

        # ── 5. Embed ALL chunks (HuggingFace — local, no rate limits) ─────
        log(f"Embedding {total_chunks} chunks with HuggingFace (local, fast)...")
        try:
            vector_ids = self.vector.add_chunks(chunk_records)
            log(f"Embedded {len(vector_ids)} chunks ✅")
        except Exception as e:
            log(f"Embedding failed: {e}")
            vector_ids = [""] * total_chunks

        # ── 6. Store chunk nodes in Neo4j ─────────────────────────────────
        log("Storing chunk nodes in Neo4j...")
        for i, (chunk, vid) in enumerate(zip(chunk_records, vector_ids)):
            try:
                self.graph.store_chunk(
                    chunk_id=chunk["id"],
                    doc_id=doc_id,
                    chunk_index=i,
                    text=chunk["text"],
                    vector_id=vid or ""
                )
            except Exception as e:
                log(f"Warning chunk {i}: {e}")

        # ── 7. LLMGraphTransformer extraction (sampled, rate limited) ─────
        # Sample max 10 chunks to stay within Gemini free tier
        sample_step = max(1, total_chunks // 10)
        sampled = [chunk_records[i] for i in range(0, total_chunks, sample_step)][:10]
        log(f"Running LLMGraphTransformer on {len(sampled)}/{total_chunks} chunks...")

        entity_count = 0
        for i, chunk in enumerate(sampled):
            log(f"Graph extraction {i+1}/{len(sampled)}: chunk {chunk['id'].split('_')[-1]}...")
            try:
                count = self.graph.extract_and_store_graph(
                    chunk_text=chunk["text"],
                    chunk_id=chunk["id"],
                    doc_id=doc_id
                )
                entity_count += count
            except Exception as e:
                log(f"  Skipped: {e}")

            # Gemini free tier: 15 RPM → wait 5s between calls
            if i < len(sampled) - 1:
                log("  Waiting 5s (rate limit)...")
                time.sleep(5)

        log(f"✅ Done! {total_chunks} chunks indexed, {entity_count} entities extracted")

        return {
            "doc_id": doc_id,
            "filename": filename,
            "total_chunks": total_chunks,
            "embedded_chunks": len([v for v in vector_ids if v]),
            "entities_extracted": entity_count,
            "status": "success"
        }