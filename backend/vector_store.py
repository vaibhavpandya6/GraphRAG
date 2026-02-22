"""
vector_store.py
Uses HuggingFaceEmbeddings (local, no API key) + Qdrant.
Compatible with qdrant-client >= 1.10.1
"""
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
import uuid


class VectorStore:
    def __init__(
        self,
        collection_name: str = "graphrag_docs",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        mode: str = "embedded",
        qdrant_path: str = "./qdrant_storage",
        host: str = "localhost",
        port: int = 6333,
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None
    ):
        print(f"Loading HuggingFace embeddings: {embedding_model}")
        print("(First run downloads ~90MB model — please wait...)")

        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        # Get embedding dimension
        test_vec = self.embeddings.embed_query("test")
        self.embedding_dim = len(test_vec)
        print(f"Embedding dim: {self.embedding_dim}")

        # Qdrant connection
        if mode == "embedded":
            self.client = QdrantClient(path=qdrant_path)
            print(f"Qdrant: embedded → {qdrant_path}")
        elif mode == "cloud" and qdrant_url:
            self.client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
            print(f"Qdrant: cloud → {qdrant_url}")
        else:
            self.client = QdrantClient(host=host, port=port)
            print(f"Qdrant: local → {host}:{port}")

        self.collection_name = collection_name
        self._ensure_collection()
        print("VectorStore ready ✅")

    def _ensure_collection(self):
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dim,
                    distance=Distance.COSINE
                )
            )
            print(f"Created collection: {self.collection_name}")
        else:
            print(f"Using collection: {self.collection_name}")

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> List[str]:
        """Embed and store chunks locally — no API calls, no rate limits."""
        if not chunks:
            return []

        texts = [c.get("text", "") for c in chunks]
        print(f"  Embedding {len(texts)} chunk(s) locally...")
        vectors = self.embeddings.embed_documents(texts)

        points = []
        ids = []
        for chunk, vector in zip(chunks, vectors):
            point_id = str(uuid.uuid4())
            ids.append(point_id)
            payload = {
                "chunk_id": chunk.get("id", ""),
                "text": chunk.get("text", ""),
                **chunk.get("metadata", {})
            }
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))

        self.client.upsert(collection_name=self.collection_name, points=points)
        print(f"  Stored {len(points)} vectors ✅")
        return ids

    def search(self, query: str, top_k: int = 5, doc_id: Optional[str] = None) -> List[Dict]:
        """Semantic search using query_points (qdrant-client >= 1.7)."""
        query_vector = self.embeddings.embed_query(query)

        search_filter = None
        if doc_id:
            search_filter = Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            )

        # Use query_points instead of deprecated search()
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            query_filter=search_filter,
            with_payload=True
        )

        # query_points returns a QueryResponse with .points
        points = results.points if hasattr(results, "points") else results

        return [
            {
                "chunk_id": p.payload.get("chunk_id", ""),
                "text": p.payload.get("text", ""),
                "score": p.score,
                "doc_id": p.payload.get("doc_id", ""),
                "filename": p.payload.get("filename", ""),
            }
            for p in points
        ]

    def as_langchain_retriever(self, top_k: int = 5):
        """Return a LangChain-compatible retriever for LCEL chains."""
        store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
        )
        return store.as_retriever(search_kwargs={"k": top_k})

    def delete_by_doc_id(self, doc_id: str):
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            )
        )

    def get_collection_info(self) -> Dict:
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "vectors_count": info.vectors_count,
                "points_count": info.points_count,
                "embedding_model": "HuggingFace (local)",
            }
        except Exception as e:
            return {"error": str(e)}

    def clear_collection(self):
        self.client.delete_collection(self.collection_name)
        self._ensure_collection()