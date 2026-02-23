"""
graph_builder.py
Uses LLMGraphTransformer with Groq. Stores nodes with BOTH `id` and `name`
so Cypher queries work correctly.
"""
from typing import List, Dict
from langchain_core.documents import Document
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph
from langchain_groq import ChatGroq


class GraphBuilder:
    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        groq_api_key: str,
        groq_model: str = "llama-3.3-70b-versatile"
    ):
        self.graph = Neo4jGraph(
            url=neo4j_uri,
            username=neo4j_user,
            password=neo4j_password,
        )

        self.llm = ChatGroq(
            model=groq_model,
            groq_api_key=groq_api_key,
            temperature=0,
        )

        self.graph_transformer = LLMGraphTransformer(llm=self.llm)

        self._setup_constraints()
        self._add_name_property_to_existing_nodes()  # fix existing data
        print(f"GraphBuilder ready — LLMGraphTransformer + Groq ({groq_model})")

    def _setup_constraints(self):
        try:
            self.graph.query("CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:__Entity__) REQUIRE e.id IS UNIQUE")
            self.graph.query("CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE")
            self.graph.query("CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE")
        except Exception as e:
            print(f"Constraint warning: {e}")

    def _add_name_property_to_existing_nodes(self):
        """
        LLMGraphTransformer stores entities with only `id`.
        Copy `id` → `name` for all entity nodes so Cypher can query by name.
        """
        try:
            result = self.graph.query("""
                MATCH (n)
                WHERE n.id IS NOT NULL AND n.name IS NULL
                  AND NOT n:Chunk AND NOT n:Document
                SET n.name = n.id
                RETURN count(n) AS updated
            """)
            updated = result[0].get("updated", 0) if result else 0
            if updated:
                print(f"  Fixed {updated} nodes: copied id → name")
        except Exception as e:
            print(f"  Name fix warning: {e}")

    def extract_and_store_graph(self, chunk_text: str, chunk_id: str, doc_id: str) -> int:
        doc = Document(
            page_content=chunk_text,
            metadata={"chunk_id": chunk_id, "doc_id": doc_id}
        )
        try:
            graph_docs = self.graph_transformer.convert_to_graph_documents([doc])
            self.graph.add_graph_documents(
                graph_docs,
                baseEntityLabel=True,
                include_source=True
            )
            # After storing, copy id → name for new nodes
            self.graph.query("""
                MATCH (n)
                WHERE n.id IS NOT NULL AND n.name IS NULL
                  AND NOT n:Chunk AND NOT n:Document
                SET n.name = n.id
            """)
            total_nodes = sum(len(gd.nodes) for gd in graph_docs)
            total_rels = sum(len(gd.relationships) for gd in graph_docs)
            print(f"  → {total_nodes} nodes, {total_rels} relationships extracted")
            return total_nodes
        except Exception as e:
            print(f"  → Graph extraction failed: {e}")
            return 0

    def store_document(self, doc_id: str, filename: str, total_chunks: int):
        self.graph.query(
            """
            MERGE (d:Document {id: $doc_id})
            SET d.filename = $filename,
                d.total_chunks = $total_chunks,
                d.created_at = datetime()
            """,
            params={"doc_id": doc_id, "filename": filename, "total_chunks": total_chunks}
        )

    def store_chunk(self, chunk_id: str, doc_id: str, chunk_index: int, text: str, vector_id: str):
        self.graph.query(
            """
            MERGE (c:Chunk {id: $chunk_id})
            SET c.text = $text,
                c.chunk_index = $chunk_index,
                c.vector_id = $vector_id
            WITH c
            MATCH (d:Document {id: $doc_id})
            MERGE (d)-[:HAS_CHUNK]->(c)
            """,
            params={
                "chunk_id": chunk_id, "doc_id": doc_id,
                "chunk_index": chunk_index, "text": text[:500],
                "vector_id": vector_id
            }
        )
        if chunk_index > 0:
            prev_id = f"{doc_id}_chunk_{chunk_index - 1}"
            try:
                self.graph.query(
                    """
                    MATCH (prev:Chunk {id: $prev_id}), (curr:Chunk {id: $curr_id})
                    MERGE (prev)-[:NEXT_CHUNK]->(curr)
                    """,
                    params={"prev_id": prev_id, "curr_id": chunk_id}
                )
            except Exception:
                pass

    def get_schema(self) -> str:
        try:
            self.graph.refresh_schema()
            return self.graph.schema
        except Exception as e:
            return f"Schema unavailable: {e}"

    def get_graph_stats(self) -> Dict:
        try:
            result = self.graph.query("""
                MATCH (d:Document) WITH count(d) AS docs
                MATCH (c:Chunk) WITH docs, count(c) AS chunks
                MATCH (e:__Entity__) WITH docs, chunks, count(e) AS entities
                RETURN docs, chunks, entities
            """)
            if result:
                return {
                    "documents": result[0].get("docs", 0),
                    "chunks": result[0].get("chunks", 0),
                    "entities": result[0].get("entities", 0)
                }
        except Exception as e:
            print(f"Stats error: {e}")
        return {"documents": 0, "chunks": 0, "entities": 0}

    @property
    def neo4j_graph(self):
        return self.graph