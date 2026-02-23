"""
retriever.py - GraphRAG retriever with schema-accurate Cypher generation.

Key fix: nodes store data in `id` property (not `name`).
After graph_builder fix, nodes will also have `name` = `id`.
Queries use both for compatibility.
"""
from typing import Dict
from langchain_neo4j import GraphCypherQAChain
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from graph_builder import GraphBuilder
from vector_store import VectorStore


VECTOR_RAG_PROMPT = ChatPromptTemplate.from_template(
    "You are an expert assistant. Use ONLY the context below to answer.\n"
    "If the context doesn't contain enough info, say so.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

SYNTHESIS_PROMPT = ChatPromptTemplate.from_template(
    "Use the information below to answer the question concisely.\n"
    "Prefer graph data for specific facts (names, roles, relationships).\n"
    "Prefer document context for explanations.\n"
    "Do NOT mention 'graph' or 'vector' — just give the answer.\n\n"
    "Graph Data: {graph_answer}\n\n"
    "Document Context: {vector_answer}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

CYPHER_GENERATION_TEMPLATE = """You are a Neo4j Cypher expert. Write a Cypher query to answer the question.

Schema:
{schema}

CRITICAL RULES:
- Nodes use the `id` property to store their name/value (e.g. Person {{id: "Alice"}})
- Also check `name` property as a fallback: use COALESCE(n.name, n.id)
- Match using: toLower(COALESCE(n.name, n.id)) CONTAINS toLower('search_value')
- RETURN COALESCE(n.name, n.id) AS name — always return human-readable values
- NEVER return raw node objects, always return specific properties
- Use the EXACT relationship types from the schema — do not invent new ones

Schema-based examples:
- "Who manages project X?" → MATCH (p:Person)-[:MANAGER]->(pr:Project) WHERE toLower(COALESCE(pr.name, pr.id)) CONTAINS toLower('X') RETURN COALESCE(p.name, p.id) AS manager
- "What projects did person X work on?" → MATCH (p:Person)-[:WORKED_ON]->(pr:Project) WHERE toLower(COALESCE(p.name, p.id)) CONTAINS toLower('X') RETURN COALESCE(pr.name, pr.id) AS project
- "Who leads department X?" → MATCH (p:Person)-[:LEADER]->(d:Department) WHERE toLower(COALESCE(d.name, d.id)) CONTAINS toLower('X') RETURN COALESCE(p.name, p.id) AS leader
- "Who reports to X?" → MATCH (p:Person)-[:REPORTS_TO]->(m:Person) WHERE toLower(COALESCE(m.name, m.id)) CONTAINS toLower('X') RETURN COALESCE(p.name, p.id) AS person
- "What database does project X use?" → MATCH (pr:Project)-[:USES]->(db:Database) WHERE toLower(COALESCE(pr.name, pr.id)) CONTAINS toLower('X') RETURN COALESCE(db.name, db.id) AS database

Question: {question}

Cypher query (ONLY the query, no explanation, no markdown backticks):"""

CYPHER_QA_TEMPLATE = """Answer the question based on Neo4j query results.

Question: {question}
Results: {context}

If results are empty, say: "I could not find this in the knowledge graph."
Otherwise state the answer clearly and directly.

Answer:"""


class GraphRAGRetriever:
    def __init__(
        self,
        graph_builder: GraphBuilder,
        vector_store: VectorStore,
        groq_api_key: str,
        groq_model: str = "llama-3.3-70b-versatile"
    ):
        self.graph_builder = graph_builder
        self.vector_store = vector_store
        self.neo4j_graph = graph_builder.neo4j_graph

        self.llm = ChatGroq(
            model=groq_model,
            groq_api_key=groq_api_key,
            temperature=0,
            max_tokens=1024,
        )

        # Refresh + print schema so we know exactly what Groq sees
        print("Loading Neo4j schema...")
        self.neo4j_graph.refresh_schema()
        print(f"Schema:\n{self.neo4j_graph.schema}\n")

        cypher_prompt = PromptTemplate(
            input_variables=["schema", "question"],
            template=CYPHER_GENERATION_TEMPLATE
        )
        cypher_qa_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=CYPHER_QA_TEMPLATE
        )

        self.cypher_chain = GraphCypherQAChain.from_llm(
            llm=self.llm,
            graph=self.neo4j_graph,
            cypher_prompt=cypher_prompt,
            qa_prompt=cypher_qa_prompt,
            verbose=True,
            allow_dangerous_requests=True,
            return_intermediate_steps=True,
            validate_cypher=True,
        )

        # LCEL vector chain
        self.lc_retriever = vector_store.as_langchain_retriever(top_k=5)

        def format_docs(docs) -> str:
            if not docs:
                return "No relevant documents found."
            return "\n\n---\n\n".join(
                f"[{doc.metadata.get('filename', 'doc')}]\n{doc.page_content}"
                for doc in docs
            )

        self.vector_chain = (
            RunnablePassthrough.assign(
                context=lambda x: format_docs(self.lc_retriever.invoke(x["question"]))
            )
            | VECTOR_RAG_PROMPT
            | self.llm
            | StrOutputParser()
        )

        self.synthesis_chain = SYNTHESIS_PROMPT | self.llm | StrOutputParser()
        print(f"GraphRAGRetriever ready ✅  ({groq_model})")

    def _is_empty_answer(self, answer: str) -> bool:
        if not answer or not answer.strip():
            return True
        lower = answer.lower().strip()
        empty_phrases = [
            "i don't know", "i do not know", "don't know",
            "no answer", "not enough information", "no information",
            "could not find", "cannot find", "can't find",
            "failed", "don't have", "do not have",
            "unable to", "no relevant", "not find",
            "i could not", "no data", "no relevant graph data",
        ]
        return any(p in lower for p in empty_phrases)

    def _run_vector_chain(self, query: str) -> str:
        try:
            result = self.vector_chain.invoke({"question": query})
            answer = (result or "").strip()
            print(f"[Vector] {answer[:150]}")
            return answer
        except Exception as e:
            print(f"[Vector] Error: {e}")
            return ""

    def _run_cypher_chain(self, query: str) -> Dict:
        try:
            result = self.cypher_chain.invoke({"query": query})
            steps = result.get("intermediate_steps", [])
            cypher = steps[0].get("query", "") if steps else ""
            rows = steps[-1].get("context", []) if steps else []

            print(f"[Graph] Cypher: {cypher}")
            print(f"[Graph] Rows: {rows}")

            # Parse raw rows — most reliable source of truth
            if rows:
                values = []
                for row in rows:
                    if isinstance(row, dict):
                        for v in row.values():
                            if v is not None and str(v).strip():
                                values.append(str(v).strip())
                    elif row is not None:
                        values.append(str(row).strip())
                if values:
                    answer = ", ".join(dict.fromkeys(values))
                    print(f"[Graph] Parsed answer: {answer}")
                    return {"answer": answer, "cypher": cypher}

            # Fallback to LLM-generated answer
            llm_answer = (result.get("result") or "").strip()
            print(f"[Graph] LLM answer: {llm_answer}")
            return {"answer": llm_answer, "cypher": cypher}

        except Exception as e:
            print(f"[Graph] Error: {e}")
            return {"answer": "", "cypher": ""}

    def answer(self, query: str, top_k: int = 5) -> Dict:
        print(f"\n{'='*50}\n[Query] {query}\n{'='*50}")

        print("[Step 1] Vector chain...")
        vector_answer = self._run_vector_chain(query)

        print("[Step 2] Cypher chain...")
        graph_result = self._run_cypher_chain(query)
        graph_answer = graph_result["answer"]
        generated_cypher = graph_result["cypher"]

        v_empty = self._is_empty_answer(vector_answer)
        g_empty = self._is_empty_answer(graph_answer)
        print(f"[Step 3] vector_ok={not v_empty}, graph_ok={not g_empty}")

        if v_empty and g_empty:
            final_answer = "I could not find relevant information to answer your question."
        elif v_empty:
            final_answer = graph_answer
        elif g_empty:
            final_answer = vector_answer
        else:
            try:
                final_answer = self.synthesis_chain.invoke({
                    "vector_answer": vector_answer,
                    "graph_answer": graph_answer,
                    "question": query
                }).strip()
            except Exception as e:
                print(f"[Synthesis] Error: {e}")
                final_answer = graph_answer if not g_empty else vector_answer

        if not final_answer:
            final_answer = vector_answer or graph_answer or "No answer could be generated."

        print(f"[Final] {len(final_answer)} chars: {final_answer[:100]}")

        raw_sources = self.vector_store.search(query, top_k=top_k)

        return {
            "answer": final_answer,
            "sources": [
                {
                    "chunk_id": s.get("chunk_id"),
                    "text_preview": s.get("text", "")[:200] + "...",
                    "score": round(s.get("score", 0), 3),
                    "source": "vector",
                    "filename": s.get("filename", "")
                }
                for s in raw_sources
            ],
            "retrieval_info": {
                "vector_answer_preview": vector_answer[:300],
                "graph_answer_preview": graph_answer[:300],
                "generated_cypher": generated_cypher,
                "total_context_chunks": len(raw_sources)
            }
        }