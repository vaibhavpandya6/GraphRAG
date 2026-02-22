"""
retriever.py
GraphRAG retriever using:
  - GraphCypherQAChain from langchain_neo4j (compatible with Neo4jGraph)
  - LCEL vector RAG chain (HF embeddings + Qdrant)
  - Groq LLM for everything
"""
from typing import Dict
from langchain_neo4j import GraphCypherQAChain
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from graph_builder import GraphBuilder
from vector_store import VectorStore


VECTOR_RAG_PROMPT = ChatPromptTemplate.from_template("""
You are an expert assistant. Use the following document context to answer the question.
Be concise and accurate. If the context doesn't contain the answer, say so clearly.

Context:
{context}

Question: {question}

Answer:""")


SYNTHESIS_PROMPT = ChatPromptTemplate.from_template("""
You are an expert assistant synthesizing answers from two retrieval sources.

1. VECTOR SEARCH ANSWER (semantic document search):
{vector_answer}

2. GRAPH QUERY ANSWER (knowledge graph traversal):
{graph_answer}

Original Question: {question}

Synthesize both into one comprehensive, accurate final answer.
If one source has no relevant info, rely on the other.
Do not mention "vector search" or "graph query" — just give the answer.

Final Answer:""")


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

        # Groq LLM
        self.llm = ChatGroq(
            model=groq_model,
            groq_api_key=groq_api_key,
            temperature=0.2,
        )

        # ── GraphCypherQAChain from langchain_neo4j ───────────────────────
        # Must use langchain_neo4j version — compatible with Neo4jGraph object
        self.cypher_chain = GraphCypherQAChain.from_llm(
            llm=self.llm,
            graph=graph_builder.neo4j_graph,
            verbose=True,
            allow_dangerous_requests=True,
            return_intermediate_steps=True,
        )

        # ── LCEL Vector RAG Chain ─────────────────────────────────────────
        self.retriever = vector_store.as_langchain_retriever(top_k=5)

        def format_docs(docs) -> str:
            return "\n\n---\n\n".join(
                f"[Source: {doc.metadata.get('filename', 'unknown')}]\n{doc.page_content}"
                for doc in docs
            )

        self.vector_chain = (
            RunnablePassthrough.assign(
                context=lambda x: format_docs(self.retriever.invoke(x["question"]))
            )
            | VECTOR_RAG_PROMPT
            | self.llm
            | StrOutputParser()
        )

        # ── Synthesis chain ───────────────────────────────────────────────
        self.synthesis_chain = SYNTHESIS_PROMPT | self.llm | StrOutputParser()

        print(f"GraphRAGRetriever ready — GraphCypherQAChain + LCEL + Groq ({groq_model}) ✅")

    def _run_cypher_chain(self, query: str) -> Dict:
        try:
            result = self.cypher_chain.invoke({"query": query})
            answer = result.get("result", "No graph answer found.")
            cypher = ""
            steps = result.get("intermediate_steps", [])
            if steps:
                cypher = steps[0].get("query", "")
            return {"answer": answer, "cypher": cypher}
        except Exception as e:
            print(f"GraphCypherQAChain error: {e}")
            return {"answer": "Graph query could not be completed.", "cypher": ""}

    def _run_vector_chain(self, query: str) -> str:
        try:
            return self.vector_chain.invoke({"question": query})
        except Exception as e:
            print(f"Vector chain error: {e}")
            return "Vector search could not be completed."

    def answer(self, query: str, top_k: int = 5) -> Dict:
        """Full GraphRAG pipeline: vector + graph → Groq synthesis."""
        print(f"\n[Retriever] Query: {query}")

        print("[Retriever] Running LCEL vector chain...")
        vector_answer = self._run_vector_chain(query)

        print("[Retriever] Running GraphCypherQAChain...")
        graph_result = self._run_cypher_chain(query)
        graph_answer = graph_result["answer"]
        generated_cypher = graph_result["cypher"]

        print("[Retriever] Synthesizing final answer with Groq...")
        final_answer = self.synthesis_chain.invoke({
            "vector_answer": vector_answer,
            "graph_answer": graph_answer,
            "question": query
        })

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
                "vector_answer_preview": vector_answer[:200],
                "graph_answer_preview": graph_answer[:200],
                "generated_cypher": generated_cypher,
                "total_context_chunks": len(raw_sources)
            }
        }