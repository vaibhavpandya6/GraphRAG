"""
main.py — FastAPI GraphRAG backend
"""
import os
import tempfile
import asyncio
import traceback
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="GraphRAG API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_graph_builder = None
_vector_store  = None
_retriever     = None
_init_error    = None   # store any startup error here
processing_status: dict = {}


def init_components():
    """Initialize all components. Raises clearly if anything fails."""
    global _graph_builder, _vector_store, _retriever, _init_error

    if _retriever is not None:
        return  # already ready

    if _init_error:
        raise RuntimeError(f"Previous init failed: {_init_error}")

    try:
        from graph_builder import GraphBuilder
        from vector_store import VectorStore
        from retriever import GraphRAGRetriever

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if not groq_key:
            raise ValueError("GROQ_API_KEY is not set in .env")

        neo4j_uri  = os.getenv("NEO4J_URI", "").strip()
        neo4j_user = os.getenv("NEO4J_USERNAME", "neo4j").strip()
        neo4j_pass = os.getenv("NEO4J_PASSWORD", "").strip()
        if not neo4j_uri or not neo4j_pass:
            raise ValueError("NEO4J_URI or NEO4J_PASSWORD is not set in .env")

        groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

        print("── Initializing GraphBuilder ──")
        _graph_builder = GraphBuilder(
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_pass,
            groq_api_key=groq_key,
            groq_model=groq_model
        )
        print("GraphBuilder ✅")

        print("── Initializing VectorStore ──")
        _vector_store = VectorStore(
            collection_name=os.getenv("COLLECTION_NAME", "graphrag_docs"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            mode=os.getenv("QDRANT_MODE", "embedded"),
            qdrant_path=os.getenv("QDRANT_PATH", "./qdrant_storage"),
            host=os.getenv("QDRANT_HOST", "localhost"),
            port=int(os.getenv("QDRANT_PORT", 6333)),
            qdrant_url=os.getenv("QDRANT_URL") or None,
            qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
        )
        print("VectorStore ✅")

        print("── Initializing GraphRAGRetriever ──")
        _retriever = GraphRAGRetriever(
            graph_builder=_graph_builder,
            vector_store=_vector_store,
            groq_api_key=groq_key,
            groq_model=groq_model
        )
        print("GraphRAGRetriever ✅")
        print("═══ All components ready ✅ ═══")

    except Exception as e:
        tb = traceback.format_exc()
        _init_error = str(e)
        print(f"❌ INIT FAILED:\n{tb}")
        raise


def get_components():
    init_components()
    return _graph_builder, _vector_store, _retriever


# ── Startup: eagerly initialize so errors are visible immediately ─────────────
@app.on_event("startup")
async def startup():
    loop = asyncio.get_event_loop()
    try:
        await loop.run_in_executor(None, init_components)
    except Exception as e:
        print(f"❌ Startup init failed: {e}")
        print("Server will still run but /query will fail until fixed.")


# ── Routes ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


@app.get("/health")
async def health():
    return {
        "status": "ok" if _retriever is not None else "degraded",
        "retriever_ready": _retriever is not None,
        "init_error": _init_error,
        "llm": "Groq",
        "embeddings": "HuggingFace (local)",
    }


@app.post("/upload")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    allowed = {".pdf", ".txt", ".md"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported: {ext}. Allowed: {allowed}")

    content = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    task_id = f"task_{os.urandom(6).hex()}"
    processing_status[task_id] = {
        "status": "processing",
        "filename": file.filename,
        "progress": "Queued..."
    }
    background_tasks.add_task(_process_task, tmp_path, file.filename, task_id)
    return {"task_id": task_id, "filename": file.filename, "message": f"Processing '{file.filename}'"}


async def _process_task(file_path: str, filename: str, task_id: str):
    try:
        gb, vs, _ = get_components()
        from document_processor import DocumentProcessor
        processor = DocumentProcessor(gb, vs)

        def on_progress(msg: str):
            processing_status[task_id]["progress"] = msg

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: processor.process_document(file_path, filename, on_progress)
        )
        processing_status[task_id] = {
            "status": "completed",
            "filename": filename,
            **result
        }
        print(f"✅ Task {task_id} completed")

    except Exception as e:
        tb = traceback.format_exc()
        print(f"❌ Task {task_id} failed:\n{tb}")
        processing_status[task_id] = {
            "status": "failed",
            "filename": filename,
            "error": str(e)
        }
    finally:
        try:
            os.unlink(file_path)
        except Exception:
            pass


@app.get("/upload/status/{task_id}")
async def get_status(task_id: str):
    if task_id not in processing_status:
        raise HTTPException(status_code=404, detail="Task not found")
    return processing_status[task_id]


@app.post("/query")
async def query_endpoint(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if _retriever is None:
        msg = f"Retriever not initialized. Init error: {_init_error or 'unknown'}"
        raise HTTPException(status_code=503, detail=msg)

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: _retriever.answer(request.query, top_k=request.top_k)
        )
        return result
    except Exception as e:
        tb = traceback.format_exc()
        print(f"❌ Query error:\n{tb}")
        raise HTTPException(status_code=500, detail=f"{str(e)}\n\nTraceback:\n{tb}")


@app.get("/schema")
async def get_schema():
    try:
        gb, _, _ = get_components()
        return {"schema": gb.get_schema()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    try:
        gb, vs, _ = get_components()
        return {
            "graph": gb.get_graph_stats(),
            "vector_store": vs.get_collection_info(),
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/tasks")
async def list_tasks():
    return processing_status


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)