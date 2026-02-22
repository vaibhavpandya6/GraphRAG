# GraphRAG — Knowledge Intelligence System

A full **Graph-enhanced Retrieval Augmented Generation** system using:
- 🧠 **Gemini 1.5 Flash** (free tier) — LLM + embeddings
- 🕸 **Neo4j** — Knowledge graph storage
- 🎯 **Qdrant** — Vector similarity search
- ⛓ **LangChain** — Orchestration
- 🚀 **FastAPI** — Backend API

---

## Architecture

```
PDF/TXT Upload
     │
     ▼
┌─────────────────────────────┐
│   Document Processor        │
│  • Extract text (pypdf)     │
│  • Chunk (800 chars, 150    │
│    overlap, recursive)      │
└────────┬────────────────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌───────┐  ┌──────────────────┐
│Qdrant │  │  Neo4j Graph     │
│Vector │  │  • Document node │
│  DB   │  │  • Chunk nodes   │
│(embed)│  │  • Entity nodes  │
└───┬───┘  │  • Relationships │
    │      └────────┬─────────┘
    │               │
    └───────┬───────┘
            │
     Query Time
            │
    ┌───────┴────────┐
    │  GraphRAG      │
    │  Retriever     │
    │                │
    │ 1. Vector      │
    │    search      │
    │    (Qdrant)    │
    │                │
    │ 2. Entity      │
    │    extract     │
    │    from query  │
    │                │
    │ 3. Graph       │
    │    traverse    │
    │    (Neo4j)     │
    │                │
    │ 4. Dedupe +    │
    │    rank        │
    └───────┬────────┘
            │
            ▼
     Gemini 1.5 Flash
     (Answer synthesis)
            │
            ▼
       Final Answer
```

---

## Quick Start

### 1. Prerequisites

- Python 3.10+
- Docker & Docker Compose
- [Gemini API key](https://makersuite.google.com/app/apikey) (free)

### 2. Start Databases

```bash
docker compose up -d
```

Wait 30 seconds for Neo4j and Qdrant to initialize.

Verify:
- Neo4j Browser: http://localhost:7474 (user: `neo4j`, pass: `graphrag123`)
- Qdrant Dashboard: http://localhost:6333/dashboard

### 3. Backend Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

**.env file:**
```env
GEMINI_API_KEY=your_gemini_api_key_here
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=graphrag123
QDRANT_HOST=localhost
QDRANT_PORT=6333
COLLECTION_NAME=graphrag_docs
```

### 4. Run Backend

```bash
cd backend
python main.py
```

API will be live at: http://localhost:8000
API docs: http://localhost:8000/docs

### 5. Open Frontend

Simply open `frontend/index.html` in your browser.

Set the API URL to `http://localhost:8000` in the sidebar (default).

---

## Usage

1. **Upload a document** — Drag & drop or click upload. Processing is async (runs in background). Entity extraction takes ~1.2s per chunk (Gemini free tier: 15 RPM).

2. **Ask questions** — Type in the query box, press Enter or click Search.

3. **See results** — The system shows:
   - Number of vector hits (Qdrant)
   - Number of graph hits (Neo4j)
   - Detected entities from your query
   - Gemini's synthesized answer
   - Source chunks with scores

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/upload` | Upload document (async) |
| GET | `/upload/status/{task_id}` | Poll processing status |
| POST | `/query` | Query GraphRAG |
| GET | `/stats` | Neo4j + Qdrant stats |
| GET | `/health` | Health check |
| GET | `/docs` | Swagger UI |

### Query Example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main topics discussed?", "top_k": 5}'
```

---

## Gemini Free Tier Limits

| Limit | Value |
|-------|-------|
| RPM (Requests/min) | 15 |
| TPM (Tokens/min) | 1,000,000 |
| RPD (Requests/day) | 1,500 |

The processor automatically adds 1.2s delay between Gemini calls to stay within limits.

---

## File Structure

```
graphrag/
├── docker-compose.yml       # Neo4j + Qdrant services
├── frontend/
│   └── index.html           # Single-file React-free UI
└── backend/
    ├── requirements.txt
    ├── .env.example
    ├── main.py              # FastAPI app
    ├── document_processor.py # PDF→chunks→Neo4j+Qdrant
    ├── graph_builder.py     # Neo4j operations + entity extraction
    ├── vector_store.py      # Qdrant operations
    └── retriever.py         # GraphRAG hybrid retrieval + Gemini
```

---

## Customization

**Chunk size** (in `document_processor.py`):
```python
self.text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,    # Increase for more context per chunk
    chunk_overlap=150  # Increase for better boundary coverage
)
```

**Retrieval depth** (in `retriever.py`):
```python
graph_results = self.graph.get_related_context(query_entities, depth=2)
# depth=3 gives broader graph traversal but slower
```

**Model** (in `graph_builder.py` and `retriever.py`):
```python
model="gemini-1.5-flash"    # Faster, free
model="gemini-1.5-pro"      # More capable, still has free tier
```
