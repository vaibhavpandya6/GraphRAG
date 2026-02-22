# GraphRAG — Knowledge Intelligence System

A full **Graph-enhanced Retrieval Augmented Generation** system using:

- 🦙 **Groq** (llama-3.3-70b-versatile) — LLM, fast & free
- 🤗 **HuggingFace** (all-MiniLM-L6-v2) — local embeddings, no API key
- 🕸 **Neo4j AuraDB** — cloud knowledge graph (free tier)
- 🎯 **Qdrant** — vector similarity search (embedded, no server)
- ⛓ **LangChain** — LLMGraphTransformer, GraphCypherQAChain, LCEL
- 🚀 **FastAPI** — backend API

---

## Architecture

```
PDF / TXT Upload
      │
      ▼
┌─────────────────────────────────┐
│       Document Processor        │
│  • Extract text (pypdf)         │
│  • Chunk (1000 chars, 200 overlap)│
└────────┬────────────────────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌─────────┐  ┌──────────────────────────┐
│  Qdrant │  │       Neo4j AuraDB       │
│ Embedded│  │  • Document node         │
│         │  │  • Chunk nodes           │
│ HF      │  │  • Entity nodes          │
│Embeddings│  │  • Relationships         │
│(local)  │  │  (via LLMGraphTransformer)│
└────┬────┘  └────────────┬─────────────┘
     │                    │
     └──────────┬──────────┘
                │
         Query Time
                │
     ┌──────────┴──────────┐
     │                     │
     ▼                     ▼
┌──────────┐     ┌──────────────────────┐
│  LCEL    │     │  GraphCypherQAChain  │
│  Vector  │     │                      │
│  Chain   │     │  NL → Cypher → Neo4j │
│          │     │  → NL Answer         │
│ Qdrant   │     │                      │
│ semantic │     │  (langchain_neo4j)   │
│ search   │     └──────────────────────┘
└────┬─────┘              │
     │                    │
     └──────────┬──────────┘
                │
                ▼
         Groq LLM
       (Synthesis Chain)
                │
                ▼
          Final Answer
```

---

## File Structure

```
graphrag/
├── README.md
├── frontend/
│   └── index.html              # Single-file UI (dark theme)
└── backend/
    ├── requirements.txt
    ├── .env.example
    ├── main.py                 # FastAPI app + startup init
    ├── graph_builder.py        # Neo4j + LLMGraphTransformer
    ├── vector_store.py         # Qdrant + HuggingFace embeddings
    ├── retriever.py            # GraphCypherQAChain + LCEL
    └── document_processor.py  # PDF/text ingestion pipeline
```

---

## Quick Start

### 1. Get API Keys (both free)

| Service | URL | What you need |
|---------|-----|---------------|
| Groq | [console.groq.com](https://console.groq.com) | API Key |
| Neo4j AuraDB | [neo4j.com/cloud/aura](https://neo4j.com/cloud/aura) | URI + Password |

> ⚠️ Save your AuraDB password when shown — it's only displayed once.

### 2. Setup Environment

```bash
cd backend
copy .env.example .env   # Windows
# cp .env.example .env   # Mac/Linux
```

Edit `.env` and fill in:
```env
GROQ_API_KEY=gsk_...
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_PASSWORD=your-auradb-password
```

Everything else can stay as default.

### 3. Install Dependencies

```bash
# Create fresh venv
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Mac/Linux

pip install --upgrade pip
pip install -r requirements.txt
```

> First run downloads the HuggingFace model (~90MB). This only happens once.

### 4. Run Backend

```bash
cd backend
python main.py
```

You should see:
```
── Initializing GraphBuilder ──
GraphBuilder ✅
── Initializing VectorStore ──
Embedding dim: 384
VectorStore ✅
── Initializing GraphRAGRetriever ──
GraphRAGRetriever ready — GraphCypherQAChain + LCEL + Groq ✅
═══ All components ready ✅ ═══
```

### 5. Open Frontend

Open `frontend/index.html` in your browser.
Set API URL to `http://localhost:8000` (default).

---

## Usage

1. **Upload** — Drag & drop a PDF or TXT. Processing runs in background:
   - Text extracted → chunked → embedded locally → stored in Qdrant
   - LLMGraphTransformer extracts entities/relationships → stored in Neo4j

2. **Query** — Type a question, press Enter or click Search:
   - LCEL chain does semantic vector search in Qdrant
   - GraphCypherQAChain generates Cypher → queries Neo4j graph
   - Groq synthesizes both results into final answer

3. **Results** show:
   - Final synthesized answer
   - Source chunks with similarity scores
   - Generated Cypher query
   - Graph vs vector answer previews

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check + init status |
| POST | `/upload` | Upload document (async) |
| GET | `/upload/status/{task_id}` | Poll processing status |
| POST | `/query` | Query GraphRAG |
| GET | `/schema` | Neo4j graph schema |
| GET | `/stats` | Neo4j + Qdrant stats |
| GET | `/tasks` | List all upload tasks |
| GET | `/docs` | Swagger UI |

### Query Example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main topics discussed?", "top_k": 5}'
```

---

## Configuration

All config is in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | Required. From console.groq.com |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model to use |
| `NEO4J_URI` | — | Required. AuraDB connection URI |
| `NEO4J_USERNAME` | `neo4j` | AuraDB username |
| `NEO4J_PASSWORD` | — | Required. AuraDB password |
| `QDRANT_MODE` | `embedded` | `embedded` / `local` / `cloud` |
| `QDRANT_PATH` | `./qdrant_storage` | Path for embedded Qdrant data |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local HF model |
| `COLLECTION_NAME` | `graphrag_docs` | Qdrant collection name |

### Alternative Groq Models

```env
GROQ_MODEL=llama-3.3-70b-versatile   # Best quality (default)
GROQ_MODEL=llama-3.1-8b-instant      # Fastest
GROQ_MODEL=mixtral-8x7b-32768        # Best for long context
```

---

## Key Design Decisions

**Why Groq instead of Gemini/OpenAI?**
No rate limit issues on free tier, ~200 tokens/sec, reliable API.

**Why HuggingFace embeddings?**
Runs fully locally — no API key, no rate limits, no cost, instant.

**Why Qdrant embedded mode?**
Zero setup — no Docker, no server, data stored in a local folder.

**Why Neo4j AuraDB?**
Free managed cloud instance — no local install needed.

**Why sample chunks for graph extraction?**
Groq free tier has token limits. Sampling 10 chunks per document gives good graph coverage without hitting limits.

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `GROQ_API_KEY not set` | Add key to `.env` |
| `Neo4j connection failed` | Check URI/password in `.env`, ensure AuraDB instance is running |
| `QdrantClient has no attribute 'search'` | Already fixed — uses `query_points()` |
| `GraphCypherQAChain graph validation error` | Already fixed — uses `from langchain_neo4j` |
| `LLMGraphTransformer unexpected keyword argument` | Already fixed — no type filters |
| Task stuck on "processing" | Check backend terminal for errors, hit `/health` endpoint |
| Query returns 503 | Retriever failed to init — check `/health` for `init_error` |