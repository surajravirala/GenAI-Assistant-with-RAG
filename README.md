# GenAI RAG Assistant (FastAPI + Gemini + FAISS)

Production-style Retrieval-Augmented Generation (RAG) chatbot that answers from a local knowledge base (`data/docs.json`) and returns grounded responses through a FastAPI API and simple web UI.

## 1. GitHub Repository

- Local repository is initialized in this project folder.
- Add your remote URL and push:

```bash
git remote add origin <your-github-repo-url>
git add .
git commit -m "Initial project submission"
git branch -M main
git push -u origin main
```

## 2. README Requirements

### Architecture Diagram

```mermaid
flowchart LR
  U[User] --> UI[Web UI<br/>app/frontend/index.html]
  UI --> API[FastAPI<br/>app/main.py]
  API --> MODELS[Pydantic Models<br/>app/models.py]
  MODELS --> CHAT[Chat Service<br/>app/chat_service.py]
  CHAT <--> MEM[(In-memory Sessions)]
  CHAT --> RAG[RAG Pipeline<br/>app/rag_pipeline.py]
  RAG --> VS[Vector Store / Retriever]
  VS --> FAISS[(FAISS Index)]
  DOCS[(data/docs.json)] --> BUILD[Vector Builder<br/>app/vector_store.py]
  BUILD --> FAISS
  EMB[Embeddings Adapter<br/>app/embeddings.py] --> BUILD
  EMB --> GEME[Gemini Embeddings API]
  RAG --> GEMC[Gemini Chat API]
  GEMC --> RAG
  RAG --> CHAT --> API --> UI
```

### RAG Workflow Explanation

1. API receives `sessionId` and `message` on `POST /api/chat`.
2. `chat_service` loads session memory and trims it with FIFO (`CHAT_HISTORY_MAX_TURNS`).
3. `rag_pipeline.generate_answer()` retrieves relevant chunks from FAISS.
4. Retrieval returns scored chunks (`RAG_RETRIEVAL_K` candidates), then applies threshold (`RAG_SIMILARITY_THRESHOLD`) and keeps `RAG_TOP_K`.
5. If threshold filtering returns zero chunks and `RAG_THRESHOLD_FALLBACK_TO_TOP_K=true`, the best top-k chunks are still used.
6. Prompt is built from retrieved context + trimmed conversation + user question.
7. Gemini chat model generates the grounded response.
8. API returns JSON with `reply`, `tokensUsed`, and `retrievedChunks`.

### Embedding Strategy

- Provider: Gemini embeddings (`models/gemini-embedding-001`) via `langchain-google-genai`.
- Chunking:
  - Preferred: word-based chunking with `RAG_CHUNK_SIZE_WORDS` and `RAG_CHUNK_OVERLAP_WORDS`.
  - Fallback: token-approx mode (`RAG_CHUNK_SIZE_TOKENS`, `RAG_CHUNK_OVERLAP_TOKENS`) using 4 chars per token approximation.
- Chunk metadata stored for traceability:
  - `title`, `doc_index`, `chunk_index`, `chunk_count`.

### Similarity Search Explanation

- Store: FAISS in-memory index.
- Retrieval process:
  - Fetch up to `RAG_RETRIEVAL_K` relevant chunks with scores.
  - Filter by `RAG_SIMILARITY_THRESHOLD`.
  - Keep top `RAG_TOP_K` for prompt context.
  - Optional fail-safe fallback to top-k when strict threshold returns no chunks.
- Distance metric is configurable using `RAG_DISTANCE_METRIC`:
  - `cosine` (default behavior via normalized vectors)
  - `dot`/`inner_product`.

### Prompt Design Reasoning

The prompt in `app/rag_pipeline.py` is designed to reduce hallucination:

1. Injects only retrieved context chunks.
2. Adds recent conversation history from session memory.
3. Includes direct instruction to answer only from context.
4. Enforces a deterministic fallback sentence if context is not enough.

This prioritizes grounded answers and predictable behavior for RAG demos.

## Setup Instructions

### Prerequisites

- Python 3.10+ (recommended: 3.11+)
- A valid Gemini API key

### Install and run (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env`:

```env
GOOGLE_API_KEY=your_api_key
GOOGLE_CHAT_MODEL=models/gemini-flash-latest
GOOGLE_EMBEDDING_MODEL=models/gemini-embedding-001

RAG_TOP_K=3
RAG_RETRIEVAL_K=8
RAG_SIMILARITY_THRESHOLD=0.35
RAG_THRESHOLD_FALLBACK_TO_TOP_K=true
RAG_DISTANCE_METRIC=cosine
RAG_CHUNK_SIZE_WORDS=260
RAG_CHUNK_OVERLAP_WORDS=40

CHAT_HISTORY_MAX_TURNS=6
RAG_FALLBACK_MESSAGE=I do not have enough information in the knowledge base to answer that question.
```

Run:

```powershell
uvicorn app.main:app --reload
```

Open:

- UI: `http://127.0.0.1:8000`
- API Docs: `http://127.0.0.1:8000/docs`

## 3. Screenshots

Place final screenshots under `assets/screenshots/` (replace placeholders):

- `assets/screenshots/chat-ui.png`
- `assets/screenshots/api-docs.png`

Example embed block for this README:

```md
![Chat UI](assets/screenshots/chat-ui.png)
![API Docs](assets/screenshots/api-docs.png)
```

Current placeholders:

![Chat UI Placeholder](assets/screenshots/chat-ui-placeholder.svg)
![API Docs Placeholder](assets/screenshots/api-docs-placeholder.svg)

## 4. Demo Video (Recommended)

- Keep video in `assets/demo/` or upload to Google Drive/YouTube and link it here.
- Suggested duration: 2 to 4 minutes.
- Suggested flow:
  1. Project startup and API docs page.
  2. Ask a known question (shows grounded response).
  3. Ask unrelated question (shows fallback behavior).
  4. Show session memory behavior (`CHAT_HISTORY_MAX_TURNS`).

Demo script template: `docs/demo-script.md`

## API Contract

### `POST /api/chat`

Request:

```json
{
  "sessionId": "abc123",
  "message": "How do I reset my password?"
}
```

Response:

```json
{
  "reply": "Use the Forgot Password link on the login page...",
  "tokensUsed": 123,
  "retrievedChunks": 3
}
```

Error mapping:

- `401` invalid or missing API key
- `429` quota/rate limit from LLM provider
- `504` timeout from upstream model
- `500` generic failure

## Project Structure

```text
app/
  main.py
  models.py
  chat_service.py
  rag_pipeline.py
  vector_store.py
  embeddings.py
  frontend/index.html
data/
  docs.json
assets/
  screenshots/
  demo/
docs/
  demo-script.md
```
