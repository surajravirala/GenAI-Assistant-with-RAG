# Demo Video Script (2 to 4 minutes)

## 1) Intro (10 to 15 sec)
- "This is a GenAI RAG Assistant built with FastAPI, Gemini, and FAISS."
- Show repository root and key folders (`app/`, `data/`).

## 2) Startup (20 to 30 sec)
- Run:
  - `.\venv\Scripts\Activate.ps1`
  - `uvicorn app.main:app --reload`
- Open:
  - `http://127.0.0.1:8000`
  - `http://127.0.0.1:8000/docs`

## 3) Grounded Query Demo (45 to 60 sec)
- Ask: "How do I reset my password?"
- Explain:
  - system retrieves chunks from `data/docs.json`
  - model answers from retrieved context
  - response includes grounded operational steps

## 4) Non-grounded Query Demo (30 to 45 sec)
- Ask an unrelated question like: "Who won the FIFA World Cup in 1998?"
- Show fallback response:
  - "I do not have enough information in the knowledge base to answer that question."

## 5) Retrieval + Memory Notes (30 to 45 sec)
- Mention retrieval controls:
  - `RAG_TOP_K`
  - `RAG_RETRIEVAL_K`
  - `RAG_SIMILARITY_THRESHOLD`
- Mention session memory:
  - `CHAT_HISTORY_MAX_TURNS`
  - FIFO trimming of older turns

## 6) Close (10 to 15 sec)
- Summarize:
  - local KB grounding
  - structured API
  - configurable retrieval + prompt behavior
