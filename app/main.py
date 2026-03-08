from dotenv import load_dotenv
load_dotenv(override=True)

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from .models import ChatRequest, ChatResponse
from .chat_service import chat

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],   ## # Production — only allow your specific frontend domain
    allow_headers=["*"],
)

app.mount("/frontend", StaticFiles(directory="app/frontend"), name="frontend")

@app.get("/")
def serve_ui():
    return FileResponse("app/frontend/index.html")

@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    try:
        return chat(req.sessionId, req.message)
    except Exception as exc:
        message = str(exc)
        lowered = message.lower()

        if "LLM_RATE_LIMIT" in message or "resource_exhausted" in lowered or "quota" in lowered:
            raise HTTPException(
                status_code=429,
                detail="Gemini API quota exceeded. Check billing/quota, then retry."
            )

        if "LLM_AUTH_ERROR" in message or "api key required" in lowered or "api key" in lowered:
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid GOOGLE_API_KEY."
            )

        if "LLM_TIMEOUT" in message or "timeout" in lowered or "timed out" in lowered:
            raise HTTPException(
                status_code=504,
                detail="Upstream LLM request timed out. Please retry."
            )

        raise HTTPException(status_code=500, detail="Chat request failed.")
