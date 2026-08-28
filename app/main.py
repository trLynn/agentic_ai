import os
from pathlib import Path
from dotenv import load_dotenv

# Define base paths dynamically and load environment variables
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.agent.graph import research_agent

# Initialize Rate Limiter using client IP
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="Production AI Research Agent API",
    description="Enterprise LangGraph Agent with SSE Streaming, HITL Interrupts, & Rate Limiting",
    version="1.0.0"
)

# Attach rate limiter to app state and exception handler
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# ==========================================
# Request Schemas
# ==========================================

class QueryRequest(BaseModel):
    topic: str
    thread_id: str = "default_session"


class ResumeRequest(BaseModel):
    thread_id: str
    feedback: str | None = None


# ==========================================
# 1. UI & Health Check Routes
# ==========================================

@app.get("/", response_class=FileResponse)
async def serve_ui():
    """Serves index.html UI at the root path."""
    html_path = BASE_DIR / "app" / "index.html"
    if not html_path.exists():
        html_path = BASE_DIR / "index.html"
        
    if not html_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="index.html file not found in project directory."
        )
    return FileResponse(html_path)


@app.get("/health")
async def health_check():
    """Simple API status check."""
    return {"status": "online", "agent": "AI Research Agent API"}


# ==========================================
# 2. Agent Streaming & State Endpoints
# ==========================================

@app.post("/api/v1/research/stream")
@limiter.limit("5/minute")
async def stream_research(request_obj: Request, request: QueryRequest):
    """Streams graph execution node updates via SSE (Rate limited to 5 req/min)."""
    async def event_generator():
        config = {"configurable": {"thread_id": request.thread_id}}
        inputs = {"topic": request.topic}
        
        # Stream Node Updates from LangGraph
        async for event in research_agent.astream(inputs, config=config):
            for node, output in event.items():
                yield f"data: Node '{node}' completed.\n\n"
                
    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/v1/research/resume")
@limiter.limit("10/minute")
async def resume_research(request_obj: Request, body: ResumeRequest):
    """Resumes Graph execution following Human Interruption with optional state feedback."""
    config = {"configurable": {"thread_id": body.thread_id}}
    
    # Update graph state if dynamic human feedback is provided
    if body.feedback:
        research_agent.update_state(
            config,
            {"human_feedback": body.feedback},
            as_node="reflect"
        )
    
    async def event_generator():
        async for event in research_agent.astream(None, config=config):
            for node, output in event.items():
                yield f"data: Node '{node}' resumed & completed.\n\n"
                
    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/v1/research/{thread_id}")
async def get_research_status(thread_id: str):
    """Retrieves current execution state for a specific thread session."""
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        state = research_agent.get_state(config)
        if not state or not state.values:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Research session with thread_id '{thread_id}' was not found."
            )
        return {
            "thread_id": thread_id,
            "next_node": state.next,
            "state_values": state.values
        }
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Research session with thread_id '{thread_id}' was not found."
        )