import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.agent.graph import research_agent

app = FastAPI(title="Production AI Research Agent API")

class QueryRequest(BaseModel):
    topic: str
    thread_id: str = "default_session"

@app.post("/api/v1/research/stream")
async def stream_research(request: QueryRequest):
    async def event_generator():
        config = {"configurable": {"thread_id": request.thread_id}}
        inputs = {"topic": request.topic}
        
        # Stream Node Updates
        async for event in research_agent.astream(inputs, config=config):
            for node, output in event.items():
                yield f"data: Node '{node}' completed.\n\n"
                
    return StreamingResponse(event_generator(), media_type="text/event-stream")

# Resume Graph execution after Human Interruption
@app.post("/api/v1/research/resume")
async def resume_research(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    async def event_generator():
        async for event in research_agent.astream(None, config=config):
            for node, output in event.items():
                yield f"data: Node '{node}' resumed & completed.\n\n"
    return StreamingResponse(event_generator(), media_type="text/event-stream")