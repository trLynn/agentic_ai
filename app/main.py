from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.agent.graph import research_agent

app = FastAPI(title="AI Research Agent API")

class QueryRequest(BaseModel):
    topic: str

@app.post("/api/v1/research/stream")
async def stream_research(request: QueryRequest):
    async def event_generator():
        inputs = {"topic": request.topic}
        # Stream updates from the agent step-by-step
        async for event in research_agent.astream(inputs):
            for node, output in event.items():
                yield f"data: Node '{node}' completed.\n\n"
                
    return StreamingResponse(event_generator(), media_type="text/event-stream")