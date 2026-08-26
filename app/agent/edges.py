from typing_extensions import Literal
from app.agent.state import ResearchState

def route_next(state: ResearchState) -> Literal["search", "synthesizer"]:
    if state["is_sufficient"]:
        return "synthesizer"
    return "search"