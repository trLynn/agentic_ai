import sqlite3
from pathlib import Path
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Send

from app.agent.state import ResearchState
from app.agent.nodes import planner_node, search_node, reflect_node, synthesizer_node
from app.agent.edges import route_next

# SQLite database path for state persistence
DB_PATH = Path(__file__).resolve().parent.parent.parent / "checkpoints.db"

def build_research_graph():
    graph = StateGraph(ResearchState)
    
    # Add Nodes
    graph.add_node("planner", planner_node)
    graph.add_node("search", search_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("synthesizer", synthesizer_node)
    
    # Add Edges
    graph.set_entry_point("planner")
    graph.add_edge("planner", "search")
    graph.add_edge("search", "reflect")
    
    # Dynamic Routing
    graph.add_conditional_edges(
        "reflect",
        route_next,
        {
            "search": "search",
            "synthesizer": "synthesizer"
        }
    )
    graph.add_edge("synthesizer", END)
    
    # 1. Persistent SQLite Checkpointer (replaces in-memory MemorySaver)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    
    # 2. Compile graph with Checkpointer and Human-in-the-Loop Interrupt
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["synthesizer"]
    )
    
def continue_to_search(state: ResearchState):
    # Sub-queries အားလုံးကို Parallel Search Node များဆီသို့ ပြိုင်တူ ပို့ဆောင်ခြင်း
    return [Send("search", {"search_query": q}) for q in state["sub_queries"]]

# graph builder တွင် conditional edges ချိတ်ဆက်ခြင်း
graph.add_conditional_edges("planner", continue_to_search, ["search"])

research_agent = build_research_graph()