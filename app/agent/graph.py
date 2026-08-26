from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from app.agent.state import ResearchState
from app.agent.nodes import planner_node, search_node, reflect_node, synthesizer_node
from app.agent.edges import route_next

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
    
    # 1. Memory Checkpointer
    checkpointer = MemorySaver()
    
    # 2. Compile with Human-in-the-Loop Interrupt before final synthesis
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["synthesizer"]
    )

research_agent = build_research_graph()