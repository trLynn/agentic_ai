from langgraph.graph import StateGraph, END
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
    
    return graph.compile()

research_agent = build_research_graph()