import os
import asyncio
from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.agent.state import ResearchState
from app.agent.tools import scrape_web_page, search_arxiv

# Load environment variables
load_dotenv()

# ==========================================
# 1. Pydantic Schemas for Structured Output
# ==========================================

class ResearchPlan(BaseModel):
    queries: List[str] = Field(description="3 distinct search queries targeting different sub-topics.")

class ReflectionOutput(BaseModel):
    is_sufficient: bool = Field(description="True if current docs answer the topic thoroughly.")
    followup_queries: List[str] = Field(default_factory=list, description="Refined queries if is_sufficient is false.")

# ==========================================
# 2. Model & Tool Initializations
# ==========================================

primary_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

fallback_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

llm = primary_llm.with_fallbacks([fallback_llm])
embeddings = FastEmbedEmbeddings()
web_search = DuckDuckGoSearchRun()

# ==========================================
# 3. Helper Functions for Async Search
# ==========================================

async def fetch_single_query(query: str) -> list[dict]:
    """Runs web search, ArXiv search, and web scraping concurrently for a single query."""
    docs = []
    
    # Run blocking synchronous web search and ArXiv search concurrently in separate threads
    web_results, arxiv_papers = await asyncio.gather(
        asyncio.to_thread(web_search.run, query),
        asyncio.to_thread(search_arxiv, query, 2)
    )
    
    for paper in arxiv_papers:
        docs.append({"url": "ArXiv Academic", "content": paper})
        
    urls = [word for word in web_results.split() if word.startswith("http://") or word.startswith("https://")]
    
    if urls:
        scraped_text = await scrape_web_page(urls[0])
        if scraped_text:
            docs.append({"url": urls[0], "content": scraped_text})
            
    if not docs:
        docs.append({"url": "DuckDuckGo Web", "content": web_results})
        
    return docs

# ==========================================
# 4. Graph Nodes
# ==========================================

def planner_node(state: ResearchState) -> dict:
    structured_llm = llm.with_structured_output(ResearchPlan)
    prompt = f"Decompose research topic into 3 specific technical search queries: {state['topic']}"
    res: ResearchPlan = structured_llm.invoke(prompt)
    return {"search_queries": res.queries, "loop_count": 0}

async def search_node(state: ResearchState) -> dict:
    queries = state.get("search_queries") or [state.get("search_query", state["topic"])]
    existing_docs = state.get("retrieved_docs", [])
    
    # Execute search tasks concurrently across all sub-queries
    results = await asyncio.gather(*[fetch_single_query(q) for q in queries])
    
    # Flatten output results (List of lists -> single list)
    new_docs = [doc for query_docs in results for doc in query_docs]
    
    return {"retrieved_docs": existing_docs + new_docs}

def reflect_node(state: ResearchState) -> dict:
    current_loop = state.get("loop_count", 0) + 1

    if not state.get("retrieved_docs"):
        return {
            "is_sufficient": False,
            "search_queries": [state["topic"]],
            "loop_count": current_loop
        }

    structured_llm = llm.with_structured_output(ReflectionOutput)
    
    docs = [Document(page_content=d["content"], metadata={"url": d["url"]}) for d in state["retrieved_docs"]]
    
    vectorstore = FAISS.from_documents(docs, embeddings)
    relevant_context = vectorstore.similarity_search(state["topic"], k=3)
    
    context_str = "\n".join([f"Source ({d.metadata['url']}): {d.page_content}" for d in relevant_context])
    
    prompt = f"Topic: {state['topic']}\nRetrieved Core Context:\n{context_str}\nEvaluate if this context thoroughly answers the research question."
    res: ReflectionOutput = structured_llm.invoke(prompt)
    
    if current_loop >= 3:
        return {"is_sufficient": True, "loop_count": current_loop}
        
    return {
        "is_sufficient": res.is_sufficient, 
        "search_queries": res.followup_queries if not res.is_sufficient else [],
        "loop_count": current_loop
    }

def synthesizer_node(state: ResearchState) -> dict:
    feedback = state.get("human_feedback")
    feedback_str = f"\nHuman Feedback / Specific Focus: {feedback}\n" if feedback else ""
    
    context_str = "\n\n".join([f"[{d['url']}]: {d['content']}" for d in state["retrieved_docs"]])
    prompt = f"Synthesize a comprehensive, technical research paper on: {state['topic']}\n{feedback_str}Include inline source links.\nData Source Context:\n{context_str}"
    res = llm.invoke(prompt)
    return {"final_report": res.content}