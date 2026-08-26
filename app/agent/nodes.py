import os
import concurrent.futures
from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from app.agent.state import ResearchState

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
# 2. Free Models & Tools Initialization
# ==========================================

# Primary LLM (Strong Reasoning & Structured Planning)
primary_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# Backup / Fallback LLM (Fast Response)
fallback_llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# Resilient LLM Layer setup
llm = primary_llm.with_fallbacks([fallback_llm])
# Free Local CPU Embeddings
embeddings = FastEmbedEmbeddings()

# Free Search Engine Tool (No API key required)
web_search = DuckDuckGoSearchRun()

# ==========================================
# 3. Graph Nodes
# ==========================================

def planner_node(state: ResearchState) -> dict:
    structured_llm = llm.with_structured_output(ResearchPlan)
    prompt = f"Decompose research topic into 3 specific technical search queries: {state['topic']}"
    res: ResearchPlan = structured_llm.invoke(prompt)
    return {"search_queries": res.queries, "loop_count": 0}

def search_node(state: ResearchState) -> dict:
    queries = state["search_queries"]
    results = []

    def fetch(query: str):
        try:
            # DuckDuckGo search returns direct string content
            res = web_search.invoke(query)
            return [{"url": "https://duckduckgo.com", "content": res}]
        except Exception:
            return []

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(fetch, q) for q in queries]
        for f in concurrent.futures.as_completed(futures):
            results.extend(f.result())

    return {"retrieved_docs": results, "loop_count": state["loop_count"] + 1}

def reflect_node(state: ResearchState) -> dict:
    # 1. Edge-Case Safety Check: ရှာဖွေထားသော docs မရှိပါက Search ထပ်မံလုပ်ဆောင်ရန် လမ်းကြောင်းပေးမည်
    if not state.get("retrieved_docs"):
        return {
            "is_sufficient": False,
            "search_queries": [state["topic"]]
        }

    structured_llm = llm.with_structured_output(ReflectionOutput)
    
    docs = [Document(page_content=d["content"], metadata={"url": d["url"]}) for d in state["retrieved_docs"]]
    
    # Empty List မဟုတ်မှသာ FAISS Vectorstore ဆောက်မည်
    vectorstore = FAISS.from_documents(docs, embeddings)
    relevant_context = vectorstore.similarity_search(state["topic"], k=3)
    
    context_str = "\n".join([f"Source ({d.metadata['url']}): {d.page_content}" for d in relevant_context])
    
    prompt = f"Topic: {state['topic']}\nRetrieved Core Context:\n{context_str}\nEvaluate if this context thoroughly answers the research question."
    res: ReflectionOutput = structured_llm.invoke(prompt)
    
    if state["loop_count"] >= 3:
        return {"is_sufficient": True}
        
    return {"is_sufficient": res.is_sufficient, "search_queries": res.followup_queries if not res.is_sufficient else []}

def synthesizer_node(state: ResearchState) -> dict:
    context_str = "\n\n".join([f"[{d['url']}]: {d['content']}" for d in state["retrieved_docs"]])
    prompt = f"Synthesize a comprehensive, technical research paper on: {state['topic']}\nInclude inline source links.\nData Source Context:\n{context_str}"
    res = llm.invoke(prompt)
    return {"final_report": res.content}