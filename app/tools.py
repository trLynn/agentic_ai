import httpx
from bs4 import BeautifulSoup
import arxiv
from langchain_community.tools import DuckDuckGoSearchRun

search_tool = DuckDuckGoSearchRun()

async def scrape_web_page(url: str, max_chars: int = 2000) -> str:
    """URL တစ်ခု၏ HTML စာမျက်နှာမှ အဓိက စာသားများကို သန့်စင်၍ ဆွဲယူပေးသည်။"""
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            response = await client.get(url, headers=headers)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, "html.parser")
                # မလိုအပ်သော Tags များကို ဖယ်ထုတ်ခြင်း
                for script in soup(["script", "style", "nav", "footer", "header"]):
                    script.extract()
                text = soup.get_text(separator=" ", strip=True)
                return text[:max_chars]
    except Exception:
        pass
    return ""

def search_arxiv(query: str, max_results: int = 2) -> list[str]:
    """ArXiv API မှ Academic Research Paper များကို ရှာဖွေပေးသည်။"""
    try:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )
        papers = []
        for paper in search.results():
            papers.append(
                f"[Paper Title]: {paper.title}\n"
                f"[Summary]: {paper.summary[:600]}...\n"
                f"[PDF URL]: {paper.pdf_url}"
            )
        return papers
    except Exception:
        return []