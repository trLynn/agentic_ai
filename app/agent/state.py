import operator
from typing import Annotated, List, TypedDict

class ResearchState(TypedDict):
    topic: str
    search_queries: List[str]
    retrieved_docs: Annotated[List[dict], operator.add]
    loop_count: int
    is_sufficient: bool
    final_report: str