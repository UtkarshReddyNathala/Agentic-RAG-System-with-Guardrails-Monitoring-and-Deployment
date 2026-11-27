import operator
from typing import Annotated, List, TypedDict


class AgentState(TypedDict):
    """
    The data that moves through the agent.

    Each node reads what it needs from here and returns only the fields it changes.
    """

    # operator.add means new messages are added to the chat history instead of replacing it.
    messages: Annotated[List[dict], operator.add]
    current_query: str  # "CONVERSATIONAL", or the search queries joined together
    search_queries: List[str]  # one search query per part of the question
    documents: List[str]  # the numbered sources sent to the LLM
    plan: List[str]  # the steps shown to the user as "thought process"
    status: str
    final_answer: str
