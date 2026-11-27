"""
Planner node: the first step of the agent.

It reads the user's message and decides what to do with it:
- A greeting or a question about the chat itself ("what is my name?") is answered from memory, with no search.
- A technical question is split into its parts, and one search query is written for each part.
"""

import logfire
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.agents.state import AgentState
from app.gateway import get_llm


class QuestionPlan(BaseModel):
    """The shape of the planner's answer. The LLM fills in these two fields."""

    conversational: bool = Field(
        description="True for greetings or messages that the conversation history alone can answer."
    )
    questions: list[str] = Field(
        description="Standalone questions, one per thing the user asks. Empty when conversational."
    )


DECOMPOSE_PROMPT = """You are an intelligent Assistant Planner.
Read the conversation history and the latest user message.
1. If the latest message is a greeting (hi, hello) or can be answered using ONLY the conversation history
   (e.g. "what is my name"), set conversational to true.
2. Otherwise split the latest message into standalone questions, one for each thing it asks. Use the history to
   replace words like "it" or "that" with what they refer to. If it asks one thing, return one question."""

REWRITE_PROMPT = (
    "You are an intelligent Assistant Planner. The user asks a technical question about Kubernetes or Databricks "
    "that requires fresh documentation. Output a refined search query. Output ONLY the search query."
)


def format_history(state: AgentState) -> str:
    """Turns the earlier chat messages into plain text, one line per message."""
    lines = []
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def planner_node(state: AgentState) -> AgentState:
    """
    Decides if a search is needed.

    For a technical message it does two things:
    1. Splits the message into separate questions (for example, a two-part question becomes two questions).
    2. Writes a short search query for each question.
    """
    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    with logfire.span("🧠 Planner Decision"):
        # Step 1: ask the LLM whether this needs a search, and split the message into questions.
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", DECOMPOSE_PROMPT),
                ("user", "CONVERSATION HISTORY:\n{history}\n\nLATEST MESSAGE:\n{message}"),
            ]
        )
        chain = prompt | get_llm(schema=QuestionPlan)
        plan = chain.invoke({"history": format_history(state), "message": user_message})

        if plan.conversational or not plan.questions:
            logfire.info("Intent identified: CONVERSATIONAL")
            return {
                "current_query": "CONVERSATIONAL",
                "search_queries": [],
                "status": "Handling conversationally (using memory)...",
                "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
            }

        # Step 2: write one short search query for each question.
        rewrite_prompt = ChatPromptTemplate.from_messages([("system", REWRITE_PROMPT), ("user", "{question}")])
        rewrite_chain = rewrite_prompt | get_llm() | StrOutputParser()
        search_queries = [rewrite_chain.invoke({"question": question}).strip() for question in plan.questions]
        logfire.info(f"Intent identified: technical, {len(search_queries)} part(s): {search_queries}")

    return {
        "current_query": " | ".join(search_queries),
        "search_queries": search_queries,
        "status": f"Technical research needed. Searching for: {' | '.join(search_queries)}",
        "plan": ["Intent: Technical", f"Question parts: {len(search_queries)}"]
        + [f"Search Term: {query}" for query in search_queries],
    }
