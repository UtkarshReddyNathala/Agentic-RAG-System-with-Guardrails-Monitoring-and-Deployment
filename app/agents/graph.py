"""
The agent graph (LangGraph).

    START → planner → retriever → responder → END
                  └──(greeting or chat question)──→ responder

The conversation memory is saved in Neon Postgres, so a user's chat survives app restarts.
"""

import logfire
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.nodes.planner import planner_node
from app.agents.nodes.responder import generate_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.state import AgentState
from app.config import settings


def create_checkpointer() -> BaseCheckpointSaver:
    """
    Creates the place where conversation memory is saved.

    - Normally this is Neon Postgres, so memory is kept even if the app restarts.
    - If Postgres can't be reached, memory is kept in RAM instead (it is lost on restart).
    """
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            conninfo=settings.postgres_uri,
            max_size=20,
            open=False,
            timeout=10,
            num_workers=3,
            check=ConnectionPool.check_connection,
            max_idle=240,
        )
        # Open one connection now to make sure Postgres is reachable.
        pool.open()
        conn = pool.getconn()
        pool.putconn(conn)

        # Create the memory tables. This runs on its own connection because Neon
        # doesn't allow some of these table commands inside a normal transaction.
        try:
            with PostgresSaver.from_conn_string(settings.postgres_uri) as setup_saver:
                setup_saver.setup()
        except Exception as e:
            logfire.warning(f"⚠️ Postgres checkpointer setup failed ({e}); falling back to MemorySaver.")
            pool.close()
            return MemorySaver()

        logfire.info("🗄️ Postgres checkpointer configured.")
        return PostgresSaver(pool)
    except Exception as e:
        logfire.warning(
            f"⚠️ Postgres checkpointer unavailable ({e}); falling back to MemorySaver. "
            "Do not use MemorySaver in production — state is lost on restart."
        )
        return MemorySaver()


def route_planner(state: AgentState) -> str:
    """After the planner: greetings and chat questions skip the search and go straight to the responder."""
    if state["current_query"] == "CONVERSATIONAL":
        return "responder"
    return "retriever"


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """
    Builds the agent graph and returns it ready to use.

    Tests pass in a MemorySaver; the app passes nothing and gets Postgres memory.
    """
    if checkpointer is None:
        checkpointer = create_checkpointer()

    workflow = StateGraph(AgentState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("retriever", retrieve_node)
    workflow.add_node("responder", generate_node)

    workflow.add_edge(START, "planner")
    workflow.add_conditional_edges("planner", route_planner)
    workflow.add_edge("retriever", "responder")
    workflow.add_edge("responder", END)

    return workflow.compile(checkpointer=checkpointer)
