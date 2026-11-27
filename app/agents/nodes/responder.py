"""
Responder node: the last step of the agent. It writes the answer the user sees.
"""

import logfire
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.agents.nodes.planner import format_history
from app.agents.state import AgentState
from app.gateway import get_llm

REFUSAL = "I don't know based on the documents."

CONVERSATIONAL_PROMPT = (
    "You are a friendly and helpful Enterprise AI Assistant. "
    "Answer the user's latest message using the conversation history."
)

GROUNDED_PROMPT = (
    "You are a Senior Technical Architect. Answer the question using only the numbered sources. "
    "After each sentence, cite the sources it uses, like [1] or [2][3]. Be concise. "
    f"If the sources do not contain the answer, reply exactly: {REFUSAL}"
)


def generate_node(state: AgentState) -> AgentState:
    """
    Writes the answer.

    - Greetings and chat questions are answered from the conversation history.
    - Technical questions are answered only from the documents that were found, with a source number
      after each sentence. If the documents don't have the answer, the reply is "I don't know based on the documents."
    """
    user_message = state["messages"][-1]["content"] if state["messages"] else ""
    history = format_history(state)

    if state["current_query"] == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory.")
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", CONVERSATIONAL_PROMPT),
                ("user", "CONVERSATION HISTORY:\n{history}\nLATEST MESSAGE:\n{question}"),
            ]
        )
        inputs = {"history": history, "question": user_message}
    else:
        logfire.info("Generating grounded RAG response.")
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", GROUNDED_PROMPT),
                ("user", "Sources:\n\n{context}\n\nCONVERSATION HISTORY:\n{history}\nQuestion: {question}"),
            ]
        )
        inputs = {"context": "\n\n".join(state["documents"]), "history": history, "question": user_message}

    chain = prompt | get_llm() | StrOutputParser()

    with logfire.span("✍️ LLM Synthesis"):
        answer = chain.invoke(inputs).strip()

    logfire.info("✅ Response generated.")
    return {
        "final_answer": answer,
        "status": "Response generated.",
        "plan": state["plan"],
        "messages": [{"role": "assistant", "content": answer}],
    }
