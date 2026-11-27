"""
LLM gateway.

Every LLM call in the project goes through this file, so the model is chosen in one place.

- Main LLM: Google Gemini.
- Backup LLM: OpenAI. It is used only when an OpenAI key is set in .env and Gemini keeps failing.
"""

from langchain_openai import ChatOpenAI

from app.config import settings

# Main LLM: Gemini, called through its OpenAI-compatible endpoint.
# max_retries=3 means a failed call (for example, a busy server) is tried again up to 3 times.
gemini_llm = ChatOpenAI(
    model=settings.LLM_MODEL,
    api_key=settings.GEMINI_API_KEY,
    base_url=settings.GEMINI_BASE_URL,
    max_retries=3,
    timeout=60,
)

# Backup LLM: OpenAI. It is created only when OPENAI_API_KEY is set.
backup_llm = None
if settings.OPENAI_API_KEY:
    backup_llm = ChatOpenAI(
        model=settings.FALLBACK_LLM_MODEL,
        api_key=settings.OPENAI_API_KEY,
        max_retries=2,
        timeout=60,
    )


def get_llm(schema=None):
    """
    Returns the LLM to use inside a chain, for example: chain = prompt | get_llm() | parser

    - Without schema: the LLM replies with normal text.
    - With schema (a Pydantic class): the LLM replies with that class filled in.

    If the backup LLM exists, it takes over automatically when Gemini fails.
    """
    llm = gemini_llm if schema is None else gemini_llm.with_structured_output(schema)

    if backup_llm is None:
        return llm

    backup = backup_llm if schema is None else backup_llm.with_structured_output(schema)
    return llm.with_fallbacks([backup])
