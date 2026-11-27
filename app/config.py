"""
All project settings in one place.

Values are read from the .env file. If a required key is missing, the app stops at startup with a clear error.
"""

import os
from urllib.parse import quote, urlunsplit

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Reads the settings from .env.

    Settings without a default value (like GEMINI_API_KEY) are required.
    Extra keys in .env that are not listed here are ignored.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- JINA AI (embeddings + reranker) ---
    JINA_API_KEY: str

    # --- LLM: Gemini (primary) with OpenAI (backup) ---
    GEMINI_API_KEY: str
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    LLM_MODEL: str = "gemini-3.5-flash-lite"
    OPENAI_API_KEY: str | None = None
    FALLBACK_LLM_MODEL: str = "gpt-5-mini"

    # --- EVALUATION JUDGE (the LLM that scores answers in the evaluation) ---
    JUDGE_GEMINI_API_KEY: str | None = None
    JUDGE_MODEL: str = "gemini-3.1-flash-lite"

    # --- QDRANT VECTOR DB ---
    QDRANT_URL: str = Field(validation_alias=AliasChoices("QDRANT_URL", "QDRANT_CLUSTER_ENDPOINT"))
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "enterprise_rag"

    # --- RETRIEVAL (chosen in notebooks/01_retrieval_experiments.ipynb) ---
    PARENT_CHUNK_SIZE: int = 1600  # characters sent to the LLM
    PARENT_CHUNK_OVERLAP: int = 200
    CHILD_CHUNK_SIZE: int = 500  # characters searched
    CHILD_CHUNK_OVERLAP: int = 50
    SEARCH_DEPTH: int = 15  # parent chunks sent to the reranker per question part
    RERANK_TOP_K: int = 5  # parent chunks kept per question part
    MAX_CONTEXT_CHARS: int = 25000
    TRUSTED_SOURCES_ONLY: bool = True  # search only the trusted documents (DATA/true_data)

    # --- NEON POSTGRES (conversation memory) ---
    NEON_DB_URL: str

    # --- UPSTASH REDIS (rate limiting) ---
    UPSTASH_REDIS_REST_URL: str
    UPSTASH_REDIS_REST_TOKEN: str

    # --- API SAFETY ---
    API_KEY: str | None = Field(default=None, alias="RAG_API_KEY")
    RATE_LIMIT_PER_MINUTE: int = 20
    STRICT_STARTUP: bool = False

    # --- OBSERVABILITY ---
    LOGFIRE_TOKEN: str | None = None
    LOGFIRE_BASE_URL: str | None = None  # e.g. https://logfire-eu.pydantic.dev for EU tokens
    LANGSMITH_TRACING: str = "true"
    LANGSMITH_API_KEY: str | None = None
    LANGSMITH_PROJECT: str = "rag_scale_test"
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"

    @field_validator(
        "QDRANT_API_KEY",
        "OPENAI_API_KEY",
        "JUDGE_GEMINI_API_KEY",
        "LOGFIRE_TOKEN",
        "LOGFIRE_BASE_URL",
        "LANGSMITH_API_KEY",
        mode="before",
    )
    @classmethod
    def _empty_key_as_none(cls, v):
        """An optional key left empty in .env counts as "not set"."""
        return v or None

    @property
    def judge_api_key(self) -> str:
        """The judge's own Gemini key if one is set, otherwise the main Gemini key."""
        return self.JUDGE_GEMINI_API_KEY or self.GEMINI_API_KEY

    @property
    def postgres_uri(self) -> str:
        """
        The Neon Postgres address used for conversation memory.

        Neon closes connections that sit unused, so "keepalive" options are added to keep them open.
        """
        base = self.NEON_DB_URL.rstrip("/")
        keepalive = "keepalives=1&keepalives_idle=30&keepalives_interval=10&keepalives_count=5"
        if "?" in base:
            return f"{base}&{keepalive}"
        return f"{base}?{keepalive}"

    @property
    def redis_url(self) -> str:
        """
        The Upstash Redis address, built from the Upstash REST URL and token in .env.

        Upstash uses the same host for both, and the token works as the Redis password.
        Used for rate limiting and by the health check.
        """
        host = self.UPSTASH_REDIS_REST_URL.replace("https://", "").rstrip("/")
        token = quote(self.UPSTASH_REDIS_REST_TOKEN, safe="")
        netloc = f"default:{token}@{host}"
        return urlunsplit(("rediss", netloc, "/0", "ssl_cert_reqs=required", ""))


# One settings object, shared by the whole app.
settings = Settings()


def apply_langchain_env():
    """
    Turns on LangSmith tracing, but only when a LangSmith API key is pasted in .env.

    LangChain reads these environment variables by itself and then records every LLM call and graph step.
    """
    if settings.LANGSMITH_TRACING and settings.LANGSMITH_API_KEY:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", settings.LANGSMITH_TRACING)
        os.environ.setdefault("LANGCHAIN_API_KEY", settings.LANGSMITH_API_KEY)
    if settings.LANGSMITH_PROJECT:
        os.environ.setdefault("LANGCHAIN_PROJECT", settings.LANGSMITH_PROJECT)
    if settings.LANGSMITH_ENDPOINT:
        os.environ.setdefault("LANGCHAIN_ENDPOINT", settings.LANGSMITH_ENDPOINT)


apply_langchain_env()
