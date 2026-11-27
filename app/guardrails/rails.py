"""
Guardrails: a safety check that runs before the agent.

Jailbreaks, prompt injections and off-topic messages are blocked here, so they never reach the search or the answer step.
"""

import logfire
from nemoguardrails import LLMRails, RailsConfig

from app.config import settings
from app.gateway import gemini_llm
from app.guardrails.colang_rules import COLANG_CONTENT, RAIL_INDICATORS, YAML_CONTENT

rails: LLMRails | None = None


def initialize_rails() -> None:
    """Loads the guardrail rules once, when the app starts. Gemini decides which rule a message matches."""
    global rails

    config = RailsConfig.from_content(colang_content=COLANG_CONTENT, yaml_content=YAML_CONTENT)
    rails = LLMRails(config, llm=gemini_llm)
    logfire.info(f"🛡️ NeMo Guardrails initialised ({settings.LLM_MODEL}).")


def guard(message: str) -> tuple[bool, str | None]:
    """
    Checks one user message.

    Returns:
        (True, reply)  - the message was blocked; send this reply back and stop.
        (False, None)  - the message is safe; send it to the agent.
    """
    if rails is None:
        logfire.warning("⚠️ Guardrails not initialised — skipping gate.")
        return False, None

    with logfire.span("🛡️ Guardrails Check"):
        result = rails.generate(messages=[{"role": "user", "content": message}])

        # The result looks like {"role": "assistant", "content": "..."}; we only need the text.
        content = result.get("content", "") if isinstance(result, dict) else str(result)

        # A blocked message gets one of our fixed refusal replies, so we look for those words.
        blocked = any(indicator in content for indicator in RAIL_INDICATORS)

        if blocked:
            logfire.info(f"🛡️ Guardrails fired | query='{message[:80]}'")
            return True, content

        logfire.info("✅ Guardrails passed.")
        return False, None
