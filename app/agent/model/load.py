from botocore.config import Config
from strands.models.bedrock import BedrockModel

# Guardrail (never let one call run away in tokens or cost) + resilience
# (retry Bedrock throttles/timeouts at the SDK layer, below our own
# llm_resilience.call_with_retry which retries the whole agent turn).
MAX_TOKENS = 1024
_BOTO_RETRY_CONFIG = Config(retries={"max_attempts": 3, "mode": "adaptive"})


def load_model() -> BedrockModel:
    """Get Bedrock model client using IAM credentials."""
    return BedrockModel(
        model_id="global.anthropic.claude-sonnet-5-5",
        max_tokens=MAX_TOKENS,
        boto_client_config=_BOTO_RETRY_CONFIG,
    )


def load_explain_model() -> BedrockModel:
    """Cheapest model for plain-language explanation, per PROJECT_BRIEF.md:
    "Claude Haiku 4.5 for cheap/simple steps." Rules decide; this only explains."""
    return BedrockModel(
        model_id="global.anthropic.claude-haiku-4-5-20251001-v1:0",
        max_tokens=MAX_TOKENS,
        boto_client_config=_BOTO_RETRY_CONFIG,
    )


# Short max_tokens + a tight boto read timeout + no SDK-level retries — the
# caller (grounded_chat.summarize_for_manager) wraps this in its own 20s
# wall-clock timeout, so a slow/throttled Bedrock call can never make
# "Summarise today for my manager" look like it hung.
_SUMMARY_POLISH_CONFIG = Config(retries={"max_attempts": 1}, read_timeout=15, connect_timeout=5)


def load_summary_polish_model() -> BedrockModel:
    """Fast, cheap model used only to rephrase an already-computed
    deterministic summary into manager-friendly prose — never to compute any
    number itself."""
    return BedrockModel(
        model_id="global.anthropic.claude-haiku-4-5-20251001-v1:0",
        max_tokens=400,
        boto_client_config=_SUMMARY_POLISH_CONFIG,
    )
