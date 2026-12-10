"""Retry-with-backoff wrapper for Bedrock-backed LLM calls shared by every
specialist that calls Sonnet/Haiku to explain or recommend (never decide).
On a throttle/timeout, retries a few times with exponential backoff; if it
still fails, the caller's own deterministic fallback takes over — the action
feed must never go blank just because Bedrock is briefly unavailable.
"""
import time

_RETRYABLE_SUBSTRINGS = (
    "throttl", "timeout", "timed out", "too many requests",
    "serviceunavailable", "internalservererror", "modelnotready",
)


def _is_retryable(exc: Exception) -> bool:
    code = getattr(getattr(exc, "response", {}), "get", lambda *_: None)("Error", {}).get("Code", "") \
        if hasattr(exc, "response") else ""
    text = f"{code} {exc}".lower()
    return any(s in text for s in _RETRYABLE_SUBSTRINGS)


def call_with_retry(fn, *args, max_attempts: int = 3, base_delay: float = 1.0, **kwargs):
    """Call fn(*args, **kwargs), retrying on retryable Bedrock errors
    (throttling/timeout) with exponential backoff (base_delay, base_delay*2,
    base_delay*4, ...). Re-raises the last exception if every attempt fails,
    or immediately re-raises a non-retryable error — callers wrap this in
    their own try/except to fall back to a deterministic explanation."""
    last_exc = None
    for attempt in range(max_attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if not _is_retryable(exc) or attempt == max_attempts - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise last_exc
