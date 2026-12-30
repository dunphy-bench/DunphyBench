"""Errors that must end a session rather than be retried.

An API request the server rejects as malformed — a prompt over the model's context length, more images
than --limit-mm-per-prompt — fails identically on every retry (temperature 0, same prompt). Retrying
it 12 times with backoff (~68 minutes) and then stepping with a MoveAhead fallback would hide it, and
the sweep launcher would re-queue the session forever. Such errors raise FatalAgentError instead, which
EvalSession.run lets through so the session fails visibly.
"""


class FatalAgentError(RuntimeError):
    """The agent cannot take a step; the session must stop (e.g. an HTTP 400 from the model server)."""


# 404: an unknown model (wrong name, or a region that does not serve it) fails the same way on every retry
NON_RETRYABLE_STATUS = (400, 404, 413, 422)


def non_retryable(exc: BaseException) -> bool:
    """True for API errors that fail the same way on every retry (the server rejected the request)."""
    return getattr(exc, "status_code", None) in NON_RETRYABLE_STATUS
