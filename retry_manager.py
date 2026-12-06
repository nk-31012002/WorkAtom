# retry_manager.py
import random
from dataclasses import dataclass
from typing import Optional

from instructor.core.exceptions import IncompleteOutputException, InstructorRetryException
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)


@dataclass(frozen=True)
class RetryDecision:
    retryable: bool
    switch_deployment: bool
    prefer_non_reasoning: bool
    cooldown_s: float
    backoff_s: float
    error_category: str  # "rate_limit" | "timeout_or_5xx" | "context_window" | "auth_or_not_found" | "bad_request" | "output_truncated" | "schema_validation"


class RetryManager:
    """
    Port of LiteLLM's centralized error classifier & bounded retry policy:
    - Single retry owner: disables SDK (`max_retries=0`) and Instructor (`max_retries=0`) retries.
    - Distinguishes retryable transient faults (408/409/429/5xx, truncated reasoning output)
      from terminal errors (400 BadRequest, ContextWindowExceeded, 401/403 Auth, 404 NotFound).
    - Computes capped exponential backoff (0.5s * 2^attempt, max 8.0s) + LiteLLM 0..0.75s jitter.
    """

    def __init__(
        self,
        max_request_attempts: int = 4,
        initial_delay_s: float = 0.5,
        max_delay_s: float = 8.0,
        max_jitter_s: float = 0.75,
        max_schema_retries: int = 1,
    ):
        self.max_request_attempts = max_request_attempts
        self.initial_delay_s = initial_delay_s
        self.max_delay_s = max_delay_s
        self.max_jitter_s = max_jitter_s
        self.max_schema_retries = max_schema_retries

    def _compute_backoff(self, attempt_index: int) -> float:
        exp = min(self.max_delay_s, self.initial_delay_s * (2 ** attempt_index))
        return exp + random.uniform(0.0, self.max_jitter_s)

    @staticmethod
    def _is_context_window_error(err: BaseException) -> bool:
        msg = str(err).lower()
        return any(
            k in msg
            for k in (
                "context_length_exceeded",
                "context window",
                "maximum context length",
                "too many tokens",
                "reduce the length",
            )
        )

    def classify_exception(
        self,
        err: BaseException,
        attempt_index: int,
        schema_failures_so_far: int = 0,
    ) -> RetryDecision:
        """Classifies an exception into a deterministic retry/failover decision."""
        if isinstance(err, IncompleteOutputException):
            return RetryDecision(
                retryable=True,
                switch_deployment=True,
                prefer_non_reasoning=True,
                cooldown_s=0.0,
                backoff_s=0.1,
                error_category="output_truncated",
            )

        if isinstance(err, RateLimitError):
            return RetryDecision(
                retryable=True,
                switch_deployment=True,
                prefer_non_reasoning=False,
                cooldown_s=20.0,
                backoff_s=self._compute_backoff(attempt_index),
                error_category="rate_limit",
            )

        if isinstance(err, (APITimeoutError, APIConnectionError, InternalServerError)):
            return RetryDecision(
                retryable=True,
                switch_deployment=True,
                prefer_non_reasoning=False,
                cooldown_s=10.0,
                backoff_s=self._compute_backoff(attempt_index),
                error_category="timeout_or_5xx",
            )

        if isinstance(err, (AuthenticationError, PermissionDeniedError)):
            return RetryDecision(
                retryable=False,
                switch_deployment=False,
                prefer_non_reasoning=False,
                cooldown_s=300.0,
                backoff_s=0.0,
                error_category="auth_error",
            )

        if isinstance(err, NotFoundError):
            return RetryDecision(
                retryable=True,
                switch_deployment=True,
                prefer_non_reasoning=False,
                cooldown_s=300.0,
                backoff_s=0.05,
                error_category="not_found",
            )

        if isinstance(err, BadRequestError):
            if self._is_context_window_error(err):
                return RetryDecision(
                    retryable=False,
                    switch_deployment=False,
                    prefer_non_reasoning=False,
                    cooldown_s=0.0,
                    backoff_s=0.0,
                    error_category="context_window",
                )
            err_msg = str(err).lower()
            if "failed to validate json" in err_msg or "json_validate_failed" in err_msg:
                can_retry_schema = schema_failures_so_far < self.max_schema_retries
                return RetryDecision(
                    retryable=can_retry_schema,
                    switch_deployment=True,
                    prefer_non_reasoning=True,
                    cooldown_s=5.0,
                    backoff_s=self._compute_backoff(attempt_index) if can_retry_schema else 0.0,
                    error_category="schema_validation",
                )
            return RetryDecision(
                retryable=False,
                switch_deployment=False,
                prefer_non_reasoning=False,
                cooldown_s=0.0,
                backoff_s=0.0,
                error_category="bad_request",
            )

        if isinstance(err, InstructorRetryException):
            inner = getattr(err, "__cause__", None) or getattr(err, "last_attempt", None)
            if isinstance(inner, BaseException) and not isinstance(inner, InstructorRetryException):
                return self.classify_exception(inner, attempt_index, schema_failures_so_far)
            can_retry_schema = schema_failures_so_far < self.max_schema_retries
            return RetryDecision(
                retryable=can_retry_schema,
                switch_deployment=True,
                prefer_non_reasoning=True,
                cooldown_s=5.0,
                backoff_s=self._compute_backoff(attempt_index) if can_retry_schema else 0.0,
                error_category="schema_validation",
            )

        status_code: Optional[int] = getattr(err, "status_code", None)
        if status_code in (408, 409, 429) or (status_code is not None and status_code >= 500):
            return RetryDecision(
                retryable=True,
                switch_deployment=True,
                prefer_non_reasoning=False,
                cooldown_s=10.0,
                backoff_s=self._compute_backoff(attempt_index),
                error_category=f"http_{status_code}",
            )

        return RetryDecision(
            retryable=False,
            switch_deployment=False,
            prefer_non_reasoning=False,
            cooldown_s=0.0,
            backoff_s=0.0,
            error_category=type(err).__name__,
        )


retry_manager = RetryManager()