# token_monitor.py
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional


class PipelineTokenBudgetExceeded(RuntimeError):
    """Raised before dispatching a provider request when the shared run token budget is exhausted."""


@dataclass(frozen=True)
class AttemptTelemetryEvent:
    """
    Privacy-safe attempt telemetry record (mirrors LiteLLM StandardLoggingPayload + Langfuse spans).
    NEVER stores raw source code or prompt text for multi-tenant SaaS compliance.
    """
    run_id: str
    request_id: str
    tenant_id: str
    stage: str               # e.g. "module_reduce" | "repo_synthesis" | "atomic_breakdown" | "critic" | "targeted_repair"
    agent_name: str
    attempt_number: int      # 1 = initial attempt, >=2 = retry/failover
    is_retry: bool
    model: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    cache_hit: bool
    is_estimated: bool
    latency_ms: float
    status: str              # "success" | "cache_hit" | "failed"
    error_type: str = ""
    timestamp: float = field(default_factory=time.time)


class TokenMonitor:
    """
    Thread-safe, run-scoped token budget ledger and privacy-safe telemetry collector:
    - Enforces a shared `max_pipeline_tokens` ceiling across concurrent `asyncio.gather` workers
      and worker threads (`complete_sync`) via `threading.Lock`.
    - Tracks initial attempts vs. retry token overhead, cache hits, and estimated tokens avoided.
    """

    def __init__(
        self,
        max_pipeline_tokens: int = 120_000,
        tenant_id: str = "default",
        run_id: Optional[str] = None,
    ):
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.tenant_id = tenant_id
        self.max_pipeline_tokens = max_pipeline_tokens
        self._lock = threading.Lock()
        self._reserved_tokens: int = 0
        self._committed_tokens: int = 0
        self.events: List[AttemptTelemetryEvent] = []

    def reset(self, max_pipeline_tokens: Optional[int] = None, tenant_id: Optional[str] = None) -> None:
        with self._lock:
            self.run_id = uuid.uuid4().hex[:12]
            if max_pipeline_tokens is not None:
                self.max_pipeline_tokens = max_pipeline_tokens
            if tenant_id is not None:
                self.tenant_id = tenant_id
            self._reserved_tokens = 0
            self._committed_tokens = 0
            self.events.clear()

    @property
    def consumed_tokens(self) -> int:
        with self._lock:
            return self._committed_tokens

    @property
    def remaining_tokens(self) -> int:
        with self._lock:
            return max(0, self.max_pipeline_tokens - (self._committed_tokens + self._reserved_tokens))

    def reserve_budget(self, est_tokens: int, stage: str = "general") -> int:
        """Atomically reserves estimated tokens before dispatching an LLM call."""
        with self._lock:
            projected = self._committed_tokens + self._reserved_tokens + est_tokens
            if projected > self.max_pipeline_tokens:
                raise PipelineTokenBudgetExceeded(
                    f"[Token Monitor] 🛑 Pipeline budget exceeded at stage '{stage}': "
                    f"projected {projected:,} > ceiling {self.max_pipeline_tokens:,} tokens."
                )
            self._reserved_tokens += est_tokens
            return est_tokens

    def commit_attempt(
        self,
        reserved_tokens: int,
        event: AttemptTelemetryEvent,
    ) -> None:
        """Reconciles reserved tokens with actual/estimated usage and appends privacy-safe telemetry."""
        with self._lock:
            self._reserved_tokens = max(0, self._reserved_tokens - reserved_tokens)
            if not event.cache_hit:
                self._committed_tokens += max(0, event.total_tokens)
            self.events.append(event)

    def record_cache_hit(
        self,
        request_id: str,
        stage: str,
        agent_name: str,
        model: str,
        avoided_prompt_tokens: int,
        avoided_completion_tokens: int = 512,
    ) -> None:
        """Records a cache hit ($0 actual spend) along with estimated tokens avoided."""
        evt = AttemptTelemetryEvent(
            run_id=self.run_id,
            request_id=request_id,
            tenant_id=self.tenant_id,
            stage=stage,
            agent_name=agent_name,
            attempt_number=1,
            is_retry=False,
            model=model,
            prompt_tokens=avoided_prompt_tokens,
            completion_tokens=avoided_completion_tokens,
            reasoning_tokens=0,
            total_tokens=avoided_prompt_tokens + avoided_completion_tokens,
            cache_hit=True,
            is_estimated=True,
            latency_ms=0.0,
            status="cache_hit",
        )
        with self._lock:
            self.events.append(evt)


# Global run-scoped monitor shared across gateway, reducers, parser, and agents
token_monitor = TokenMonitor()