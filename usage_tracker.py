# usage_tracker.py
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict

from token_monitor import TokenMonitor, token_monitor


@dataclass
class PipelineAnalyticsReport:
    run_id: str
    total_tokens_consumed: int
    initial_attempt_tokens: int
    retry_token_overhead: int
    retry_overhead_pct: float
    llm_requests_sent: int
    retried_attempts: int
    cache_hits: int
    cache_hit_rate_pct: float
    estimated_tokens_avoided_by_cache: int
    budget_ceiling: int
    budget_remaining: int
    tokens_by_stage: Dict[str, int] = field(default_factory=dict)
    tokens_by_model: Dict[str, int] = field(default_factory=dict)


class UsageTracker:
    """Aggregates per-stage, per-model, retry-overhead, and cache-savings metrics from TokenMonitor."""

    def __init__(self, monitor: TokenMonitor = token_monitor):
        self.monitor = monitor

    def build_report(self) -> PipelineAnalyticsReport:
        events = list(self.monitor.events)
        live_events = [e for e in events if not e.cache_hit]
        cache_events = [e for e in events if e.cache_hit]

        total_consumed = sum(e.total_tokens for e in live_events)
        retry_tokens = sum(e.total_tokens for e in live_events if e.is_retry)
        initial_tokens = max(0, total_consumed - retry_tokens)
        retry_pct = round((retry_tokens / total_consumed) * 100.0, 1) if total_consumed > 0 else 0.0

        # Logical requests = initial live attempts + cache hits
        initial_live_calls = sum(1 for e in live_events if not e.is_retry)
        total_logical_ops = initial_live_calls + len(cache_events)
        cache_rate = (
            round((len(cache_events) / total_logical_ops) * 100.0, 1)
            if total_logical_ops > 0
            else 0.0
        )
        avoided_tokens = sum(e.total_tokens for e in cache_events)

        by_stage: Dict[str, int] = defaultdict(int)
        by_model: Dict[str, int] = defaultdict(int)
        for e in live_events:
            by_stage[e.stage] += e.total_tokens
            by_model[e.model] += e.total_tokens
        if retry_tokens > 0:
            by_stage["retry_overhead"] = retry_tokens

        return PipelineAnalyticsReport(
            run_id=self.monitor.run_id,
            total_tokens_consumed=total_consumed,
            initial_attempt_tokens=initial_tokens,
            retry_token_overhead=retry_tokens,
            retry_overhead_pct=retry_pct,
            llm_requests_sent=len(live_events),
            retried_attempts=sum(1 for e in live_events if e.is_retry),
            cache_hits=len(cache_events),
            cache_hit_rate_pct=cache_rate,
            estimated_tokens_avoided_by_cache=avoided_tokens,
            budget_ceiling=self.monitor.max_pipeline_tokens,
            budget_remaining=self.monitor.remaining_tokens,
            tokens_by_stage=dict(by_stage),
            tokens_by_model=dict(by_model),
        )

    def render_cli_summary(self) -> str:
        r = self.build_report()
        lines = [
            "\n==================================================================",
            f"📊 ATOMIC ORCHESTRATOR — TOKEN & RETRY ANALYTICS (Run: {r.run_id})",
            "==================================================================",
            f"  • Total Tokens Consumed   : {r.total_tokens_consumed:,} / {r.budget_ceiling:,} (Remaining: {r.budget_remaining:,})",
            f"  • Initial vs. Retry Split : {r.initial_attempt_tokens:,} initial ({100.0 - r.retry_overhead_pct:.1f}%) | "
            f"{r.retry_token_overhead:,} retry overhead ({r.retry_overhead_pct:.1f}%)",
            f"  • Wire LLM Attempts       : {r.llm_requests_sent} sent ({r.retried_attempts} retries/failovers)",
            f"  • Cache Efficiency        : {r.cache_hits} hits ({r.cache_hit_rate_pct:.1f}% hit rate, "
            f"~{r.estimated_tokens_avoided_by_cache:,} tokens avoided)",
        ]
        if r.tokens_by_stage:
            lines.append("  • Consumption by Stage    :")
            for stage, toks in sorted(r.tokens_by_stage.items(), key=lambda kv: -kv[1]):
                lines.append(f"      - {stage:<22}: {toks:,} tokens")
        return "\n".join(lines)


usage_tracker = UsageTracker()