# rate_limiter.py
import asyncio
import email.utils
import random
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class ModelDeployment:
    id: str
    model: str
    tpm_limit: int
    rpm_limit: int
    is_reasoning: bool = False
    configured_cooldown_s: Optional[float] = None


class RateLimitStore(ABC):
    """
    Storage abstraction mirroring LiteLLM's RouterUsageStore:
    - Scalar per-deployment, per-model, per-UTC-minute keys:
      `{tenant}:{deployment_id}:{model}:tpm:{HH-MM}`
      `{tenant}:{deployment_id}:{model}:rpm:{HH-MM}`
    - Swap `InMemoryRateLimitStore` for `RedisRateLimitStore` in multi-user SaaS.
    """

    @abstractmethod
    def atomic_try_reserve(
        self,
        rpm_key: str,
        tpm_key: str,
        rpm_limit: int,
        tpm_limit: int,
        est_tokens: int,
        ttl_s: int = 65,
    ) -> bool:
        """Atomically checks and increments both RPM and TPM; rolls back both if either exceeds limit."""

    @abstractmethod
    def reconcile_tokens(
        self,
        tpm_key: str,
        reserved_tokens: int,
        actual_tokens: Optional[int],
        ttl_s: int = 65,
    ) -> None:
        """Adjusts reserved TPM by `actual_tokens - reserved_tokens` (or refunds full reservation on failure)."""

    @abstractmethod
    def set_cooldown(self, cooldown_key: str, duration_s: float) -> None:
        """Places a deployment into cooldown until `now + duration_s`."""

    @abstractmethod
    def get_cooldown_remaining(self, cooldown_key: str) -> float:
        """Returns remaining cooldown seconds (0.0 if healthy)."""


class InMemoryRateLimitStore(RateLimitStore):
    """Thread-safe in-process store with automatic TTL expiration."""

    def __init__(self):
        self._lock = threading.Lock()
        self._counters: Dict[str, tuple[int, float]] = {}   # key -> (value, expires_at)
        self._cooldowns: Dict[str, float] = {}              # cooldown_key -> expires_at

    def _get_val(self, key: str, now: float) -> int:
        entry = self._counters.get(key)
        if entry is None:
            return 0
        val, exp = entry
        if now >= exp:
            del self._counters[key]
            return 0
        return val

    def _prune_expired(self, now: float) -> None:
        if len(self._counters) > 2048:
            self._counters = {k: v for k, v in self._counters.items() if now < v[1]}
        if len(self._cooldowns) > 512:
            self._cooldowns = {k: exp for k, exp in self._cooldowns.items() if now < exp}

    def atomic_try_reserve(
        self,
        rpm_key: str,
        tpm_key: str,
        rpm_limit: int,
        tpm_limit: int,
        est_tokens: int,
        ttl_s: int = 65,
    ) -> bool:
        now = time.time()
        with self._lock:
            self._prune_expired(now)
            cur_rpm = self._get_val(rpm_key, now)
            cur_tpm = self._get_val(tpm_key, now)

            if (cur_rpm + 1) > rpm_limit or (cur_tpm + est_tokens) > tpm_limit:
                return False

            exp = now + ttl_s
            self._counters[rpm_key] = (cur_rpm + 1, exp)
            self._counters[tpm_key] = (cur_tpm + est_tokens, exp)
            return True

    def reconcile_tokens(
        self,
        tpm_key: str,
        reserved_tokens: int,
        actual_tokens: Optional[int],
        ttl_s: int = 65,
    ) -> None:
        now = time.time()
        with self._lock:
            cur_tpm = self._get_val(tpm_key, now)
            if actual_tokens is None:
                new_tpm = max(0, cur_tpm - reserved_tokens)
            else:
                new_tpm = max(0, cur_tpm + (actual_tokens - reserved_tokens))
            self._counters[tpm_key] = (new_tpm, now + ttl_s)

    def set_cooldown(self, cooldown_key: str, duration_s: float) -> None:
        if duration_s <= 0:
            return
        now = time.time()
        with self._lock:
            existing = self._cooldowns.get(cooldown_key, 0.0)
            self._cooldowns[cooldown_key] = max(existing, now + duration_s)

    def get_cooldown_remaining(self, cooldown_key: str) -> float:
        now = time.time()
        with self._lock:
            exp = self._cooldowns.get(cooldown_key)
            if exp is None:
                return 0.0
            if now >= exp:
                del self._cooldowns[cooldown_key]
                return 0.0
            return exp - now


class RedisRateLimitStore(RateLimitStore):
    """
    Drop-in Redis backend for multi-user SaaS deployments using Lua atomic compare-and-increment
    on `{tenant}:{deployment_id}:{model}:tpm:{HH-MM}` and `:rpm:{HH-MM}`.
    """

    _RESERVE_LUA = """
    local cur_rpm = tonumber(redis.call('GET', KEYS[1]) or '0')
    local cur_tpm = tonumber(redis.call('GET', KEYS[2]) or '0')
    if (cur_rpm + 1) > tonumber(ARGV[1]) or (cur_tpm + tonumber(ARGV[3])) > tonumber(ARGV[2]) then
        return 0
    end
    redis.call('INCRBY', KEYS[1], 1)
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
    redis.call('INCRBY', KEYS[2], tonumber(ARGV[3]))
    redis.call('EXPIRE', KEYS[2], tonumber(ARGV[4]))
    return 1
    """

    def __init__(self, redis_client: Any):
        self.redis = redis_client
        self._reserve_script = self.redis.register_script(self._RESERVE_LUA)

    def atomic_try_reserve(
        self,
        rpm_key: str,
        tpm_key: str,
        rpm_limit: int,
        tpm_limit: int,
        est_tokens: int,
        ttl_s: int = 65,
    ) -> bool:
        ok = self._reserve_script(
            keys=[rpm_key, tpm_key],
            args=[rpm_limit, tpm_limit, est_tokens, ttl_s],
        )
        return bool(ok)

    def reconcile_tokens(
        self,
        tpm_key: str,
        reserved_tokens: int,
        actual_tokens: Optional[int],
        ttl_s: int = 65,
    ) -> None:
        delta = -reserved_tokens if actual_tokens is None else (actual_tokens - reserved_tokens)
        if delta != 0:
            new_val = self.redis.incrby(tpm_key, delta)
            if new_val < 0:
                self.redis.set(tpm_key, 0, ex=ttl_s)
            else:
                self.redis.expire(tpm_key, ttl_s)

    def set_cooldown(self, cooldown_key: str, duration_s: float) -> None:
        if duration_s > 0:
            self.redis.set(cooldown_key, "1", px=int(duration_s * 1000))

    def get_cooldown_remaining(self, cooldown_key: str) -> float:
        pttl = self.redis.pttl(cooldown_key)
        return max(0.0, pttl / 1000.0) if pttl and pttl > 0 else 0.0


def parse_retry_after_seconds(exc: BaseException, max_cap_s: float = 60.0) -> Optional[float]:
    """
    Port of LiteLLM's retry_after_seconds():
    Checks `exc.headers`, `exc.response.headers`, then `exc.litellm_response_headers`
    for `retry-after` (integer seconds or HTTP date) and caps large delays.
    """
    headers = None
    if getattr(exc, "headers", None):
        headers = exc.headers
    elif getattr(getattr(exc, "response", None), "headers", None):
        headers = exc.response.headers
    elif getattr(exc, "litellm_response_headers", None):
        headers = exc.litellm_response_headers

    if not headers:
        return None

    raw_val = None
    for k, v in headers.items():
        if str(k).lower() == "retry-after":
            raw_val = str(v).strip()
            break

    if not raw_val:
        return None

    # 1. Integer / float seconds
    try:
        secs = float(raw_val)
        if secs <= 0:
            return None
        return min(secs, max_cap_s)
    except ValueError:
        pass

    # 2. HTTP-date format (RFC 7231)
    try:
        parsed_dt = email.utils.parsedate_to_datetime(raw_val)
        if parsed_dt is not None:
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
            delta = (parsed_dt - datetime.now(timezone.utc)).total_seconds()
            if delta <= 0:
                return None
            return min(delta, max_cap_s)
    except Exception:
        pass

    return None


@dataclass
class ReservationTicket:
    deployment: ModelDeployment
    rpm_key: str
    tpm_key: str
    reserved_tokens: int


class TokenAwareRateLimiter:
    """
    Token-aware concurrent request scheduler combining:
    - LiteLLM UTC `HH-MM` scalar bucket keys (`{tenant}:{dep}:{model}:tpm:{HH-MM}`)
    - Atomic pre-call RPM + TPM reservation (race-free under asyncio.gather)
    - Cooldown precedence: configured_cooldown -> parsed Retry-After -> default_cooldown
    - Tenacity-style exponential backoff + jitter (0..0.75s) to avoid thundering herds
    """

    def __init__(
        self,
        deployments: List[ModelDeployment],
        store: Optional[RateLimitStore] = None,
        tenant_id: str = "global_router",
        default_cooldown_s: float = 20.0,
        max_concurrency: int = 4,
    ):
        self.deployments = deployments
        self.store = store or InMemoryRateLimitStore()
        self.tenant_id = tenant_id
        self.default_cooldown_s = default_cooldown_s
        self._async_semaphore: Optional[asyncio.Semaphore] = None
        self._max_concurrency = max_concurrency

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._async_semaphore is None:
            self._async_semaphore = asyncio.Semaphore(self._max_concurrency)
        return self._async_semaphore

    @staticmethod
    def _utc_minute_bucket() -> str:
        return datetime.now(timezone.utc).strftime("%H-%M")

    def _keys_for(self, dep: ModelDeployment) -> tuple[str, str, str]:
        bucket = self._utc_minute_bucket()
        base = f"{self.tenant_id}:{dep.id}:{dep.model}"
        return f"{base}:rpm:{bucket}", f"{base}:tpm:{bucket}", f"{base}:cooldown"

    def try_acquire(
        self,
        est_tokens: int,
        skip_ids: Optional[set[str]] = None,
        prefer_non_reasoning: bool = False,
    ) -> Optional[ReservationTicket]:
        """Atomically reserves RPM + TPM on the highest-priority eligible deployment."""
        skip = skip_ids or set()
        ordered = self.deployments
        if prefer_non_reasoning:
            ordered = sorted(self.deployments, key=lambda d: (1 if d.is_reasoning else 0))

        for dep in ordered:
            if dep.id in skip:
                continue
            rpm_key, tpm_key, cd_key = self._keys_for(dep)
            if self.store.get_cooldown_remaining(cd_key) > 0:
                continue
            if self.store.atomic_try_reserve(
                rpm_key=rpm_key,
                tpm_key=tpm_key,
                rpm_limit=dep.rpm_limit,
                tpm_limit=dep.tpm_limit,
                est_tokens=est_tokens,
            ):
                return ReservationTicket(
                    deployment=dep,
                    rpm_key=rpm_key,
                    tpm_key=tpm_key,
                    reserved_tokens=est_tokens,
                )
        return None

    def _ensure_request_can_fit(self, est_tokens: int) -> None:
        max_tpm = max((d.tpm_limit for d in self.deployments), default=0)
        if est_tokens > max_tpm:
            raise ValueError(
                f"Request estimated at {est_tokens:,} tokens exceeds maximum deployment "
                f"TPM limit ({max_tpm:,}). Split the input or raise WORKATOM_TPM_LIMIT."
            )

    async def acquire_async(
        self,
        est_tokens: int,
        skip_ids: Optional[set[str]] = None,
        prefer_non_reasoning: bool = False,
    ) -> ReservationTicket:
        """
        Async scheduler: loops with adaptive minute-boundary + jittered exponential backoff
        until a deployment has sufficient TPM + RPM capacity.
        """
        self._ensure_request_can_fit(est_tokens)
        backoff_attempt = 0
        while True:
            ticket = self.try_acquire(
                est_tokens=est_tokens,
                skip_ids=skip_ids,
                prefer_non_reasoning=prefer_non_reasoning,
            )
            if ticket is not None:
                return ticket

            if skip_ids:
                skip_ids.clear()

            now = time.time()
            seconds_to_next_min = 60.0 - (now % 60.0)
            # Tenacity exponential backoff capped at 15s + LiteLLM 0..0.75s jitter
            exp_delay = min(15.0, (1.5 ** min(backoff_attempt, 5)))
            wait_s = min(seconds_to_next_min + 0.15, exp_delay) + random.uniform(0.05, 0.75)
            backoff_attempt += 1
            print(f"[Rate Limiter] ⏳ TPM/RPM window saturated. Backing off {wait_s:.2f}s with jitter...")
            await asyncio.sleep(wait_s)

    def acquire_sync(
        self,
        est_tokens: int,
        skip_ids: Optional[set[str]] = None,
        prefer_non_reasoning: bool = False,
    ) -> ReservationTicket:
        """Sync counterpart for sequential callers."""
        self._ensure_request_can_fit(est_tokens)
        backoff_attempt = 0
        while True:
            ticket = self.try_acquire(
                est_tokens=est_tokens,
                skip_ids=skip_ids,
                prefer_non_reasoning=prefer_non_reasoning,
            )
            if ticket is not None:
                return ticket

            if skip_ids:
                skip_ids.clear()

            now = time.time()
            seconds_to_next_min = 60.0 - (now % 60.0)
            exp_delay = min(15.0, (1.5 ** min(backoff_attempt, 5)))
            wait_s = min(seconds_to_next_min + 0.15, exp_delay) + random.uniform(0.05, 0.75)
            backoff_attempt += 1
            print(f"[Rate Limiter] ⏳ TPM/RPM window saturated. Backing off {wait_s:.2f}s with jitter...")
            time.sleep(wait_s)

    def release(self, ticket: ReservationTicket, actual_tokens: Optional[int]) -> None:
        """Reconciles reserved TPM with actual usage (or refunds 100% if actual_tokens is None)."""
        self.store.reconcile_tokens(
            tpm_key=ticket.tpm_key,
            reserved_tokens=ticket.reserved_tokens,
            actual_tokens=actual_tokens,
        )

    def record_rate_limit_429(self, ticket: ReservationTicket, exc: BaseException) -> float:
        """
        Applies LiteLLM cooldown precedence:
        configured_cooldown_s -> parsed Retry-After header -> default_cooldown_s
        """
        dep = ticket.deployment
        _, _, cd_key = self._keys_for(dep)
        parsed = parse_retry_after_seconds(exc)
        cooldown_s = (
            dep.configured_cooldown_s
            if dep.configured_cooldown_s is not None
            else (parsed if parsed is not None else self.default_cooldown_s)
        )
        self.store.set_cooldown(cd_key, cooldown_s)
        return cooldown_s