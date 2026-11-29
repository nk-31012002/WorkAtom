# llm_gateway.py
import asyncio
import hashlib
import json
import os
import random
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Type, TypeVar

import diskcache
import instructor
from openai import AsyncOpenAI, OpenAI, RateLimitError, APITimeoutError, InternalServerError, NotFoundError
from instructor.core.exceptions import IncompleteOutputException, InstructorRetryException
from pydantic import BaseModel

from token_budget import budget_manager

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class Deployment:
    id: str
    model: str
    tpm_limit: int
    rpm_limit: int
    is_reasoning: bool = False


@dataclass
class MinuteUsage:
    tokens: int = 0
    requests: int = 0


DEFAULT_DEPLOYMENTS: List[Deployment] = [
    Deployment(
        id="groq-oss-120b",
        model="openai/gpt-oss-120b",
        tpm_limit=8000,
        rpm_limit=30,
        is_reasoning=True,
    ),
    Deployment(
        id="groq-oss-20b",
        model="openai/gpt-oss-20b",
        tpm_limit=8000,
        rpm_limit=30,
        is_reasoning=True,
    ),
]


class LLMGateway:
    def __init__(
        self,
        deployments: Optional[List[Deployment]] = None,
        cache_dir: str = ".workatom.llm.cache",
        cache_ttl: int = 86400,
    ):
        self.deployments = {d.id: d for d in (deployments or DEFAULT_DEPLOYMENTS)}
        self.usage: Dict[str, Dict[str, MinuteUsage]] = {d_id: {} for d_id in self.deployments}
        self.cool_until: Dict[str, float] = {}
        self.lock = asyncio.Lock()
        self.cache_ttl = cache_ttl

        try:
            self.cache = diskcache.Cache(os.path.join(os.getcwd(), cache_dir))
        except Exception:
            self.cache = {}

    def _get_async_client(self):
        return instructor.from_openai(
            AsyncOpenAI(
                base_url="https://api.groq.com/openai/v1",
                api_key=os.environ.get("GROQ_API_KEY"),
            ),
            mode=instructor.Mode.JSON,
        )

    def _current_window(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d-%H-%M")

    def _prune_old_windows(self, current_win: str):
        for d_id in self.usage:
            stale = [w for w in self.usage[d_id] if w != current_win]
            for w in stale:
                del self.usage[d_id][w]

    def estimate_tokens(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        response_model: Optional[Type[BaseModel]] = None,
        model: str = "openai/gpt-oss-120b",
    ) -> int:
        report = budget_manager.evaluate_request_budget(
            messages=messages,
            response_model=response_model,
            model=model,
            requested_max_tokens=max_tokens,
        )
        return report.total_estimated_input_tokens + report.effective_max_output_tokens

    def _make_cache_key(
        self,
        messages: List[Dict[str, Any]],
        response_model: Type[BaseModel],
        temperature: float,
        max_tokens: int,
        prefer_non_reasoning: bool,
    ) -> str:
        payload = {
            "schema": response_model.__name__,
            "schema_json": response_model.model_json_schema(),
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "prefer_non_reasoning": prefer_non_reasoning,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return f"llm:{digest}"

    async def _reserve_deployment(
        self,
        est_tokens: int,
        skip_ids: set[str],
        prefer_non_reasoning: bool = False,
    ) -> Optional[Deployment]:
        async with self.lock:
            now = time.time()
            win = self._current_window()
            self._prune_old_windows(win)

            candidates: List[tuple[int, int, Deployment]] = []
            for d_id, dep in self.deployments.items():
                if d_id in skip_ids:
                    continue
                if self.cool_until.get(d_id, 0.0) > now:
                    continue

                bucket = self.usage[d_id].setdefault(win, MinuteUsage())
                if bucket.tokens + est_tokens <= dep.tpm_limit and bucket.requests + 1 <= dep.rpm_limit:
                    # Priority 0 if matches reasoning preference, 1 otherwise
                    pref_penalty = 0 if (not prefer_non_reasoning or not dep.is_reasoning) else 1
                    candidates.append((pref_penalty, bucket.tokens, dep))

            if not candidates:
                return None

            # Pick lowest current TPM among preferred candidates (randomized tie-break)
            candidates.sort(key=lambda x: (x[0], x[1], random.random()))
            chosen = candidates[0][2]
            bucket = self.usage[chosen.id].setdefault(win, MinuteUsage())
            bucket.tokens += est_tokens
            bucket.requests += 1
            return chosen

    async def _reconcile_usage(self, dep_id: str, reserved_tokens: int, actual_tokens: Optional[int]):
        async with self.lock:
            win = self._current_window()
            bucket = self.usage.get(dep_id, {}).get(win)
            if not bucket:
                return
            if actual_tokens is None:
                bucket.tokens = max(0, bucket.tokens - reserved_tokens)
                bucket.requests = max(0, bucket.requests - 1)
            else:
                delta = actual_tokens - reserved_tokens
                bucket.tokens = max(0, bucket.tokens + delta)

    def _set_cooldown(self, dep_id: str, seconds: float = 20.0):
        self.cool_until[dep_id] = time.time() + seconds

    async def complete_async(
        self,
        messages: List[Dict[str, Any]],
        response_model: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 3072,
        prefer_non_reasoning: bool = False,
        use_cache: bool = True,
    ) -> T:
        cache_key = self._make_cache_key(
            messages, response_model, temperature, max_tokens, prefer_non_reasoning
        )
        if use_cache:
            cached_raw = self.cache.get(cache_key)
            if cached_raw is not None:
                return response_model.model_validate_json(cached_raw)

        client = self._get_async_client()
        est_tokens = self.estimate_tokens(messages, max_tokens, response_model=response_model)
        skip_ids: set[str] = set()
        max_attempts = len(self.deployments) * 2

        for attempt in range(max_attempts):
            dep = await self._reserve_deployment(
                est_tokens, skip_ids=skip_ids, prefer_non_reasoning=prefer_non_reasoning
            )

            if dep is None:
                # All deployments busy or cooled down: wait for next minute boundary or cooldown expiry
                skip_ids.clear()
                now = time.time()
                seconds_to_next_min = 60.0 - (now % 60.0) + 0.25
                wait_time = min(seconds_to_next_min, 15.0) + (0.5 * random.random())
                print(f"[LLM Gateway] ⏳ TPM/RPM window saturated. Waiting {wait_time:.1f}s for capacity...")
                await asyncio.sleep(wait_time)
                continue

            report = budget_manager.evaluate_request_budget(
                messages=messages,
                response_model=response_model,
                model=dep.model,
                requested_max_tokens=max_tokens,
            )
            if not report.fits_context_window:
                await self._reconcile_usage(dep.id, est_tokens, None)
                skip_ids.add(dep.id)
                print(
                    f"[Token Budget] ⚠️ Request ({report.total_estimated_input_tokens} tok) exceeds "
                    f"{dep.model} context window ({report.max_input_tokens}); skipping deployment."
                )
                continue

            try:
                result, raw_completion = await client.chat.completions.create_with_completion(
                    model=dep.model,
                    response_model=response_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=report.effective_max_output_tokens,
                    max_retries=1,
                )
                raw_usage = getattr(raw_completion, "usage", None)
                actual_tokens = getattr(raw_usage, "total_tokens", None)
                await self._reconcile_usage(dep.id, est_tokens, actual_tokens)
                budget_manager.record_actual_usage(
                    model=dep.model,
                    estimated_input_tokens=report.total_estimated_input_tokens,
                    raw_usage=raw_usage,
                )

                if use_cache:
                    try:
                        self.cache.set(cache_key, result.model_dump_json(), expire=self.cache_ttl)
                    except Exception:
                        pass

                return result

            except IncompleteOutputException:
                # Reasoning tokens exhausted max_tokens; refund, skip reasoning models, and retry
                await self._reconcile_usage(dep.id, est_tokens, None)
                skip_ids.add(dep.id)
                prefer_non_reasoning = True
                max_tokens = min(max_tokens + 1024, 4096)
                print(f"[LLM Gateway] ⚠️ Output truncated on {dep.model}; falling back to non-reasoning model...")

            except RateLimitError as err:
                await self._reconcile_usage(dep.id, est_tokens, None)
                retry_after = 20.0
                resp = getattr(err, "response", None)
                if resp is not None and hasattr(resp, "headers"):
                    ra = resp.headers.get("retry-after")
                    if ra and ra.isdigit():
                        retry_after = min(60.0, max(1.0, float(ra)))
                self._set_cooldown(dep.id, retry_after)
                skip_ids.add(dep.id)
                print(f"[LLM Gateway] 🚦 429 Rate limit on {dep.model} (cooldown {retry_after:.0f}s); routing to fallback...")

            except (NotFoundError, InstructorRetryException) as err:
                await self._reconcile_usage(dep.id, est_tokens, None)
                self._set_cooldown(dep.id, 300.0 if isinstance(err, NotFoundError) else 15.0)
                skip_ids.add(dep.id)
                print(f"[LLM Gateway] ⚠️ Model {dep.model} failed ({type(err).__name__}); routing to fallback...")

            except (APITimeoutError, InternalServerError):
                await self._reconcile_usage(dep.id, est_tokens, None)
                self._set_cooldown(dep.id, 10.0)
                skip_ids.add(dep.id)
                backoff = min(8.0, 0.5 * (2 ** attempt)) + (0.75 * random.random())
                await asyncio.sleep(backoff)

        raise RuntimeError("LLMGateway exhausted all deployment retries.")

    def complete_sync(
        self,
        messages: List[Dict[str, Any]],
        response_model: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 3072,
        prefer_non_reasoning: bool = False,
        use_cache: bool = True,
    ) -> T:
        """Thread-safe synchronous wrapper so parser_mvp.py and orchestrator_graph.py share the exact same gateway."""
        coro = self.complete_async(
            messages=messages,
            response_model=response_model,
            temperature=temperature,
            max_tokens=max_tokens,
            prefer_non_reasoning=prefer_non_reasoning,
            use_cache=use_cache,
        )
        try:
            asyncio.get_running_loop()
            # If called inside an active event loop, run in a dedicated worker thread
            result_box: List[Any] = []
            err_box: List[BaseException] = []

            def _runner():
                try:
                    result_box.append(asyncio.run(coro))
                except BaseException as exc:
                    err_box.append(exc)

            t = threading.Thread(target=_runner)
            t.start()
            t.join()
            if err_box:
                raise err_box[0]
            return result_box[0]
        except RuntimeError:
            return asyncio.run(coro)


# Global singleton shared by all modules
gateway = LLMGateway()