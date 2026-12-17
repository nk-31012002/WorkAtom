# llm_gateway.py
import asyncio
import hashlib
import json
import os
import random
import threading
from typing import Any, Dict, List, Optional, Type, TypeVar

import diskcache
import instructor
import time
import uuid
from openai import AsyncOpenAI
from pydantic import BaseModel

from config import FALLBACK_MODEL, LLM_API_KEY_ENV, LLM_BASE_URL, PRIMARY_MODEL, RPM_LIMIT, TPM_LIMIT
from rate_limiter import ModelDeployment, TokenAwareRateLimiter
from retry_manager import retry_manager
from token_budget import budget_manager
from token_monitor import AttemptTelemetryEvent, token_monitor

T = TypeVar("T", bound=BaseModel)

# Keep Deployment alias for backwards compatibility with any external imports
Deployment = ModelDeployment

DEFAULT_DEPLOYMENTS: List[ModelDeployment] = [
    ModelDeployment(
        id="groq-oss-120b",
        model=PRIMARY_MODEL,
        tpm_limit=TPM_LIMIT,
        rpm_limit=RPM_LIMIT,
        is_reasoning=True,
    ),
    ModelDeployment(
        id="groq-oss-20b",
        model=FALLBACK_MODEL,
        tpm_limit=TPM_LIMIT,
        rpm_limit=RPM_LIMIT,
        is_reasoning=True,
    ),
]


class LLMGateway:
    def __init__(
        self,
        deployments: Optional[List[ModelDeployment]] = None,
        cache_dir: str = ".workatom.llm.cache",
        cache_ttl: int = 86400,
        max_concurrency: int = 4,
    ):
        self.deployment_list = deployments or DEFAULT_DEPLOYMENTS
        self.deployments = {d.id: d for d in self.deployment_list}
        self.limiter = TokenAwareRateLimiter(
            deployments=self.deployment_list,
            max_concurrency=max_concurrency,
        )
        self.cache_ttl = cache_ttl

        try:
            self.cache = diskcache.Cache(os.path.join(os.getcwd(), cache_dir))
        except Exception:
            self.cache = {}

    def _get_async_client(self):
        return instructor.from_openai(
            AsyncOpenAI(
                base_url=LLM_BASE_URL,
                api_key=os.environ.get(LLM_API_KEY_ENV),
                max_retries=0,
            ),
            mode=instructor.Mode.JSON,
        )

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
        tenant_id: str = "default",
        prompt_version: str = "v1",
    ) -> str:
        payload = {
            "tenant_id": tenant_id,
            "models": [d.model for d in self.deployment_list],
            "prompt_version": prompt_version,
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
        return f"llm:{tenant_id}:{digest}"

    async def complete_async(
        self,
        messages: List[Dict[str, Any]],
        response_model: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 3072,
        prefer_non_reasoning: bool = False,
        use_cache: bool = True,
        stage: str = "general",
        agent_name: str = "gateway",
    ) -> T:
        request_id = uuid.uuid4().hex[:10]
        primary_model = self.deployment_list[0].model
        cache_key = self._make_cache_key(
            messages, response_model, temperature, max_tokens, prefer_non_reasoning
        )
        if use_cache:
            cached_raw = self.cache.get(cache_key)
            if cached_raw is not None:
                avoided_in = budget_manager.count_messages_tokens(messages, model=primary_model)
                token_monitor.record_cache_hit(
                    request_id=request_id,
                    stage=stage,
                    agent_name=agent_name,
                    model=primary_model,
                    avoided_prompt_tokens=avoided_in,
                )
                return response_model.model_validate_json(cached_raw)

        client = self._get_async_client()
        est_tokens = self.estimate_tokens(messages, max_tokens, response_model=response_model)
        skip_ids: set[str] = set()
        max_attempts = retry_manager.max_request_attempts
        schema_failures = 0
        last_err: Optional[BaseException] = None

        async with self.limiter._get_semaphore():
            for attempt in range(max_attempts):
                attempt_num = attempt + 1
                is_retry = attempt_num > 1

                ticket = await self.limiter.acquire_async(
                    est_tokens, skip_ids=skip_ids, prefer_non_reasoning=prefer_non_reasoning
                )
                dep = ticket.deployment

                report = budget_manager.evaluate_request_budget(
                    messages=messages,
                    response_model=response_model,
                    model=dep.model,
                    requested_max_tokens=max_tokens,
                )
                if not report.fits_context_window:
                    self.limiter.release(ticket, None)
                    skip_ids.add(dep.id)
                    print(
                        f"[Token Budget] ⚠️ Request ({report.total_estimated_input_tokens} tok) exceeds "
                        f"{dep.model} context window ({report.max_input_tokens}); skipping deployment."
                    )
                    continue

                reserved_for_attempt = report.total_estimated_input_tokens + report.effective_max_output_tokens
                try:
                    token_monitor.reserve_budget(reserved_for_attempt, stage=stage)
                except Exception:
                    self.limiter.release(ticket, None)
                    raise

                t0 = time.perf_counter()
                try:
                    result, raw_completion = await client.chat.completions.create_with_completion(
                        model=dep.model,
                        response_model=response_model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=report.effective_max_output_tokens,
                        max_retries=0,
                    )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    raw_usage = getattr(raw_completion, "usage", None)
                    actual_total = getattr(raw_usage, "total_tokens", None)
                    self.limiter.release(ticket, actual_total)

                    rec = budget_manager.record_actual_usage(
                        model=dep.model,
                        estimated_input_tokens=report.total_estimated_input_tokens,
                        raw_usage=raw_usage,
                    )
                    prompt_toks = rec.actual_prompt_tokens if rec else report.total_estimated_input_tokens
                    comp_toks = rec.actual_completion_tokens if rec else 0
                    reason_toks = rec.estimated_reasoning_tokens if rec else 0
                    tot_toks = rec.total_tokens if rec else (prompt_toks + comp_toks)

                    token_monitor.commit_attempt(
                        reserved_tokens=reserved_for_attempt,
                        event=AttemptTelemetryEvent(
                            run_id=token_monitor.run_id,
                            request_id=request_id,
                            tenant_id=token_monitor.tenant_id,
                            stage=stage,
                            agent_name=agent_name,
                            attempt_number=attempt_num,
                            is_retry=is_retry,
                            model=dep.model,
                            prompt_tokens=prompt_toks,
                            completion_tokens=comp_toks,
                            reasoning_tokens=reason_toks,
                            total_tokens=tot_toks,
                            cache_hit=False,
                            is_estimated=(rec is None),
                            latency_ms=round(latency_ms, 1),
                            status="success",
                        ),
                    )

                    if use_cache:
                        try:
                            self.cache.set(cache_key, result.model_dump_json(), expire=self.cache_ttl)
                        except Exception:
                            pass

                    return result

                except BaseException as err:
                    last_err = err
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    self.limiter.release(ticket, None)

                    decision = retry_manager.classify_exception(
                        err=err,
                        attempt_index=attempt,
                        schema_failures_so_far=schema_failures,
                    )
                    if decision.error_category == "schema_validation":
                        schema_failures += 1

                    # Record estimated prompt tokens consumed by the dispatched wire attempt
                    est_failed_prompt = report.total_estimated_input_tokens
                    token_monitor.commit_attempt(
                        reserved_tokens=reserved_for_attempt,
                        event=AttemptTelemetryEvent(
                            run_id=token_monitor.run_id,
                            request_id=request_id,
                            tenant_id=token_monitor.tenant_id,
                            stage=stage,
                            agent_name=agent_name,
                            attempt_number=attempt_num,
                            is_retry=is_retry,
                            model=dep.model,
                            prompt_tokens=est_failed_prompt,
                            completion_tokens=0,
                            reasoning_tokens=0,
                            total_tokens=est_failed_prompt,
                            cache_hit=False,
                            is_estimated=True,
                            latency_ms=round(latency_ms, 1),
                            status="failed",
                            error_type=decision.error_category,
                        ),
                    )

                    if decision.error_category == "rate_limit":
                        cd = self.limiter.record_rate_limit_429(ticket, err)
                        print(f"[LLM Gateway] 🚦 429 on {dep.model} (cooldown {cd:.1f}s); routing to fallback...")
                    elif decision.cooldown_s > 0:
                        cd_key = f"{self.limiter.tenant_id}:{dep.id}:{dep.model}:cooldown"
                        self.limiter.store.set_cooldown(cd_key, decision.cooldown_s)

                    if not decision.retryable or attempt_num >= max_attempts:
                        print(f"[LLM Gateway] 🛑 Terminal/max-attempt stop ({decision.error_category}) on {dep.model}.")
                        raise

                    if decision.switch_deployment:
                        skip_ids.add(dep.id)
                    if decision.prefer_non_reasoning:
                        prefer_non_reasoning = True
                        max_tokens = min(max_tokens + 1024, 4096)

                    print(
                        f"[LLM Gateway] ⚠️ Attempt {attempt_num}/{max_attempts} failed "
                        f"({decision.error_category}) on {dep.model}; retrying in {decision.backoff_s:.2f}s..."
                    )
                    if decision.backoff_s > 0:
                        await asyncio.sleep(decision.backoff_s)

        raise RuntimeError(f"LLMGateway exhausted {max_attempts} attempts.") from last_err

    def complete_sync(
        self,
        messages: List[Dict[str, Any]],
        response_model: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 3072,
        prefer_non_reasoning: bool = False,
        use_cache: bool = True,
        stage: str = "general",
        agent_name: str = "gateway",
    ) -> T:
        """Thread-safe synchronous wrapper preserving stage/agent telemetry across worker threads."""
        coro = self.complete_async(
            messages=messages,
            response_model=response_model,
            temperature=temperature,
            max_tokens=max_tokens,
            prefer_non_reasoning=prefer_non_reasoning,
            use_cache=use_cache,
            stage=stage,
            agent_name=agent_name,
        )
        try:
            asyncio.get_running_loop()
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