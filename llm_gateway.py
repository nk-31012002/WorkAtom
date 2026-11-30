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
from openai import (
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)
from instructor.core.exceptions import IncompleteOutputException, InstructorRetryException
from pydantic import BaseModel

from rate_limiter import ModelDeployment, TokenAwareRateLimiter
from token_budget import budget_manager

T = TypeVar("T", bound=BaseModel)

# Keep Deployment alias for backwards compatibility with any external imports
Deployment = ModelDeployment

DEFAULT_DEPLOYMENTS: List[ModelDeployment] = [
    ModelDeployment(
        id="groq-oss-120b",
        model="openai/gpt-oss-120b",
        tpm_limit=8000,
        rpm_limit=30,
        is_reasoning=True,
    ),
    ModelDeployment(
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
                base_url="https://api.groq.com/openai/v1",
                api_key=os.environ.get("GROQ_API_KEY"),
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

        async with self.limiter._get_semaphore():
            for attempt in range(max_attempts):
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
                    self.limiter.release(ticket, actual_tokens)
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
                    self.limiter.release(ticket, None)
                    skip_ids.add(dep.id)
                    prefer_non_reasoning = True
                    max_tokens = min(max_tokens + 1024, 4096)
                    print(f"[LLM Gateway] ⚠️ Output truncated on {dep.model}; falling back to non-reasoning model...")

                except RateLimitError as err:
                    self.limiter.release(ticket, None)
                    cooldown_s = self.limiter.record_rate_limit_429(ticket, err)
                    skip_ids.add(dep.id)
                    print(
                        f"[LLM Gateway] 🚦 429 Rate limit on {dep.model} "
                        f"(cooldown {cooldown_s:.1f}s); routing to fallback..."
                    )

                except (NotFoundError, InstructorRetryException) as err:
                    self.limiter.release(ticket, None)
                    cd_key = f"{self.limiter.tenant_id}:{dep.id}:{dep.model}:cooldown"
                    self.limiter.store.set_cooldown(cd_key, 300.0 if isinstance(err, NotFoundError) else 15.0)
                    skip_ids.add(dep.id)
                    print(f"[LLM Gateway] ⚠️ Model {dep.model} failed ({type(err).__name__}); routing to fallback...")

                except (APITimeoutError, InternalServerError):
                    self.limiter.release(ticket, None)
                    cd_key = f"{self.limiter.tenant_id}:{dep.id}:{dep.model}:cooldown"
                    self.limiter.store.set_cooldown(cd_key, 10.0)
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