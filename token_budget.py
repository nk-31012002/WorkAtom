# token_budget.py
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel

try:
    import tiktoken
except ImportError:
    tiktoken = None


@dataclass(frozen=True)
class ModelTokenSpec:
    model: str
    encoding_name: str
    max_input_tokens: int
    max_output_tokens: int
    shared_context_window: bool
    is_reasoning: bool


# Model metadata table mirroring LiteLLM's get_max_tokens / max_input_tokens registry
MODEL_TOKEN_SPECS: Dict[str, ModelTokenSpec] = {
    "openai/gpt-oss-120b": ModelTokenSpec(
        model="openai/gpt-oss-120b",
        encoding_name="o200k_base",
        max_input_tokens=131072,
        max_output_tokens=8192,
        shared_context_window=True,
        is_reasoning=True,
    ),
    "openai/gpt-oss-20b": ModelTokenSpec(
        model="openai/gpt-oss-20b",
        encoding_name="o200k_base",
        max_input_tokens=131072,
        max_output_tokens=8192,
        shared_context_window=True,
        is_reasoning=True,
    ),
    "llama-3.3-70b-versatile": ModelTokenSpec(
        model="llama-3.3-70b-versatile",
        encoding_name="cl100k_base",
        max_input_tokens=32768,
        max_output_tokens=8192,
        shared_context_window=True,
        is_reasoning=False,
    ),
}

DEFAULT_SPEC = ModelTokenSpec(
    model="default",
    encoding_name="o200k_base",
    max_input_tokens=32768,
    max_output_tokens=4096,
    shared_context_window=True,
    is_reasoning=False,
)


@dataclass
class TokenBudgetReport:
    model: str
    message_tokens: int
    schema_tokens: int
    safety_buffer_tokens: int
    total_estimated_input_tokens: int
    effective_max_output_tokens: int
    max_input_tokens: int
    available_for_code_tokens: int
    fits_context_window: bool


@dataclass
class TokenUsageRecord:
    model: str
    estimated_input_tokens: int
    actual_prompt_tokens: int
    actual_completion_tokens: int
    estimated_reasoning_tokens: int
    visible_text_tokens: int
    total_tokens: int
    input_drift_tokens: int


class TokenBudgetManager:
    """
    Port of LiteLLM's token_counter, _MessageCountParams, get_modified_max_tokens,
    and Usage detail normalization:
    - Offline tiktoken encoding selection (`o200k_base` / `cl100k_base`) with exact-text cache
    - OpenAI chat framing (3 tokens/message + 1/name + 3 reply primer)
    - Pydantic JSON schema overhead accounting for Instructor JSON-mode calls
    - Safety-buffered output reservation & shared context-window clamping
    - Post-call actual vs. estimated token drift and reasoning-token tracking
    """

    def __init__(self):
        self._encoders: Dict[str, Any] = {}
        self._text_token_cache: Dict[tuple[str, str], int] = {}
        self.usage_history: List[TokenUsageRecord] = []

    def get_spec(self, model: str) -> ModelTokenSpec:
        return MODEL_TOKEN_SPECS.get(model, DEFAULT_SPEC)

    def _get_encoder(self, encoding_name: str):
        if tiktoken is None:
            return None
        enc = self._encoders.get(encoding_name)
        if enc is None:
            try:
                enc = tiktoken.get_encoding(encoding_name)
            except Exception:
                enc = tiktoken.get_encoding("cl100k_base")
            self._encoders[encoding_name] = enc
        return enc

    def count_text_tokens(self, text: str, model: str = "openai/gpt-oss-120b") -> int:
        if not text:
            return 0
        spec = self.get_spec(model)
        cache_key = (spec.encoding_name, text)
        cached = self._text_token_cache.get(cache_key)
        if cached is not None:
            return cached

        enc = self._get_encoder(spec.encoding_name)
        if enc is not None:
            tokens = len(enc.encode(text, disallowed_special=()))
        else:
            # Conservative code-safe fallback only if tiktoken is missing
            tokens = max(1, (len(text) + 2) // 3)

        if len(self._text_token_cache) > 8192:
            self._text_token_cache.clear()
        self._text_token_cache[cache_key] = tokens
        return tokens

    def count_schema_tokens(
        self,
        response_model: Optional[Type[BaseModel]],
        model: str = "openai/gpt-oss-120b",
        has_system_message: bool = False,
    ) -> int:
        """
        Estimates Instructor JSON-mode / schema injection overhead mirroring LiteLLM's
        tool/schema accounting (+9 framing tokens, -4 discount if a system message already exists).
        """
        if response_model is None:
            return 0
        schema_str = json.dumps(
            response_model.model_json_schema(),
            separators=(",", ":"),
            sort_keys=True,
        )
        base_tokens = self.count_text_tokens(schema_str, model=model)
        framing = 9 - (4 if has_system_message else 0)
        return base_tokens + max(0, framing)

    def count_messages_tokens(
        self,
        messages: List[Dict[str, Any]],
        model: str = "openai/gpt-oss-120b",
    ) -> int:
        """
        Exact LiteLLM _MessageCountParams framing:
        - 3 tokens per message
        - +1 token when `name` is present
        - +3 reply primer tokens
        """
        tokens_per_message = 3
        tokens_per_name = 1
        total = 3  # reply primer (_count_extra)

        for msg in messages:
            total += tokens_per_message
            if msg.get("name"):
                total += tokens_per_name
            role = msg.get("role", "")
            if isinstance(role, str) and role:
                total += self.count_text_tokens(role, model=model)

            content = msg.get("content", "")
            if isinstance(content, str):
                total += self.count_text_tokens(content, model=model)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        total += self.count_text_tokens(block["text"], model=model)

        return total

    def compute_available_code_budget(
        self,
        system_prompt: str = "",
        instruction_overhead: str = "",
        response_model: Optional[Type[BaseModel]] = None,
        model: str = "openai/gpt-oss-120b",
        reserved_output_tokens: int = 3072,
        tpm_ceiling: int = 8000,
    ) -> int:
        """
        Calculates the exact safe token budget left for source code chunks before calling
        `chunk_code()`, accounting for system prompt, JSON schema, output reservation, and TPM cap.
        """
        spec = self.get_spec(model)
        base_msgs = []
        if system_prompt:
            base_msgs.append({"role": "system", "content": system_prompt})
        if instruction_overhead:
            base_msgs.append({"role": "user", "content": instruction_overhead})

        fixed_input = self.count_messages_tokens(base_msgs, model=model)
        fixed_input += self.count_schema_tokens(
            response_model, model=model, has_system_message=bool(system_prompt)
        )
        safety_buffer = max(int(fixed_input * 0.10), 16)

        # Bound by both model context window and Groq per-minute TPM ceiling
        effective_ceiling = min(spec.max_input_tokens, tpm_ceiling)
        available = effective_ceiling - fixed_input - reserved_output_tokens - safety_buffer
        return max(300, available)

    def evaluate_request_budget(
        self,
        messages: List[Dict[str, Any]],
        response_model: Optional[Type[BaseModel]] = None,
        model: str = "openai/gpt-oss-120b",
        requested_max_tokens: int = 3072,
    ) -> TokenBudgetReport:
        """
        Port of LiteLLM's get_modified_max_tokens() + clamp_max_tokens() + pre_call_checks():
        1. Counts exact message tokens + JSON schema tokens.
        2. Adds LiteLLM's safety buffer: max(10% of prompt tokens, 10).
        3. Clamps `requested_max_tokens` to `spec.max_output_tokens`, and shrinks output reservation
           if `prompt + buffer + max_tokens` exceeds a shared context window.
        """
        spec = self.get_spec(model)
        has_sys = any(m.get("role") == "system" for m in messages)

        msg_tokens = self.count_messages_tokens(messages, model=model)
        schema_tokens = self.count_schema_tokens(response_model, model=model, has_system_message=has_sys)
        prompt_tokens = msg_tokens + schema_tokens
        safety_buffer = max(int(prompt_tokens * 0.10), 10)

        # Clamp requested output tokens to model output ceiling
        effective_out = min(requested_max_tokens, spec.max_output_tokens)

        # If shared context window, reduce output reservation if prompt + buffer + output exceeds ceiling
        if spec.shared_context_window and prompt_tokens < spec.max_input_tokens:
            remaining = spec.max_input_tokens - prompt_tokens - safety_buffer
            if remaining < effective_out:
                effective_out = max(256, remaining)

        fits = (prompt_tokens + safety_buffer) <= spec.max_input_tokens
        available_code = max(300, spec.max_input_tokens - prompt_tokens - effective_out - safety_buffer)

        return TokenBudgetReport(
            model=model,
            message_tokens=msg_tokens,
            schema_tokens=schema_tokens,
            safety_buffer_tokens=safety_buffer,
            total_estimated_input_tokens=prompt_tokens,
            effective_max_output_tokens=effective_out,
            max_input_tokens=spec.max_input_tokens,
            available_for_code_tokens=available_code,
            fits_context_window=fits,
        )

    def record_actual_usage(
        self,
        model: str,
        estimated_input_tokens: int,
        raw_usage: Any,
    ) -> Optional[TokenUsageRecord]:
        """
        Port of LiteLLM's Usage & CompletionTokensDetailsWrapper normalization:
        Extracts prompt, completion, total, and reasoning tokens (deriving visible text tokens
        as `max(0, completion - reasoning)`) and logs drift vs. pre-call estimation.
        """
        if raw_usage is None:
            return None

        prompt_toks = getattr(raw_usage, "prompt_tokens", 0) or 0
        comp_toks = getattr(raw_usage, "completion_tokens", 0) or 0
        total_toks = getattr(raw_usage, "total_tokens", 0) or (prompt_toks + comp_toks)

        details = getattr(raw_usage, "completion_tokens_details", None)
        reasoning_toks = (getattr(details, "reasoning_tokens", None) if details else None) or 0
        visible_text_toks = max(0, comp_toks - reasoning_toks)

        rec = TokenUsageRecord(
            model=model,
            estimated_input_tokens=estimated_input_tokens,
            actual_prompt_tokens=prompt_toks,
            actual_completion_tokens=comp_toks,
            estimated_reasoning_tokens=reasoning_toks,
            visible_text_tokens=visible_text_toks,
            total_tokens=total_toks,
            input_drift_tokens=prompt_toks - estimated_input_tokens,
        )
        self.usage_history.append(rec)
        return rec

    def summary_stats(self) -> Dict[str, Any]:
        if not self.usage_history:
            return {"calls": 0, "total_tokens": 0, "avg_input_drift": 0.0}
        calls = len(self.usage_history)
        total = sum(r.total_tokens for r in self.usage_history)
        avg_drift = sum(r.input_drift_tokens for r in self.usage_history) / calls
        return {
            "calls": calls,
            "total_tokens": total,
            "avg_input_drift": round(avg_drift, 1),
        }


# Global singleton shared across gateway, chunker, parser, and agents
budget_manager = TokenBudgetManager()