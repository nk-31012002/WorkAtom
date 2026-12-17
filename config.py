# config.py
import os

# Provider & endpoint
LLM_BASE_URL: str = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY_ENV: str = "GROQ_API_KEY"

# Active models
PRIMARY_MODEL: str = os.environ.get("WORKATOM_PRIMARY_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL: str = os.environ.get("WORKATOM_FALLBACK_MODEL", "openai/gpt-oss-20b")

# Plan limits (per model deployment)
TPM_LIMIT: int = int(os.environ.get("WORKATOM_TPM_LIMIT", "8000"))
RPM_LIMIT: int = int(os.environ.get("WORKATOM_RPM_LIMIT", "30"))

# Run-level pipeline token ceiling
MAX_PIPELINE_TOKENS: int = int(os.environ.get("WORKATOM_MAX_PIPELINE_TOKENS", "120000"))