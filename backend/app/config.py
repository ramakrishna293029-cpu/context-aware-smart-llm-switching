"""Application configuration loaded from environment variables / .env."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

_CURRENT_FILE = Path(__file__).resolve()
if _CURRENT_FILE.parent.parent.name == "backend":
    PROJECT_ROOT = _CURRENT_FILE.parent.parent.parent
    BACKEND_DIR = _CURRENT_FILE.parent.parent
else:
    PROJECT_ROOT = _CURRENT_FILE.parent.parent
    BACKEND_DIR = PROJECT_ROOT

BASE_DIR = PROJECT_ROOT

# Load environment configuration (.env) from project root or backend directory
if (PROJECT_ROOT / ".env").exists():
    load_dotenv(PROJECT_ROOT / ".env")
elif (BACKEND_DIR / ".env").exists():
    load_dotenv(BACKEND_DIR / ".env")
else:
    load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """Typed access to configuration. Loaded once at startup or reloaded on changes."""

    database_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "data" / "metrics.db"))
        )
    )
    static_dir: Path = field(
        default_factory=lambda: (
            PROJECT_ROOT / "frontend"
            if (PROJECT_ROOT / "frontend").exists()
            else (
                PROJECT_ROOT / "static"
                if (PROJECT_ROOT / "static").exists()
                else (BACKEND_DIR / "static")
            )
        )
    )

    mock_models_mode: str = field(
        default_factory=lambda: os.getenv("MOCK_MODELS_ENABLED", "false").strip().lower()
    )

    # Provider Base URLs
    gemini_base_url: str = field(
        default_factory=lambda: os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").strip().rstrip("/")
    )
    groq_base_url: str = field(
        default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip().rstrip("/")
    )

    # --- Analyzer LLM (Gemini 3.1 Flash-Lite) ---
    gemini_analyzer_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_ANALYZER_API_KEY", "").strip()
    )
    gemini_analyzer_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_ANALYZER_MODEL", "gemini-3.1-flash-lite").strip()
    )

    # --- Tier 1: Lightweight / Fast (Gemini 3.5 Flash-Lite) ---
    gemini_tier1_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_TIER1_API_KEY", "").strip()
    )
    gemini_tier1_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_TIER1_MODEL", "gemini-3.5-flash-lite").strip()
    )

    # --- Tier 2: Fast General Purpose (Groq GPT-OSS 20B) ---
    groq_tier2_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_TIER2_API_KEY", "").strip()
    )
    groq_tier2_model: str = field(
        default_factory=lambda: os.getenv("GROQ_TIER2_MODEL", "openai/gpt-oss-20b").strip()
    )

    # --- Tier 3: Balanced (Gemini 3.6 Flash) ---
    gemini_tier3_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_TIER3_API_KEY", "").strip()
    )
    gemini_tier3_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_TIER3_MODEL", "gemini-3.6-flash").strip()
    )

    # --- Tier 4: Coding Specialist (Groq Qwen3.8 27B) ---
    groq_tier4_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_TIER4_API_KEY", "").strip()
    )
    groq_tier4_model: str = field(
        default_factory=lambda: os.getenv("GROQ_TIER4_MODEL", "qwen/qwen3.8-27b").strip()
    )

    # --- Tier 5: Advanced Reasoning (Groq GPT-OSS 120B) ---
    groq_tier5_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_TIER5_API_KEY", "").strip()
    )
    groq_tier5_model: str = field(
        default_factory=lambda: os.getenv("GROQ_TIER5_MODEL", "openai/gpt-oss-120b").strip()
    )

    # --- Tier 6: High-Capability Gemini (Gemini 3.8 Flash) ---
    gemini_tier6_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_TIER6_API_KEY", "").strip()
    )
    gemini_tier6_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_TIER6_MODEL", "gemini-3.8-flash").strip()
    )
    gemini_tier6_fallback_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_TIER6_FALLBACK_MODEL", "gemini-3.5-flash").strip()
    )

    # --- Legacy & Compatibility Keys ---
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", os.getenv("GEMINI_TIER1_API_KEY", "")).strip()
    )
    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", os.getenv("GROQ_TIER2_API_KEY", "")).strip()
    )
    openrouter_api_key: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "").strip()
    )
    openrouter_base_url: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/")
    )
    openrouter_analyzer_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_ANALYZER_MODEL", "meta-llama/llama-3.2-3b-instruct").strip()
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip()
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    )
    custom_base_url: str = field(
        default_factory=lambda: os.getenv("CUSTOM_BASE_URL", "").strip().rstrip("/")
    )
    custom_api_key: str = field(
        default_factory=lambda: os.getenv("CUSTOM_API_KEY", "").strip()
    )
    custom_model: str = field(
        default_factory=lambda: os.getenv("CUSTOM_MODEL", "default").strip()
    )

    # External Catalog & Benchmarks Feeds
    artificial_analysis_api_key: str = field(
        default_factory=lambda: os.getenv("ARTIFICIAL_ANALYSIS_API_KEY", "").strip()
    )
    huggingface_token: str = field(
        default_factory=lambda: os.getenv("HUGGINGFACE_TOKEN", "").strip()
    )
    max_tiers: int = field(
        default_factory=lambda: max(2, _env_int("MAX_TIERS", 24))
    )
    openrouter_catalog_ttl_seconds: int = field(
        default_factory=lambda: max(60, _env_int("OPENROUTER_CATALOG_TTL_SECONDS", 3600))
    )
    benchmarks_ttl_seconds: int = field(
        default_factory=lambda: max(60, _env_int("BENCHMARKS_TTL_SECONDS", 21600))
    )
    trusted_proxies: str = field(
        default_factory=lambda: os.getenv("TRUSTED_PROXIES", "").strip()
    )

    # Legacy model aliases
    analyzer_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_ANALYZER_MODEL", "gemini-3.1-flash-lite").strip()
    )
    gemini_fast_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_TIER1_MODEL", "gemini-3.5-flash-lite").strip()
    )
    groq_coding_model: str = field(
        default_factory=lambda: os.getenv("GROQ_TIER4_MODEL", "qwen/qwen3.8-27b").strip()
    )
    groq_reasoning_model: str = field(
        default_factory=lambda: os.getenv("GROQ_TIER5_MODEL", "openai/gpt-oss-120b").strip()
    )
    openrouter_fast_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_FAST_MODEL", "meta-llama/llama-3.2-3b-instruct").strip()
    )
    openrouter_fast_general_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_FAST_GENERAL_MODEL", "google/gemma-2-9b-it").strip()
    )
    openrouter_balanced_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_BALANCED_MODEL", "google/gemma-2-27b-it").strip()
    )
    openrouter_coding_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_CODING_MODEL", "qwen/qwen-2.5-coder-32b-instruct").strip()
    )
    openrouter_powerful_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_POWERFUL_MODEL", "meta-llama/llama-3.1-70b-instruct").strip()
    )
    openrouter_reasoning_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_REASONING_MODEL", "deepseek/deepseek-r1").strip()
    )

    system_prompt: str = field(
        default_factory=lambda: os.getenv(
            "SYSTEM_PROMPT",
            "You are a helpful, expert AI assistant. Provide accurate, clear, and direct responses."
        ).strip()
    )

    # --- Runtime & Limits ---
    default_strategy: str = field(
        default_factory=lambda: os.getenv("DEFAULT_STRATEGY", "balanced").strip().lower()
    )
    max_cost_per_request: float = field(
        default_factory=lambda: _env_float("MAX_COST_PER_REQUEST", 0.50)
    )
    daily_budget_usd: float = field(
        default_factory=lambda: _env_float("DAILY_BUDGET_USD", 50.00)
    )
    monthly_budget_usd: float = field(
        default_factory=lambda: _env_float("MONTHLY_BUDGET_USD", 500.00)
    )
    max_context_tokens: int = field(
        default_factory=lambda: max(256, _env_int("MAX_CONTEXT_TOKENS", 1000000))
    )
    default_max_output_tokens: int = field(
        default_factory=lambda: max(128, _env_int("DEFAULT_MAX_OUTPUT_TOKENS", 4096))
    )
    cors_origins: str = field(
        default_factory=lambda: os.getenv("CORS_ORIGINS", "*").strip()
    )
    request_timeout_seconds: float = field(
        default_factory=lambda: _env_float("REQUEST_TIMEOUT_SECONDS", 60.0)
    )
    max_history_messages: int = field(
        default_factory=lambda: max(1, _env_int("MAX_HISTORY_MESSAGES", 10))
    )
    analyzer_max_output_tokens: int = field(
        default_factory=lambda: max(128, _env_int("ANALYZER_MAX_OUTPUT_TOKENS", 1024))
    )

    # --- Document Upload & Long-Context Routing Limits ---
    max_upload_file_bytes: int = field(
        default_factory=lambda: max(1024, _env_int("MAX_UPLOAD_FILE_BYTES", 50 * 1024 * 1024))
    )
    max_upload_files_per_request: int = field(
        default_factory=lambda: max(1, _env_int("MAX_UPLOAD_FILES_PER_REQUEST", 10))
    )
    max_pdf_pages: int = field(
        default_factory=lambda: max(1, _env_int("MAX_PDF_PAGES", 1000))
    )
    max_extracted_doc_chars: int = field(
        default_factory=lambda: max(10000, _env_int("MAX_EXTRACTED_DOC_CHARS", 8_000_000))
    )
    document_ttl_seconds: int = field(
        default_factory=lambda: max(300, _env_int("DOCUMENT_TTL_SECONDS", 7 * 24 * 3600))
    )
    long_context_routing_threshold_tokens: int = field(
        default_factory=lambda: max(1000, _env_int("LONG_CONTEXT_ROUTING_THRESHOLD_TOKENS", 8000))
    )
    rag_fallback_threshold_tokens: int = field(
        default_factory=lambda: max(2000, _env_int("RAG_FALLBACK_THRESHOLD_TOKENS", 64000))
    )

    # Feature flags
    enable_fallback: bool = field(
        default_factory=lambda: _env_bool("ENABLE_FALLBACK", True)
    )
    enable_escalation: bool = field(
        default_factory=lambda: _env_bool("ENABLE_ESCALATION", True)
    )
    enable_telemetry: bool = field(
        default_factory=lambda: _env_bool("ENABLE_TELEMETRY", True)
    )

    # Routing weights
    routing_weights: dict = field(default_factory=lambda: {
        "quality_suitability": _env_float("W_QUALITY", 0.30),
        "complexity_compatibility": _env_float("W_COMPLEXITY", 0.15),
        "reasoning_compatibility": _env_float("W_REASONING", 0.15),
        "task_compatibility": _env_float("W_TASK", 0.10),
        "cost_efficiency": _env_float("W_COST", 0.25),
        "latency_efficiency": _env_float("W_LATENCY", 0.15),
        "historical_performance": _env_float("W_HISTORY", 0.15),
    })

    @property
    def has_analyzer(self) -> bool:
        return bool(
            self.gemini_analyzer_api_key
            or self.gemini_api_key
            or self.openrouter_api_key
            or self.openai_api_key
        )

    @property
    def has_gemini(self) -> bool:
        return bool(
            self.gemini_analyzer_api_key
            or self.gemini_tier1_api_key
            or self.gemini_tier3_api_key
            or self.gemini_tier6_api_key
            or self.gemini_api_key
        )

    @property
    def has_groq(self) -> bool:
        return bool(
            self.groq_tier2_api_key
            or self.groq_tier4_api_key
            or self.groq_tier5_api_key
            or self.groq_api_key
        )

    @property
    def has_openrouter(self) -> bool:
        return bool(self.openrouter_api_key)

    @property
    def has_openai(self) -> bool:
        return bool(self.openai_api_key)

    @property
    def has_custom(self) -> bool:
        return bool(self.custom_base_url)

    @property
    def has_real_providers(self) -> bool:
        return (
            self.has_gemini
            or self.has_groq
            or self.has_openrouter
            or self.has_openai
            or self.has_custom
        )


settings = Settings()