"""Pydantic schemas shared between API layer, engine, and frontend."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


# --- Core Chat Messages ---
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"] = "user"
    content: str


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000_000, description="User prompt")
    history: List[ChatMessage] = Field(default_factory=list, description="Prior conversational turns")
    messages: Optional[List[ChatMessage]] = Field(default=None, description="Alias for history")
    conversation_id: Optional[str] = Field(default=None, description="Client conversation identifier for sticky pinning")
    strategy: Literal["balanced", "lowest_cost", "fastest", "highest_quality"] = Field(
        default="balanced", description="Routing strategy"
    )
    deadline_ms: Optional[float] = Field(default=None, description="Latency deadline in ms for statistical deadline compliance")
    max_budget_usd: Optional[float] = Field(default=None, description="Maximum budget cap in USD for this query")
    session_last_model_id: Optional[str] = Field(default=None, description="Previous turn served model ID for hysteresis continuity")
    document_ids: List[str] = Field(default_factory=list, description="Attached uploaded document IDs (.pdf, .txt, .md)")

    @model_validator(mode="before")
    @classmethod
    def reconcile_history_and_messages(cls, data: Any) -> Any:
        if isinstance(data, dict):
            hist = data.get("history")
            msgs = data.get("messages")
            if not hist and msgs:
                data["history"] = msgs
            elif not msgs and hist:
                data["messages"] = hist
        return data


# --- Candidate Scoring ---
class CandidateInfo(BaseModel):
    model_id: str
    name: str
    provider: str
    tier: str
    total: float
    expected_cost_usd: float
    expected_latency_ms: float
    selected: bool
    factors: Dict[str, float] = Field(default_factory=dict)


# --- Analyzer Decision Contract (Box 3) ---
class AnalyzerInfo(BaseModel):
    """Structured decision output from Gemini 3.1 Flash-Lite Analyzer (Box 3)."""
    model_id: str
    model_name: str
    provider: str
    task_type: Literal["coding", "general", "reasoning", "factual", "math"] | str
    complexity: Literal["low", "medium", "high"] | str = "medium"
    required_capability: str = "tier_1"
    reason: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    latency_ms: float = 0.0
    cost_usd: Optional[float] = None
    # Compatibility attributes
    complexity_score: Optional[float] = 0.5
    answer_mode: Optional[Literal["self", "switch"]] = "switch"
    target_tier: Optional[str] = "tier_1"
    target_provider: Optional[str] = "gemini"
    target_model: Optional[str] = None
    reasoning_required: Optional[bool] = False
    coding_required: Optional[bool] = False
    context_required: Optional[bool] = False


# --- Model Execution Info ---
class ModelInfo(BaseModel):
    model_id: str
    model_name: str
    provider: str
    tier: str
    mode: Literal["real", "demo"] = "real"
    strategy: str = "balanced"
    reason: str
    arm_epoch: Optional[int] = 1
    routing_rationale: Optional[str] = None


# --- Full Response Schema ---
class ChatResponse(BaseModel):
    response: str
    answer: Optional[str] = None          # Box 8 direct field (alias for response)
    selected_model: Optional[str] = None  # Box 8 direct field
    tier: Optional[str] = None            # Box 8 model tier
    usage: Optional[Dict[str, Any]] = None # Box 8 usage object
    answer_mode: Literal["self", "switch"] = "switch"
    switch_reason: Optional[str] = None
    model: ModelInfo
    analyzer: AnalyzerInfo
    context_relevant: bool = False
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None
    analyzer_cost_usd: Optional[float] = None
    total_cost_usd: Optional[float] = None
    baseline_cost_usd: Optional[float] = None
    savings_usd: Optional[float] = None
    savings_percent: Optional[float] = None
    latency_ms: float                     # generation latency
    analyzer_latency_ms: float            # analyzer latency
    total_latency_ms: float               # total end-to-end latency
    routing_latency_ms: Optional[float] = None
    verification_latency_ms: Optional[float] = None
    retries: int = 0
    ttft_ms: Optional[float] = None       # time-to-first-token
    success: bool = True
    request_id: int
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    escalation_used: bool = False
    escalated: bool = False
    original_tier: Optional[str] = None
    escalated_tier: Optional[str] = None
    escalation_reason: Optional[str] = None
    candidates: List[CandidateInfo] = Field(default_factory=list)
    # LinUCB Contextual Bandit Telemetry
    bandit_score: Optional[float] = None
    expected_reward: Optional[float] = None
    uncertainty: Optional[float] = None
    reward: Optional[float] = None
    scores: Optional[Dict[str, Any]] = None
    ineligible_models: Optional[Dict[str, str]] = None
    context_compressed: bool = False
    compression_ratio: Optional[float] = None
    document_mode: Optional[str] = None
    document_count: int = 0
    document_tokens: int = 0


# --- Document Upload Schemas ---
class DocumentMetadata(BaseModel):
    doc_id: str
    filename: str
    mime_type: str
    extension: str
    byte_size: int
    page_count: int = 1
    char_count: int
    token_count: int
    chunks_count: int = 0
    sha256: str
    preview_text: str = ""
    truncated: bool = False
    created_at: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentMetadata] = Field(default_factory=list)


# --- Route Preview Schemas ---
class RoutePreviewRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000_000, description="User prompt")
    history: List[ChatMessage] = Field(default_factory=list, description="Prior conversational turns")
    conversation_id: Optional[str] = Field(default=None, description="Conversation session ID")
    deadline_ms: Optional[float] = Field(default=None, description="Latency deadline in ms")
    strategy: Optional[str] = "balanced"
    max_budget_usd: Optional[float] = Field(default=None, description="Maximum budget cap in USD")
    estimated_input_tokens: Optional[int] = None
    estimated_output_tokens: Optional[int] = None
    query_length: Optional[int] = None
    alpha: Optional[float] = None
    document_ids: List[str] = Field(default_factory=list, description="Attached document IDs for preview estimation")


# --- Analyze Only Schemas ---
class AnalyzeRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000_000)
    history: List[ChatMessage] = Field(default_factory=list)
    strategy: str = Field(default="balanced", max_length=32)


class AnalyzeResponse(BaseModel):
    analyzer: AnalyzerInfo
    candidates: List[CandidateInfo] = Field(default_factory=list)
    strategy: str = "balanced"


# --- Feedback Schemas ---
class FeedbackRequest(BaseModel):
    request_id: int
    rating: int = Field(ge=-1, le=1)  # 1 = good, -1 = poor


class FeedbackResponse(BaseModel):
    ok: bool
    message: str


# --- Telemetry History ---
class HistoryRow(BaseModel):
    id: int
    timestamp: str
    query: str
    task_type: str
    complexity: str
    selected_model: str
    provider: str
    answer_mode: Optional[str] = "switch"
    fallback_used: bool = False
    escalation_used: bool = False
    escalated: bool = False
    original_tier: Optional[str] = None
    escalated_tier: Optional[str] = None
    escalation_reason: Optional[str] = None
    required_capability: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None
    estimated_cost: Optional[float] = None  # alias for backward-compatibility
    total_cost_usd: Optional[float] = None
    latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    success: bool = True
    feedback: Optional[int] = None
    routing_reason: Optional[str] = None
    analyzer_model: Optional[str] = None


# --- Benchmark Schemas ---
class BenchmarkRunRequest(BaseModel):
    queries: Optional[List[str]] = None
    include_reasoning: bool = True
    include_coding: bool = True
    include_factual: bool = True


class BenchmarkComparisonItem(BaseModel):
    query: str
    task_type: str
    complexity: str

    # Baseline 1: Always Powerful Model (Tier 6)
    baseline1_model: str
    baseline1_cost_usd: float
    baseline1_latency_ms: float

    # Baseline 2: Static Routing
    baseline2_model: str
    baseline2_cost_usd: float
    baseline2_latency_ms: float

    # Our System: Context-Aware Smart LLM Switching
    smart_model: str
    smart_cost_usd: float
    smart_latency_ms: float
    smart_savings_percent: float
    smart_speedup_percent: float

    error: Optional[str] = None


class BenchmarkResult(BaseModel):
    total_queries: int
    baseline1_total_cost_usd: float
    baseline1_avg_latency_ms: float
    baseline2_total_cost_usd: float
    baseline2_avg_latency_ms: float
    smart_total_cost_usd: float
    smart_avg_latency_ms: float
    total_cost_saved_usd: float
    overall_cost_savings_percent: float
    overall_speedup_percent: float
    items: List[BenchmarkComparisonItem] = Field(default_factory=list)
    execution_mode: str = "real"


# --- Provider Health & Test Schemas ---
class ProviderStatusItem(BaseModel):
    status: Literal["connected", "error", "missing_api_key", "disabled"]
    latency_ms: Optional[float] = None
    model: Optional[str] = None
    error: Optional[str] = None


class ProviderHealthResponse(BaseModel):
    gemini: ProviderStatusItem
    groq: ProviderStatusItem
    openrouter: Optional[ProviderStatusItem] = None
    openai: Optional[ProviderStatusItem] = None
    custom: Optional[ProviderStatusItem] = None
    overall_status: str


class ProviderTestResponse(BaseModel):
    ok: bool
    message: str
    latency_ms: Optional[float] = None
    model: Optional[str] = None


# --- Public Model Item Schema ---
class ModelPublicItem(BaseModel):
    model_id: str
    name: str
    provider: str
    endpoint_model: str
    available: bool
    demo_mode: bool = False
    mode: str = "real"
    quality: float
    reasoning: float
    coding: float
    context_window: int
    effective_context_window: Optional[int] = None
    benchmark_safe_context_window: Optional[int] = None
    long_context_retention: Optional[float] = None
    input_price_per_mtok: float
    output_price_per_mtok: float
    expected_latency_ms: float
    tier: str
    fallback_model: Optional[str] = None
    arm_epoch: Optional[int] = 1
    display_label: Optional[str] = ""
    specialty_focus: Optional[str] = "auto"
    suggested_role: Optional[str] = ""
    routing_rationale: Optional[str] = ""
    benchmark_confidence: Optional[str] = "low"
    pareto_status: Optional[str] = "unranked"
    dominated_by: Optional[str] = None
    capability_vector: Optional[Dict[str, float]] = None


# --- Tier CRUD Schemas ---
class TierCreateRequest(BaseModel):
    provider: str = "gemini"
    endpoint_model: str = "gemini-3.5-flash-lite"
    display_label: Optional[str] = None
    specialty_focus: str = "auto"
    fallback_model: Optional[str] = None
    custom_alias: Optional[str] = None


class TierAssignRequest(BaseModel):
    provider: str
    endpoint_model: str
    fallback_model: Optional[str] = None
    specialty_focus: Optional[str] = None
    allow_swap: bool = False


class TierReorderRequest(BaseModel):
    ordered_tier_ids: List[str]


class AutoOptimizeRequest(BaseModel):
    num_tiers: Optional[int] = None
    apply: bool = False

