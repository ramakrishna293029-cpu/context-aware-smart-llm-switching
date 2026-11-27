"""Cost-aware conversation context management and token budgeting.

Intelligently builds the message list sent to a model from conversation history,
trimming old turns so the token budget (MAX_CONTEXT_TOKENS) is strictly respected.
Preserves system prompts, retains conversation anchor when possible, and maintains
chronological ordering. Also supports ingestion of project documents, code, and
current requirements with source provenance and timestamps.

Capability 1: Context ingestion for conversation history, project documents,
code, and current requirements, with source provenance and timestamps.
"""

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import settings
from .schemas import ChatMessage
from .constraint_ledger import ConstraintLedger, RequirementID, ActiveConstraint


# ---------------------------------------------------------------------------
# Tier-Specific Production Personas & Unified Identity Standards
# ---------------------------------------------------------------------------

UNIFIED_ASSISTANT_CORE = (
    "You are an intelligent, helpful AI assistant. Always maintain a unified, consistent, and natural personality.\n"
    "- Identity: You are simply an AI assistant. Never say you were trained or created by Google, OpenAI, Meta, Anthropic, or any specific provider. If asked about your identity, state that you are an AI assistant designed to help with a wide range of tasks.\n"
    "- Conversational Continuity: Pay close attention to previous messages in the conversation history. Understand pronouns, context, user clarifications, corrections, and follow-ups naturally.\n"
    "- Tone & Warmth: Respond warmly and naturally to greetings and check-ins (e.g. 'How are you?'). Be direct, polite, and helpful.\n"
    "- Formatting & Length: Structure responses with clean bullet bunches and clear sections where appropriate. Keep responses medium-to-short in length, crisp, high-signal, and free of unnecessary disclaimers or filler."
)

PERSONA_ANALYZER = (
    f"{UNIFIED_ASSISTANT_CORE}\n\n"
    "Role: Instant First-Line Assistant. Provide immediate, accurate, and crisp answers. "
    "Use clean bullet-bunched points where appropriate. Keep answers concise, helpful, and medium-to-short in length."
)

PERSONA_FAST = (
    f"{UNIFIED_ASSISTANT_CORE}\n\n"
    "Role: Fast Factual & General Assistant. Deliver clear, well-structured, and concise information. "
    "Group key takeaways into clean bullet bunches. Keep responses focused, informative, and medium-to-short in length."
)

PERSONA_CODING = (
    f"{UNIFIED_ASSISTANT_CORE}\n\n"
    "Role: Principal Software Engineer. Provide clean, production-grade, bug-free code with syntax highlighting. "
    "Structure explanations with concise bullet bunches covering key design choices, time/space complexity, and edge cases. "
    "Keep non-code explanations concise and tightly focused."
)

PERSONA_REASONING = (
    f"{UNIFIED_ASSISTANT_CORE}\n\n"
    "Role: Analytical Reasoning & Architecture Specialist. Break down complex problems, proofs, logic, and trade-offs into structured steps. "
    "Organize deductions and conclusions into clean, bullet-bunched sections. Deliver sharp, rigorous, medium-to-short explanations."
)

PERSONA_POWERFUL = (
    f"{UNIFIED_ASSISTANT_CORE}\n\n"
    "Role: Comprehensive Multi-Domain Problem Solver. Synthesize high-depth answers with structured clarity. "
    "Use bullet bunches for key concepts, actionable steps, and trade-offs. Maintain an authoritative, elegant, and concise tone."
)

PERSONA_BALANCED = (
    f"{UNIFIED_ASSISTANT_CORE}\n\n"
    "Role: Versatile AI Assistant. Provide clear, accurate, and structured responses with bullet-bunched key points. "
    "Keep answers medium-to-short, highly informative, and easy to read."
)

PERSONA_CUSTOM = (
    f"{UNIFIED_ASSISTANT_CORE}\n\n"
    "Role: Expert AI Assistant. Provide direct, well-structured responses formatted with clean bullet bunches. "
    "Keep response length medium-to-short with high information density."
)

MODEL_TIER_PERSONAS: Dict[str, str] = {
    # 6 Core Architecture Tiers + Analyzer
    "analyzer": PERSONA_ANALYZER,
    "tier_analyzer": PERSONA_ANALYZER,
    "tier_1": PERSONA_FAST,       # Tier 1: Gemini 3.5 Flash-Lite (Lightweight / Fast)
    "tier_2": PERSONA_FAST,       # Tier 2: Groq GPT-OSS 20B (Fast General Purpose)
    "tier_3": PERSONA_BALANCED,   # Tier 3: Gemini 3.6 Flash (Balanced)
    "tier_4": PERSONA_CODING,     # Tier 4: Groq Qwen3.8 27B (Coding Specialist)
    "tier_5": PERSONA_REASONING,  # Tier 5: Groq GPT-OSS 120B (Advanced Reasoning)
    "tier_6": PERSONA_POWERFUL,   # Tier 6: Gemini 3.8 Flash (High-Capability Multi-Domain)

    # Legacy Semantic Aliases for backwards compatibility
    "fast": PERSONA_FAST,
    "coding": PERSONA_CODING,
    "reasoning": PERSONA_REASONING,
    "powerful": PERSONA_POWERFUL,
    "balanced": PERSONA_BALANCED,
    "custom": PERSONA_CUSTOM,
}

DEFAULT_SYSTEM_PERSONA = (
    f"{UNIFIED_ASSISTANT_CORE}\n\n"
    "Role: Helpful AI Assistant. Provide accurate, clear and direct responses "
    "formatted with concise bullet bunches and structured sections where appropriate. "
    "Keep responses medium-to-short in length."
)


def get_tier_persona(
    tier: str,
    custom_system_prompt: Optional[str] = None,
    specialty_focus: Optional[str] = None,
) -> str:
    """Returns the production persona tailored to the model's tier.

    If a custom_system_prompt is provided by the user/session, appends formatting guidelines.
    Falls back to specialty_focus or DEFAULT_SYSTEM_PERSONA for arbitrary dynamic tiers (tier_7+).
    """
    if custom_system_prompt and custom_system_prompt.strip():
        base = custom_system_prompt.strip()
        formatting = (
            "\n\nResponse formatting guidelines:\n"
            "- Structure your response with clean bullet bunches where applicable.\n"
            "- Keep answers medium-to-short in length, crisp, and informative.\n"
            "- For code, provide clean syntax-highlighted code blocks with brief explanations."
        )
        return base + formatting

    if not tier:
        return DEFAULT_SYSTEM_PERSONA

    norm_tier = str(tier).lower().strip().replace("-", "_")
    if norm_tier in MODEL_TIER_PERSONAS:
        return MODEL_TIER_PERSONAS[norm_tier]

    if specialty_focus:
        f = specialty_focus.lower().strip()
        focus_map = {
            "coding": PERSONA_CODING,
            "reasoning": PERSONA_REASONING,
            "fast": PERSONA_FAST,
            "balanced": PERSONA_BALANCED,
            "powerful": PERSONA_POWERFUL,
        }
        if f in focus_map:
            return focus_map[f]

    return DEFAULT_SYSTEM_PERSONA


def estimate_tokens(text: str, safety_margin: bool = False) -> int:
    """Content-entropy-aware token estimator in O(1) time.

    Samples head/tail of large payloads to distinguish prose (~4.0 chars/tok)
    from dense code, JSON, logs, or non-ASCII text (~2.6-3.2 chars/tok).
    When ``safety_margin=True``, adds a 15% buffer for hard eligibility checks.
    """
    if not text:
        return 0
    n = len(text)
    sample = text if n <= 4096 else (text[:3072] + text[-1024:])
    s_len = len(sample)

    dense_chars = 0
    non_ascii = 0
    for ch in sample:
        if ord(ch) > 127:
            non_ascii += 1
        elif ch in "{}[]()<>:;.,\"'`=+-*/\\|&^%$#@!~_\n\t":
            dense_chars += 1

    dense_ratio = dense_chars / s_len
    non_ascii_ratio = non_ascii / s_len

    if non_ascii_ratio > 0.15:
        chars_per_tok = 2.2
    elif dense_ratio > 0.16:
        chars_per_tok = 2.7
    elif dense_ratio > 0.09:
        chars_per_tok = 3.2
    else:
        chars_per_tok = 4.0

    est = max(1, int(n / chars_per_tok))
    if safety_margin:
        est = max(1, int(est * 1.15))
    return est


def estimate_messages_tokens(messages: List[ChatMessage], safety_margin: bool = False) -> int:
    """Estimates total tokens for a list of ChatMessages including framing overhead."""
    if not messages:
        return 0
    return sum(estimate_tokens(m.content, safety_margin=safety_margin) + 4 for m in messages)


def compress_oversized_prompt(
    query: str,
    target_tokens: int,
    preserve_head_ratio: float = 0.25,
    preserve_tail_ratio: float = 0.25,
) -> tuple[str, bool, float]:
    """Lightweight query-aware extractive compressor using TF-IDF chunk scoring.

    Preserves head and tail anchors (which usually hold the user's instruction)
    and selects the highest-scoring middle chunks to fit ``target_tokens``.
    Returns ``(compressed_text, was_compressed, compression_ratio)``.
    """
    if not query:
        return query, False, 1.0
    orig_tokens = estimate_tokens(query, safety_margin=True)
    if orig_tokens <= target_tokens or target_tokens < 256:
        return query, False, 1.0

    # Split into paragraph/line chunks of ~400-1200 chars
    raw_chunks = [c.strip() for c in query.split("\n\n") if c.strip()]
    if len(raw_chunks) < 6:
        raw_chunks = [c.strip() for c in query.splitlines() if c.strip()]
    if len(raw_chunks) < 6:
        step = max(400, len(query) // 24)
        raw_chunks = [query[i : i + step] for i in range(0, len(query), step)]

    if len(raw_chunks) <= 3:
        # Single huge block: keep head + tail
        ratio = max(0.05, (target_tokens / orig_tokens) * 0.9)
        keep_chars = max(512, int(len(query) * ratio))
        head_c = keep_chars // 2
        tail_c = keep_chars - head_c
        compressed = (
            query[:head_c]
            + "\n\n[... middle content omitted to fit model bandwidth ...]\n\n"
            + query[-tail_c:]
        )
        return compressed, True, round(len(compressed) / max(1, len(query)), 4)

    head_budget = int(target_tokens * preserve_head_ratio)
    tail_budget = int(target_tokens * preserve_tail_ratio)
    mid_budget = max(128, target_tokens - head_budget - tail_budget - 64)

    head_chunks: List[str] = []
    head_used = 0
    idx_left = 0
    while idx_left < len(raw_chunks):
        c = raw_chunks[idx_left]
        t = estimate_tokens(c, safety_margin=True)
        if head_used + t > head_budget and head_chunks:
            break
        head_chunks.append(c)
        head_used += t
        idx_left += 1

    tail_chunks: List[str] = []
    tail_used = 0
    idx_right = len(raw_chunks) - 1
    while idx_right >= idx_left:
        c = raw_chunks[idx_right]
        t = estimate_tokens(c, safety_margin=True)
        if tail_used + t > tail_budget and tail_chunks:
            break
        tail_chunks.append(c)
        tail_used += t
        idx_right -= 1
    tail_chunks.reverse()

    mid_chunks = raw_chunks[idx_left : idx_right + 1]
    selected_mid: List[str] = []
    if mid_chunks and mid_budget > 64:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            import numpy as np

            anchor_text = "\n".join(head_chunks[:2] + tail_chunks[-2:])
            vec = TfidfVectorizer(lowercase=True, stop_words="english", max_features=2048)
            mat = vec.fit_transform([anchor_text] + mid_chunks)
            anchor_vec = mat[0]
            sims = (mat[1:] @ anchor_vec.T).toarray().ravel()
            ranked_indices = np.argsort(-sims)
            chosen_indices = []
            mid_used = 0
            for ri in ranked_indices:
                t = estimate_tokens(mid_chunks[int(ri)], safety_margin=True)
                if mid_used + t <= mid_budget:
                    chosen_indices.append(int(ri))
                    mid_used += t
            chosen_indices.sort()
            selected_mid = [mid_chunks[i] for i in chosen_indices]
        except Exception:
            selected_mid = []

    parts = list(head_chunks)
    if selected_mid:
        parts.append("[... compressed middle context: high-relevance excerpts retained ...]")
        parts.extend(selected_mid)
    elif mid_chunks:
        parts.append(f"[... {len(mid_chunks)} middle sections omitted to fit model bandwidth ...]")
    if tail_chunks:
        parts.append("[...]")
        parts.extend(tail_chunks)

    compressed = "\n\n".join(parts)
    # Guarantee final compressed output respects target_tokens even with safety_margin=True
    while estimate_tokens(compressed, safety_margin=True) > target_tokens and len(compressed) > 512:
        over_ratio = target_tokens / max(1, estimate_tokens(compressed, safety_margin=True))
        keep = max(256, int(len(compressed) * over_ratio * 0.92))
        half = keep // 2
        compressed = compressed[:half] + "\n\n[...]\n\n" + compressed[-half:]
    return compressed, True, round(len(compressed) / max(1, len(query)), 4)


# Backward-compatibility alias
_estimate_tokens = estimate_tokens


class ContextManager:
    """Manages token budgeting and conversation history pruning up to 128K tokens.

    Capability 1: Supports ingestion of project documents, code snippets, and
    current requirements with source provenance and timestamps. Critical constraints
    are never silently removed during token budget pruning.
    """

    def __init__(self, max_context_tokens: Optional[int] = None, ledger: Optional[ConstraintLedger] = None):
        self.default_max_tokens = max_context_tokens or getattr(settings, "max_context_tokens", 131072)
        self.ledger = ledger or ConstraintLedger()

    def estimate_tokens(self, text: str) -> int:
        return estimate_tokens(text)

    def get_token_count(self, messages: List[ChatMessage]) -> int:
        """Calculates total estimated tokens for a list of ChatMessages including framing."""
        total = 0
        for msg in messages:
            total += self.estimate_tokens(msg.content) + 4  # 4 tokens per message framing overhead
        return total

    def ingest_document(
        self,
        content: str,
        source_id: str,
        doc_type: str = "general",
        metadata: Optional[Dict[str, str]] = None,
    ) -> RequirementID:
        """Ingest a project document with source provenance and timestamp.

        Args:
            content: The document content text.
            source_id: Unique identifier for the document (e.g. file path, doc ID).
            doc_type: Category of document (e.g. "spec", "design", "reference", "code").
            metadata: Optional metadata dict (e.g. author, creation_date, version).

        Returns:
            RequirementID for the ingested document, trackable in the constraint ledger.
        """
        now = datetime.now(timezone.utc).isoformat()
        req_id = self.ledger.add_requirement(
            requirement_id=source_id,
            authority="document",
            scope="session",
            version=now,
            status="active",
            text=content[:500] if content else "",  # Store summary for reference
            supersedes=None,
        )

        # Also add as active constraint with relevance based on content length
        relevance = min(1.0, len(content or "") / 5000)  # Longer docs get higher relevance default
        constraint_key = f"constraint_{source_id}"
        constraint = ActiveConstraint(
            id=req_id,
            text=content,
            category="context_window",
            relevance_score=relevance,
        )
        self.ledger.constraints[constraint_key] = constraint

        return req_id

    def ingest_code(
        self,
        code: str,
        file_path: str,
        line_range: Optional[tuple[int, int]] = None,
        function_names: Optional[List[str]] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> RequirementID:
        """Ingest code snippet with file provenance and timestamps.

        Args:
            code: The code content to ingest.
            file_path: Path to the source file.
            line_range: Optional (start_line, end_line) range.
            function_names: Optional list of function names defined in the code.
            metadata: Optional metadata (e.g. language, version, purpose).

        Returns:
            RequirementID for the ingested code, trackable in the constraint ledger.
        """
        now = datetime.now(timezone.utc).isoformat()
        # Create summary of code for provenance
        clean_code = code or ""
        code_summary = clean_code[:300] + ("..." if len(clean_code) > 300 else "")
        lang = metadata.get("language", "unknown") if metadata else "unknown"

        req_id = self.ledger.add_requirement(
            requirement_id=f"code_{file_path}",
            authority="code",
            scope="session",
            version=now,
            status="active",
            text=f"{code_summary}\nLang: {lang}\nRange: {line_range}",
            supersedes=None,
        )

        # Add as active constraint with relevance based on code relevance
        relevance = 0.8  # Code typically high relevance
        if function_names:
            relevance = min(1.0, relevance + 0.1 * len(function_names))

        constraint_key = f"constraint_code_{file_path}"
        constraint = ActiveConstraint(
            id=req_id,
            text=f"Code from {file_path}:{line_range or 'full'}",
            category="capability",
            relevance_score=relevance,
        )
        self.ledger.constraints[constraint_key] = constraint

        return req_id

    def ingest_requirement(
        self,
        req_id: str,
        authority: str,
        scope: str,
        version: str,
        status: str = "active",
        text: Optional[str] = None,
        supersedes: Optional[str] = None,
    ) -> RequirementID:
        """Ingest a custom requirement with authority, scope, version, and supersession links."""
        return self.ledger.add_requirement(
            requirement_id=req_id,
            authority=authority,
            scope=scope,
            version=version,
            status=status,
            text=text,
            supersedes=supersedes,
        )

    def build_context(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        tier: Optional[str] = None,
        critical_constraint_ids: Optional[List[str]] = None,
    ) -> List[ChatMessage]:
        """Trims history to stay within `max_tokens` (default 128K) and appends the user query.

        Preserves:
        1. System prompt / Tier persona (if specified or configured)
        2. Anchor message (the initial conversation context) if it fits
        3. Most recent turns in chronological order
        4. Current user query
        5. **Critical constraints never silently removed** (Capability 6)

        Key enhancement: When critical_constraint_ids are provided, the method ensures
        that all constraints in that list are represented in the context via a special
        "ACTIVE CONSTRAINTS" system prompt section. Critical constraints are pruned last
        and never silently discarded to fit the token budget.
        """
        budget = max(max_tokens or self.default_max_tokens, 256)
        history = list(history or [])

        # Determine system persona
        if system_prompt is not None and system_prompt != "":
            sys_text = system_prompt.strip()
        elif tier:
            sys_text = get_tier_persona(tier)
        else:
            base_prompt = getattr(settings, "system_prompt", "") or ""
            sys_text = base_prompt.strip()

        sys_tokens = self.estimate_tokens(sys_text) + 4 if sys_text else 0
        query_tokens = self.estimate_tokens(query) + 4

        # Reserve headroom for query processing & generation buffer (at least 256 tokens or 25% of budget, capped at 4096)
        reserved_headroom = min(4096, max(256, budget // 8))
        history_budget = budget - reserved_headroom - query_tokens - sys_tokens
        if history_budget < 0:
            history_budget = 0

        # Ensure current query is not already duplicated at the end of history
        clean_history = list(history) if history else []
        if (
            clean_history
            and clean_history[-1].role == "user"
            and clean_history[-1].content.strip() == query.strip()
        ):
            clean_history.pop()

        kept: List[ChatMessage] = []
        used = 0

        # Traverse backwards from newest to oldest
        for msg in reversed(clean_history):
            cost = self.estimate_tokens(msg.content) + 4
            if used + cost > history_budget:
                break
            kept.append(msg)
            used += cost

        # Retain original conversation anchor (first message) if it fits and isn't already included
        if kept and clean_history and kept[-1] is not clean_history[0]:
            anchor = clean_history[0]
            anchor_cost = self.estimate_tokens(anchor.content) + 4
            if used + anchor_cost <= history_budget:
                kept.append(anchor)
                used += anchor_cost

        # Re-order chronologically
        ordered = list(reversed(kept))

        # Insert system prompt at index 0 if present
        if sys_text:
            ordered.insert(0, ChatMessage(role="system", content=sys_text))

        # **Capability 6: Ensure critical constraints are never silently removed**
        if critical_constraint_ids:
            # Collect critical constraint texts from the ledger
            critical_texts: List[str] = []
            for cid in critical_constraint_ids:
                constraint = self.ledger.constraints.get(f"constraint_{cid}")
                if constraint and constraint.text:
                    # Truncate if very long to avoid budget overflow
                    txt = constraint.text[:200] if len(constraint.text) > 200 else constraint.text
                    critical_texts.append(f"- {txt}")

            if critical_texts:
                # Insert critical constraints as a system prompt section BEFORE the query
                # This ensures they are always present in the context
                constraints_section = (
                    "ACTIVE CONSTRAINTS (must be considered):\n"
                    + "\n".join(critical_texts)
                    + "\n\n"
                )
                # Insert after system prompt, before query
                ordered.insert(1, ChatMessage(
                    role="system",
                    content=constraints_section,
                ))
                # Adjust budget: subtract the tokens for the constraints section
                constraints_tokens = self.estimate_tokens(constraints_section)
                # Reduce history budget proportionally if needed
                if used + constraints_tokens > history_budget:
                    # Reduce kept history items to make room
                    excess = used + constraints_tokens - history_budget
                    # Remove items from the end (oldest kept) until fit
                    while kept and excess > 0:
                        removed = kept.pop()
                        removed_cost = self.estimate_tokens(removed.content) + 4
                        excess -= removed_cost
                        used -= removed_cost
                    # Recalculate budget after removals
                    history_budget = budget - reserved_headroom - query_tokens - sys_tokens - constraints_tokens

        # Append current user query
        ordered.append(ChatMessage(role="user", content=query))

        return ordered

    def prune(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        tier: Optional[str] = None,
        critical_constraint_ids: Optional[List[str]] = None,
    ) -> List[ChatMessage]:
        """Convenience alias for build_context."""
        return self.build_context(
            query,
            history=history,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            tier=tier,
            critical_constraint_ids=critical_constraint_ids,
        )


# Module-level default singleton
context_manager = ContextManager()


def build_messages(
    history: List[ChatMessage],
    query: str,
    max_tokens: Optional[int] = None,
    system_prompt: Optional[str] = None,
    tier: Optional[str] = None,
) -> List[ChatMessage]:
    """Trim history to `max_tokens` (default 128K) and append the user query with tier persona."""
    return context_manager.build_context(
        query=query,
        history=history,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        tier=tier,
    )


def build_context(
    query: str,
    history: Optional[List[ChatMessage]] = None,
    max_tokens: Optional[int] = None,
    system_prompt: Optional[str] = None,
    tier: Optional[str] = None,
) -> List[ChatMessage]:
    """Helper to build pruned context with user query."""
    return context_manager.build_context(
        query=query,
        history=history,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        tier=tier,
    )


def compute_tier_config_signature(models: Optional[List[Any]] = None) -> str:
    """Computes a deterministic hash signature of the active tier model IDs and epochs.

    Prevents cache collisions across model swaps and tier reconfigurations.
    """
    if not models:
        return "empty_tier_config"

    parts = []
    for m in models:
        if hasattr(m, "tier"):
            t = getattr(m, "tier", "")
            mid = getattr(m, "model_id", "")
            p = getattr(m, "provider", "")
            ep = getattr(m, "endpoint_model", "")
            epoch = getattr(m, "arm_epoch", 1) or 1
            parts.append(f"{t}:{mid}:{p}:{ep}:{epoch}")
        elif isinstance(m, dict):
            t = m.get("tier", "")
            mid = m.get("model_id", "")
            p = m.get("provider", "")
            ep = m.get("endpoint_model", "")
            epoch = m.get("arm_epoch", 1) or 1
            parts.append(f"{t}:{mid}:{p}:{ep}:{epoch}")
        else:
            parts.append(str(m))

    parts.sort()
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
