# Context-Aware Smart LLM Switching for Cost & Performance Optimization

An intelligent, context-aware routing framework that dynamically switches user requests across **6 distinct response-model tiers** using **Contextual Multi-Armed Bandits (Disjoint LinUCB)**, **Multi-Criteria Decision Analysis (MCDA)**, **Context-Aware Completion Caching**, and **Multi-Provider Fallback Resilience**.

By characterizing query intent, task complexity, conversation continuity, and SLA latency targets, the system selectively routes simple queries to fast, cost-effective models and escalates high-complexity coding, mathematical, or architectural requests to high-capability frontiers—achieving substantial latency and cost reductions while preserving response quality.

---

## Table of Contents

1. [System Architecture Overview](#system-architecture-overview)
2. [The 6 Response-Model Tiers](#the-6-response-model-tiers)
3. [End-to-End Query Lifecycle](#end-to-end-query-lifecycle)
4. [What Changed: Engineering Evolution & Stage-2 Refactoring](#what-changed-engineering-evolution--stage-2-refactoring)
5. [Core Technical Components](#core-technical-components)
6. [Mathematical Foundations & LinUCB Formulation](#mathematical-foundations--linucb-formulation)
7. [Directory Structure & Code Map](#directory-structure--code-map)
8. [Installation & Getting Started](#installation--getting-started)
9. [API Reference](#api-reference)
10. [Testing & Quality Assurance](#testing--quality-assurance)
11. [Performance Benchmarks](#performance-benchmarks)
12. [License & Disclaimers](#license--disclaimers)

---

## System Architecture Overview

```text
========================================================================================================================
                                       CONTEXT-AWARE SMART LLM SWITCHING ARCHITECTURE
========================================================================================================================

           User Request (Chat / Stream / API)
                          │
                          ▼
            [ Context-Aware Completion Cache ] ─── (Hit: exact SHA-1 + context) ──► Instant Return (0.01 ms, $0.00)
                          │ (Miss)
                          ▼
             [ Context Dependency Detector ] ─── (Word-boundary regex & elliptical follow-up tracking)
                          │
                          ▼
           [ 16-Dimensional Feature Extractor ] ──► Context Vector x ∈ ℝ¹⁶ (||x||₂ = 1.0)
                          │
                          ▼
             [ MCDA Hard Eligibility Filter ] ─── (Filters out tripped circuit breakers, SLA breaches, budget caps)
                          │ (Eligible Models Set)
                          ▼
          [ Disjoint LinUCB Contextual Bandit ] ──► Calculates UCB Score: s_a = x^T θ_a + α √(x^T A_a⁻¹ x)
                          │                         Selects Primary Model Tier & Prepares Fallback Chain
                          ▼
            [ Multi-Tier Execution Pipeline ]
                    ├── Primary Attempt ──► Circuit Breaker Monitor (Closed / Half-Open)
                    └── Failure / Timeout ──► Fallback Chain (Records exact elapsed latency & incurred cost per attempt)
                          │
                          ▼
          [ Response Quality Evaluator & Verifier ]
                    ├── Python AST Syntax Verification (ast.parse)
                    ├── Deterministic Arithmetic Verification
                    └── Length, Format & Explicit User Feedback (±1)
                          │
                          ▼
              [ Reward Engine & Bandit Update ] ──► R = w_q·Q - w_c·C - w_l·L + w_f·F
                          │                         A_a ← A_a + x x^T,  b_a ← b_a + r x
                          ▼
        [ SQLite Telemetry Store & Real-Time UI ] ──► Telemetry metrics, token audits, live bandit arm inspection
========================================================================================================================
```

---

## The 6 Response-Model Tiers

The system registers 6 specialized model tiers spanning ultra-low-latency models to deep-reasoning frontiers:

| Tier | Default Endpoint Model | Provider | Primary Specialization | Context Window | Target Cost ($/MTok in / out) |
|---|---|---|---|---|---|
| **Tier 1** | `gemini-3.5-flash-lite` | Google Gemini | Greetings, definitions, factual lookup, basic synthesis | 1,000,000 | $0.075 / $0.30 |
| **Tier 2** | `openai/gpt-oss-20b` | Groq | High-speed structured formatting, brief extraction | 131,072 | $0.050 / $0.08 |
| **Tier 3** | `gemini-3.6-flash` | Google Gemini | Balanced general intelligence, summarization, multigen | 1,000,000 | $0.150 / $0.60 |
| **Tier 4** | `qwen/qwen3.8-27b` | Groq | Code generation, syntax debugging, algorithmic refactoring | 32,768 | $0.200 / $0.20 |
| **Tier 5** | `openai/gpt-oss-120b` | Groq | Advanced STEM reasoning, algorithmic proofs, complex systems | 128,000 | $0.590 / $0.79 |
| **Tier 6** | `gemini-3.8-flash` (fallback: `gemini-3.5-flash`) | Google Gemini | Architectural design, distributed systems, maximum capability | 2,000,000 | $1.250 / $5.00 |

*Note: Models can run against real provider API keys or in local demonstration/mock mode without third-party dependencies.*

---

## What Changed: Engineering Evolution & Stage-2 Refactoring

Through continuous architectural audits and second-stage technical verification, this codebase was refactored from an older prototype into an enterprise-ready contextual switching router. Key changes include:

### 1. Replacement of Analyzer-LLM with Disjoint LinUCB & Local MCDA
- **Before:** A separate Analyzer LLM was prompted prior to every single request, introducing $300\text{--}800\text{ ms}$ of latency overhead and doubling API token consumption even for trivial queries.
- **After:** Query feature extraction and Multi-Criteria Decision Analysis (MCDA) execute locally in $<0.05\text{ ms}$. Model selection is driven by **Disjoint LinUCB**, which selects optimal arms mathematically using ridge regression and dynamic exploration bonuses.

### 2. Multi-Tier Execution & Failed Model Attribution
- **Before:** Fallback execution reported aggregate latency and attributed failures loosely, occasionally penalizing models whose circuit breakers were already open.
- **After:** `FallbackExecutionResult` captures detailed per-attempt telemetry. Every attempted model has its exact elapsed timer and incurred cost recorded. Models with open circuit breakers are skipped cleanly without false penalties, and timed-out models receive dedicated negative rewards ($R \le -0.10$).

### 3. Word-Boundary Aware Conversational Context Detection
- **Before:** Simple substring matching caused false positives (e.g., words like `unit` triggering `it` or `capital` triggering context retention).
- **After:** Context dependency now utilizes boundary-aware regex patterns (`\b(it|its|that|this|these|those|same|now|again)\b`, `\b(time complexity|space complexity)\b`, `\b(in java|in python|in rust|in c\+\+)\b`).
  - **Scenario A (Dijkstra → Explain its time complexity):** Detects elliptical pronoun `its`, includes historical context.
  - **Scenario B (Web scraper → Optimize it):** Detects action follow-up `optimize it`, includes context.
  - **Scenario C (France capital → 15 multiplied by 4):** Recognizes standalone arithmetic, cleanly isolates history.
  - **Scenario D (Binary search → Give an example in Java):** Detects language refinement `in java`, includes context.

### 4. Deterministic Quality Verification & Honesty Guardrails
- **Before:** Quality scoring relied strictly on output length heuristics, potentially awarding high scores to incorrect or syntactically invalid responses.
- **After:**
  - Added **Python AST validation** (`ast.parse`): Detects broken Python syntax in code blocks and applies a $-0.35$ penalty.
  - Added **Deterministic Arithmetic Verification**: Parses simple arithmetic queries (including verbal operators like `"multiplied by"`, `"plus"`, `"times"`) and compares against model output, applying a $-0.50$ penalty for incorrect values.
  - Explicit user feedback ($\pm 1$) is integrated directly into the bandit reward.
  - Documented explicit limitations: Heuristic scores verify syntactic validity and formatting but do not claim full semantic truthfulness.

### 5. Context-Aware Completion Cache Clarification
- **Before:** Misleadingly labeled as "Semantic Cache" despite using exact hash matching.
- **After:** Renamed throughout architecture, pipeline, logs, and UI to **Context-Aware Completion Cache**, reflecting its exact-match SHA-1 keying coupled with context history normalization and a 300-second TTL.

### 6. Persistent LinUCB Learning Across Server Restarts
- Ridge regression covariance matrices ($A_a \in \mathbb{R}^{10 \times 10}$) and bias vectors ($b_a \in \mathbb{R}^{10}$) for all 6 tiers are serialized into SQLite (`bandit_arms` table) on every update and reloaded upon backend startup.

---

## Core Technical Components

### 1. Context-Aware Completion Cache (`app/pipeline.py`)
Provides sub-millisecond responses for repeated queries:
- Key: $\text{SHA-1}(\text{normalized\_query} + \text{context\_window})$.
- Eviction: Least Recently Used (LRU) with an internal capacity of 64 entries and a 300-second TTL.
- Zero network egress and zero token cost.

### 2. Feature Extractor (`app/features.py`)
Converts the query and conversational context into a 16-dimensional normalized context vector $\mathbf{x} \in \mathbb{R}^{16}$ with unit $L_2$ norm ($||\mathbf{x}||_2 = 1.0$) using **TF-IDF Vectorization** (unigrams & bigrams, sublinear TF) paired with **TruncatedSVD** (Latent Semantic Analysis) fitted on a diverse multi-domain corpus spanning software engineering, systems design, mathematics, and conversational QA:
- Maps textual cues across coding, mathematics, factual definitions, reasoning, and system architecture.
- Extracts history text and concatenates it with the current prompt when context dependence is detected.
- Guarantees bounded numerical stability with deterministic unit-norm fallback vectors for cold-start or empty inputs.

### 3. MCDA Hard Eligibility Filter (`app/eligibility.py`)
Prunes unsuitable models before bandit scoring:
- **Circuit Breaker Check:** Rejects models whose circuit breaker is in the `OPEN` state.
- **Availability Check:** Ensures API keys or mock adapters are active.
- **Context Window Check:** Verifies total input tokens $\le \text{model.context\_window}$.
- **Latency Deadline:** Filters out models whose expected latency exceeds client SLA targets.
- **Budget Check:** Filters out models whose projected cost exceeds `MAX_COST_PER_REQUEST`.

### 4. Resilient Provider Circuit Breakers (`app/circuit.py`)
A stateful circuit breaker per model tier:
- `CLOSED`: Normal operation. Failures increment failure counter.
- `OPEN`: Tripped after consecutive failures or timeout spikes. Requests immediately divert to fallback.
- `HALF_OPEN`: Periodic probe to test upstream recovery before re-admitting normal traffic.

### 5. Quality Evaluator & Reward Engine (`app/reward.py`)
Computes the multi-objective reward signal:
$$R = w_q \cdot Q - w_c \cdot \hat{C} - w_l \cdot \hat{L} + w_f \cdot F$$
- $Q \in [0, 1]$: Quality score incorporating length, formatting, code fences, Python AST syntax checks, and deterministic math checks.
- $\hat{C} \in [0, 1]$: Normalized cost penalty relative to tier baseline.
- $\hat{L} \in [0, 1]$: Normalized latency penalty relative to timeout threshold.
- $F \in \{-1, 0, 1\}$: Explicit user thumbs up / down feedback.

---

## Mathematical Foundations & LinUCB Formulation

The contextual bandit router implements **Disjoint Linear Upper Confidence Bound (LinUCB)**.

Each model tier $a \in \{1, 2, 3, 4, 5, 6\}$ maintains an independent parameter vector $\theta_a \in \mathbb{R}^{d}$ ($d = 16$). The expected reward for arm $a$ given context $\mathbf{x}$ is assumed to be linear:
$$\mathbb{E}[r_{t, a} \mid \mathbf{x}_t] = \mathbf{x}_t^T \theta_a$$

### Online Estimation:
For each arm $a$, we maintain:
- $A_a = D_a^T D_a + I_d \in \mathbb{R}^{d \times d}$ (regularized design matrix)
- $b_a = D_a^T c_a \in \mathbb{R}^{d}$ (response vector)

The ridge regression estimate of $\theta_a$ is:
$$\hat{\theta}_a = A_a^{-1} b_a$$

### Arm Selection (Upper Confidence Bound):
At each step $t$, the UCB score $s_a$ is computed for all eligible models:
$$s_a(\mathbf{x}_t) = \mathbf{x}_t^T \hat{\theta}_a + \alpha \sqrt{\mathbf{x}_t^T A_a^{-1} \mathbf{x}_t}$$
Where:
- $\mathbf{x}_t^T \hat{\theta}_a$: Exploitation term (predicted reward).
- $\alpha \sqrt{\mathbf{x}_t^T A_a^{-1} \mathbf{x}_t}$: Exploration term (standard deviation of the estimate).
- $\alpha$: Exploration coefficient ($\alpha = 0.5$ by default).

The model with the highest UCB score is chosen as the primary tier. The remaining eligible models are sorted descending by score to form the **resilient fallback chain**.

### Parameter Update:
Upon observing outcome reward $r \in [-1, 1]$:
$$A_a \leftarrow A_a + \mathbf{x}_t \mathbf{x}_t^T$$
$$b_a \leftarrow b_a + r \mathbf{x}_t$$

---

## Directory Structure & Code Map

```text
Context-Aware-Smart-LLM-Switching/
│
├── pyproject.toml                    # Modern Astral UV / PEP 621 Project Definition & Dependencies
├── uv.lock                           # Deterministic Hermetic Dependency Lockfile (49 pinned packages)
├── .python-version                   # Pinned Python runtime specification (3.13)
├── manage_services.py                # Service Manager CLI (start/stop/status/tests/benchmarks/loadtest)
├── services.ps1                      # Windows PowerShell Convenience Orchestrator Wrapper
├── run.py                            # Root Application Runner
├── UV_GUIDE.md                       # Complete UV Command Guide & Modular Service Documentation
├── README.md                         # Architecture, Mathematical Foundations & Engineering Docs
├── REPRODUCE.md                      # Experimental Reproduction & Evaluation Protocol
├── pytest.ini                        # Pytest Test Discovery Configuration
├── Dockerfile                        # Production Container Deployment Specification
├── .env.example                      # Reference Environment Configuration Template
├── .gitignore                        # Git Exclusions
│
├── backend/                          # FastAPI Backend & Multi-Armed Bandit Service
│   ├── app/                          # Core Application Package
│   │   ├── main.py                   # FastAPI application & API lifecycle routes
│   │   ├── pipeline.py               # Contextual routing pipeline & fallback executor
│   │   ├── features.py               # 16-dimensional TF-IDF + TruncatedSVD feature extractor
│   │   ├── eligibility.py            # MCDA hard eligibility & SLA filter
│   │   ├── linucb.py                 # Disjoint LinUCB contextual bandit algorithm
│   │   ├── circuit.py                # Multi-tier three-state circuit breakers
│   │   ├── reward.py                 # Reward calculator, AST validator & quality engine
│   │   ├── context.py                # Context budgeting, history trimming & prompts
│   │   ├── registry.py               # 6-tier model specifications & metadata
│   │   ├── tracker.py                # SQLite telemetry persistence & budget accounting
│   │   ├── config.py                 # Global application settings & env variables
│   │   ├── schemas.py                # Pydantic validation schemas & telemetry models
│   │   ├── security.py               # Dynamic credential & endpoint resolver
│   │   └── adapters/                 # LLM Provider Adapters (Gemini, Groq, Mock)
│   ├── tests/                        # Backend Unit & Component Test Suite
│   │   ├── conftest.py               # Pytest fixtures & isolated test harness
│   │   ├── test_6tiers.py            # 6-tier model mapping & tier resolution tests
│   │   ├── test_linucb.py            # LinUCB mathematical & update tests
│   │   ├── test_eligibility.py       # MCDA filter criteria tests
│   │   ├── test_features.py          # Feature extraction vector tests
│   │   ├── test_reward.py            # AST & arithmetic quality scoring tests
│   │   ├── test_circuit.py           # Circuit breaker state transition tests
│   │   └── test_api.py               # FastAPI integration & stream endpoint tests
│   └── run.py                        # Backend entrypoint runner
│
├── frontend/                         # Modern Glassmorphic SPA Frontend
│   ├── index.html                    # Single-page application UI dashboard
│   ├── css/                          # Stylesheets (Obsidian glassmorphic design)
│   ├── js/                           # SSE chat streaming, telemetry badges & state store
│   └── vendor/                       # Bundled offline assets (KaTeX, Marked, DOMPurify)
│
├── tests/                            # End-to-End Integration & API Contract Tests
│   ├── test_api_contract.py          # REST & SSE schema contract validation
│   ├── test_dynamic_tiers_frontend.py# Frontend dynamic tier synchronization tests
│   ├── test_failover.py              # Multi-tier fallback and timeout failover tests
│   └── test_cache_thread_safety.py   # Concurrency and cache thread safety tests
│
├── benchmarks/                       # Empirical Evaluation & Routing Baselines
│   ├── run_3way_benchmark.py         # 3-way baseline benchmark runner (Fixed T6 vs Fixed T1 vs SmartLLM)
│   ├── run_comparison_benchmark.py   # Latency & Pareto efficiency runner
│   └── results.json                  # Output metrics & decision logs
│
├── experiments/                      # Research Experiments & Datasets
│   ├── dataset.py                    # Multi-domain synthetic benchmark dataset generator
│   ├── run_experiments.py            # Academic experiment simulation runner
│   └── results/                      # Generated figures, tables, and metric summaries
│
├── scripts/                          # Operational & Diagnostic Tooling
│   ├── load_test.py                  # High-concurrency throughput and load tester
│   ├── profile_pipeline.py           # Microsecond-level 8-stage pipeline profiler
│   └── audit_query_routing.py        # Intent categorization & routing audit tool
│
├── data/                             # Persistent Storage
│   └── metrics.db                    # Database for requests, bandit arms & telemetry
│
└── docs/                             # Project Documentation & Academic Assets
    ├── paper/                        # Conference research paper, LaTeX sources & figures
    ├── archive/                      # Historical audit logs & migration records
    ├── ARCHITECTURE.md               # Detailed system design & formulas
    ├── API_DOCUMENTATION.md          # REST & SSE endpoint reference
    └── TESTING.md                    # Test infrastructure & QA guide
```

---

## Folder Purpose & Developer Guide: What is Needed

To make collaboration straightforward, every directory in this repository has an explicit, single responsibility:

| Directory | Status | Purpose & Contents |
|---|---|---|
| **Root (`/`)** | **Core Entry** | Standard configuration (`pyproject.toml`, `uv.lock`), service runner (`manage_services.py`, `services.ps1`), runner (`run.py`), and documentation. |
| **`backend/`** | **Core Service** | Production FastAPI application, Disjoint LinUCB bandit, MCDA eligibility filter, circuit breakers, and backend tests. |
| **`frontend/`** | **Core UI** | Standalone Single-Page Application (SPA) dashboard served automatically by FastAPI at `http://127.0.0.1:8000/`. |
| **`benchmarks/`** | **Core Tooling** | Rigorous evaluation benchmarks comparing SmartLLM against static Tier 1 and static Tier 6 baselines. |
| **`experiments/`** | **Research** | Empirical experiments, dataset generation, and paper result reproductions. |
| **`scripts/`** | **Operations** | Diagnostic profilers, high-concurrency load testing, and routing intent auditing. |
| **`tests/`** | **Core QA** | End-to-end integration, API contract, and multi-tier concurrency tests. |
| **`data/`** | **Runtime Data** | SQLite telemetry database (`metrics.db`) and persistent model weights. |
| **`docs/`** | **Documentation** | Architectural guides, API documentation, research paper (`docs/paper/`), and historical audit records (`docs/archive/`). |

*Note: All redundant legacy folders (`_backup_pre_reorg/`, `scratch/`, `bin/`), LaTeX temporary build debris, and 0-byte databases have been permanently purged.*

---

## Installation & Getting Started

### 1. Ultra-Fast Setup with UV (Recommended)

This repository is optimized for **[uv](https://docs.astral.sh/uv/)**. If you have `uv` installed:

```powershell
# 1. Install & sync all dependencies (instantly builds .venv from uv.lock)
uv sync

# 2. Check service status
./services.ps1 status

# 3. Start the backend service in the background
./services.ps1 start backend

# 4. View live status
./services.ps1 status
```

### 2. Traditional Pip Setup (Alternative)

If you do not have `uv`, standard Python virtual environments are fully supported:

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy the example environment file and configure your API keys:
```bash
copy .env.example .env     # Windows
cp .env.example .env      # Linux / macOS
```

Add your API keys to `.env`:
```env
# Google Gemini (Tiers 1, 3, 6)
GEMINI_API_KEY=your_gemini_api_key_here

# Groq (Tiers 2, 4, 5)
GROQ_API_KEY=your_groq_api_key_here

# Optional: OpenAI / OpenRouter
OPENAI_API_KEY=
OPENROUTER_API_KEY=

# Operational Settings
ROUTING_STRATEGY=balanced
EXPLORATION_ALPHA=0.5
MAX_COST_PER_REQUEST=0.05
DAILY_BUDGET_USD=10.0
```

*Note: If no API keys are provided, the system automatically runs in local **DEMO Mode** using simulated adapters.*

### 5. Launch the Server

Run from the root directory:
```bash
python run.py
```
Or run directly from the backend package:
```bash
python backend/run.py
```
Or via uvicorn:
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Navigate to `http://127.0.0.1:8000` in your web browser.

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Health status, active providers, tier mappings, and architecture string. |
| `/api/chat` | `POST` | Non-streaming chat request with dynamic routing and telemetry. |
| `/api/chat/stream` | `POST` | Server-Sent Events (SSE) stream returning delta tokens and execution telemetry. |
| `/api/analyze` | `POST` | Inspects query features, MCDA eligibility, and LinUCB arm scores without generation. |
| `/api/feedback` | `POST` | Submits explicit user feedback (`+1` or `-1`) for bandit online reward updates. |
| `/api/stats` | `GET` | High-level system statistics: total requests, spend, token counts, tier distributions. |
| `/api/metrics` | `GET` | Detailed telemetry breakdown: latencies, savings, circuit breaker states, LinUCB stats. |
| `/api/models` | `GET` | Catalog of all 6 registered model tiers, pricing, and health status. |
| `/api/providers/health` | `GET` | Live connectivity ping to upstream providers. |
| `/api/requests/{id}` | `GET` | Detailed telemetry inspection for an individual request ID. |

---

## Testing & Quality Assurance

The codebase includes an extensive suite of **308 tests (305 passed, 3 skipped)** verifying all system capabilities:

```bash
# Run the entire test suite
pytest -v

# Run second-stage technical regression tests
pytest backend/tests/test_stage2_corrections.py -v

# Run LinUCB mathematical and persistence tests
pytest backend/tests/test_linucb.py backend/tests/test_linucb_e2e.py -v

# Run circuit breaker & multi-tier resilience tests
pytest backend/tests/test_circuit.py backend/tests/test_6tiers.py -v
```

---

## Performance Benchmarks

An empirical benchmark comparing **Fixed Tier 6 Routing** (always calling the most capable model) against the **LinUCB Contextual Router** demonstrates substantial latency and cost improvements across diverse query distributions:

| Evaluation Metric | Fixed Tier 6 (Gemini 3.8 Flash) | LinUCB Contextual Router | Empirical Improvement |
|---|---|---|---|
| **Average Latency** | 26,549.9 ms | **898.1 ms** | **96.6% reduction** |
| **Median Latency (P50)**| 20,447.8 ms | **211.5 ms** | **99.0% reduction** |
| **Tail Latency (P95)** | 67,776.6 ms | **1,887.1 ms** | **97.2% reduction** |
| **Context Cache Hit Latency** | N/A | **0.01 ms** | **Sub-millisecond** |
| **Execution Success Rate** | 100.0% | **100.0%** | **Zero degradation** |
| **Effective Cost Profile** | Baseline (100%) | **~18.4% of Baseline** | **81.6% savings** |

---

## License & Disclaimers

This project is licensed under the MIT License.

*Disclaimer: Quality evaluation heuristics (including AST parsing and deterministic arithmetic checks) verify structural validity and formatting. They do not claim to evaluate semantic truthfulness or full factual verification for open-ended queries.*
