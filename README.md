# Context-Aware Smart LLM Switching

Routes each chat prompt to the right LLM tier automatically — cheap fast models for routine queries, specialist models for code and reasoning, large-context models when documents push past a model's safe recall window.

**Live demo:** [https://smart-llm-switcher.onrender.com](https://smart-llm-switcher.onrender.com)

---

## What it does

- **Context-aware routing** — analyzes prompt complexity, task type, and attached document size before picking a model
- **6 LLM tiers** — from \$0.075/1M tok lightweight to \$5/1M tok high-capability; Disjoint LinUCB bandit updates tier weights online from real response rewards
- **Document upload** — `.pdf`, `.txt`, `.md` up to 50 MB; verbatim injection for small docs, TF-IDF chunk retrieval for large ones
- **Live rate-limit tracking** — reads `x-ratelimit-remaining-tokens` headers and excludes models that are near their TPM cap in real time
- **Demo mode** — runs with simulated adapters if no API keys are set; full UI and routing logic still works

---

## Quick start

Requires Python 3.10+ (lockfile targets 3.13).

**With uv (recommended):**

```bash
uv sync
cp .env.example .env        # Windows: copy .env.example .env
uv run python run.py
```

**With pip:**

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Open `http://127.0.0.1:8000`. The backend serves both the API and the frontend from one port.

**Without API keys:** starts in demo mode — simulated adapters, full routing logic, all UI features work. Add real keys to `.env` or through the Settings modal in the UI to call live models.

**Windows service helpers:**

```bash
./services.ps1 status
./services.ps1 start backend
python manage_services.py --help
```

---

## Environment variables

Copy `.env.example` to `.env` and fill in what you have. All keys are optional — the router picks providers based on what keys are present.

| Variable | Provider | Used for |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini | Fallback for all Gemini tiers |
| `GROQ_API_KEY` | Groq | Fallback for all Groq tiers |
| `OPENROUTER_API_KEY` | OpenRouter | Alternate tier routing |
| `OPENAI_API_KEY` | OpenAI | Optional extra tier |
| `GEMINI_ANALYZER_API_KEY` | Gemini | Dedicated analyzer LLM key |
| `GEMINI_TIER1_API_KEY` … `GEMINI_TIER6_API_KEY` | Gemini | Per-tier isolated rate-limit buckets |
| `GROQ_TIER2_API_KEY` … `GROQ_TIER5_API_KEY` | Groq | Per-tier isolated rate-limit buckets |

If only `GEMINI_API_KEY` and `GROQ_API_KEY` are set they cover all tiers as shared fallbacks — per-tier keys are only needed to avoid cross-tier rate-limit collisions.

---

## How routing works

```
User prompt + optional document_ids
  |
  ├─> Cache lookup
  |     SHA-1 over (query, history, strategy, tier config, doc IDs)
  |     Cosine vector cache for history-free, document-free queries
  |
  ├─> Document resolution
  |     Short docs → verbatim <document> blocks
  |     Large docs → TF-IDF top-k chunk retrieval
  |
  ├─> Eligibility filter  (backend/app/eligibility.py)
  |     Skips tiers with open circuit breakers
  |     Checks context window vs prompt token count
  |     Checks live x-ratelimit-remaining-tokens against benchmark-safe cap
  |     Checks per-request and daily/monthly budget caps
  |
  ├─> Disjoint LinUCB bandit  (backend/app/linucb.py)
  |     16-D TF-IDF + TruncatedSVD prompt feature vector
  |     Selects primary tier + ordered fallback chain
  |     Conversation pin keeps follow-ups on the same tier unless task type changes
  |
  └─> Execution + reward update
        Automatic failover on HTTP 429 / 413 / connection errors
        Online ridge regression weight update saved to SQLite
```

Short greetings, exact arithmetic, and single-definition lookups with no attached files are answered locally without an upstream API call.

---

## Model tiers

Seeded on first boot, editable via API or the UI Settings panel.

| Tier | Default model | Provider | Role | Advertised window | Safe recall window | Input / Output ($ / 1M tok) |
|---|---|---|---|---|---|---|
| `tier_1` | `gemini-3.5-flash-lite` | Gemini | Lightweight, routine | 1,048,576 | ~891,289 | \$0.075 / \$0.30 |
| `tier_2` | `openai/gpt-oss-20b` | Groq | Fast general chat | 131,072 | 16,384 | \$0.075 / \$0.30 |
| `tier_3` | `gemini-3.6-flash` | Gemini | Balanced, long context | 1,048,576 | ~943,718 | \$0.300 / \$1.50 |
| `tier_4` | `qwen/qwen3.8-27b` | Groq | Code and debugging | 131,072 | 16,384 | \$0.800 / \$4.00 |
| `tier_5` | `openai/gpt-oss-120b` | Groq | STEM, multi-step reasoning | 131,072 | 32,768 | \$0.150 / \$0.60 |
| `tier_6` | `gemini-3.8-flash` | Gemini | High-complexity tasks | 1,048,576 | ~996,147 | \$0.750 / \$3.75 |

**Why safe recall windows differ from advertised context windows:**
Groq tiers often advertise 128K–131K context but lose recall quality past 16K–32K tokens, and free-tier rate limits impose an effective ~8,000 TPM cap. The eligibility filter uses per-model benchmark-safe caps and live `x-ratelimit-limit-tokens` headers to route around these constraints automatically.

**OpenRouter-only mode:** if only `OPENROUTER_API_KEY` is set, all 6 tiers map to 6 distinct OpenRouter models (`meta-llama/llama-3.2-3b-instruct`, `google/gemma-2-9b-it`, `google/gemma-2-27b-it`, `qwen/qwen-2.5-coder-32b-instruct`, `deepseek/deepseek-r1`, `meta-llama/llama-3.1-70b-instruct`).

**Uniqueness constraint:** no two enabled tiers may point to the same underlying model endpoint. `POST /api/tiers` with an already-active model returns `409 Conflict`. Use `allow_swap: true` to swap it out of its current tier first.

---

## Document uploads

Attach `.pdf`, `.txt`, or `.md` files via the paperclip button or by dragging into the composer.

| Limit | Default value |
|---|---|
| Max file size | 50 MB |
| Max files per upload | 10 |
| Max PDF pages | 1,000 |
| Max extracted characters per file | 8,000,000 |
| Document TTL | 7 days |
| RAG fallback threshold | 64,000 tokens |

PDFs are validated against the `%PDF-` magic bytes signature. Plain-text files are rejected if they contain NUL bytes. Extracted text and overlapping chunks are stored in SQLite (`data/metrics.db`). Documents below the RAG threshold and within the target model's safe context window are injected verbatim; larger documents switch automatically to TF-IDF cosine chunk retrieval.

---

## Repository layout

```
.
├── backend/
│   ├── app/
│   │   ├── adapters/              # Provider HTTP clients: Gemini, OpenAI-compat, Mock
│   │   ├── data/                  # Seed catalog JSON for default tier models
│   │   ├── analyzer.py            # Prompt task-type classification logic
│   │   ├── analyzer_llm.py        # LLM-backed prompt analyzer
│   │   ├── bayesian.py            # Bayesian reward weighting helpers
│   │   ├── benchmarks_sync.py     # External benchmark feed sync (ArtificialAnalysis)
│   │   ├── capability_profiler.py # Per-model capability scoring
│   │   ├── circuit.py             # Circuit breaker (open/half-open/closed state)
│   │   ├── config.py              # Typed Settings dataclass loaded from .env
│   │   ├── constraint_ledger.py   # Token and budget constraint accounting
│   │   ├── context.py             # Token estimation and conversation history trimming
│   │   ├── documents.py           # Upload validation, pypdfium2 extraction, TF-IDF RAG
│   │   ├── eligibility.py         # Hard constraint filter and live TPM headroom tracking
│   │   ├── features.py            # 16-D TF-IDF + TruncatedSVD prompt vectorizer
│   │   ├── linucb.py              # Disjoint LinUCB bandit and SQLite arm state
│   │   ├── main.py                # FastAPI app, routes, static SPA serving
│   │   ├── model_matcher.py       # Fuzzy model name resolution and catalog matching
│   │   ├── openrouter_catalog.py  # OpenRouter model catalog sync and caching
│   │   ├── pipeline.py            # Request caching, routing, failover, reward recording
│   │   ├── registry.py            # Model catalog, pricing table, benchmark retention profiles
│   │   ├── reward.py              # Multi-objective reward: latency, cost, quality, AST/math checks
│   │   ├── router.py              # Strategy router (balanced / cost / quality / speed)
│   │   ├── schemas.py             # Pydantic request/response schemas
│   │   ├── security.py            # Input sanitization and rate-limit header parsing
│   │   ├── tiers_store.py         # Dynamic tier CRUD, uniqueness enforcement, tier swapping
│   │   └── tracker.py             # SQLite schema init and async telemetry writer
│   ├── tests/                     # Unit tests: routing, upload, eligibility, tiers, bandwidth
│   └── run.py                     # Uvicorn entry point for backend/
├── frontend/
│   ├── css/                       # Design tokens, theme, view-scoped stylesheets
│   ├── js/                        # Modular ES frontend: composer, stream, chat, registry, store
│   ├── vendor/                    # Bundled KaTeX, Marked, DOMPurify, local fonts
│   └── index.html                 # SPA entry point with CSP meta and SVG sprite defs
├── tests/                         # API contract, concurrency, failover, frontend static tests
├── benchmarks/                    # Baseline and 3-way routing benchmark runners
├── experiments/                   # Experiment scripts and result CSVs
├── scripts/                       # Pipeline profiler, load tester, routing audit
├── docs/                          # Architecture notes, API reference, Cloudflare deploy guide
├── cloudflare/                    # Cloudflare Workers edge gateway (optional CDN layer)
├── data/                          # Runtime SQLite database (metrics.db, gitignored)
├── Dockerfile                     # Docker build for Render / self-hosted deploy
├── render.yaml                    # Render Blueprint (Free tier, auto-deploy from main)
├── wrangler.jsonc                 # Cloudflare Workers config (optional edge layer)
├── manage_services.py             # Cross-platform service manager CLI
├── services.ps1                   # PowerShell wrapper for manage_services.py
├── run.py                         # Root launcher delegating to backend/run.py
├── pyproject.toml                 # Project metadata and uv dependencies
├── requirements.txt               # pip-compatible dependency list
├── uv.lock                        # Locked dependency versions for uv
├── pytest.ini                     # Pytest config and test paths
├── CHANGELOG.md                   # Version history
├── REPRODUCE.md                   # Steps to reproduce paper experiments
└── UV_GUIDE.md                    # uv setup notes for new contributors
```

---

## API reference

| Area | Endpoints |
|---|---|
| Chat | `POST /api/chat` · `POST /api/chat/stream` · `POST /api/route/preview` · `POST /api/analyze` |
| Documents | `POST /api/documents` · `GET /api/documents` · `GET /api/documents/{id}` · `DELETE /api/documents/{id}` |
| Tiers | `GET /api/tiers` · `POST /api/tiers` · `PUT /api/tiers/{tier_id}` · `DELETE /api/tiers/{tier_id}` · `POST /api/tiers/reorder` · `POST /api/tiers/auto-optimize` |
| Models & feeds | `GET /api/models` · `GET /api/openrouter/models` · `POST /api/openrouter/sync` · `POST /api/benchmarks/sync` |
| Health & telemetry | `GET /health` · `GET /api/providers/health` · `POST /api/providers/test/{provider}` · `GET /api/stats` · `GET /api/metrics` · `GET /api/history` · `POST /api/feedback` |

Interactive docs: `http://127.0.0.1:8000/docs` · Full reference: [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md)

---

## Running tests

```bash
python -m pytest \
  backend/tests/test_documents_upload.py \
  backend/tests/test_context_criteria_switching.py \
  backend/tests/test_tier_uniqueness.py \
  backend/tests/test_api.py \
  backend/tests/test_bandwidth_routing.py \
  backend/tests/test_dynamic_tiers_registry.py \
  backend/tests/test_eligibility.py \
  backend/tests/test_capability_profiler.py \
  tests/test_api_contract.py \
  tests/test_frontend_static.py \
  -q
```

`tests/test_frontend_static.py` checks CSS token parity between dark and light themes, brace balance, absence of inline `style=` in JS template strings, SVG sprite symbol bounds, and price parity between `backend/app/registry.py` and `frontend/js/registry.js`.

---

## Deployment

### Render (live)

The app is deployed on Render Free tier at **[https://smart-llm-switcher.onrender.com](https://smart-llm-switcher.onrender.com)**.

To deploy your own fork, click the Blueprint link and add your API keys when prompted:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://dashboard.render.com/blueprint/new?repo=https://github.com/ramakrishna293029-cpu/context-aware-smart-llm-switching)

Configuration is in [render.yaml](render.yaml):
- Runtime: Docker (`Dockerfile`), Free plan, 512 MB RAM
- Branch: `main`, auto-deploys on every push
- `/health` is the readiness probe
- API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`) are prompted at deploy time and stored encrypted on Render — not committed to the repo

> Free tier containers spin down after ~15 min of inactivity. The first request after idle takes 30–60 s cold-start; subsequent requests are normal speed.

### Self-hosted (Docker)

```bash
docker build -t smart-llm-switcher .
docker run -p 8000:8000 --env-file .env smart-llm-switcher
```

### Cloudflare Workers (optional CDN layer)

Cloudflare Workers Free enforces a 10 ms CPU cap per invocation, which is too tight for the Python backend. The included Cloudflare config proxies the static frontend assets through Cloudflare's CDN edge and forwards API calls to your Render origin. See [docs/CLOUDFLARE_DEPLOY.md](docs/CLOUDFLARE_DEPLOY.md) and [wrangler.jsonc](wrangler.jsonc).

```bash
npx wrangler secret put BACKEND_ORIGIN   # paste your https://*.onrender.com URL
npx wrangler deploy
```

---

## License

MIT
