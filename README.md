# Context-Aware Smart LLM Switching

A FastAPI backend and single-page web UI that routes each prompt to an appropriate LLM tier instead of sending everything to one expensive frontier model or hardcoding static rules.

Short prompts and routine questions stay on cheap, fast models. Coding questions, multi-step reasoning tasks, and long uploaded documents (`.pdf`, `.txt`, `.md`) move automatically to models that have the right specialization, context retention window, and rate-limit headroom.

## Quick start

You need Python 3.10+ (the lockfile targets Python 3.13).

### Using uv (recommended)

```bash
uv sync
cp .env.example .env   # Windows PowerShell: copy .env.example .env
uv run python run.py
```

### Using pip

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Open `http://127.0.0.1:8000` in your browser. FastAPI serves both the JSON/SSE API and the static frontend from that single port.

If you do not add any API keys to `.env`, the router starts in demo mode with simulated adapters so you can inspect the UI, upload documents, preview routing choices, and run tests locally. To call live models, set keys in `.env` or enter them in the UI Settings modal (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, or `CUSTOM_BASE_URL`).

On Windows, you can also manage background processes with `./services.ps1 status`, `./services.ps1 start backend`, or `python manage_services.py --help`.

## How routing works

Every request to `/api/chat` or `/api/chat/stream` passes through the same pipeline:

```text
User prompt + optional document_ids
  |
  +-> Cache lookup (exact SHA-1 over query, history, strategy, tier config, doc IDs;
  |                 cosine vector cache when no history or documents are attached)
  |
  +-> Document resolution (.pdf / .txt / .md from SQLite)
  |     - Short/medium docs within safe window -> full text in <document> blocks
  |     - Docs above threshold or safe cap     -> TF-IDF top matching chunks + intro chunk
  |
  +-> Hard eligibility filter (backend/app/eligibility.py)
  |     - Open circuit breakers
  |     - Context window, live x-ratelimit-remaining/limit-tokens TPM, and
  |       benchmark-safe retention window checks
  |     - Per-request budget cap and daily/monthly spend caps
  |
  +-> Disjoint LinUCB contextual bandit (backend/app/linucb.py)
  |     - 16-D TF-IDF + TruncatedSVD prompt vector x_t
  |     - Selects primary tier and ordered fallback chain
  |     - Conversation pins keep follow-ups stable unless task changes or payload grows
  |
  +-> Multi-tier execution + reward update
        - Automatic failover across fallback_chain on errors or HTTP 429/413
        - Online ridge regression update saved to SQLite (data/metrics.db)
```

For trivial greetings, exact arithmetic, and a small set of direct definitions with no attached files, local heuristics answer immediately without waiting on an upstream completion call.

## Default model tiers

The database seeds 6 tiers on first boot (`tier_1` through `tier_6`). You can add custom tiers up to `MAX_TIERS` (default `24`), swap models between tiers, or run `/api/tiers/auto-optimize` using synced OpenRouter and external benchmark feeds.

No two enabled tiers may point to the same underlying model. Attempting to assign an already active model returns HTTP `409 Conflict` unless you request an explicit swap (`allow_swap: true`).

| Tier | Default model | Provider | Role | Advertised window | Safe retention window | Input / output ($ per 1M tokens) |
|---|---|---|---|---|---|---|
| `tier_1` | `gemini-3.5-flash-lite` | `gemini` | Lightweight routine and summaries | 1,048,576 | ~891,289 | $0.075 / $0.30 |
| `tier_2` | `openai/gpt-oss-20b` | `groq` | Fast general chat | 131,072 | 16,384 | $0.075 / $0.30 |
| `tier_3` | `gemini-3.6-flash` | `gemini` | Balanced synthesis and long context | 1,048,576 | ~943,718 | $0.300 / $1.50 |
| `tier_4` | `qwen/qwen3.8-27b` | `groq` | Code generation and debugging | 131,072 | 16,384 | $0.800 / $4.00 |
| `tier_5` | `openai/gpt-oss-120b` | `groq` | STEM and multi-step reasoning | 131,072 | 32,768 | $0.150 / $0.60 |
| `tier_6` | `gemini-3.8-flash` | `gemini` | High-complexity and architecture | 1,048,576 | ~996,147 | $0.750 / $3.75 |

If only `OPENROUTER_API_KEY` is configured, fallback defaults map `tier_1` through `tier_6` across 6 distinct OpenRouter models (`meta-llama/llama-3.2-3b-instruct`, `google/gemma-2-9b-it`, `google/gemma-2-27b-it`, `qwen/qwen-2.5-coder-32b-instruct`, `deepseek/deepseek-r1`, and `meta-llama/llama-3.1-70b-instruct`).

### Why advertised context windows differ from safe windows

Models on fast inference providers often advertise 128K or 131K context windows while losing recall past 16K to 32K tokens (or hitting free-tier 8,000 TPM limits). Keeping a single 131K cutoff causes either truncated accuracy or HTTP 413/429 errors on long prompts.

To handle both cases without starving short queries:

- When a prompt is short (under ~8,000 tokens), small fast models (`tier_1`, `tier_2`, `tier_4`, `tier_5`) stay in the candidate pool and win on latency and price.
- When a prompt or attached document grows past a model's `benchmark_safe_context_window` or live `x-ratelimit-limit-tokens` cap, `EligibilityFilter` excludes that model and routes automatically to 200K to 1M+ models (`tier_3`, `tier_6`, or large-context OpenRouter tiers).

## Document uploads (.pdf, .txt, .md)

You can click the attach button or drag files into the chat composer to upload `.pdf`, `.txt`, and `.md` files.

Default limits enforced in [backend/app/config.py](backend/app/config.py) and [backend/app/documents.py](backend/app/documents.py):

- Up to 50 MB per file, read in bounded 1 MiB slices (`413` if exceeded)
- Up to 10 files per upload request and 1,000 PDF pages per document
- Up to 8,000,000 extracted characters per file
- Strict extension checks plus `%PDF-` signature validation for PDFs and NUL-byte rejection for plain text
- Local PDF text extraction via `pypdfium2`, persisted with overlapping chunks in SQLite (`uploaded_documents`, 7-day TTL)
- Hybrid prompt injection: documents up to `RAG_FALLBACK_THRESHOLD_TOKENS` (default `64,000`) inside a model's safe window go in verbatim inside escaped `<document>` tags; larger files or restricted deployments automatically switch to TF-IDF cosine chunk retrieval so queries still succeed instead of failing with HTTP 503

## Repository layout

```text
.
├── backend/
│   ├── app/
│   │   ├── adapters/        # Provider clients (Gemini, OpenAI/Groq/OpenRouter, Mock)
│   │   ├── data/            # Seed catalog JSON
│   │   ├── config.py        # Typed Settings dataclass loaded from .env
│   │   ├── context.py       # Token estimation, history trimming, constraint ledger
│   │   ├── documents.py     # Upload validation, pypdfium2 extraction, TF-IDF chunk RAG
│   │   ├── eligibility.py   # Hard constraint filter and live TPM headroom tracker
│   │   ├── features.py      # 16-D TF-IDF + TruncatedSVD prompt vectorizer
│   │   ├── linucb.py        # Disjoint LinUCB bandit and SQLite arm state
│   │   ├── main.py          # FastAPI routes and static SPA serving
│   │   ├── pipeline.py      # Caching, routing, failover, and reward recording
│   │   ├── registry.py      # Model catalog, pricing table, benchmark retention profiles
│   │   ├── reward.py        # Multi-objective reward, Python AST check, arithmetic check
│   │   ├── tiers_store.py   # Dynamic tier CRUD, uniqueness enforcement, tier swapping
│   │   └── tracker.py       # SQLite schema and async telemetry writer
│   ├── tests/               # Unit, routing, upload, eligibility, and API tests
│   └── run.py               # Uvicorn launcher (app.main:app on port 8000)
├── frontend/
│   ├── css/                 # Design tokens and view-scoped stylesheets
│   ├── js/                  # Modular ES frontend (composer, stream, chat, registry, store)
│   ├── vendor/              # Bundled KaTeX, Marked, DOMPurify, and local fonts
│   └── index.html           # SPA entry HTML with CSP meta and SVG sprite defs
├── tests/                   # Contract, concurrency, failover, and frontend static tests
├── benchmarks/              # Baseline and 3-way routing benchmark runners
├── experiments/             # Paper experiment scripts and result CSVs
├── scripts/                 # Pipeline profiler, load tester, and routing audit scripts
├── docs/                    # Architecture notes, API reference, and conference paper files
├── data/                    # Runtime SQLite database directory (metrics.db)
├── manage_services.py       # Cross-platform service manager CLI
├── services.ps1             # PowerShell wrapper for manage_services.py
├── run.py                   # Root launcher delegating to backend/run.py
├── pyproject.toml           # Project metadata and dependencies
└── uv.lock                  # Locked dependency versions for uv
```

## API overview

| Area | Endpoints | Notes |
|---|---|---|
| Chat & preview | `POST /api/chat`, `POST /api/chat/stream`, `POST /api/route/preview`, `POST /api/analyze` | Accepts optional `document_ids`, `strategy`, `deadline_ms`, `max_budget_usd` |
| Documents | `POST /api/documents`, `GET /api/documents`, `GET /api/documents/{doc_id}`, `DELETE /api/documents/{doc_id}` | Multipart `files` upload for `.pdf`, `.txt`, `.md` |
| Tiers & catalog | `GET /api/tiers`, `POST /api/tiers`, `PUT /api/tiers/{tier_id}`, `DELETE /api/tiers/{tier_id}`, `POST /api/tiers/reorder`, `POST /api/tiers/auto-optimize` | Enforces unique models per active tier (`allow_swap: true` swaps) |
| Models & feeds | `GET /api/models`, `GET /api/openrouter/models`, `POST /api/openrouter/sync`, `POST /api/benchmarks/sync`, `GET /api/benchmarks/sources` | Returns advertised, effective, and safe context windows |
| Telemetry & health | `GET /health`, `GET /api/providers/health`, `POST /api/providers/test/{provider}`, `GET /api/stats`, `GET /api/metrics`, `GET /api/history`, `POST /api/feedback` | Feeds the dashboard, trace inspector, and bandit feedback loop |

For request and response schemas, start the server and open `http://127.0.0.1:8000/docs` or read [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md).

## Running tests

Run the upload, context-switching, uniqueness, routing, API contract, and frontend hygiene suites:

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

Frontend static tests (`tests/test_frontend_static.py`) verify CSS token parity between dark and light themes, brace balance, zero inline `style=` attributes in templates/JS strings, sprite symbol bounds, and price parity between `backend/app/registry.py` and `frontend/js/registry.js` / `frontend/js/topology.js`.

## Deploying on Render and Cloudflare Free Tier

Cloudflare Workers Free enforces a `10 ms` CPU cap and `128 MB` RAM per invocation, while Cloudflare Containers requires the `$5/month` Paid plan. Because the Python backend relies on `numpy`, `scikit-learn`, and native `pypdfium2` C++ libraries, the full stack deploys cleanly on Render's free Docker tier ([render.yaml](render.yaml)), optionally fronted by Cloudflare Workers + Static Assets ([wrangler.jsonc](wrangler.jsonc), [docs/CLOUDFLARE_DEPLOY.md](docs/CLOUDFLARE_DEPLOY.md)).

- 1-click Render Blueprint import: https://dashboard.render.com/blueprint/new?repo=https://github.com/ramakrishna293029-cpu/context-aware-smart-llm-switching
- Renders full UI + FastAPI API directly at `https://<your-service>.onrender.com` without paid add-ons.

## License

MIT License.
