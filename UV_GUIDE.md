# Context-Aware Smart LLM Switching: UV & Service Architecture Guide

This comprehensive guide details the modern Python dependency and service orchestration system powered by **[uv](https://docs.astral.sh/uv/)** (the ultra-fast Rust-based Python package and project manager) and the **Smart LLM Switcher Service Manager**.

---

## 1. Executive Summary & Why `uv`

The Smart LLM Switching project utilizes `uv` to manage virtual environments, dependencies, and modular execution across all components:

- **10-100x Faster Performance**: Instant package resolution and environment creation without pip/virtualenv latency.
- **Hermetic & Reproducible**: Fully deterministic `uv.lock` file pinning all 49+ transitive runtime and development dependencies.
- **Zero-Activation Execution (`uv run`)**: Commands run inside the project virtual environment automatically without manual `source .venv/bin/activate` or `.\.venv\Scripts\Activate.ps1`.
- **First-Class Project Scripts**: Standard entry points configured in `pyproject.toml` (`smartllm-backend`, `smartllm-service`).
- **Independent Module Orchestration**: Clean commands to run individual modules (backend, frontend, pytest suite, benchmarks, load testing, latency profiling) independently.

---

## 2. Prerequisites & Installation on Windows

On Windows systems, `uv` installs to `$HOME\.local\bin\uv.exe`.

### 2.1 Configuring PowerShell PATH
Ensure `$HOME\.local\bin` is in your environment `PATH`:

```powershell
$env:PATH = "$HOME\.local\bin;" + $env:PATH
```

> **Note**: Both `services.ps1` and `manage_services.py` automatically detect and configure this path, so manual export is optional when using the provided scripts.

### 2.2 Verifying Installation
```powershell
uv --version
# Expected: uv 0.13.8 or newer
```

---

## 3. Quickstart: Virtual Environment & Sync

### 3.1 Synchronize Dependencies
To create or update the virtual environment (`.venv`) based on `pyproject.toml` and `uv.lock`:

```powershell
uv sync
```

To sync including development dependencies (pytest, pytest-asyncio):
```powershell
uv sync --dev
```

### 3.2 Lockfile Maintenance
When modifying `dependencies` in `pyproject.toml`:
```powershell
uv lock
# Or to upgrade all dependencies to latest compliant versions:
uv lock --upgrade
```

---

## 4. Service Orchestration (`services.ps1` & `manage_services.py`)

The project includes a robust service manager (`manage_services.py`) and a PowerShell convenience wrapper (`services.ps1`) for managing background services with PID tracking and health inspection.

### 4.1 Visual Status & Health Monitoring
Inspect running processes, PID files in `.run/`, ports, and live health status:

```powershell
./services.ps1 status
# Or directly via uv:
uv run python manage_services.py status
# Or via entry point:
uv run smartllm-service status
```

**Example Output Table**:
```
================================================================================================================
           SMART LLM SWITCHER - COMPONENT & SERVICE STATUS
================================================================================================================
+--------------+-------------+-------------+-----------+----------+--------------------------------------------+
| SERVICE      | STATUS      | HEALTH      | PID       | PORT     | URL / RUNTIME DETAILS                      |
+--------------+-------------+-------------+-----------+----------+--------------------------------------------+
| backend      | RUNNING     | HEALTHY     | 35316     | 8000     | Healthy (mode=demo, 6 tiers active)        |
| frontend     | STOPPED     | N/A         | -         | 3000     | Available via backend at http://127.0.0.1:8000/ |
+--------------+-------------+-------------+-----------+----------+--------------------------------------------+
 -> Backend API Docs:  http://127.0.0.1:8000/docs
 -> Live Web UI:       http://127.0.0.1:8000/
```

### 4.2 Backend Service Control (FastAPI + Disjoint LinUCB)

The backend provides the FastAPI gateway with multi-tier LLM routing, LinUCB bandit algorithms, and the integrated Single-Page Application (SPA) frontend.

#### Start Backend in Detached Background (Default)
```powershell
./services.ps1 start backend
```
- Spawns background process with PID tracking in `.run/backend.pid`.
- Streams logs to `.run/backend.log`.
- Polls `http://127.0.0.1:8000/health` until healthy.

#### Start Backend in Foreground (Terminal Attached)
```powershell
./services.ps1 start backend -f
# Or with hot-reload enabled:
./services.ps1 start backend -f -r
```

#### Custom Port & Host
```powershell
./services.ps1 start backend -p 8080 --host 0.0.0.0
```

#### Stop & Restart Backend
```powershell
./services.ps1 stop backend
./services.ps1 restart backend
```

---

### 4.3 Frontend Service Control (Standalone UI Server)

While the backend already serves the frontend SPA at `http://127.0.0.1:8000/`, a standalone static server can be started on port 3000 (e.g. for isolated UI development):

#### Start Standalone Frontend
```powershell
./services.ps1 start frontend
# Or with custom port:
./services.ps1 start frontend -p 3001
```

#### Stop Standalone Frontend
```powershell
./services.ps1 stop frontend
```

---

### 4.4 Unified Multi-Service Control
Start, stop, or restart all project services with a single command:

```powershell
./services.ps1 start all
./services.ps1 stop all
./services.ps1 restart all
```

---

### 4.5 Inspecting Service Logs
Tail the most recent stdout/stderr lines from background services:

```powershell
./services.ps1 logs backend
./services.ps1 logs frontend
# Tail specific number of lines:
./services.ps1 logs backend -n 50
```

---

## 5. Independent Module Execution via `uv run`

Every module in the repository can be executed independently using `uv run`. `services.ps1` provides clean shortcuts for each.

### 5.1 Running the Automated Test Suite (`run-tests`)
Run unit, regression, dynamic tiers, and LinUCB mathematical tests:

```powershell
# Run core test suite:
./services.ps1 run-tests

# Run specific test file:
./services.ps1 run-tests backend/tests/test_6tiers.py
./services.ps1 run-tests tests/test_dynamic_tiers_frontend.py

# Run all tests with pytest flags:
./services.ps1 run-tests -v -k "linucb"

# Direct uv command:
uv run pytest backend/tests/ tests/
```

---

### 5.2 Running Routing Benchmarks (`run-benchmark`)
Evaluates Always-Frontier (Tier 6), Static Regex Router, and Context-Aware Smart Switching across cost savings, latency, and constraint adherence.

```powershell
# Run 3-Way Comparative Benchmark Matrix (default):
./services.ps1 run-benchmark

# Run 3-Policy Comparison Benchmark:
./services.ps1 run-benchmark --type comparison

# Run all benchmarks:
./services.ps1 run-benchmark --type all

# Direct uv command:
uv run python benchmarks/run_3way_benchmark.py
uv run python benchmarks/run_comparison_benchmark.py
```

---

### 5.3 Running Gateway Load Tests (`run-loadtest`)
Simulates 1, 10, and 50 concurrent users evaluating requests/sec, p50, p95, and p99 latencies.

```powershell
# In-process ASGI transport (no running server needed):
./services.ps1 run-loadtest --in-process

# Against a live running backend:
./services.ps1 run-loadtest --url http://127.0.0.1:8000

# Direct uv command:
uv run python scripts/load_test.py --in-process
```

---

### 5.4 Running Pipeline Latency Profiling (`run-profile`)
Profiles all 8 pipeline stages down to the sub-millisecond level (parsing, 16D feature extraction, semantic cache, LinUCB arm selection, upstream LLM, SQLite telemetry):

```powershell
./services.ps1 run-profile

# Direct uv command:
uv run python scripts/profile_pipeline.py
```

---

### 5.5 Running Categorical Query Routing Audits (`run-audit`)
Audits query classifications and routing decisions against a live gateway:

```powershell
./services.ps1 run-audit

# Direct uv command:
uv run python scripts/audit_query_routing.py
```

---

### 5.6 Running Research Experiments (`run-experiment`)
Executes scientific evaluation across 10 random seeds (Thompson Sampling, LinUCB, FrugalGPT cascade, provider drift recovery):

```powershell
./services.ps1 run-experiment

# Direct uv command:
uv run python experiments/run_experiments.py
```

---

## 6. Project Script Entry Points

`pyproject.toml` defines CLI entry points that can be called directly with `uv run`:

| Entry Point | Target Function | Description |
|---|---|---|
| `smartllm-backend` | `backend.run:main` | Launches the FastAPI server with banner and routing registry |
| `smartllm-service` | `manage_services:main` | Service management CLI (status, start, stop, restart, logs, etc.) |

**Examples**:
```powershell
uv run smartllm-backend --show-only
uv run smartllm-service status
uv run smartllm-service start backend
```

---

## 7. Package Management with `uv`

### 7.1 Adding Dependencies
To add a new runtime dependency:
```powershell
uv add pydantic-settings
```

To add a development or testing dependency:
```powershell
uv add --dev pytest-mock
```

### 7.2 Ephemeral / Ad-Hoc Execution (`uv run --with`)
Run any script with extra temporary packages without adding them permanently to `pyproject.toml`:
```powershell
uv run --with cowsay python -c "import cowsay; cowsay.cow('SmartLLM Switching')"
```

---

## 8. Directory Architecture for Process State (`.run/`)

The `.run/` directory stores ephemeral runtime files:

```
.run/
├── backend.pid     # Process ID of detached backend
├── backend.port    # Active listening port (e.g., 8000)
├── backend.log     # Background stdout and stderr logs
├── frontend.pid    # Process ID of detached frontend
├── frontend.port   # Active listening port (e.g., 3000)
└── frontend.log    # Background stdout and stderr logs
```

- When `stop <service>` is called, the manager terminates the process tree using Win32 API (`Toolhelp32Snapshot` and `TerminateProcess`) on Windows or POSIX signals (`SIGTERM`/`SIGKILL`) and removes the corresponding `.pid` and `.port` files.
- If a machine restarts or a process ends unexpectedly, the status inspector detects stale PID files and automatically cleans them up.

---

## 9. Troubleshooting & FAQ

### Issue: `uv: The term 'uv' is not recognized`
**Resolution**: Run `$env:PATH = "$HOME\.local\bin;" + $env:PATH` in your PowerShell terminal, or use `./services.ps1` which handles PATH setup automatically.

### Issue: `Port 8000 is already in use`
**Resolution**: Check what process is occupying port 8000 using `./services.ps1 status` or `./services.ps1 stop backend`. Alternatively, launch backend on an alternate port using `./services.ps1 start backend -p 8001`.

### Issue: Backend process exits prematurely
**Resolution**: Inspect the log file with `./services.ps1 logs backend -n 50` to review the traceback. Common causes include missing environment variables or syntax issues.
