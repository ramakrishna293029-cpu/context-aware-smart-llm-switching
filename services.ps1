<#
.SYNOPSIS
    Smart LLM Switcher - PowerShell Service & Module Orchestrator.

.DESCRIPTION
    Fast PowerShell convenience wrapper around manage_services.py.
    Provides one-click management for background services, health monitoring,
    pytest runs, benchmark execution, and load tests via uv.

.EXAMPLE
    ./services.ps1 status
    ./services.ps1 start backend
    ./services.ps1 stop backend
    ./services.ps1 start frontend
    ./services.ps1 stop frontend
    ./services.ps1 run-tests
    ./services.ps1 run-benchmark
    ./services.ps1 run-loadtest
#>

[CmdletBinding()]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$CommandArgs
)

# ---------------------------------------------------------------------------
# Configure uv binary PATH
# ---------------------------------------------------------------------------
$uvBinDir = Join-Path $HOME ".local\bin"
if (Test-Path (Join-Path $uvBinDir "uv.exe")) {
    if ($env:PATH -notlike "*$uvBinDir*") {
        $env:PATH = "$uvBinDir;$env:PATH"
    }
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# ---------------------------------------------------------------------------
# Help Menu Display
# ---------------------------------------------------------------------------
function Show-Help {
    Write-Host @"
================================================================================
          SMART LLM SWITCHER - POWERSHELL SERVICE WRAPPER
================================================================================

SERVICE LIFECYCLE:
  ./services.ps1 status                  View visual status & health table
  ./services.ps1 start backend [-f]      Start FastAPI backend (port 8000)
  ./services.ps1 stop backend            Stop backend service
  ./services.ps1 restart backend         Restart backend service
  ./services.ps1 start frontend [-f]     Start standalone frontend UI (port 3000)
  ./services.ps1 stop frontend           Stop frontend service
  ./services.ps1 restart frontend        Restart frontend service
  ./services.ps1 start all               Start both backend and frontend
  ./services.ps1 stop all                Stop all running services
  ./services.ps1 restart all             Restart all services
  ./services.ps1 logs <backend|frontend> View recent service logs

MODULAR UV EXECUTION:
  ./services.ps1 run-tests [args]        Run pytest suite with uv
  ./services.ps1 run-benchmark [args]    Run 3-way & comparative routing benchmarks
  ./services.ps1 run-experiment [args]   Run scientific multi-baseline experiments
  ./services.ps1 run-loadtest [args]     Run concurrent gateway load test
  ./services.ps1 run-profile             Run microsecond pipeline stage profiler
  ./services.ps1 run-audit               Run categorical query routing audit

OPTIONS:
  -f, --foreground                       Run in foreground instead of detached
  -p, --port <port>                      Specify custom port to bind
  -r, --reload                           Enable uvicorn hot-reload (backend)
  -n, --lines <n>                        Number of lines for log tail (default 30)
================================================================================
"@
}

# ---------------------------------------------------------------------------
# Dispatch Logic
# ---------------------------------------------------------------------------
if (-not $CommandArgs -or $CommandArgs.Length -eq 0) {
    # Default: Show status followed by quick help hint
    & uv run python "$ScriptDir\manage_services.py" status
    Write-Host "Hint: Run './services.ps1 help' for a list of all commands and options.`n" -ForegroundColor DarkGray
    exit $LASTEXITCODE
}

$first = $CommandArgs[0].ToLower()

if ($first -in @("help", "-h", "--help", "/?")) {
    Show-Help
    exit 0
}

# Delegate directly to manage_services.py via uv run
& uv run python "$ScriptDir\manage_services.py" @CommandArgs
exit $LASTEXITCODE
