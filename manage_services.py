"""
Context-Aware Smart LLM Switching - Unified Service & Module Manager.

Provides robust process lifecycle control, health inspection, and modular execution
for backend, frontend, benchmarks, load testing, and research experiments.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Directories & Defaults
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RUN_DIR = PROJECT_ROOT / ".run"
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

DEFAULT_BACKEND_PORT = 8000
DEFAULT_FRONTEND_PORT = 3000
DEFAULT_HOST = "127.0.0.1"


def ensure_run_dir() -> Path:
    """Ensures .run directory exists for PID and log files."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    return RUN_DIR


# ---------------------------------------------------------------------------
# Win32 / POSIX Process Utilities (Zero External Binaries)
# ---------------------------------------------------------------------------
if sys.platform == "win32":
    import ctypes.wintypes

    class PROCESSENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.wintypes.DWORD),
            ("cntUsage", ctypes.wintypes.DWORD),
            ("th32ProcessID", ctypes.wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
            ("th32ModuleID", ctypes.wintypes.DWORD),
            ("cntThreads", ctypes.wintypes.DWORD),
            ("th32ParentProcessID", ctypes.wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", ctypes.wintypes.DWORD),
            ("szExeFile", ctypes.c_char * 260),
        ]


def is_pid_alive(pid: int) -> bool:
    """Checks whether a process with given PID is currently active."""
    if not pid or pid <= 0:
        return False

    if sys.platform == "win32":
        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid
        )
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                STILL_ACTIVE = 259
                return exit_code.value == STILL_ACTIVE
            return False
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    else:
        try:
            os.kill(pid, 0)
            return True
        except (OSError, ProcessLookupError):
            return False


def get_child_pids_windows(parent_pid: int) -> List[int]:
    """Finds all child processes of a given PID using Win32 Toolhelp snapshot."""
    if sys.platform != "win32":
        return []

    children: List[int] = []
    snapshot = ctypes.windll.kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    if snapshot == -1:
        return children

    pe32 = PROCESSENTRY32()
    pe32.dwSize = ctypes.sizeof(PROCESSENTRY32)
    try:
        if ctypes.windll.kernel32.Process32First(snapshot, ctypes.byref(pe32)):
            while True:
                if pe32.th32ParentProcessID == parent_pid:
                    children.append(pe32.th32ProcessID)
                if not ctypes.windll.kernel32.Process32Next(snapshot, ctypes.byref(pe32)):
                    break
    finally:
        ctypes.windll.kernel32.CloseHandle(snapshot)
    return children


def terminate_single_pid(pid: int) -> bool:
    """Terminates a single process immediately via kernel API."""
    if not is_pid_alive(pid):
        return True

    if sys.platform == "win32":
        PROCESS_TERMINATE = 0x0001
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_TERMINATE, False, pid)
        if handle:
            try:
                ctypes.windll.kernel32.TerminateProcess(handle, 1)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        time.sleep(0.1)
        return not is_pid_alive(pid)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
            time.sleep(0.15)
            if is_pid_alive(pid):
                os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
        return not is_pid_alive(pid)


def kill_pid_tree(pid: int, timeout: float = 3.0) -> bool:
    """Gracefully terminates and forces kill of a PID and all its descendant processes."""
    if not is_pid_alive(pid):
        return True

    # Gather children
    all_pids_to_kill: List[int] = []
    if sys.platform == "win32":
        queue = [pid]
        visited: Set[int] = set()
        while queue:
            curr = queue.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            kids = get_child_pids_windows(curr)
            all_pids_to_kill.extend(kids)
            queue.extend(kids)
        # Terminate children first, then parent
        for child_pid in reversed(all_pids_to_kill):
            terminate_single_pid(child_pid)
        terminate_single_pid(pid)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass

    t_end = time.time() + timeout
    while time.time() < t_end:
        if not is_pid_alive(pid):
            return True
        time.sleep(0.15)

    terminate_single_pid(pid)
    return not is_pid_alive(pid)


def is_port_open(port: int, host: str = DEFAULT_HOST) -> bool:
    """Checks whether a TCP port is currently open and accepting connections."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.35)
            return s.connect_ex((host, port)) == 0
    except Exception:
        return False


def get_pid_from_port_socket(port: int) -> Optional[int]:
    """Fallback helper to identify process from port via netstat if available."""
    if sys.platform == "win32":
        try:
            p = subprocess.run(
                f"netstat -ano | findstr :{port}",
                shell=True,
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            for line in p.stdout.strip().splitlines():
                parts = line.split()
                if len(parts) >= 5 and "LISTENING" in parts:
                    pid_str = parts[-1]
                    if pid_str.isdigit():
                        found_pid = int(pid_str)
                        if found_pid > 0:
                            return found_pid
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# PID File Management
# ---------------------------------------------------------------------------
def get_pid_file(service: str) -> Path:
    return RUN_DIR / f"{service}.pid"


def get_port_file(service: str) -> Path:
    return RUN_DIR / f"{service}.port"


def get_log_file(service: str) -> Path:
    return RUN_DIR / f"{service}.log"


def read_pid_file(service: str) -> Optional[int]:
    pid_file = get_pid_file(service)
    if pid_file.exists():
        try:
            content = pid_file.read_text(encoding="utf-8").strip()
            if content.isdigit():
                return int(content)
        except Exception:
            pass
    return None


def read_port_file(service: str, default: int) -> int:
    port_file = get_port_file(service)
    if port_file.exists():
        try:
            content = port_file.read_text(encoding="utf-8").strip()
            if content.isdigit():
                return int(content)
        except Exception:
            pass
    return default


def write_service_files(service: str, pid: int, port: int):
    ensure_run_dir()
    get_pid_file(service).write_text(str(pid), encoding="utf-8")
    get_port_file(service).write_text(str(port), encoding="utf-8")


def remove_service_files(service: str):
    for f in [get_pid_file(service), get_port_file(service)]:
        try:
            if f.exists():
                f.unlink()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Health Inspection
# ---------------------------------------------------------------------------
def check_http_health(url: str, timeout: float = 1.5) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Pings an HTTP endpoint and returns (is_healthy, json_data, detail_msg)."""
    try:
        # Use direct proxy-free opener to prevent localhost calls from proxy routing
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(url, headers={"User-Agent": "SmartLLM-ServiceManager/1.0"})
        with opener.open(req, timeout=timeout) as resp:
            status_code = resp.getcode()
            body = resp.read().decode("utf-8", errors="replace")
            if status_code == 200:
                try:
                    data = json.loads(body)
                    return True, data, "HTTP 200 OK"
                except Exception:
                    return True, None, "HTTP 200 OK"
            return False, None, f"HTTP {status_code}"
    except urllib.error.HTTPError as e:
        return False, None, f"HTTP {e.code}"
    except urllib.error.URLError as e:
        return False, None, f"Connection Failed: {e.reason}"
    except Exception as e:
        return False, None, str(e)


def inspect_service(service: str) -> Dict[str, Any]:
    """Inspects PID, port, process state, and HTTP health for a given service."""
    default_port = DEFAULT_BACKEND_PORT if service == "backend" else DEFAULT_FRONTEND_PORT
    port = read_port_file(service, default_port)
    pid = read_pid_file(service)

    active_pid: Optional[int] = None
    state = "STOPPED"
    health_status = "N/A"
    details = ""
    url = f"http://{DEFAULT_HOST}:{port}"

    port_active = is_port_open(port)

    if pid and is_pid_alive(pid):
        active_pid = pid
        state = "RUNNING"
    elif port_active:
        # Port is open even if PID file was missing or stale
        active_pid = get_pid_from_port_socket(port)
        state = "RUNNING"
        details = "Active on port"
    elif pid:
        # Stale PID file
        remove_service_files(service)

    if state == "RUNNING":
        if service == "backend":
            health_url = f"http://{DEFAULT_HOST}:{port}/health"
            ok, data, msg = check_http_health(health_url)
            if ok:
                health_status = "HEALTHY"
                mode = data.get("mode", "ok") if data else "ok"
                count = data.get("models_count", "?") if data else "?"
                details = f"Healthy (mode={mode}, {count} tiers active)"
            else:
                health_status = "UNHEALTHY"
                details = f"Port open, /health check: {msg}"
        elif service == "frontend":
            health_url = f"http://{DEFAULT_HOST}:{port}/"
            ok, _, msg = check_http_health(health_url)
            if ok:
                health_status = "HEALTHY"
                details = "Static UI server responding"
            else:
                health_status = "UNHEALTHY"
                details = f"Port open, index check: {msg}"
    else:
        # When frontend standalone is stopped, check if backend is serving it
        if service == "frontend":
            backend_port = read_port_file("backend", DEFAULT_BACKEND_PORT)
            if is_port_open(backend_port):
                details = f"Available via backend at http://{DEFAULT_HOST}:{backend_port}/"

    return {
        "service": service,
        "pid": active_pid,
        "port": port,
        "state": state,
        "health": health_status,
        "url": url,
        "details": details,
    }


# ---------------------------------------------------------------------------
# CLI Commands: Service Control
# ---------------------------------------------------------------------------
def cmd_status(args: argparse.Namespace):
    """Outputs a clean visual status table of RUNNING / STOPPED / HEALTHY services."""
    services = ["backend", "frontend"]
    records = [inspect_service(s) for s in services]

    col_service = 12
    col_state = 11
    col_health = 11
    col_pid = 9
    col_port = 8
    col_details = 42

    divider = (
        "+"
        + "-" * (col_service + 2)
        + "+"
        + "-" * (col_state + 2)
        + "+"
        + "-" * (col_health + 2)
        + "+"
        + "-" * (col_pid + 2)
        + "+"
        + "-" * (col_port + 2)
        + "+"
        + "-" * (col_details + 2)
        + "+"
    )

    print("\n" + "=" * len(divider))
    print("           SMART LLM SWITCHER - COMPONENT & SERVICE STATUS")
    print("=" * len(divider))
    print(divider)
    print(
        f"| {'SERVICE':<{col_service}} "
        f"| {'STATUS':<{col_state}} "
        f"| {'HEALTH':<{col_health}} "
        f"| {'PID':<{col_pid}} "
        f"| {'PORT':<{col_port}} "
        f"| {'URL / RUNTIME DETAILS':<{col_details}} |"
    )
    print(divider)

    for r in records:
        pid_str = str(r["pid"]) if r["pid"] else "-"
        port_str = str(r["port"])
        details_str = r["details"] or r["url"]
        if len(details_str) > col_details:
            details_str = details_str[: col_details - 3] + "..."

        print(
            f"| {r['service']:<{col_service}} "
            f"| {r['state']:<{col_state}} "
            f"| {r['health']:<{col_health}} "
            f"| {pid_str:<{col_pid}} "
            f"| {port_str:<{col_port}} "
            f"| {details_str:<{col_details}} |"
        )
    print(divider)

    backend_rec = records[0]
    frontend_rec = records[1]
    if backend_rec["state"] == "RUNNING":
        print(f" -> Backend API Docs:  {backend_rec['url']}/docs")
        print(f" -> Live Web UI:       {backend_rec['url']}/")
    elif frontend_rec["state"] == "RUNNING":
        print(f" -> Standalone UI:     {frontend_rec['url']}/")
    else:
        print(" -> All services stopped. Use './services.ps1 start backend' to launch.")
    print("")


def start_service(
    service: str,
    cmd: List[str],
    port: int,
    foreground: bool = False,
    health_url: Optional[str] = None,
    env_override: Optional[Dict[str, str]] = None,
) -> bool:
    """Starts a service either in foreground or detached background with PID tracking."""
    info = inspect_service(service)
    if info["state"] == "RUNNING":
        print(f"[!] {service} is already RUNNING (PID {info['pid'] or 'N/A'}, Port {info['port']}).")
        return True

    if is_port_open(port):
        print(f"[ERROR] Port {port} is already in use by another process. Please free port {port} or pick another.")
        return False

    ensure_run_dir()
    log_path = get_log_file(service)

    env = os.environ.copy()
    if env_override:
        env.update(env_override)

    # Ensure backend and root are in PYTHONPATH
    python_path = str(PROJECT_ROOT) + os.pathsep + str(BACKEND_DIR)
    if "PYTHONPATH" in env:
        env["PYTHONPATH"] = python_path + os.pathsep + env["PYTHONPATH"]
    else:
        env["PYTHONPATH"] = python_path

    if foreground:
        print(f"[*] Starting {service} in FOREGROUND on port {port} (Ctrl+C to stop)...")
        try:
            subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
        except KeyboardInterrupt:
            print(f"\n[*] {service} terminated by user.")
        return True

    # Detached background process
    print(f"[*] Spawning {service} in background on port {port}...")
    log_file = open(log_path, "a", encoding="utf-8")

    creation_flags = 0
    if sys.platform == "win32":
        creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000008  # DETACHED_PROCESS

    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=log_file,
        stderr=log_file,
        stdin=subprocess.DEVNULL,
        creationflags=creation_flags,
        close_fds=True if sys.platform != "win32" else False,
    )

    write_service_files(service, proc.pid, port)
    print(f"[*] Process spawned with PID {proc.pid}. Verifying readiness...")

    # Wait up to 10 seconds for service readiness
    ready = False
    for _ in range(35):
        time.sleep(0.3)
        if not is_pid_alive(proc.pid):
            print(f"[ERROR] {service} process exited prematurely with code {proc.poll()}.")
            print(f"[-] Check log output at: {log_path}")
            remove_service_files(service)
            return False

        if health_url:
            ok, _, _ = check_http_health(health_url, timeout=0.8)
            if ok:
                ready = True
                break
        elif is_port_open(port):
            ready = True
            break

    if ready:
        print(f"[SUCCESS] {service.upper()} is active and HEALTHY!")
        print(f"  PID:  {proc.pid}")
        print(f"  Port: {port}")
        print(f"  URL:  http://{DEFAULT_HOST}:{port}")
        print(f"  Log:  {log_path}")
        return True
    else:
        print(f"[WARNING] {service} process started (PID {proc.pid}), but readiness check timed out.")
        print(f"[-] Inspect log file: {log_path}")
        return False


def stop_service(service: str) -> bool:
    """Stops a running service by its recorded PID or port and cleans up files."""
    info = inspect_service(service)
    pid = info["pid"]
    port = info["port"]

    if info["state"] == "STOPPED":
        print(f"[*] {service} is already STOPPED.")
        remove_service_files(service)
        return True

    print(f"[*] Stopping {service} (PID: {pid or 'N/A'}, Port: {port})...")
    stopped = False

    if pid and is_pid_alive(pid):
        stopped = kill_pid_tree(pid)

    if is_port_open(port):
        port_pid = get_pid_from_port_socket(port)
        if port_pid and port_pid != pid:
            print(f"[*] Freeing port {port} from process {port_pid}...")
            kill_pid_tree(port_pid)

    remove_service_files(service)

    if stopped or not is_port_open(port):
        print(f"[SUCCESS] {service.upper()} successfully stopped.")
        return True
    else:
        print(f"[ERROR] Failed to terminate {service} on port {port}.")
        return False


def cmd_start_backend(args: argparse.Namespace):
    port = getattr(args, "port", None) or DEFAULT_BACKEND_PORT
    host = getattr(args, "host", None) or DEFAULT_HOST
    foreground = getattr(args, "foreground", False)
    reload_flag = getattr(args, "reload", False)

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        host,
        "--port",
        str(port),
        "--app-dir",
        str(BACKEND_DIR),
    ]
    if reload_flag:
        cmd.append("--reload")

    env_override = {
        "PORT": str(port),
        "HOST": host,
        "PYTHONUNBUFFERED": "1",
    }
    health_url = f"http://{host}:{port}/health"
    start_service("backend", cmd, port, foreground=foreground, health_url=health_url, env_override=env_override)


def cmd_stop_backend(args: argparse.Namespace):
    stop_service("backend")


def cmd_restart_backend(args: argparse.Namespace):
    print("[*] Restarting backend service...")
    stop_service("backend")
    time.sleep(0.5)
    cmd_start_backend(args)


def cmd_start_frontend(args: argparse.Namespace):
    port = getattr(args, "port", None) or DEFAULT_FRONTEND_PORT
    foreground = getattr(args, "foreground", False)

    cmd = [
        sys.executable,
        "-m",
        "http.server",
        str(port),
        "--directory",
        str(FRONTEND_DIR),
    ]
    health_url = f"http://{DEFAULT_HOST}:{port}/"
    start_service("frontend", cmd, port, foreground=foreground, health_url=health_url)


def cmd_stop_frontend(args: argparse.Namespace):
    stop_service("frontend")


def cmd_restart_frontend(args: argparse.Namespace):
    print("[*] Restarting frontend service...")
    stop_service("frontend")
    time.sleep(0.5)
    cmd_start_frontend(args)


def cmd_start_all(args: argparse.Namespace):
    print("[*] Starting all smartllm services...")
    cmd_start_backend(args)
    cmd_start_frontend(args)
    cmd_status(args)


def cmd_stop_all(args: argparse.Namespace):
    print("[*] Stopping all smartllm services...")
    stop_service("frontend")
    stop_service("backend")
    cmd_status(args)


def cmd_restart_all(args: argparse.Namespace):
    print("[*] Restarting all services...")
    cmd_stop_all(args)
    time.sleep(0.5)
    cmd_start_all(args)


def cmd_logs(args: argparse.Namespace):
    service = args.service
    lines = getattr(args, "lines", 30) or 30
    log_path = get_log_file(service)

    if not log_path.exists():
        print(f"[-] No log file found for '{service}' at {log_path}.")
        return

    print(f"\n--- Recent {lines} lines from {log_path.name} ---")
    try:
        content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = content[-lines:]
        for line in tail:
            print(line)
    except Exception as e:
        print(f"[ERROR] Failed reading log file: {e}")
    print("--- End of Log ---\n")


# ---------------------------------------------------------------------------
# CLI Commands: Modular uv Execution
# ---------------------------------------------------------------------------
def run_uv_command(cmd_args: List[str], desc: str) -> int:
    """Runs a command via uv run, ensuring PATH and environment are configured."""
    print(f"\n=======================================================")
    print(f"Executing: {desc}")
    print(f"Command:   uv run {' '.join(cmd_args)}")
    print(f"=======================================================\n")

    env = os.environ.copy()
    uv_bin_dir = Path.home() / ".local" / "bin"
    if uv_bin_dir.exists():
        env["PATH"] = str(uv_bin_dir) + os.pathsep + env.get("PATH", "")

    full_cmd = ["uv", "run"] + cmd_args
    try:
        res = subprocess.run(full_cmd, cwd=str(PROJECT_ROOT), env=env)
        return res.returncode
    except FileNotFoundError:
        print("[!] 'uv' not found directly in PATH. Attempting fallback to sys.executable...")
        res = subprocess.run([sys.executable] + cmd_args, cwd=str(PROJECT_ROOT), env=env)
        return res.returncode


def cmd_run_tests(args: argparse.Namespace, extra_args: List[str]):
    """Executes the test suite via uv run pytest."""
    test_targets = extra_args if extra_args else [
        "backend/tests/test_6tiers.py",
        "tests/test_dynamic_tiers_frontend.py",
    ]
    pytest_cmd = ["pytest"] + test_targets
    code = run_uv_command(pytest_cmd, f"Pytest Suite ({' '.join(test_targets)})")
    sys.exit(code)


def cmd_run_benchmark(args: argparse.Namespace, extra_args: List[str]):
    """Executes 3-way or comparison benchmarks via uv run."""
    b_type = getattr(args, "type", "3way")
    if b_type == "comparison":
        script = "benchmarks/run_comparison_benchmark.py"
        desc = "Empirical 3-Policy Comparison Benchmark"
    elif b_type == "all":
        code1 = run_uv_command(["python", "benchmarks/run_3way_benchmark.py"] + extra_args, "3-Way Baseline Benchmark")
        code2 = run_uv_command(["python", "benchmarks/run_comparison_benchmark.py"] + extra_args, "Comparison Benchmark")
        sys.exit(code1 or code2)
    else:
        script = "benchmarks/run_3way_benchmark.py"
        desc = "Context-Aware 3-Way Baseline Benchmark Matrix"

    cmd = ["python", script] + extra_args
    code = run_uv_command(cmd, desc)
    sys.exit(code)


def cmd_run_experiment(args: argparse.Namespace, extra_args: List[str]):
    """Executes scientific evaluation experiments via uv run."""
    script = "experiments/run_experiments.py"
    desc = "Scientific Multi-Baseline & Drift Adaptation Experiments"
    cmd = ["python", script] + extra_args
    code = run_uv_command(cmd, desc)
    sys.exit(code)


def cmd_run_loadtest(args: argparse.Namespace, extra_args: List[str]):
    """Executes concurrent load testing via uv run."""
    script = "scripts/load_test.py"
    desc = "Concurrent Gateway Load & Latency Profiling"

    backend_info = inspect_service("backend")
    cmd_flags = list(extra_args)
    if "--in-process" not in cmd_flags and "--url" not in cmd_flags:
        if backend_info["state"] == "RUNNING":
            cmd_flags.extend(["--url", backend_info["url"]])
        else:
            print("[INFO] Live backend not running; defaulting to --in-process ASGI transport.")
            cmd_flags.append("--in-process")

    cmd = ["python", script] + cmd_flags
    code = run_uv_command(cmd, desc)
    sys.exit(code)


def cmd_run_profile(args: argparse.Namespace, extra_args: List[str]):
    """Executes in-depth pipeline latency profiling via uv run."""
    script = "scripts/profile_pipeline.py"
    desc = "Pipeline Stage Microsecond Profiler"
    cmd = ["python", script] + extra_args
    code = run_uv_command(cmd, desc)
    sys.exit(code)


def cmd_run_audit(args: argparse.Namespace, extra_args: List[str]):
    """Executes query routing audit script via uv run."""
    script = "scripts/audit_query_routing.py"
    desc = "Live Query Routing Categorical Audit"
    cmd = ["python", script] + extra_args
    code = run_uv_command(cmd, desc)
    sys.exit(code)


# ---------------------------------------------------------------------------
# Argument Parser & Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manage_services",
        description="Smart LLM Switcher - Process & Module Lifecycle Manager",
    )
    subparsers = parser.add_subparsers(dest="command", help="Operational Subcommands")

    # status
    p_status = subparsers.add_parser("status", help="Display visual health and status of all services")
    p_status.set_defaults(func=cmd_status)

    # start
    p_start = subparsers.add_parser("start", help="Start service(s)")
    p_start.add_argument("target", choices=["backend", "frontend", "all"], help="Service target to launch")
    p_start.add_argument("--port", "-p", type=int, help="Port to bind (default: 8000 backend, 3000 frontend)")
    p_start.add_argument("--host", default=DEFAULT_HOST, help="Host to bind (default: 127.0.0.1)")
    p_start.add_argument("--foreground", "-f", action="store_true", help="Run service in foreground instead of detached")
    p_start.add_argument("--reload", "-r", action="store_true", help="Enable auto-reload for development (backend only)")

    # stop
    p_stop = subparsers.add_parser("stop", help="Stop service(s)")
    p_stop.add_argument("target", choices=["backend", "frontend", "all"], help="Service target to terminate")

    # restart
    p_restart = subparsers.add_parser("restart", help="Restart service(s)")
    p_restart.add_argument("target", choices=["backend", "frontend", "all"], help="Service target to restart")
    p_restart.add_argument("--port", "-p", type=int, help="Port to bind")
    p_restart.add_argument("--host", default=DEFAULT_HOST, help="Host to bind")

    # logs
    p_logs = subparsers.add_parser("logs", help="View recent log output of a service")
    p_logs.add_argument("service", choices=["backend", "frontend"], help="Service name")
    p_logs.add_argument("-n", "--lines", type=int, default=30, help="Number of lines to tail (default: 30)")
    p_logs.set_defaults(func=cmd_logs)

    # Modular execution subcommands
    p_tests = subparsers.add_parser("run-tests", help="Run pytest suite via uv run")
    p_tests.set_defaults(func=cmd_run_tests)

    p_bench = subparsers.add_parser("run-benchmark", help="Run benchmarks via uv run")
    p_bench.add_argument("--type", choices=["3way", "comparison", "all"], default="3way", help="Benchmark type")
    p_bench.set_defaults(func=cmd_run_benchmark)

    p_exp = subparsers.add_parser("run-experiment", help="Run experiments via uv run")
    p_exp.set_defaults(func=cmd_run_experiment)

    p_load = subparsers.add_parser("run-loadtest", help="Run load test via uv run")
    p_load.set_defaults(func=cmd_run_loadtest)

    p_prof = subparsers.add_parser("run-profile", help="Run pipeline stage profiler via uv run")
    p_prof.set_defaults(func=cmd_run_profile)

    p_audit = subparsers.add_parser("run-audit", help="Run query routing audit via uv run")
    p_audit.set_defaults(func=cmd_run_audit)

    return parser


def main(argv: Optional[List[str]] = None):
    if argv is None:
        argv = sys.argv[1:]

    parser = build_parser()

    # Pass through extra args to modular runners
    if argv and argv[0] in [
        "run-tests",
        "run-benchmark",
        "run-experiment",
        "run-loadtest",
        "run-profile",
        "run-audit",
    ]:
        subcmd = argv[0]
        parsed, extra = parser.parse_known_args(argv)
        if subcmd == "run-tests":
            cmd_run_tests(parsed, extra)
        elif subcmd == "run-benchmark":
            cmd_run_benchmark(parsed, extra)
        elif subcmd == "run-experiment":
            cmd_run_experiment(parsed, extra)
        elif subcmd == "run-loadtest":
            cmd_run_loadtest(parsed, extra)
        elif subcmd == "run-profile":
            cmd_run_profile(parsed, extra)
        elif subcmd == "run-audit":
            cmd_run_audit(parsed, extra)
        return

    # If no arguments provided, display status by default
    if not argv:
        cmd_status(argparse.Namespace())
        return

    parsed = parser.parse_args(argv)

    if parsed.command == "start":
        if parsed.target == "backend":
            cmd_start_backend(parsed)
        elif parsed.target == "frontend":
            cmd_start_frontend(parsed)
        elif parsed.target == "all":
            cmd_start_all(parsed)
    elif parsed.command == "stop":
        if parsed.target == "backend":
            cmd_stop_backend(parsed)
        elif parsed.target == "frontend":
            cmd_stop_frontend(parsed)
        elif parsed.target == "all":
            cmd_stop_all(parsed)
    elif parsed.command == "restart":
        if parsed.target == "backend":
            cmd_restart_backend(parsed)
        elif parsed.target == "frontend":
            cmd_restart_frontend(parsed)
        elif parsed.target == "all":
            cmd_restart_all(parsed)
    elif hasattr(parsed, "func"):
        parsed.func(parsed)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
