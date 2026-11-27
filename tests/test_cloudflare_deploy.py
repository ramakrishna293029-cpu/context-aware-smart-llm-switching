"""Verification tests for Cloudflare Workers + Static Assets free-tier deployment files."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CF_DIR = ROOT / "cloudflare"
FRONTEND_DIR = ROOT / "frontend"


def test_wrangler_config_is_valid_free_tier_manifest():
    cfg_path = ROOT / "wrangler.jsonc"
    assert cfg_path.is_file()
    data = json.loads(cfg_path.read_text(encoding="utf-8"))

    assert data["name"] == "smart-llm-switcher"
    assert data["main"] == "cloudflare/worker.js"
    assert data["workers_dev"] is True
    assert data["assets"]["directory"] == "./cloudflare/dist"
    assert data["assets"]["binding"] == "ASSETS"
    run_first = set(data["assets"]["run_worker_first"])
    assert {"/api/*", "/health"}.issubset(run_first)
    # Static CDN paths must not require Worker invocation on every asset load
    assert "/static/*" not in run_first
    # Never hardcode secrets in wrangler.jsonc
    assert data.get("vars", {}).get("BACKEND_ORIGIN", "") == ""


def test_prepare_assets_builds_complete_static_tree_and_security_headers(tmp_path):
    from cloudflare.prepare_assets import build_cloudflare_assets

    dist = tmp_path / "dist"
    out = build_cloudflare_assets(frontend_dir=FRONTEND_DIR, dist_dir=dist)
    assert out == dist
    assert (dist / "index.html").is_file()
    assert (dist / "_headers").is_file()
    assert (dist / "static" / "js" / "main.js").is_file()

    # Every /static/... asset referenced in frontend/index.html must exist in dist/static/
    index_html = (dist / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:href|src)="/static/([^"?#]+)', index_html)
    assert len(refs) >= 10
    for rel in refs:
        assert (dist / "static" / rel).is_file(), f"Missing prepared asset: static/{rel}"

    # Verify Cloudflare free limits: <= 20,000 files and max file < 25 MiB
    files = [p for p in dist.rglob("*") if p.is_file()]
    assert len(files) <= 20000
    max_bytes = max(p.stat().st_size for p in files)
    assert max_bytes < 25 * 1024 * 1024

    headers_txt = (dist / "_headers").read_text(encoding="utf-8")
    assert "Content-Security-Policy:" in headers_txt
    assert "X-Frame-Options: DENY" in headers_txt


def test_cloudflare_worker_syntax_valid_if_node_present():
    worker_js = CF_DIR / "worker.js"
    assert worker_js.is_file()
    node = shutil.which("node")
    if node:
        res = subprocess.run([node, "--check", str(worker_js)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


def test_render_blueprint_is_valid_free_tier_docker_config():
    import yaml

    render_path = ROOT / "render.yaml"
    assert render_path.is_file()
    spec = yaml.safe_load(render_path.read_text(encoding="utf-8"))
    services = spec.get("services") or []
    assert len(services) == 1
    svc = services[0]
    assert svc["type"] == "web"
    assert svc["runtime"] == "docker"
    assert svc["plan"] == "free"
    assert svc["healthCheckPath"] == "/health"
    assert svc["dockerfilePath"] == "./Dockerfile"
    env_map = {item["key"]: item for item in svc.get("envVars", [])}
    assert env_map["OPENBLAS_NUM_THREADS"]["value"] == "1"
    for secret_key in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        assert env_map[secret_key]["sync"] is False
        assert "value" not in env_map[secret_key]

