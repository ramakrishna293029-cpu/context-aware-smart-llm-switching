"""Builds Cloudflare Workers Static Assets directory from frontend/."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
DIST_DIR = ROOT / "cloudflare" / "dist"
STATIC_DEST = DIST_DIR / "static"

EDGE_HEADERS = """/*
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: strict-origin-when-cross-origin
  Permissions-Policy: camera=(), microphone=(), geolocation=()
  Cross-Origin-Resource-Policy: same-origin
  Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'

/static/vendor/*
  Cache-Control: public, max-age=604800, immutable
"""


def build_cloudflare_assets(
    frontend_dir: Path = FRONTEND_DIR,
    dist_dir: Path = DIST_DIR,
) -> Path:
    """Packages frontend/ so /static/* and / resolve from Cloudflare Static Assets CDN."""
    if not frontend_dir.is_dir():
        raise FileNotFoundError(f"Frontend directory not found: {frontend_dir}")

    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)

    # Mirror frontend/* into cloudflare/dist/static/* to match FastAPI StaticFiles("/static")
    shutil.copytree(frontend_dir, dist_dir / "static")

    # Root entrypoint
    index_src = frontend_dir / "index.html"
    if not index_src.is_file():
        raise FileNotFoundError(f"Missing frontend/index.html at {index_src}")
    shutil.copy2(index_src, dist_dir / "index.html")

    # Edge security & caching headers for Cloudflare Static Assets
    (dist_dir / "_headers").write_text(EDGE_HEADERS.strip() + "\n", encoding="utf-8")
    return dist_dir


if __name__ == "__main__":
    out = build_cloudflare_assets()
    file_count = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"Prepared Cloudflare static assets at {out} ({file_count} files)")
