# Deploying on Cloudflare Free Tier ($0/month)

This guide covers how the full stack maps onto Cloudflare's Free plan and how to deploy it in a few commands.

## Architecture decision

Cloudflare's Free plan offers two separate runtime shapes:

1. **Cloudflare Workers + Static Assets (Free Plan):** Unlimited free static CDN bandwidth, `100,000` Worker requests/day, `100 MB` request upload limit (for `.pdf`, `.txt`, and `.md` uploads), and streaming SSE (`ReadableStream`) support. Execution on the Free plan is capped at `10 ms` CPU time and `128 MB` RAM per Worker request, and bundle sizes are capped at `64 MiB` uncompressed.
2. **Cloudflare Containers (`Dockerfile`):** Supports full Python containers, but requires the **$5/month Workers Paid plan** (not included in the Free tier).

This project's backend uses `numpy`, `scikit-learn` (`TfidfVectorizer` + `TruncatedSVD`), `pypdfium2` (native Chromium PDFium C++ binary without a Pyodide Wasm wheel), and local SQLite persistence (`data/metrics.db`). Because `pypdfium2` and `scikit-learn` do not fit inside a `10 ms` / `128 MB` Free Python Worker, the cleanest `$0/month` architecture splits edge delivery from Python compute:

- **Cloudflare Edge (`wrangler.jsonc` + `cloudflare/worker.js`):** Serves the entire frontend (`frontend/` HTML, CSS, ES modules, KaTeX, fonts) directly from Cloudflare Static Assets CDN (`0` Worker invocations) and runs a lightweight JS proxy on `/api/*` and `/health` (`< 2 ms` CPU time, full SSE streaming and multipart upload passthrough).
- **Python Origin (`Dockerfile` / `render.yaml` / `cloudflared`):** Runs the FastAPI backend + SQLite anywhere for free (Render Free Web Service, Hugging Face Spaces Docker, Oracle Cloud Always Free VM, or locally over a Cloudflare Zero Trust Named Tunnel).

Note on Cloudflare Quick Tunnels (`*.trycloudflare.com`): Quick Tunnels do not natively support SSE streaming and assign a new URL on every restart. Use either a Cloudflare Named Tunnel (included in Cloudflare Zero Trust Free for up to 50 users) or a persistent HTTPS host URL such as Render (`render.yaml`).

---

## Step 1: Deploy the Python origin ($0/month)

Pick either Option A or Option B.

### Option A: Render Free Docker service (`render.yaml`)

1. Push this repository to GitHub (already done if deploying from `main`).
2. In the Render Dashboard, click **New -> Blueprint** and select this repository. Render reads [render.yaml](../render.yaml), builds [Dockerfile](../Dockerfile), and binds `${PORT}` automatically.
3. Add your provider keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, etc.) in Render environment variables (or configure keys per browser session in the app Settings modal).
4. Copy the service HTTPS URL, for example `https://smart-llm-switcher-api.onrender.com`.

### Option B: Local or VM origin with a Cloudflare Named Tunnel ($0/month)

1. Run the FastAPI backend locally or in Docker on port `8000`:
   ```bash
   python run.py
   ```
2. Install `cloudflared`, authenticate (`cloudflared tunnel login`), create a named tunnel (`cloudflared tunnel create smart-llm-api`), and route a hostname in your Cloudflare zone (for example `https://api.yourdomain.com -> http://127.0.0.1:8000`).

---

## Step 2: Deploy to Cloudflare Workers Free Plan ($0/month)

1. Log into Cloudflare via Wrangler (uses `npx`, no global install required):
   ```bash
   npx wrangler login
   ```
2. Preview static asset packaging locally if desired:
   ```bash
   python cloudflare/prepare_assets.py
   ```
3. Set your origin URL as a Worker secret:
   ```bash
   npx wrangler secret put BACKEND_ORIGIN
   # Paste: https://smart-llm-switcher-api.onrender.com
   ```
4. Deploy the edge frontend + API gateway to your `*.workers.dev` URL:
   ```bash
   npx wrangler deploy
   ```

---

## Local edge emulation

You can emulate Cloudflare Static Assets + `cloudflare/worker.js` locally against your running FastAPI server on port `8000`:

```bash
# Terminal 1: FastAPI backend on http://127.0.0.1:8000
python run.py

# Terminal 2: Cloudflare Worker + Static Assets emulator
npx wrangler dev --var BACKEND_ORIGIN:http://127.0.0.1:8000
```

All static assets (`/`, `/static/*`) load from `cloudflare/dist/` with strict CSP headers, and `/api/*` requests proxy cleanly to FastAPI.
