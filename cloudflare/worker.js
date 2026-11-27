/**
 * Cloudflare Worker Edge Gateway (Free Plan Compatible).
 *
 * Serves static assets directly via Cloudflare's CDN (`ASSETS` binding) with zero
 * Worker CPU usage, and proxies `/api/*`, `/health`, `/docs`, `/redoc`, and
 * `/openapi.json` to the Python FastAPI origin specified in `env.BACKEND_ORIGIN`.
 *
 * Streams request and response bodies untouched so 50 MB multipart uploads and
 * `/api/chat/stream` Server-Sent Events (SSE) pass through in real time.
 */

const EDGE_PREFIXES = ["/api/", "/health", "/docs", "/redoc", "/openapi.json"];

const HOP_BY_HOP_HEADERS = new Set([
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailers",
  "transfer-encoding",
  "upgrade",
  "host",
]);

function isEdgeRoute(pathname) {
  return EDGE_PREFIXES.some((prefix) =>
    prefix.endsWith("/")
      ? pathname.startsWith(prefix) || pathname === prefix.slice(0, -1)
      : pathname === prefix
  );
}

function sanitizeOrigin(rawOrigin) {
  const val = String(rawOrigin || "").trim().replace(/\/+$/, "");
  if (!val) return null;
  try {
    const parsed = new URL(val);
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
      return null;
    }
    return parsed.origin;
  } catch {
    return null;
  }
}

function unconfiguredResponse(pathname) {
  const msg =
    "BACKEND_ORIGIN is not configured on this Cloudflare Worker. " +
    "Set BACKEND_ORIGIN via `npx wrangler secret put BACKEND_ORIGIN` " +
    "(pointing to your FastAPI container or Cloudflare Named Tunnel URL).";

  if (pathname === "/health") {
    return Response.json(
      {
        status: "degraded",
        healthy: false,
        mode: "edge-unconfigured",
        detail: msg,
        providers: {},
      },
      { status: 200, headers: { "Cache-Control": "no-store" } }
    );
  }

  return Response.json(
    {
      detail: msg,
      code: "BACKEND_ORIGIN_MISSING",
    },
    { status: 503, headers: { "Cache-Control": "no-store" } }
  );
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (!isEdgeRoute(url.pathname)) {
      if (env.ASSETS) {
        return env.ASSETS.fetch(request);
      }
      return new Response("Not Found", { status: 404 });
    }

    const backendOrigin = sanitizeOrigin(env.BACKEND_ORIGIN);
    if (!backendOrigin) {
      return unconfiguredResponse(url.pathname);
    }

    const upstreamUrl = new URL(url.pathname + url.search, backendOrigin);
    const outHeaders = new Headers();
    for (const [k, v] of request.headers.entries()) {
      if (!HOP_BY_HOP_HEADERS.has(k.toLowerCase())) {
        outHeaders.set(k, v);
      }
    }

    const clientIp = request.headers.get("cf-connecting-ip");
    if (clientIp) {
      outHeaders.set("X-Forwarded-For", clientIp);
    }
    outHeaders.set("X-Forwarded-Host", url.host);
    outHeaders.set("X-Forwarded-Proto", url.protocol.replace(":", ""));

    if (env.ORIGIN_PROXY_TOKEN) {
      outHeaders.set("X-Edge-Proxy-Token", String(env.ORIGIN_PROXY_TOKEN));
    }

    const method = request.method.toUpperCase();
    const hasBody = method !== "GET" && method !== "HEAD";

    let upstreamResp;
    try {
      upstreamResp = await fetch(upstreamUrl.toString(), {
        method,
        headers: outHeaders,
        body: hasBody ? request.body : undefined,
        redirect: "manual",
      });
    } catch (err) {
      return Response.json(
        {
          detail: `Upstream backend unreachable at ${backendOrigin}: ${err?.message || "fetch failed"}`,
          code: "UPSTREAM_UNREACHABLE",
        },
        { status: 502, headers: { "Cache-Control": "no-store" } }
      );
    }

    const respHeaders = new Headers();
    for (const [k, v] of upstreamResp.headers.entries()) {
      if (!HOP_BY_HOP_HEADERS.has(k.toLowerCase())) {
        respHeaders.set(k, v);
      }
    }

    const ctype = (respHeaders.get("content-type") || "").toLowerCase();
    if (ctype.includes("text/event-stream")) {
      respHeaders.set("Cache-Control", "no-cache, no-transform");
      respHeaders.set("X-Accel-Buffering", "no");
    }

    return new Response(upstreamResp.body, {
      status: upstreamResp.status,
      statusText: upstreamResp.statusText,
      headers: respHeaders,
    });
  },
};
