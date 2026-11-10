# Baseline Performance & Architecture Profile Report

**System**: Smart LLM Switcher (Context-Aware Gateway)  
**Environment**: Python 3.13.14 / FastAPI / Uvicorn / Windows 11  
**Measurement Date**: 2026-11-10  
**Test Harness**: `scripts/profile_pipeline.py` (50 isolated requests) & `scripts/load_test.py` (1, 10, 50 concurrent users)  

---

## 1. Per-Stage Micro-Profile (50 Requests)

Stage measurements captured with `time.perf_counter()` microsecond resolution across 50 diverse queries (greetings, simple arithmetic, coding problems, multi-step reasoning, mathematical proofs, and repeated cache hits).

| Stage | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Max (ms) | Stage Share (%) |
|:---------------------------------|---------:|---------:|---------:|----------:|---------:|----------------:|
| **1. Request Parsing**           |    0.041 |    0.067 |    0.089 |     0.045 |    0.090 |           0.02% |
| **2. Feature Extraction (16D)**  |    1.225 |    2.200 |    2.717 |     1.328 |    2.877 |           0.66% |
| **3. Semantic-Cache Lookup**     |    1.700 |    2.474 |    3.354 |     1.779 |    3.531 |           0.88% |
| **4. LinUCB Arm Select**         |    0.390 |    3.157 |    3.976 |     0.855 |    4.090 |           0.42% |
| **5. Upstream LLM TTFT**         |   54.008 |   62.077 |   64.778 |    49.826 |   66.471 |               - |
| **6. Upstream LLM Total**        |  162.761 |  461.154 |  611.060 |   194.660 |  736.973 |          96.23% |
| **7. Streaming Overhead**        |    0.037 |    0.074 |    0.100 |     0.042 |    0.103 |           0.02% |
| **8. SQLite Telemetry Write**    |    3.454 |    5.186 |    6.700 |     3.583 |    7.018 |           1.77% |
| **ROUTER OVERHEAD (excl. LLM)**  | **7.145**|**10.855**|**11.540**| **7.633** |**11.840**|       **3.77%** |
| **TOTAL END-TO-END LATENCY**     |**170.825**|**467.040**|**618.715**|**202.293**|**744.058**|     **100.00%** |

*Note on Upstream Latency: Upstream measurements represent local mock simulation with 50ms base delay and word chunk delays, or real provider calls (Gemini/Groq) where network latency adds 400ms–2800ms depending on prompt complexity.*

---

## 2. Router Overhead vs. Upstream LLM Latency Breakdown

- **Router Overhead (Excluding Upstream LLM)**:
  - **p50**: **7.15 ms**
  - **p95**: **10.86 ms**
  - **p99**: **11.54 ms**
  - **Mean**: **7.63 ms**
- **Upstream LLM Total Duration**:
  - **p50**: **162.76 ms** (Mock) / ~800–2500 ms (Real Providers)
  - **p95**: **461.15 ms** (Mock) / ~2800–4500 ms (Real Providers)
  - **Share of Total Request Time**: **96.23%**

### Core Finding on Dominant Bottleneck
> **Upstream LLM latency decisively dominates total end-to-end request duration**, accounting for **>96%** of total request time.  
> However, within the **Router Overhead (3.77% of total)**, the critical internal latency contributors are:
> 1. **SQLite Telemetry Write** (p50: 3.45 ms, p95: 5.19 ms, p99: 6.70 ms): Synchronously executing file-based SQLite transactions on the response hot path before returning the HTTP payload.
> 2. **Feature Extraction + Semantic Cache Search** (combined p50: 2.93 ms, p95: 4.67 ms): Sequential un-cached TF-IDF vectorization and iterative cosine similarity distance checks.
> 3. **LinUCB Scoring & Updating** (p50: 0.39 ms, p95: 3.16 ms): Iterative Python-loop arm evaluation without vectorized matrix operations.

---

## 3. Concurrency Load Test (1, 10, 50 Users)

Load test executed via `scripts/load_test.py` against the ASGI application pipeline with mixed cache-hit (50%) and cache-miss (50%) prompts:

| Concurrent Users | Total Requests | Throughput (Req/sec) | p50 Latency (ms) | p95 Latency (ms) | p99 Latency (ms) | Error Rate (%) |
|:----------------:|:--------------:|:--------------------:|:----------------:|:----------------:|:----------------:|:--------------:|
| **1 User**       | 50             | 1.3 req/s            | 10.9 ms          | 2,881.6 ms       | 8,259.7 ms       | 0.0%           |
| **10 Users**     | 100            | 76.3 req/s           | 123.6 ms         | 159.5 ms         | 160.9 ms         | 0.0%           |
| **50 Users**     | 150            | 95.5 req/s           | 487.0 ms         | 499.7 ms         | 500.1 ms         | 2.0%           |

*Load Test Observations*:
1. Under 1 concurrent user, cache-hit requests resolve in ~5–12 ms, while cache-miss queries requiring live remote upstream generation spike to ~2.8s.
2. At 50 concurrent users, SQLite write locks and synchronous DB operations create queue wait times, driving p50 latency up to 487 ms.
3. A 2.0% transient error rate was observed at 50 concurrency due to upstream provider rate limits and SQLite connection contention before database tuning.
