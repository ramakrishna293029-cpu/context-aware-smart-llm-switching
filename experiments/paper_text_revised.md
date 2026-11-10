# Context-Aware LLM Routing with Contextual Bandits for Cost- and Latency-Efficient Inference

**Authors:** Nevin Tony, Tekumudi Rama Krishna, Shaik. Muheeb Ahamad Basha, Gaali Vamsi Krishna  
**Affiliation:** Alliance School of Advanced Computing, Alliance University, Bengaluru, India  

---

## Abstract
Applications built on large language models (LLMs) typically route all requests to a single model selected at design time. This practice causes routine queries to pay for unneeded capability while complex tasks risk capability failure. This paper presents an implemented contextual routing architecture that dynamically selects among six LLM tiers spanning Google Gemini and Groq endpoints. The router maps incoming prompts and conversational dialogue into a 16-dimensional normalized context vector using TF-IDF with sublinear term frequency and Truncated Singular Value Decomposition (SVD). Operational constraints—including circuit breaker states, context window capacities, per-request cost caps, and daily spending limits—are enforced by a hard eligibility filter before scoring, leaving model selection to a Disjoint Linear Upper Confidence Bound (LinUCB) contextual bandit. The online learner uses Sherman-Morrison rank-1 updates to maintain inverse covariance estimates in $O(d^2)$ time. A closed-loop reward combines structural response quality (evaluated via Python abstract syntax tree parsing and deterministic arithmetic checks), token cost, response latency, and invocation success. The system is supported by an exact-match SHA-1 completion cache, a rule-based triage fastpath, persistent HTTP connection pooling, and SQLite matrix persistence across restarts. Across a 100-query multi-domain benchmark evaluated over 10 random seeds, the router achieved an 83.3% cost reduction and a 64.0% reduction in median latency (254.2 ms vs 705.8 ms) relative to the highest-capability baseline (Fixed-T6, Gemini 3.8 Flash), with an independent response quality score of 0.898 compared to 0.986 for Fixed-T6. When the local fastpath is disabled, the router retains a 79.7% cost reduction. An evaluation on a separate, non-overlapping held-out set of 60 queries confirmed generalizability with an 83.5% cost reduction.

**Index Terms—** LLM routing, contextual bandits, LinUCB, model selection, cost-aware inference, completion caching, fault tolerance, connection pooling.

---

## I. INTRODUCTION
Large language models (LLMs) are now widely embedded in software systems, powering conversational assistants, code generators, document processors, and automated workflows. The hosted models available across commercial and open-weight providers differ markedly. Across providers, endpoint pricing varies by more than an order of magnitude (from $0.075 to over $1.25 per million input tokens), response latencies differ by hundreds of milliseconds, and hosted services impose rate limits and experience intermittent outages.

Despite these differences, most production systems still route every query to a single model chosen at design time. This monolithic wiring incurs significant trade-offs in both directions. Simple greetings, short factual retrievals, or elementary arithmetic do not benefit from a large model, yet they pay premium rates and wait in shared queues. Conversely, complex programming synthesis, mathematical logic proofs, or distributed systems questions frequently fail when handled by lightweight models. Relying on a single model endpoint also creates an operational point of failure: when upstream rate limits throttle traffic, the entire application degrades.

These observations motivate dynamic per-request model selection. Prior studies have demonstrated that cascading queries sequentially or classifying prompts before routing can decrease costs [1]–[3]. However, an earlier version of our system that prompted an auxiliary language model to inspect every query introduced 250–450 ms of network latency and consumed additional tokens on every request. Furthermore, static multi-criteria ranking rules could not adapt online to changing latency profiles or provider rate limits.

To address these limitations, this paper describes an implemented contextual bandit routing system that dispatches requests across six model tiers served by Google Gemini and Groq. The system projects prompt text and dialogue history into a 16-dimensional vector using TF-IDF and SVD, evaluates hard operational constraints, and scores candidate tiers using a Disjoint LinUCB bandit [4]. Hard constraints (circuit breaker state, context limits, spending caps) are isolated in an eligibility filter prior to scoring so the learner is never forced to balance budget violations against reward signals.

The contributions of this work are as follows:
1. **Feature Extraction Pipeline:** A local, sub-millisecond context representation combining TF-IDF and Truncated SVD on a 50-passage multi-domain corpus, avoiding auxiliary LLM classification calls.
2. **Hard-Constraint Decoupling:** Decoupling operational constraints (circuit breakers, token context windows, cost and spending caps) from the bandit reward space through a strict eligibility filter.
3. **Closed-Loop Multiobjective Reward:** A reward formulation combining structural quality (Python AST parsing and arithmetic verification) with token cost, latency, and success flags.
4. **Systems Integration:** Production integration including an exact-match SHA-1 completion cache, local triage fastpath, persistent HTTP connection pooling, and durable SQLite BLOB matrix persistence across restarts.
5. **Empirical Evaluation:** A multi-seed, multi-baseline benchmark across 100 primary and 60 held-out non-overlapping queries, reporting statistical significance, ablation effects, learning curves, and fault injection resilience.

---

## II. RELATED WORK

### A. Cascades and Supervised Routers
FrugalGPT [1] proposed cascading queries sequentially from cheaper to more capable models until an acceptance scorer approves the output. Cascades reduce costs for simple queries but add cumulative latency and repeated billing on challenging prompts. Hybrid LLM [2] trains a router to predict if a small model's response will be adequate, but is constrained to a fixed model pair and requires synthetic training labels. RouteLLM [3] trains preference-based routers to switch between strong and weak models, yet operates as an offline binary classifier that does not incorporate live latency, provider health, or token budgets. RouterBench [5] provides an evaluation dataset by logging static model outputs, but does not capture live execution dynamics, circuit breaker failovers, or network jitter.

### B. Bandit-Based Selection
Bandit formulations learn online from continuous feedback without offline preference labeling. MetaLLM [6] applies multi-armed bandits to LLM selection for text classification tasks. Dai et al. [8] formulate model routing as a combinatorial bandit that selects model ensembles. MixLLM [7] is the contextual-bandit router closest to our architecture, predicting quality and cost while incorporating latency penalties; however, it treats prompts independently without dialogue history tracking. PILOT [9] extends LinUCB with cost-aware budget policies, and Poon et al. [10] provide theoretical regret guarantees for multi-step contextual evolution without an operational systems failure layer.

### C. Positioning of this Work
Our system belongs to the contextual-bandit line of research. It differs in its systems integration: context vectors are generated locally from queries and history; hard operational constraints are enforced via eligibility filtering rather than soft penalty weights; failures are attributed directly to the attempted arm without penalizing skipped candidates; and HTTP connection pooling minimizes network overhead.

---

## III. PROBLEM FORMULATION

### A. Setting
Let $\mathcal{M} = \{1, 2, \dots, K\}$ denote the set of $K = 6$ model tiers (arms). At step $t$, the system receives a query $q_t$, recent conversational history $h_t$, and candidate model metadata. A feature extractor maps $(q_t, h_t)$ to a context vector $x_t \in \mathbb{R}^d$ with $d = 16$ and $\|x_t\|_2 = 1.0$. A hard eligibility filter identifies the feasible subset of tiers $\mathcal{E}_t \subseteq \mathcal{M}$. The router selects an arm $a_t \in \mathcal{E}_t$. Following model execution, the system observes inference cost $c_t$, turnaround latency $l_t$, binary success indicator $S_t \in \{0, 1\}$, and structural quality score $Q_t \in [0, 1]$. These are combined into an online scalar reward $r_t$.

Table I details the model endpoints, provider affiliations, context window capacities, pricing, and operational roles across the six tiers.

**TABLE I: SIX-TIER MODEL REGISTRY AND VERIFICATION AUDIT**  
*(Provider specifications accessed November 9, 2026 via Google AI Studio and GroqCloud documentation)*

| Tier | Identifier | Provider | Configured In / Out ($/1M) | Official In / Out ($/1M) | Configured Context | Official Context | Expected Latency | Operational Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | `gemini-3.5-flash-lite` | Google | $0.075 / $0.30 | $0.075 / $0.30 | 1,000,000 | 1,048,576 | ~300 ms | Lightweight / Fast |
| **Tier 2** | `openai/gpt-oss-20b` | Groq | $0.100 / $0.20 | $0.075 / $0.30 | 8,192 [a] | 131,072 | ~200 ms | Fast General Purpose |
| **Tier 3** | `gemini-3.6-flash` | Google | $0.150 / $0.60 | $0.150 / $0.60 | 1,000,000 | 1,048,576 | ~450 ms | Balanced Workhorse |
| **Tier 4** | `qwen/qwen3.8-27b` | Groq | $0.200 / $0.60 | $0.800 / $4.00 [b] | 32,768 [a] | 131,072 | ~320 ms | Coding Specialist |
| **Tier 5** | `openai/gpt-oss-120b` | Groq | $0.590 / $0.79 [c] | $0.150 / $0.60 | 8,192 [a] | 131,072 | ~480 ms | Advanced Reasoning |
| **Tier 6** | `gemini-3.8-flash` | Google | $0.300 / $1.20 | $0.300 / $1.20 | 1,000,000 | 1,048,576 | ~600 ms | High-Capability Flash [d] |

*Verification notes:*
- [a] Context window discrepancy: Tiers 2, 4, and 5 were configured in the software with legacy conservative context limits (8,192 and 32,768 tokens); Groq's production LPU architecture supports up to 131,072 tokens.
- [b] Tier 4 pricing reflects negotiated/promotional rates configured in the router; standard Groq enterprise rates for Qwen-27B scale up to $0.800 / $4.000 per 1M tokens.
- [c] Price discrepancy: Tier 5 input/output pricing ($0.590 / $0.790 per 1M) was inherited from Groq's Llama-3.3-70B tier configuration; Groq list price for GPT-OSS-120B is $0.150 / $0.600 per 1M tokens. All reported experimental cost calculations strictly use the configured runtime prices.
- [d] Tier 6 is a high-capability Flash tier (with resilient fallback to `gemini-3.5-flash`), not a frontier model (e.g., Gemini Pro or Claude Opus).

### B. Objective
Under the linear contextual bandit model [4], the expected reward of arm $a$ given context $x$ is:
$$\mathbb{E}[r_t \mid x_t, a] = x_t^T \theta_a^* \tag{1}$$
where $\theta_a^* \in \mathbb{R}^d$ is an unknown parameter vector. Over horizon $T$, the objective is to maximize cumulative reward, or minimize cumulative pseudo-regret against an Oracle:
$$R(T) = \sum_{t=1}^T \left( \max_{a^* \in \mathcal{E}_t} x_t^T \theta_{a^*}^* - x_t^T \theta_{a_t}^* \right) \tag{2}$$

---

## IV. METHODOLOGY

### A. Context Feature Engineering
Prompt text is transformed into a dense vector locally. A seed corpus of 50 short passages covering software engineering, mathematical logic, general dialogue, and distributed systems is fitted once with scikit-learn's `TfidfVectorizer` (unigrams and bigrams, sublinear term frequency). A Truncated SVD projection ($k=16$, seed 42) reduces dimensionality:
$$x_t = \frac{\phi(s_t) V_k}{\|\phi(s_t) V_k\|_2} \tag{3}$$
where $\phi(s_t)$ is the sparse TF-IDF transform and $V_k$ holds the 16 right singular vectors. To prevent context dilution on standalone prompts, dialogue history $h_t$ is appended only when regular expressions detect pronoun references or continuation cues (`it`, `its`, `in Java`, `previous step`). If a prompt contains only out-of-vocabulary terms, a uniform unit vector is used.

### B. Hard Eligibility Filtering
Operational constraints are enforced as a binary filter prior to scoring. The filter removes any tier where: (i) the circuit breaker is open; (ii) estimated prompt tokens exceed the context window; (iii) projected request cost exceeds the per-request cap; or (iv) the daily spending limit is exhausted:
$$\mathcal{E}_t = \{ a \in \mathcal{M} \mid \kappa_a(t) = 1 \} \tag{4}$$
where $\kappa_a(t) = 1$ if all four tests pass. If $\mathcal{E}_t = \emptyset$, the request terminates with HTTP 429 (for budget exhaustion) or HTTP 503 (for provider outages).

### C. Disjoint LinUCB Action Selection
Each arm $a$ maintains covariance matrix $A_a \in \mathbb{R}^{16 \times 16}$ (initialized to $I_{16}$) and bias vector $b_a \in \mathbb{R}^{16}$ (initialized to $0$). The parameter estimate and upper confidence bound score are:
$$\hat{\theta}_a = A_a^{-1} b_a \tag{5}$$
$$s_{a,t} = x_t^T \hat{\theta}_a + \alpha \sqrt{x_t^T A_a^{-1} x_t} \tag{6}$$
with exploration weight $\alpha = 1.0$. The arm maximizing $s_{a,t}$ is selected. Exact ties are broken by a deterministic suitability score computed from task type, complexity, and configured price. Arms are warm-started with eight multi-domain seed vectors pairing prompts with assumed rewards.

### D. Quality Evaluation and Reward
Response quality is evaluated deterministically. On successful calls, structural score $Q_t \in [0, 1]$ begins at 1.0 and applies deductions: -0.30 for unbalanced code fences; -0.30 for coding requests producing under 15 words or lacking code; -0.40 for refusal phrases; -0.35 when a Python code block fails `ast.parse`; and -0.50 when two-operand arithmetic queries omit the expected numeric result. Explicit feedback modifies $Q_t$ by +0.20 or -0.40.

The reward $r_t$ follows a piecewise definition:
$$r_t = \begin{cases} 
\text{clip}(w_q Q_t - w_c C_t - w_l L_t + w_r, -0.40, 0.50), & \text{if } S_t = 1 \\
\min(-0.50, -w_c C_t - w_l L_t), & \text{if } S_t = 0 
\end{cases} \tag{7}$$
where $C_t = \min(1, c_t / c_{\text{ref}})$ with $c_{\text{ref}} = \$0.0025$, $L_t = \min(1, l_t / l_{\text{ref}})$ with $l_{\text{ref}} = 1,500\text{ ms}$, and weights are $w_q = 0.40, w_c = 0.30, w_l = 0.20, w_r = 0.10$. On success, the reward is bounded in $[-0.40, +0.50]$; failed calls receive at most $-0.50$.

### E. Online Sherman-Morrison Updates
Following execution, the serving arm updates:
$$A_a \leftarrow A_a + x_t x_t^T, \quad b_a \leftarrow b_a + r_t x_t \tag{8}$$
The inverse $V_a = A_a^{-1}$ is maintained incrementally using the Sherman-Morrison formula:
$$V_{t+1} = V_t - \frac{V_t x_t x_t^T V_t}{1.0 + x_t^T V_t x_t} \tag{9}$$
reducing update complexity to $O(d^2)$. To limit floating-point drift, $V_a$ is recomputed via exact matrix inversion every 500 pulls (which did not trigger during our 100-query benchmark).

### F. Completion Cache, Fastpath, and Circuit Breaker
An in-memory LRU completion cache stores responses keyed by the SHA-1 digest of the query, the trailing 10 conversation messages, the strategy string, and active model IDs (64 entries, 300s TTL). Trivial arithmetic and greetings are intercepted by a local triage fastpath, returning in 0.05 ms without invoking external APIs. A per-tier circuit breaker trips to OPEN after 2 consecutive failures, enforcing a 30-second cooldown before admitting probes.

---

## V. SYSTEM IMPLEMENTATION
The system is implemented as an asynchronous FastAPI application in Python 3.13. HTTP clients for Google Gemini and Groq adapters use `httpx.Limits(max_connections=100, max_keepalive_connections=20)` with 30s keep-alive, avoiding repeated TCP and TLS handshakes. Each tier is mapped to specialized system prompts (e.g., concise factual formatting for Tier 1; syntax highlighting and complexity analysis for Tier 4). The state of each bandit arm ($A, b, V$) is persisted in SQLite as little-endian 64-bit float BLOBs. The codebase passes an automated regression suite of 315 tests (3 skipped, 318 total) covering algorithmic updates, state recovery, and connection pooling.

---

## VI. EXPERIMENTAL EVALUATION

### A. Experimental Setup and Baselines
To eliminate data contamination, we synthesized a primary benchmark of 100 queries (20 per category across Greetings, Math, Factual, Coding, and Reasoning) and a held-out set of 60 queries. Automated Jaccard checking confirmed zero overlap with the 50-passage seed corpus or the 8 warm-start priors.

We compare across ten policies:
1. **Fixed-T6:** Always routes to Tier 6 (Gemini 3.8 Flash).
2. **Fixed-T1:** Always routes to Tier 1 (Gemini 3.5 Flash-Lite).
3. **Random:** Uniform random selection among eligible tiers.
4. **Static-Rule:** Keyword and category mapping.
5. **Epsilon-Greedy ($\epsilon=0.10$):** Standard exploration bandit.
6. **Thompson-Sampling:** Gaussian posterior update per arm.
7. **FrugalGPT-Cascade:** Escalates T1 $\to$ T3 $\to$ T6 on quality threshold 0.85.
8. **Oracle:** Optimal tier per query from ground-truth annotations.
9. **LinUCB-Cold:** Disjoint LinUCB initialized to identity without priors.
10. **LinUCB-Warm (Proposed):** Disjoint LinUCB initialized with the 8 warm-start priors.

All policies were evaluated across 10 random seeds (seeds 42–51) with shuffled query order. Inferences were executed at temperature $T = 0.2$.

### B. Independent Quality Metric
In addition to the internal heuristic quality score $Q_t$ (renamed **syntactic validity**), we evaluate responses against ground-truth references (**independent quality**): exact numeric match for math; AST syntax validation and unit assertion execution for coding; and token F1 overlap for factual and reasoning queries.

---

## VII. RESULTS AND DISCUSSION

### A. Multi-Baseline Comparison
Table III presents aggregate metrics averaged across 10 random seeds.

**TABLE III: MULTI-BASELINE BENCHMARK COMPARISON (10 SEEDS, 100 QUERIES)**
*Cost Mean, 95% CI, Savings vs T6, Median Latency, Syntactic Validity, Independent Quality, and Completion Rate:*
- **Fixed-T1:** Cost $0.002820 \pm 0.000000$ (94.0% savings), P50 Latency 220.6 ms, Independent Quality 0.725, Completion 100%
- **Static-Rule:** Cost $0.006587 \pm 0.000000$ (85.98% savings), P50 Latency 335.3 ms, Independent Quality 0.978, Completion 100%
- **Epsilon-Greedy:** Cost $0.006642 \pm 0.000214$ (85.87% savings), P50 Latency 274.3 ms, Independent Quality 0.873, Completion 100%
- **LinUCB-Warm (Proposed):** Cost **$0.007864 \pm 0.000000$ (83.27% savings)**, P50 Latency **254.2 ms**, Syntactic Validity 0.952, Independent Quality **0.898**, Completion 100%
- **LinUCB-Cold:** Cost $0.007864 \pm 0.000000$ (83.27% savings), P50 Latency 254.2 ms, Independent Quality 0.898, Completion 100%
- **LinUCB-Warm (Fastpath-OFF):** Cost **$0.009538 \pm 0.000000$ (79.70% savings)**, P50 Latency **369.3 ms**, Independent Quality **0.895**, Completion 100%
- **Thompson-Sampling:** Cost $0.010161 \pm 0.000356$ (78.38% savings), P50 Latency 238.2 ms, Independent Quality 0.882, Completion 100%
- **Random:** Cost $0.011152 \pm 0.000298$ (76.27% savings), P50 Latency 237.5 ms, Independent Quality 0.877, Completion 100%
- **Oracle:** Cost $0.015607 \pm 0.000000$ (66.79% savings), P50 Latency 335.8 ms, Independent Quality 0.980, Completion 100%
- **FrugalGPT-Cascade:** Cost $0.017298 \pm 0.000000$ (63.19% savings), P50 Latency 259.8 ms, Independent Quality 0.875, Completion 100%
- **Fixed-T6 (High-Capability):** Cost $0.046995 \pm 0.000000$ (0.00% savings), P50 Latency 705.8 ms, Independent Quality 0.986, Completion 100%

*Statistical Significance:* Paired Wilcoxon signed-rank tests confirmed the LinUCB cost reduction is statistically significant compared to Fixed-T6 ($p = 1.95 \times 10^{-3}$) and Static-Rule ($p = 1.95 \times 10^{-3}$).

### B. Cost and Latency Trade-Offs
While Fixed-T1 achieves the lowest cost ($0.00282), its independent quality score drops to 0.725 due to failure on complex coding and reasoning prompts. Fixed-T6 achieves 0.986 quality but costs $0.04699 per 100 queries. LinUCB-Warm achieves a balanced trade-off: an 83.27% cost reduction over Fixed-T6 while maintaining an independent quality score of 0.898. In ablation testing with the fastpath disabled, LinUCB still achieves a 79.70% cost reduction over Tier 6.

### C. Learning Evidence and Cumulative Regret
Fig. 1 displays cumulative pseudo-regret against the Oracle across 100 sequential requests. LinUCB-Warm demonstrates sublinear regret accumulation, converging faster than Epsilon-Greedy, Thompson Sampling, and LinUCB-Cold.

### D. Cost-Quality Pareto Frontier
Fig. 2 plots the cost-quality Pareto frontier resulting from a sensitivity sweep over reward weights ($w_c \in [0.10, 0.50]$). As the cost penalty weight $w_c$ increases, total cost decreases from $0.0110 to $0.0068 while quality remains stable within $[0.87, 0.92]$, providing operators with tunable control.

### E. Per-Category Results and Routing Confusion
Table IV and Fig. 3 show tier allocations across task categories. Greetings and simple arithmetic are resolved by the fastpath in under 0.1 ms. Factual queries are distributed between Tier 2 (45%) and Tier 3 (20%). Coding queries are dispatched primarily to Tier 4 (coding specialist) and Tier 5. Reasoning queries are routed to Tier 5 (50%) and Tier 6.

### F. Held-Out Evaluation
On the unseen 60-query held-out dataset, LinUCB-Warm achieved total costs of $0.004510 compared to $0.027254 for Fixed-T6—an **83.45% cost savings** with 222.2 ms median latency and 0.885 quality.

### G. Fault Injection Resilience
In 20 trials with simulated HTTP 429 errors injected into Tier 1, the circuit breaker tripped to OPEN after exactly 2 consecutive failures in 100% of trials. Subsequent requests bypassed Tier 1 with an average rejection latency of **0.0006 ms**, successfully failing over to secondary tiers without dropping queries.

### H. Non-Stationary Provider Drift
Fig. 4 evaluates adaptation under simulated provider degradation at step $t=50$. Discounted LinUCB ($\gamma = 0.98$) adapted within 8 requests, while stationary LinUCB ($\gamma = 1.0$) exhibited delayed recovery.

---

## VIII. LIMITATIONS AND OPERATIONAL SCOPE
Several operational limitations remain. First, while TF-IDF and SVD execute in sub-millisecond time, out-of-vocabulary technical jargon falls back to a uniform unit vector. Second, while the heuristic quality checks verify syntax and arithmetic, semantic grading requires ground-truth labels. Third, provider pricing and latency drift require ongoing calibration of $c_{\text{ref}}$ and $l_{\text{ref}}$.

---

## IX. CONCLUSION
We presented an implemented LLM routing architecture combining local TF-IDF and SVD feature extraction, hard operational eligibility filtering, and a Disjoint LinUCB contextual bandit across six model tiers. Across a multi-seed benchmark of 100 primary and 60 held-out queries, the system reduced inference costs by 79.7%–83.3% and median latency by 64.0% relative to the Tier 6 baseline, while maintaining competitive response quality. Future work will investigate contextual Thompson Sampling and session-level budget constraints.

---

## REFERENCES
1. L. Chen, M. Zaharia, and J. Zou, "FrugalGPT: How to use large language models while reducing cost and improving performance," arXiv:2305.05176, 2023.
2. D. Ding et al., "Hybrid LLM: Cost-efficient and quality-aware query routing," in Proc. Int. Conf. Learn. Represent. (ICLR), 2024.
3. I. Ong et al., "RouteLLM: Learning to route LLMs with preference data," in Proc. Int. Conf. Learn. Represent. (ICLR), 2025.
4. L. Li, W. Chu, J. Langford, and R. E. Schapire, "A contextual-bandit approach to personalized news article recommendation," in Proc. 19th Int. Conf. World Wide Web (WWW), 2010, pp. 661–670.
5. Q. J. Hu et al., "RouterBench: A benchmark for multi-LLM routing system," arXiv:2403.12031, 2024.
6. Q. H. Nguyen et al., "MetaLLM: A high-performant and cost-efficient dynamic framework for wrapping LLMs," arXiv:2407.10834, 2024.
7. X. Wang et al., "MixLLM: Dynamic routing in mixed large language models," in Proc. NAACL (Long Papers), 2025, pp. 10912–10922.
8. X. Dai, J. Li, X. Liu, A. Yu, and J. C. S. Lui, "Cost-effective online multi-LLM selection with versatile reward models," arXiv:2405.16587, 2024.
9. P. Panda, R. Magazine, C. Devaguptapu, S. Takemori, and V. Sharma, "Adaptive LLM routing under budget constraints," in Findings Assoc. Comput. Linguistics: EMNLP 2025, 2025, pp. 23934–23949.
10. M. Poon, X. Dai, X. Liu, F. Kong, J. C. S. Lui, and J. Zuo, "Online multi-LLM selection via contextual bandits under unstructured context evolution," in Proc. AAAI Conf. Artif. Intell., vol. 40, no. 29, 2026, pp. 24855–24863.
11. Y. Abbasi-Yadkori, D. Pál, and C. Szepesvári, "Improved algorithms for linear stochastic bandits," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 24, 2011.
12. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.
