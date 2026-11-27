# Reproducibility Guide: Context-Aware LLM Routing Benchmark

This document provides complete instructions to replicate all experimental benchmarks, statistical analyses, figure generations, and the IEEE conference manuscript from source.

---

## 1. Environment & Prerequisites

- **Python Version:** Python 3.13+ (tested on Windows 11 / Linux x86_64)
- **Core Dependencies:**
  ```bash
  pip install -r requirements.txt
  pip install scikit-learn pandas scipy matplotlib pypdf python-docx
  ```
- **LaTeX Compilation Toolchain:**
  - Standard `pdflatex` / `bibtex` or Overleaf using `docs/paper/main.tex`, `docs/paper/references.bib`, `docs/paper/IEEEtran.cls`, and `docs/paper/IEEEtran.bst`.

---

## 2. Experimental Reproduction Steps

### Step 1: Benchmark Dataset Synthesis & Leakage Verification
Generate the 100-query multi-domain primary benchmark and the 60-query held-out evaluation dataset with automated leakage checking:
```bash
python experiments/dataset.py
```
*Outputs:*
- `experiments/results/benchmark_dataset.json` (100 queries across 5 balanced categories)
- `experiments/results/heldout_dataset.json` (60 queries across 5 balanced categories)
- Verification log confirming 0 leakage incidents (maximum pairwise Jaccard similarity $< 0.34$, semantic cosine similarity $< 0.42$ against seed corpus and warm-start priors).

### Step 2: Master Multi-Seed Benchmark Evaluation
Execute the multi-policy benchmark across 10 random seeds (seeds 42 through 51) with query order shuffling and full fastpath ablation:
```bash
python experiments/run_experiments.py
```
This script evaluates 11 policies across both Fastpath-ON and Fastpath-OFF configurations (220 total policy runs, 22,000 requests):
1. `Fixed-T6` (High-Capability frontier baseline: Gemini 2.5 Pro at \$1.25/\$5.00)
2. `Fixed-T1` (Lightweight baseline: Gemini 3.5 Flash-Lite at \$0.075/\$0.30)
3. `Empirical-Oracle` (Ground-truth empirical optimum per query)
4. `Epsilon-Greedy` ($\epsilon = 0.10$)
5. `LinUCB-Cold` (Zero-prior bandit initialization)
6. `Thompson-Sampling` (Bayesian linear bandit)
7. `Random` (Uniform random arm selection)
8. `LinUCB-Warm` (Proposed router with 8 multi-domain priors)
9. `Static-Rule` (Static heuristic router)
10. `FrugalGPT-Cascade` (Sequential tier escalation)
11. `Capability-Oracle` (Minimum tier providing $\ge 0.98$ capability)

*Key Outputs in `experiments/results`:*
- `summary_baseline_comparison.csv`: Aggregate means, standard deviations, and 95% confidence intervals across seeds 42–51.
- `significance_tests.json`: Paired Wilcoxon signed-rank and bootstrap tests ($p = 1.95 \times 10^{-3}$ vs Fixed-T6 and vs LinUCB-Cold).
- `heldout_evaluation_results.csv`: Generalization metrics on unseen held-out traffic across all 12 baselines.
- `fault_injection_trials.csv`: Circuit breaker 60-trial verification logs (trip on 2 failures in 100% of trials, $0.0012\text{ ms}$ rejection).
- `per_category_tier_shares.csv`: Category vs tier dispatch shares summing to 100.0%.
- `drift_summary_table.csv` & `drift_discount_recovery.csv`: Adaptation recovery curves for discount factors $\gamma \in \{0.95, 0.98, 1.0\}$.
- `weight_sensitivity_sweep.csv`: 19-point Pareto frontier sweep across cost penalty weights $w_c \in [0.10, 0.50]$.

### Step 3: Publication-Quality Figure Generation
Vector PDF and high-resolution (300 dpi) PNG figures in `experiments/results/` and `docs/paper/figures/`:
- `docs/paper/figures/fig1_architecture.pdf` / `docs/paper/figures/fig1_architecture.png`: Vector system architecture diagram (Times New Roman, all text $\ge 8.0\text{ pt}$).
- `docs/paper/figures/fig1_cumulative_regret.pdf` / `docs/paper/figures/fig1_cumulative_regret.png`: Cumulative pseudo-regret vs Empirical Reward Oracle.
- `docs/paper/figures/fig2_pareto_frontier.pdf` / `docs/paper/figures/fig2_pareto_frontier.png`: Cost-quality Pareto frontier sweep.
- `docs/paper/figures/fig3_category_distribution.pdf` / `docs/paper/figures/fig3_category_distribution.png`: Per-category tier allocation distribution.
- `docs/paper/figures/fig4_drift_adaptation.pdf` / `docs/paper/figures/fig4_drift_adaptation.png`: Provider degradation adaptation curves.

---

## 3. Manuscript Compilation & Artifact Verification

### Step 4: LaTeX PDF Build
Compile `docs/paper/main.tex` using system pdflatex or TeX Live:
```powershell
cd docs/paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
*Verification:*
- Target page count: **exactly 6 pages**.
- Overfull hboxes: **0 detected**.

---

## 4. Empirical Data Traceability Matrix

Every result cited in `docs/paper/main.tex`, `docs/paper/main.pdf`, and `docs/paper/Design Project Conference Paper.docx` maps directly to verified data files:
- **LinUCB-Warm Cost (\$0.016857 $\pm$ 0.000645):** `experiments/results/summary_baseline_comparison.csv`
- **LinUCB-Warm Cost Savings (64.13% vs Fixed-T6):** `experiments/results/summary_baseline_comparison.csv`
- **LinUCB-Warm P50 Latency (254.6 $\pm$ 7.0 ms, 63.93% reduction):** `experiments/results/summary_baseline_comparison.csv`
- **LinUCB-Warm Independent Quality (0.908 $\pm$ 0.005):** `experiments/results/summary_baseline_comparison.csv`
- **LinUCB-Warm Fastpath-OFF Savings (60.82%):** `experiments/results/summary_baseline_comparison.csv`
- **LinUCB-Cold Cost (\$0.009978, 78.77% savings, 0.877 quality):** `experiments/results/summary_baseline_comparison.csv`
- **Warm-Start Quality Boost (+3.09 percentage points vs Cold):** Calculated from Cold vs Warm in `summary_baseline_comparison.csv`
- **Held-Out State-Carried Cost (\$0.007363 $\pm$ 0.000808, 72.98% savings, 232.7 ms latency):** `experiments/results/heldout_evaluation_results.csv`
- **Held-Out Fresh-Priors Cost (\$0.010642, 60.95% savings, 0.919 quality):** `experiments/results/heldout_evaluation_results.csv`
- **Wilcoxon Significance vs Fixed-T6 ($W = 0.0, p = 1.95 \times 10^{-3}$):** `experiments/results/significance_tests.json`
- **Wilcoxon Significance vs LinUCB-Cold ($W = 0.0, p = 1.95 \times 10^{-3}$):** `experiments/results/significance_tests.json`
- **Drift Adaptation ($\gamma=0.95$, post-drift reward 0.2631, total 34.18):** `experiments/results/drift_summary_table.csv`
- **Fault Injection (Trip in 2 fails, 0.0012 ms rejection, 2.04 ms failover):** `experiments/results/fault_injection_trials.csv`

