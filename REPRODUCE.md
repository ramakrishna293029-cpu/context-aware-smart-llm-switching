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
  - Bundled portable TinyTeX toolchain in `bin/TinyTeX/bin/windows/` (pdfTeX 3.141592653-2.6-1.40.29, TeX Live 2026, BibTeX 0.99e).
  - Alternatively, compile using native `pdflatex` or on Overleaf using `main.tex`, `references.bib`, `IEEEtran.cls`, and `IEEEtran.bst`.

---

## 2. Experimental Reproduction Steps

### Step 1: Benchmark Dataset Synthesis & Leakage Verification
Generate the 100-query multi-domain primary benchmark and the 60-query held-out evaluation dataset with automated leakage checking:
```bash
python experiments/dataset.py
```
*Outputs:*
- `results/benchmark_dataset.json` (100 queries across 5 balanced categories)
- `results/heldout_dataset.json` (60 queries across 5 balanced categories)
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

*Key Outputs in `/results`:*
- `summary_baseline_comparison.csv`: Aggregate means, standard deviations, and 95% confidence intervals across seeds 42–51.
- `significance_tests.json`: Paired Wilcoxon signed-rank and bootstrap tests ($p = 1.95 \times 10^{-3}$ vs Fixed-T6 and vs LinUCB-Cold).
- `heldout_evaluation_results.csv`: Generalization metrics on unseen held-out traffic across all 12 baselines.
- `fault_injection_trials.csv`: Circuit breaker 60-trial verification logs (trip on 2 failures in 100% of trials, $0.0012\text{ ms}$ rejection).
- `per_category_tier_shares.csv`: Category vs tier dispatch shares summing to 100.0%.
- `drift_summary_table.csv` & `drift_discount_recovery.csv`: Adaptation recovery curves for discount factors $\gamma \in \{0.95, 0.98, 1.0\}$.
- `weight_sensitivity_sweep.csv`: 19-point Pareto frontier sweep across cost penalty weights $w_c \in [0.10, 0.50]$.

### Step 3: Publication-Quality Figure Generation
Vector PDF and high-resolution (300 dpi) PNG figures in `results/` and `figures/`:
- `figures/fig1_architecture.pdf` / `figures/fig1_architecture.png`: Vector system architecture diagram (Times New Roman, all text $\ge 8.0\text{ pt}$).
- `figures/fig1_cumulative_regret.pdf` / `figures/fig1_cumulative_regret.png`: Cumulative pseudo-regret vs Empirical Reward Oracle.
- `figures/fig2_pareto_frontier.pdf` / `figures/fig2_pareto_frontier.png`: Cost-quality Pareto frontier sweep.
- `figures/fig3_category_distribution.pdf` / `figures/fig3_category_distribution.png`: Per-category tier allocation distribution.
- `figures/fig4_drift_adaptation.pdf` / `figures/fig4_drift_adaptation.png`: Provider degradation adaptation curves.

---

## 3. Manuscript Compilation & Artifact Verification

### Step 4: LaTeX PDF Build
Compile `main.tex` using the bundled TinyTeX compiler or system pdflatex:
```powershell
& ".\bin\TinyTeX\bin\windows\pdflatex.exe" -interaction=nonstopmode main.tex
& ".\bin\TinyTeX\bin\windows\bibtex.exe" main
& ".\bin\TinyTeX\bin\windows\pdflatex.exe" -interaction=nonstopmode main.tex
& ".\bin\TinyTeX\bin\windows\pdflatex.exe" -interaction=nonstopmode main.tex
```
*Verification:*
- Target page count: **exactly 6 pages**.
- Overfull hboxes: **0 detected**.

### Step 5: Word (.docx) Build & Desktop Synchronization
Generate the corresponding Word document and copy both artifacts to Desktop `Stuff`:
```bash
python scratch/build_final_conference_docx.py
```
This automatically updates `Design Project Conference Paper.docx` and synchronizes all deliverables to `OneDrive\Desktop\Stuff` and `Desktop\Stuff`.

---

## 4. Empirical Data Traceability Matrix

Every result cited in `main.tex`, `main.pdf`, and `Design Project Conference Paper.docx` maps directly to verified data files:
- **LinUCB-Warm Cost (\$0.016857 $\pm$ 0.000645):** `results/summary_baseline_comparison.csv`
- **LinUCB-Warm Cost Savings (64.13% vs Fixed-T6):** `results/summary_baseline_comparison.csv`
- **LinUCB-Warm P50 Latency (254.6 $\pm$ 7.0 ms, 63.93% reduction):** `results/summary_baseline_comparison.csv`
- **LinUCB-Warm Independent Quality (0.908 $\pm$ 0.005):** `results/summary_baseline_comparison.csv`
- **LinUCB-Warm Fastpath-OFF Savings (60.82%):** `results/summary_baseline_comparison.csv`
- **LinUCB-Cold Cost (\$0.009978, 78.77% savings, 0.877 quality):** `results/summary_baseline_comparison.csv`
- **Warm-Start Quality Boost (+3.09 percentage points vs Cold):** Calculated from Cold vs Warm in `summary_baseline_comparison.csv`
- **Held-Out State-Carried Cost (\$0.007363 $\pm$ 0.000808, 72.98% savings, 232.7 ms latency):** `results/heldout_evaluation_results.csv`
- **Held-Out Fresh-Priors Cost (\$0.010642, 60.95% savings, 0.919 quality):** `results/heldout_evaluation_results.csv`
- **Wilcoxon Significance vs Fixed-T6 ($W = 0.0, p = 1.95 \times 10^{-3}$):** `results/significance_tests.json`
- **Wilcoxon Significance vs LinUCB-Cold ($W = 0.0, p = 1.95 \times 10^{-3}$):** `results/significance_tests.json`
- **Drift Adaptation ($\gamma=0.95$, post-drift reward 0.2631, total 34.18):** `results/drift_summary_table.csv`
- **Fault Injection (Trip in 2 fails, 0.0012 ms rejection, 2.04 ms failover):** `results/fault_injection_trials.csv`
