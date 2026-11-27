"""Redraw Fig. 1 and Fig. 2 at 300 DPI for IEEEtran two-column layout (Task F)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "docs" / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_fig1_architecture():
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    boxes = [
        (8.5, 1.1, "#EEF4FF", "#3B6FB6", "1. INCOMING REQUEST", r"User Query $q_t$ and Dialogue Context $h_t$"),
        (6.6, 1.1, "#FFF6EB", "#D9822B", "2. LOCAL FEATURE PIPELINE & TRIAGE", r"TF-IDF + Truncated SVD $\rightarrow x_t \in \mathbb{R}^{16}$  |  Fastpath Triage (0.05 ms)"),
        (4.7, 1.1, "#FDECEC", "#C94A4A", "3. OPERATIONAL ELIGIBILITY FILTER", r"Circuit Breakers ($\kappa^{\mathrm{CB}}$), Context ($\kappa^{\mathrm{CTX}}$), Cost Caps ($\kappa^{\mathrm{CAP}}$), Budget ($\kappa^{\mathrm{BUD}}$)"),
        (2.6, 1.1, "#EEF2F7", "#4A607A", "4. DISJOINT LinUCB SELECTION", r"Score $s_{a,t} = x_t^T \hat{\theta}_a + \alpha \sqrt{x_t^T A_a^{-1} x_t}$  (Sherman-Morrison / Discounted Update)"),
        (0.6, 1.1, "#EBF7EE", "#3D8B52", "5. MULTI-TIER EXECUTION & FEEDBACK", r"Google Gemini & Groq APIs (Tiers 1-6)  |  Closed-Loop Reward $r_t$"),
    ]

    for y, h, fc, ec, title, sub in boxes:
        rect = patches.FancyBboxPatch(
            (0.6, y), 8.8, h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(5.0, y + h * 0.66, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1A2433")
        ax.text(5.0, y + h * 0.28, sub, ha="center", va="center", fontsize=9.2, color="#2C3A4B")

    arrows = [
        (8.38, 7.82, None),
        (6.48, 5.92, None),
        (4.58, 3.82, r"Eligible Arms $\mathcal{E}_t$"),
        (2.48, 1.82, r"Selected Tier $a_t$"),
    ]
    for y_top, y_bot, label in arrows:
        ax.annotate(
            "", xy=(5.0, y_bot), xytext=(5.0, y_top),
            arrowprops=dict(arrowstyle="-|>", color="#2B3645", lw=1.6, mutation_scale=13)
        )
        if label:
            ax.text(5.25, (y_top + y_bot) / 2.0, label, ha="left", va="center", fontsize=9.2, fontweight="bold", color="#1F2937")

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_fig2_panels():
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
    })

    # (a) Cumulative Pseudo-Regret
    df_reg = pd.read_csv(RES_DIR / "cumulative_regret.csv")
    fig, ax = plt.subplots(figsize=(4.4, 2.7), dpi=300)
    styles = [
        ("LinUCB-Warm", "#1f77b4", "-", 1.8),
        ("LinUCB-Cold", "#aec7e8", "--", 1.5),
        ("Epsilon-Greedy", "#ff7f0e", ":", 1.6),
        ("Thompson-Sampling", "#2ca02c", "-.", 1.5),
        ("Fixed-T6", "#7f7f7f", ":", 1.5),
        ("Static-Rule", "#d62728", "-", 1.5),
    ]
    for col, color, ls, lw in styles:
        if col in df_reg.columns:
            ax.plot(np.arange(1, len(df_reg) + 1), df_reg[col], label=col, color=color, linestyle=ls, linewidth=lw)
    ax.set_title("(a) Cumulative Pseudo-Regret vs. Reward Oracle", fontweight="bold")
    ax.set_xlabel("Step t (Sequential Requests)")
    ax.set_ylabel("Cumulative Pseudo-Regret")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, ncol=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / "fig1_cumulative_regret.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_cumulative_regret.pdf", bbox_inches="tight")
    plt.close(fig)

    # (b) Pareto Frontier
    df_par = pd.read_csv(RES_DIR / "weight_sensitivity_sweep.csv")
    fig, ax = plt.subplots(figsize=(4.4, 2.7), dpi=300)
    sc = ax.scatter(df_par["total_cost_usd"], df_par["independent_quality"], c=df_par["w_c"], cmap="viridis", s=38, label="Weight Sweep Runs", zorder=3)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Cost Weight (w_c)", fontsize=8.2)
    ax.scatter([0.002820], [0.725], marker="^", color="#d62728", s=65, label="Fixed-T1", zorder=4)
    ax.scatter([0.046995], [0.986], marker="s", color="#800080", s=55, label="Fixed-T6", zorder=4)
    ax.scatter([0.017208], [0.978], marker="D", color="#8c1d18", s=55, label="Static-Rule", zorder=4)
    ax.scatter([0.016857], [0.908], marker="*", color="#0000ff", s=95, label="LinUCB-Warm (Default)", zorder=5)
    ax.set_title("(b) Cost-Quality Pareto Frontier (Weight Sweep)", fontweight="bold")
    ax.set_xlabel("Total Inference Cost (USD / 100 queries)")
    ax.set_ylabel("Simulated Quality Score")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=7.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / "fig2_pareto_frontier.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_pareto_frontier.pdf", bbox_inches="tight")
    plt.close(fig)

    # (c) Category Distribution matching Table IV order
    df_cat = pd.read_csv(RES_DIR / "per_category_tier_shares.csv")
    order = ["greeting", "math", "factual", "coding", "reasoning"]
    df_cat["category"] = pd.Categorical(df_cat["category"], categories=order, ordered=True)
    df_cat = df_cat.sort_values("category")
    cols = ["fastpath", "tier_1", "tier_2", "tier_3", "tier_4", "tier_5", "tier_6"]
    labels = ["Fastpath", "Tier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5", "Tier 6"]
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#8c564b", "#e377c2", "#bcbd22", "#17becf"]

    fig, ax = plt.subplots(figsize=(4.4, 2.7), dpi=300)
    bottom = np.zeros(len(df_cat))
    x = np.arange(len(df_cat))
    for col, lbl, clr in zip(cols, labels, colors):
        vals = df_cat[col].values
        ax.bar(x, vals, bottom=bottom, width=0.55, label=lbl, color=clr)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(["Greeting", "Math", "Factual", "Coding", "Reasoning"])
    ax.set_ylim(0, 105)
    ax.set_title("(c) Tier Dispatch Share by Category (N=1,000)", fontweight="bold")
    ax.set_xlabel("Query Task Category")
    ax.set_ylabel("Dispatched Share (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True, fontsize=7.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / "fig3_category_distribution.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_category_distribution.pdf", bbox_inches="tight")
    plt.close(fig)

    # (d) Drift Adaptation
    df_drift = pd.read_csv(RES_DIR / "drift_discount_recovery.csv")
    fig, ax = plt.subplots(figsize=(4.4, 2.7), dpi=300)
    d_cols = [
        ("gamma=1.0", "LinUCB (gamma=1.00)", "#1f77b4"),
        ("gamma=0.98", "LinUCB (gamma=0.98)", "#ff7f0e"),
        ("gamma=0.95", "LinUCB (gamma=0.95)", "#2ca02c"),
        ("Static-Rule", "Static-Rule (Fixed)", "#d62728"),
    ]
    for col, lbl, clr in d_cols:
        if col in df_drift.columns:
            ax.plot(np.arange(1, len(df_drift) + 1), df_drift[col], label=lbl, color=clr, linewidth=1.6)
    ax.axvline(50, color="#d62728", linestyle="--", linewidth=1.2, label="Drift Injected (t=50)")
    ax.set_title("(d) Cumulative Reward Under Provider Drift (t=50)", fontweight="bold")
    ax.set_xlabel("Step t (Sequential Requests)")
    ax.set_ylabel("Cumulative Reward")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=7.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / "fig4_drift_adaptation.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_drift_adaptation.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_fig1_architecture()
    draw_fig2_panels()
    print("Redrew all figures at 300 dpi.")
