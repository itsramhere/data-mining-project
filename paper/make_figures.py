"""Build the paper's figures from the committed result CSVs (run from the repo root)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

R = Path("results")
OUT = Path("paper/figures")
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 8, "font.family": "serif", "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def slices_vs_acc():
    pm = pd.read_csv(R / "crossmodel/per_model.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    ax.scatter(pm.base_acc, pm.n_sig_slices, s=18, color=BLUE, edgecolor="white", linewidth=0.8)
    for name, lab, dx, dy in [("weqweasdas/RM-Gemma-2B", "RM-Gemma-2B", -0.01, -6.0),
                              ("Ray2333/GRM-Gemma-2B-rewardmodel-ft", "GRM-Gemma-2B", -0.13, 3.5),
                              ("Skywork/Skywork-Reward-Llama-3.1-8B", "Skywork-8B", -0.01, 7.0),
                              ("OpenAssistant/reward-model-deberta-v3-large-v2", "DeBERTa-v3", 0.012, -5.0)]:
        r = pm[pm.model == name].iloc[0]
        ax.annotate(lab, (r.base_acc, r.n_sig_slices), (r.base_acc + dx, r.n_sig_slices + dy),
                    fontsize=6.5, color=INK, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.set_xlabel("RewardBench accuracy (filtered, all subsets)")
    ax.set_ylabel("significant slices (of 20)")
    ax.set_ylim(-1, 21.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "slices_vs_acc.pdf")


def replication():
    r = pd.read_csv(R / "prefsets/family_replication.csv")
    rho = spearmanr(r.rb_frac_models, r.pref_frac_models).statistic
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.scatter(r.rb_frac_models, r.pref_frac_models, s=12, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
    ax.text(0.02, 0.93, f"230 families, Spearman $\\rho$ = {rho:.2f}", transform=ax.transAxes, fontsize=7, color=INK)
    ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.9)
    ax.set_xlabel("fraction of 105 RMs failing it on RewardBench")
    ax.set_ylabel("fraction of 79 RMs failing\nit on pref-test-sets")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "replication.pdf")


def forest():
    e = pd.read_csv(R / "cf/cf_effects.csv")
    order = ["pad", "sophisticate", "simplify", "bulletize", "flatten", "llm_condense", "llm_expand"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k, (side, col, mk, off) in enumerate([("chosen", BLUE, "o", -0.17), ("rejected", ORANGE, "^", 0.17)]):
        d = e[e.side == side].set_index("edit").loc[order]
        y = [i + off for i in range(len(order))]
        ax.errorbar(d.raw_shift, y, xerr=[d.raw_shift - d.raw_lo, d.raw_hi - d.raw_shift], fmt=mk,
                    ms=4.5, color=col, mec="white", mew=0.6, elinewidth=1.2, capsize=0,
                    label=f"{side} answer edited")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(order)), order, fontfamily="monospace", fontsize=7)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("reward shift: edited $-$ original (SD units)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5, handletextpad=0.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "cf_grm.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    slices_vs_acc(); replication(); forest()
