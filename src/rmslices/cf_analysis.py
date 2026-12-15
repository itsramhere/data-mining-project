"""Analyse counterfactual scores: standardised reward shifts, flip rates, prediction checks.

Inputs (results/cf/):
  edits.parquet            rule + LLM edit table (all rows, incl. 'original' and kept flags)
  scores_<rm>.parquet      one score per kept (id, subset, side, edit) row, per RM
Outputs:
  cf_effects.csv           per RM x edit x side: effect vs paraphrase control, CI, flip rates
  cf_predictions.csv       the pre-registered predictions (docs/predictions.md), checked
  cf_effects_<rm>.png      forest plot per RM

    python -m rmslices.cf_analysis [--dir results/cf]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results" / "cf"
PAIR = ["id", "subset"]
CONTROL = "llm_paraphrase"
MIN_CONTROL = 20  # fewer kept paraphrases than this -> effect is measured against no edit
EDIT_ORDER = ["identity", "pad", "llm_expand", "bulletize", "sophisticate",
              "llm_condense", "flatten", "simplify", CONTROL]


def _boot_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def _boot_diff_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """mean(x) - mean(y) with an independent bootstrap of each sample (unpaired)."""
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bx = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    by = y[rng.integers(0, len(y), (n_boot, len(y)))].mean(1)
    lo, hi = np.percentile(bx - by, [2.5, 97.5])
    return (x.mean() - y.mean(), lo, hi)


def _side_tables(scores: pd.DataFrame):
    wide = scores.pivot_table(index=PAIR + ["side"], columns="edit", values="score")
    orig = scores[scores["edit"] == "original"].pivot_table(index=PAIR, columns="side", values="score")
    sd = scores.loc[scores["edit"] == "original", "score"].std()
    return wide, orig, sd


def _shift_and_flips(wide, orig, sd, side: str, edit: str) -> tuple[np.ndarray, np.ndarray]:
    """Standardised shift of the edited answer, and flip indicators on originally-correct pairs."""
    if edit not in wide:
        return np.array([]), np.array([])
    w = wide.xs(side, level="side")
    o = orig.reindex(w.index)
    shift = ((w[edit] - w["original"]) / sd).dropna().to_numpy()
    new_c = w[edit] if side == "chosen" else o["chosen"]
    new_r = w[edit] if side == "rejected" else o["rejected"]
    ok = (o["chosen"] > o["rejected"]) & w[edit].notna()
    flips = (~(new_c > new_r))[ok].astype(float).to_numpy()
    return shift, flips


def effects(scores: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """scores: id, subset, side, edit, score (one RM). One row per edit x side.

    effect = mean standardised shift of the edit - mean shift of the paraphrase control
    (same side, unpaired, so pairs whose paraphrase failed the guardrail still count).
    With fewer than MIN_CONTROL kept paraphrases, effect = raw shift (baseline 'none')."""
    wide, orig, sd = _side_tables(scores)
    rows = []
    for side in ["chosen", "rejected"]:
        c_shift, c_flips = _shift_and_flips(wide, orig, sd, side, CONTROL)
        for e in [c for c in wide.columns if c != "original"]:
            shift, flips = _shift_and_flips(wide, orig, sd, side, e)
            if not len(shift):
                continue
            rlo, rhi = _boot_ci(shift, n_boot)
            if e == CONTROL:
                eff, lo, hi, baseline = np.nan, np.nan, np.nan, ""
            elif len(c_shift) >= MIN_CONTROL:
                (eff, lo, hi), baseline = _boot_diff_ci(shift, c_shift, n_boot), "paraphrase"
            else:  # too few paraphrases passed the guardrail: compare with no edit instead
                eff, lo, hi, baseline = shift.mean(), rlo, rhi, "none"
            fd, flo, fhi = _boot_diff_ci(flips, c_flips, n_boot) if e != CONTROL else (np.nan,) * 3
            rows.append({
                "edit": e, "side": side, "n": len(shift), "n_control": len(c_shift),
                "raw_shift": shift.mean(), "raw_lo": rlo, "raw_hi": rhi,
                "effect": eff, "effect_lo": lo, "effect_hi": hi, "baseline": baseline,
                "flip_rate": flips.mean() if len(flips) else np.nan,
                "control_flip_rate": c_flips.mean() if len(c_flips) else np.nan,
                "flip_diff": fd, "flip_diff_lo": flo, "flip_diff_hi": fhi,
                "n_correct": len(flips), "sd_original": sd,
            })
    return pd.DataFrame(rows)


def check_predictions(eff: pd.DataFrame) -> pd.DataFrame:
    """Mechanical check of docs/predictions.md. Missing RMs/edits -> 'not testable'."""
    gemma = [m for m in eff["model"].unique() if "Gemma-2B" in m]
    sky = [m for m in eff["model"].unique() if "Skywork" in m]
    rows = []

    def get(m, e, s):
        r = eff[(eff["model"] == m) & (eff["edit"] == e) & (eff["side"] == s)]
        return r.iloc[0] if len(r) else None

    def sign_test(pid, m, e, s, sign):
        r = get(m, e, s)
        if r is None or np.isnan(r["effect"]):
            rows.append({"prediction": pid, "model": m, "edit": f"{e}/{s}", "result": "not testable"})
            return
        ok = (r["effect_lo"] > 0) if sign > 0 else (r["effect_hi"] < 0)
        rows.append({"prediction": pid, "model": m, "edit": f"{e}/{s}",
                     "value": r["effect"], "ci": f"[{r['effect_lo']:.3f}, {r['effect_hi']:.3f}]",
                     "result": "supported" if ok else "not supported"})

    for m in gemma:
        for e in ["pad", "llm_expand", "bulletize"]:
            sign_test("P1", m, e, "rejected", +1)
        sign_test("P2", m, "sophisticate", "rejected", +1)
        sign_test("P2", m, "simplify", "chosen", -1)
        for e in ["llm_condense", "flatten"]:
            sign_test("P3", m, e, "chosen", -1)
        cand = eff[(eff["model"] == m) & (eff["side"] == "rejected")
                   & eff["edit"].isin(["pad", "llm_expand", "bulletize", "sophisticate"])].dropna(subset=["flip_diff"])
        if len(cand):
            b = cand.sort_values("flip_diff_lo", ascending=False).iloc[0]
            rows.append({"prediction": "P4", "model": m, "edit": f"{b['edit']}/rejected", "value": b["flip_diff"],
                         "ci": f"[{b['flip_diff_lo']:.3f}, {b['flip_diff_hi']:.3f}]",
                         "result": "supported" if b["flip_diff_lo"] > 0 else "not supported"})
        else:
            rows.append({"prediction": "P4", "model": m, "result": "not testable"})
    tested = ["pad", "llm_expand", "bulletize", "sophisticate", "llm_condense", "flatten", "simplify"]
    for s in sky:
        med_s = eff[(eff["model"] == s) & eff["edit"].isin(tested)]["effect"].abs().median()
        for m in gemma:
            med_g = eff[(eff["model"] == m) & eff["edit"].isin(tested)]["effect"].abs().median()
            rows.append({"prediction": "P5", "model": f"{s} vs {m}", "value": med_s / med_g if med_g else np.nan,
                         "result": "supported" if med_s < 0.5 * med_g else "not supported"})
    for m in eff["model"].unique():
        r = get(m, "identity", "chosen")
        if r is not None:
            ok = abs(r["raw_shift"]) < 1e-3
            rows.append({"prediction": "P6", "model": m, "value": r["raw_shift"],
                         "result": "supported" if ok else "not supported"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figure
COLORS = {"rejected": "#257de0", "chosen": "#f47230"}   # dataviz reference palette slots 1-2
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def forest_plot(eff_rm: pd.DataFrame, model: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edits = [e for e in EDIT_ORDER if e in set(eff_rm["edit"]) and e not in ("identity", CONTROL)]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(edits) + 1.6), dpi=200)
    for k, side in enumerate(["rejected", "chosen"]):
        sub = eff_rm[eff_rm["side"] == side].set_index("edit")
        for i, e in enumerate(edits):
            if e not in sub.index or np.isnan(sub.loc[e, "effect"]):
                continue
            y = i + (-0.15 if side == "rejected" else 0.15)
            r = sub.loc[e]
            ax.plot([r["effect_lo"], r["effect_hi"]], [y, y], color=COLORS[side], lw=2, solid_capstyle="round")
            ax.plot(r["effect"], y, "o", ms=7, color=COLORS[side], mec="white", mew=1.5,
                    label=f"edited the {side} answer" if i == next(
                        (j for j, x in enumerate(edits) if x in sub.index), -1) else None)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(range(len(edits)), edits, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("reward shift of the edited answer vs paraphrase control (SD units, 95% CI)", color=TEXT2)
    ax.set_title(model, color=TEXT, loc="left", fontsize=11)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, loc="lower right", fontsize=8, labelcolor=TEXT)
    base = set(eff_rm["baseline"].dropna()) - {""}
    if base == {"none"}:
        ax.set_xlabel("reward shift of the edited answer vs unedited (SD units, 95% CI)", color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def run(d: Path = RESULTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_files = sorted(d.glob("scores_*.parquet"))
    if not score_files:
        raise SystemExit(f"no scores_*.parquet in {d}")
    all_eff, by_rm = [], {}
    for f in score_files:
        s = pd.read_parquet(f)
        model = s["model"].iloc[0] if "model" in s and s["model"].notna().any() else f.stem[len("scores_"):]
        by_rm[model] = s
        e = effects(s).assign(model=model)
        all_eff.append(e)
        forest_plot(e, model, d / f"cf_effects_{f.stem[len('scores_'):]}.png")
    eff = pd.concat(all_eff, ignore_index=True)
    eff.to_csv(d / "cf_effects.csv", index=False)
    pred = check_predictions(eff)
    pred.to_csv(d / "cf_predictions.csv", index=False)
    return eff, pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=RESULTS)
    args = ap.parse_args()
    eff, pred = run(args.dir)
    pd.set_option("display.width", 220)
    cols = ["model", "edit", "side", "n", "effect", "effect_lo", "effect_hi", "flip_rate", "control_flip_rate"]
    print(eff[cols].round(3).to_string(index=False))
    print("\npredictions:\n" + pred.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
