"""Subgroup discovery on reward-model errors (own beam search, binary target, WRAcc).

A slice is a conjunction of conditions on discretised pair features, e.g.
    d_words > 120  AND  c_bullets == 0
The target is `error` (RM ranked the rejected answer at least as high as the chosen one).

Statistical protocol (kill test):
  * discovery / holdout split by pair, stratified by RewardBench subset
  * mine on discovery, re-measure every slice on holdout
  * one-sided binomial test on holdout, Benjamini-Hochberg over the reported slices
  * "subset-adjusted excess": observed error minus the error expected from the slice's
    subset mix, so slices that merely re-discover a benchmark subset are visible as such.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .data import DATA_DIR, DEFAULT_MODELS, KEY, build_pairs, load_bench
from .features import pair_features

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
EXCLUDE = {"id", "subset"}


@dataclass(frozen=True)
class Cond:
    feature: str
    op: str  # "<=", ">", "=="
    value: float

    def mask(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.feature].to_numpy()
        if self.op == "<=":
            return x <= self.value
        if self.op == ">":
            return x > self.value
        return x == self.value

    def __str__(self) -> str:
        v = int(self.value) if float(self.value).is_integer() else round(self.value, 3)
        return f"{self.feature} {self.op} {v}"


def make_conditions(feats: pd.DataFrame, n_bins: int = 5) -> list[Cond]:
    """Binary columns -> ==0 / ==1; numeric columns -> <= q / > q at quantile cut points."""
    conds: list[Cond] = []
    for col in feats.columns:
        if col in EXCLUDE:
            continue
        x = feats[col]
        vals = np.unique(x.dropna())
        if len(vals) <= 1:
            continue
        if len(vals) == 2:
            conds += [Cond(col, "==", float(v)) for v in vals]
            continue
        cuts = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
        for q in cuts:
            if (x <= q).all() or (x > q).all():
                continue
            conds += [Cond(col, "<=", float(q)), Cond(col, ">", float(q))]
    return conds


def wracc(mask: np.ndarray, y: np.ndarray) -> float:
    n = mask.sum()
    if n == 0:
        return -np.inf
    return n / len(y) * (y[mask].mean() - y.mean())


def beam_search(feats: pd.DataFrame, y: np.ndarray, conds: list[Cond], depth: int = 2,
                beam_width: int = 30, min_support: int = 30, top_k: int = 20) -> list[tuple]:
    masks = {c: c.mask(feats) for c in conds}
    beam: list[tuple[tuple[Cond, ...], np.ndarray]] = [((), np.ones(len(y), bool))]
    seen: dict[frozenset, tuple] = {}
    for _ in range(depth):
        cand = []
        for rule, m in beam:
            used = {c.feature for c in rule}
            for c in conds:
                if c.feature in used:
                    continue
                key = frozenset(rule + (c,))
                if key in seen:
                    continue
                nm = m & masks[c]
                if nm.sum() < min_support:
                    continue
                q = wracc(nm, y)
                seen[key] = (rule + (c,), nm, q)
                cand.append((q, rule + (c,), nm))
        cand.sort(key=lambda t: t[0], reverse=True)
        beam = [(r, m) for _, r, m in cand[:beam_width]]
    ranked = sorted(seen.values(), key=lambda t: t[2], reverse=True)
    # greedy cover-redundancy filter: drop slices whose cover overlaps a kept one > 80%
    kept: list[tuple] = []
    for rule, m, q in ranked:
        if q <= 0:
            break
        if any((m & km).sum() / min(m.sum(), km.sum()) > 0.8 for _, km, _ in kept):
            continue
        kept.append((rule, m, q))
        if len(kept) >= top_k:
            break
    return kept


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    run = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        run = min(run, p[i] * n / k)
        adj[i] = run
    return adj


def stratified_split(feats: pd.DataFrame, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    disc = np.zeros(len(feats), bool)
    for _, idx in feats.groupby("subset").indices.items():
        idx = rng.permutation(idx)
        disc[idx[: len(idx) // 2]] = True
    return disc


def mine_model(feats: pd.DataFrame, labels: pd.DataFrame, depth: int = 2, min_support: int = 30,
               seed: int = 0, shuffle_labels: bool = False) -> pd.DataFrame:
    df = feats.merge(labels[KEY + ["error"]], on=KEY, how="inner", validate="one_to_one")
    y = df["error"].to_numpy().astype(float)
    if shuffle_labels:
        y = np.random.default_rng(seed + 1).permutation(y)
    X = df[feats.columns]
    disc = stratified_split(X, seed)
    conds = make_conditions(X[disc])
    found = beam_search(X[disc].reset_index(drop=True), y[disc], conds, depth=depth, min_support=min_support)

    hold = X[~disc].reset_index(drop=True)
    yh = y[~disc]
    sub_rate = pd.Series(y).groupby(X["subset"].values).mean()  # per-subset error (all data)
    exp_h = hold["subset"].map(sub_rate).to_numpy()
    base_h = yh.mean()
    rows = []
    for rule, m_d, q in found:
        m_h = np.logical_and.reduce([c.mask(hold) for c in rule])
        n_h, k_h = int(m_h.sum()), int(yh[m_h].sum())
        p = binomtest(k_h, n_h, base_h, alternative="greater").pvalue if n_h else 1.0
        top_sub = hold.loc[m_h, "subset"].value_counts(normalize=True)
        rows.append({
            "slice": " AND ".join(map(str, rule)),
            "wracc_disc": q,
            "n_disc": int(m_d.sum()),
            "err_disc": y[disc][m_d].mean(),
            "n_hold": n_h,
            "err_hold": k_h / n_h if n_h else np.nan,
            "base_err_hold": base_h,
            "subset_expected_err_hold": exp_h[m_h].mean() if n_h else np.nan,
            "p_hold": p,
            "top_subset": f"{top_sub.index[0]} ({top_sub.iloc[0]:.0%})" if n_h else "",
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = bh(out["p_hold"].to_numpy())
        out["excess_vs_subset_mix"] = out["err_hold"] - out["subset_expected_err_hold"]
        out["acc_drop_pts"] = 100 * (out["err_hold"] - out["base_err_hold"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Kill test: mine RM error slices with holdout validation.")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS[:3] + DEFAULT_MODELS[5:])
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--min-support", type=int, default=30)
    ap.add_argument("--shuffle-labels", action="store_true", help="null control: permute error labels")
    args = ap.parse_args()

    cache = DATA_DIR / "features.parquet"
    if cache.exists():
        feats = pd.read_parquet(cache)
    else:
        feats = pair_features(load_bench())
        feats.to_parquet(cache)
    pairs = build_pairs(args.models)
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    for m, lab in pairs.groupby("model"):
        res = mine_model(feats, lab, depth=args.depth, min_support=args.min_support,
                         shuffle_labels=args.shuffle_labels)
        tag = m.replace("/", "__") + ("_SHUFFLED" if args.shuffle_labels else "")
        res.to_csv(RESULTS_DIR / f"slices_{tag}.csv", index=False)
        sig = res[res["q_bh"] < 0.05] if len(res) else res
        print(f"\n=== {m}  (base accuracy {1 - lab['error'].mean():.3f}; "
              f"{len(sig)}/{len(res)} slices significant on holdout at BH q<0.05)")
        if len(res):
            cols = ["slice", "n_hold", "acc_drop_pts", "excess_vs_subset_mix", "q_bh", "top_subset"]
            print(res.sort_values("q_bh")[cols].head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
