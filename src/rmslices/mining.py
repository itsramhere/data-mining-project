"""Subgroup discovery on reward-model errors (own beam search over conjunctions).

A slice is a conjunction of conditions on discretised pair features, e.g.
    d_words <= -7  AND  topic == t6:story/movie/sentence
The target is `error` (the RM ranked the rejected answer at least as high as the chosen one).

Quality functions (a = generality exponent, default 0.5; a = 1 gives WRAcc)
  global    (n/N)^a * (error rate in slice - overall error rate)
  adjusted  (n/N)^a * mean(error - p_subset)                          (default)
            where p_subset is the RM's error rate in the pair's RewardBench subset, so
            slices that only re-discover a benchmark subset (e.g. "math-prm") score ~0.
  With a = 1 the quality cannot tell a slice from a superset that only adds average rows,
  so broad supersets win; a = 0.5 (proportional to a z-score) recovers planted slices far
  more often (docs/ablation.md).

Statistical protocol
  * 50/50 discovery/holdout split by pair, stratified by subset
  * mine on discovery only; p_subset for the search is estimated on discovery only
  * holdout test: StratTest, a stratified hypergeometric test that conditions on each
    subset's holdout error count (adjusted), or a binomial test against the base rate (global)
  * Benjamini-Hochberg over the reported slices; significant = q < 0.05, excess > 0, n_hold >= 15
  * null controls: --shuffle-labels (global) and --shuffle-within-subset (keeps subset rates)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

from .data import DATA_DIR, DEFAULT_MODELS, KEY, build_pairs, load_bench
from .features import build_features

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
EXCLUDE = {"id", "subset"}
DEFAULT_A = 0.5  # generality exponent of the quality; 1.0 = WRAcc (see docs/ablation.md)
MIN_HOLD = 15    # a slice needs >= 15 holdout pairs to count as significant


@dataclass(frozen=True)
class Cond:
    feature: str
    op: str  # "<=", ">", "=="
    value: object

    def mask(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.feature].to_numpy()
        if self.op == "<=":
            return x <= self.value
        if self.op == ">":
            return x > self.value
        return x == self.value

    def __str__(self) -> str:
        v = self.value
        if isinstance(v, float):
            v = int(v) if v.is_integer() else round(v, 3)
        return f"{self.feature} {self.op} {v}"

    @classmethod
    def parse(cls, text: str) -> "Cond":
        """Inverse of __str__ (numeric thresholds are rounded to 3 decimals there)."""
        feat, op, val = text.strip().split(" ", 2)
        try:
            v: object = float(val)
        except ValueError:
            v = val
        return cls(feat, op, v)


def parse_rule(slice_name: str) -> tuple[Cond, ...]:
    return tuple(Cond.parse(part) for part in slice_name.split(" AND "))


def make_conditions(feats: pd.DataFrame, n_bins: int = 5) -> list[Cond]:
    """Categorical -> ==value; binary -> ==0/==1; numeric -> <=q / >q at quantile cut points."""
    conds: list[Cond] = []
    for col in feats.columns:
        if col in EXCLUDE:
            continue
        x = feats[col]
        if x.dtype == object or isinstance(x.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(x):
            conds += [Cond(col, "==", v) for v in sorted(x.dropna().unique())]
            continue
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


def beam_search(feats: pd.DataFrame, y: np.ndarray, conds: list[Cond], depth: int = 2,
                beam_width: int = 30, min_support: int = 30, top_k: int = 20,
                baseline: np.ndarray | None = None, max_overlap: float = 0.8,
                a: float = 1.0) -> list[tuple]:
    """Return [(rule, mask, quality)] for the top_k non-redundant slices.

    quality = (n/N)^a * mean(y - baseline) over the slice; baseline defaults to the global mean.
    a = 1 is WRAcc; a = 0.5 is proportional to a z-score and favours smaller, sharper slices
    (WRAcc ties a slice with any superset that adds only average rows). Pass per-row expected
    error (e.g. subset rates) for the adjusted quality.
    """
    resid = y - (np.full(len(y), y.mean()) if baseline is None else baseline)
    N = len(y)
    masks = {c: c.mask(feats) for c in conds}
    beam: list[tuple[tuple[Cond, ...], np.ndarray]] = [((), np.ones(N, bool))]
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
                n = nm.sum()
                if n < min_support:
                    continue
                q = resid[nm].sum() / N if a == 1.0 else (n / N) ** a * resid[nm].mean()
                seen[key] = (rule + (c,), nm, q)
                cand.append((q, rule + (c,), nm))
        cand.sort(key=lambda t: t[0], reverse=True)
        beam = [(r, m) for _, r, m in cand[:beam_width]]
    ranked = sorted(seen.values(), key=lambda t: t[2], reverse=True)
    kept: list[tuple] = []
    for rule, m, q in ranked:  # greedy cover-redundancy filter
        if q <= 0:
            break
        if any((m & km).sum() / min(m.sum(), km.sum()) > max_overlap for _, km, _ in kept):
            continue
        kept.append((rule, m, q))
        if len(kept) >= top_k:
            break
    return kept


class StratTest:
    """One-sided test that a slice has more errors than expected from its subset mix.

    Conditions on each subset's holdout error count (the Cochran-Mantel-Haenszel /
    stratified hypergeometric null): within subset s with N_s pairs and K_s errors, a slice
    taking n_s pairs expects n_s K_s / N_s errors, with hypergeometric variance. Expected rates
    come from the same data, not from the discovery half: plugging in discovery-estimated rates
    ignores their sampling error, which inflates false positives for large slices (shown by the
    delta = 0 runs of the planted benchmark). NaN labels (pairs a model did not score) are dropped.
    """

    def __init__(self, y: np.ndarray, strata: np.ndarray):
        y = np.asarray(y, float)
        self.valid = ~np.isnan(y)
        self.y = np.where(self.valid, y, 0.0)
        self.codes, uniq = pd.factorize(pd.Series(strata), sort=True)
        S = len(uniq)
        self.N = np.bincount(self.codes, weights=self.valid, minlength=S)
        self.K = np.bincount(self.codes, weights=self.y, minlength=S)
        self.rate = np.divide(self.K, self.N, out=np.zeros(S), where=self.N > 0)

    def __call__(self, mask: np.ndarray) -> dict:
        m = np.asarray(mask, bool) & self.valid
        S = len(self.N)
        n = np.bincount(self.codes[m], minlength=S).astype(float)
        obs = float(self.y[m].sum())
        exp = float((n * self.rate).sum())
        fpc = np.divide(self.N - n, self.N - 1, out=np.zeros(S), where=self.N > 1)
        var = float((n * self.rate * (1 - self.rate) * fpc).sum())
        k = int(n.sum())
        z = (obs - exp) / np.sqrt(var) if var > 0 else 0.0
        return {"n": k, "obs": obs, "expected": exp, "excess_pts": 100 * (obs - exp) / max(k, 1),
                "p": float(norm.sf(z)) if k else 1.0}


def wracc(mask: np.ndarray, y: np.ndarray) -> float:
    n = mask.sum()
    return -np.inf if n == 0 else n / len(y) * (y[mask].mean() - y.mean())


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    run = 1.0
    for rank, i in enumerate(order[::-1]):
        run = min(run, p[i] * n / (n - rank))
        adj[i] = run
    return adj


def stratified_split(feats: pd.DataFrame, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    disc = np.zeros(len(feats), bool)
    for _, idx in feats.groupby("subset").indices.items():
        idx = rng.permutation(idx)
        disc[idx[: len(idx) // 2]] = True
    return disc


def _shuffle_within(y: np.ndarray, groups: np.ndarray, rng) -> np.ndarray:
    y = y.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        y[idx] = rng.permutation(y[idx])
    return y


def mine_model(feats: pd.DataFrame, labels: pd.DataFrame, depth: int = 2, min_support: int = 30,
               seed: int = 0, quality: str = "adjusted", null: str | None = None,
               top_k: int = 20, a: float = DEFAULT_A, n_bins: int = 5) -> pd.DataFrame:
    df = feats.merge(labels[KEY + ["error"]], on=KEY, how="inner", validate="one_to_one")
    y = df["error"].to_numpy().astype(float)
    X = df[feats.columns]
    rng = np.random.default_rng(seed + 1)
    if null == "global":
        y = rng.permutation(y)
    elif null == "within_subset":
        y = _shuffle_within(y, X["subset"].to_numpy(), rng)

    disc = stratified_split(X, seed)
    Xd, yd = X[disc].reset_index(drop=True), y[disc]
    Xh, yh = X[~disc].reset_index(drop=True), y[~disc]
    sub_rate = pd.Series(yd).groupby(Xd["subset"].values).mean()  # discovery-only estimate
    pd_ = Xd["subset"].map(sub_rate).to_numpy()
    test = StratTest(yh, Xh["subset"].to_numpy())  # holdout test conditions on holdout subset rates

    found = beam_search(Xd, yd, make_conditions(Xd, n_bins), depth=depth, min_support=min_support,
                        top_k=top_k, baseline=pd_ if quality == "adjusted" else None, a=a)
    base_h = yh.mean()
    rows = []
    for rule, m_d, q in found:
        m_h = np.logical_and.reduce([c.mask(Xh) for c in rule])
        n_h = int(m_h.sum())
        if n_h == 0:
            p = 1.0
        elif quality == "adjusted":
            t = test(m_h)
            p = t["p"]
        else:
            p = binomtest(int(yh[m_h].sum()), n_h, base_h, alternative="greater").pvalue
        top_sub = Xh.loc[m_h, "subset"].value_counts(normalize=True)
        rule = tuple(sorted(rule, key=str))  # canonical order: "A AND B" == "B AND A"
        rows.append({
            "_rule": rule,
            "slice": " AND ".join(map(str, rule)),
            "rule_len": len(rule),
            "quality_disc": q,
            "n_disc": int(m_d.sum()),
            "err_disc": yd[m_d].mean(),
            "n_hold": n_h,
            "err_hold": yh[m_h].mean() if n_h else np.nan,
            "base_err_hold": base_h,
            "subset_expected_err_hold": test(m_h)["expected"] / n_h if n_h else np.nan,
            "p_hold": p,
            "n_subsets": int((top_sub > 0.05).sum()) if n_h else 0,
            "top_subset": f"{top_sub.index[0]} ({top_sub.iloc[0]:.0%})" if n_h else "",
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = bh(out["p_hold"].to_numpy())
        out["acc_drop_pts"] = 100 * (out["err_hold"] - out["base_err_hold"])
        out["excess_pts"] = 100 * (out["err_hold"] - out["subset_expected_err_hold"])
        out["significant"] = (out["q_bh"] < 0.05) & (out["excess_pts"] > 0) & (out["n_hold"] >= MIN_HOLD)
    return out


def load_features(with_embeddings: bool = True) -> pd.DataFrame:
    cache = DATA_DIR / ("features_emb.parquet" if with_embeddings else "features.parquet")
    if cache.exists():
        return pd.read_parquet(cache)
    f = build_features(load_bench(), with_embeddings=with_embeddings)
    f.to_parquet(cache)
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine RM error slices with holdout validation.")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS[:3] + DEFAULT_MODELS[5:])
    ap.add_argument("--quality", choices=["adjusted", "global"], default="adjusted")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--min-support", type=int, default=30)
    ap.add_argument("--a", type=float, default=DEFAULT_A, help="generality exponent (1 = WRAcc)")
    ap.add_argument("--n-bins", type=int, default=5, help="quantile bins per numeric feature")
    ap.add_argument("--no-embeddings", action="store_true")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--shuffle-labels", action="store_true", help="null: permute error labels globally")
    g.add_argument("--shuffle-within-subset", action="store_true", help="null: permute within each subset")
    args = ap.parse_args()

    null = "global" if args.shuffle_labels else "within_subset" if args.shuffle_within_subset else None
    feats = load_features(not args.no_embeddings)
    pairs = build_pairs(args.models)
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    for m, lab in pairs.groupby("model"):
        res = mine_model(feats, lab, depth=args.depth, min_support=args.min_support,
                         quality=args.quality, null=null, a=args.a, n_bins=args.n_bins)
        tag = (m.replace("/", "__") + f"_{args.quality}" + ("" if args.a == DEFAULT_A else f"_a{args.a:g}")
               + (f"_NULL-{null}" if null else ""))
        res.drop(columns="_rule", errors="ignore").to_csv(RESULTS_DIR / f"slices_{tag}.csv", index=False)
        n_sig = int(res["significant"].sum()) if len(res) else 0
        print(f"\n=== {m}  [{args.quality}, a={args.a:g}{', null=' + null if null else ''}]  base acc "
              f"{1 - lab['error'].mean():.3f}; {n_sig}/{len(res)} slices significant on holdout "
              f"(BH q<0.05, excess > 0, n_hold >= {MIN_HOLD})")
        if len(res):
            cols = ["slice", "n_hold", "acc_drop_pts", "excess_pts", "q_bh", "top_subset"]
            print(res.sort_values("q_bh")[cols].head(6).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
