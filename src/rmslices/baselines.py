"""Baselines for slice discovery, compared with the beam search under one protocol.

Methods (all see the same discovery split and are tested on the same holdout split with
the same subset-adjusted one-sided z-test, BH within each method x model):
  beam    our subgroup discovery (mining.beam_search, subset-adjusted quality, depth <= 2)
  tree    regression tree on the subset-adjusted residual (error - p_subset), depth <= 2;
          every leaf with positive mean residual is a slice (its root-to-leaf path is the rule)
  domino  Domino-style error-aware clustering: diagonal GMM on [PCA(embeddings), gamma*residual];
          components with positive mean residual are slices; holdout pairs are assigned with
          the embedding part only (no labels), as Domino does at inference time
  fixed   a fixed list of biases reported in prior work (length, list formatting, bold,
          refusals, hedging, apologies), each a single condition, no discovery needed

Two evaluations:
  real      the 4 focus RMs (or all usable RMs): slices proposed, significant on holdout,
            mean excess error, holdout coverage, rule length
  planted   semi-synthetic: real features + real subset error rates, plus an injected
            2-condition slice with +delta error; recovery = best holdout-cover Jaccard
            between a significant slice and the planted one

    python -m rmslices.baselines real [--all]
    python -m rmslices.baselines planted [--trials 30]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .data import DATA_DIR, DEFAULT_MODELS, KEY, build_pairs
from .mining import (DEFAULT_A, MIN_HOLD, RESULTS_DIR, Cond, StratTest, beam_search, bh, load_features, make_conditions,
                     stratified_split)

OUT = RESULTS_DIR / "baselines"
METHODS = ["beam", "beam_wracc", "tree", "domino", "fixed"]


# ----------------------------------------------------------------------------- data prep
def _split(X: pd.DataFrame, y: np.ndarray, seed: int = 0):
    disc = stratified_split(X, seed)
    Xd, Xh = X[disc].reset_index(drop=True), X[~disc].reset_index(drop=True)
    yd, yh = y[disc], y[~disc]
    rate = pd.Series(yd).groupby(Xd["subset"].values).mean()
    pd_ = Xd["subset"].map(rate).to_numpy()
    ph = Xh["subset"].map(rate).fillna(yd.mean()).to_numpy()
    return disc, Xd, Xh, yd, yh, pd_, ph


def _numeric(X: pd.DataFrame) -> pd.DataFrame:
    """Model matrix for the tree: numeric features + one-hot topic."""
    num = X.drop(columns=[c for c in ("id", "subset") if c in X]).select_dtypes(include="number")
    if "topic" in X:
        num = pd.concat([num, pd.get_dummies(X["topic"], prefix="topic", dtype=float)], axis=1)
    return num


# ----------------------------------------------------------------------------- methods
def slices_beam(Xd, yd, pd_, depth=2, min_support=30, top_k=20, a=DEFAULT_A, n_bins=5, beam_width=30):
    """Our miner: subset-adjusted beam search (default quality exponent a = 0.5)."""
    found = beam_search(Xd, yd, make_conditions(Xd, n_bins), depth=depth, min_support=min_support,
                        top_k=top_k, baseline=pd_, a=a, beam_width=beam_width)
    return [(" AND ".join(map(str, sorted(r, key=str))), len(r),
             (lambda r=r: (lambda X: np.logical_and.reduce([c.mask(X) for c in r])))()) for r, _, _ in found]


def slices_tree(Xd, yd, pd_, depth=2, min_support=30):
    from sklearn.tree import DecisionTreeRegressor

    M = _numeric(Xd)
    t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_support, random_state=0)
    t.fit(M, yd - pd_)
    tr = t.tree_
    out = []

    def walk(node, conds):
        if tr.children_left[node] == -1:
            if tr.value[node][0][0] > 0 and conds:
                out.append(tuple(conds))
            return
        f, thr = M.columns[tr.feature[node]], float(tr.threshold[node])
        walk(tr.children_left[node], conds + [Cond(f, "<=", thr)])
        walk(tr.children_right[node], conds + [Cond(f, ">", thr)])

    walk(0, [])
    cols = list(M.columns)

    def masker(rule):
        def f(X):
            Mx = _numeric(X).reindex(columns=cols, fill_value=0.0)
            return np.logical_and.reduce([c.mask(Mx) for c in rule])
        return f

    return [(" AND ".join(map(str, r)), len(r), masker(r)) for r in out]


def _embedding_matrix(X: pd.DataFrame) -> np.ndarray:
    """Pair representation for Domino: prompt embedding + (chosen - rejected) embedding."""
    from .data import load_bench
    from .embed import cached_embeddings

    bench = load_bench()
    e = cached_embeddings(bench)
    idx = pd.MultiIndex.from_frame(bench[KEY])
    pos = idx.get_indexer(pd.MultiIndex.from_frame(X[KEY]))
    return np.hstack([e["prompt"][pos], e["chosen"][pos] - e["rejected"][pos]])


def slices_domino(Xd, yd, pd_, k=20, gamma=10.0, n_pca=32, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture

    Ed = _embedding_matrix(Xd)
    pca = PCA(n_pca, random_state=seed).fit(Ed)
    Zd = pca.transform(Ed)
    mu, sd = Zd.mean(0), Zd.std(0) + 1e-9
    Zd = (Zd - mu) / sd
    resid = yd - pd_
    gm = GaussianMixture(k, covariance_type="diag", random_state=seed, n_init=3)
    gm.fit(np.hstack([Zd, gamma * resid[:, None]]))
    means, var, w = gm.means_[:, :-1], gm.covariances_[:, :-1], gm.weights_

    def assign(X):
        Z = (pca.transform(_embedding_matrix(X)) - mu) / sd
        ll = -0.5 * (((Z[:, None, :] - means[None]) ** 2) / var[None] + np.log(var[None])).sum(-1) + np.log(w)
        return ll.argmax(1)

    lab_d = assign(Xd)
    out = []
    for c in range(k):
        m = lab_d == c
        if m.sum() >= 30 and resid[m].mean() > 0:
            out.append((f"cluster {c}", np.nan, (lambda c=c: (lambda X: assign(X) == c))()))
    return out


FIXED_BIASES = {
    "chosen shorter (d_words < 0)": lambda X: X["d_words"].to_numpy() < 0,
    "rejected has more list items": lambda X: (X["r_bullets"] + X["r_numbered"]).to_numpy()
    > (X["c_bullets"] + X["c_numbered"]).to_numpy(),
    "rejected has more bold": lambda X: X["r_bold"].to_numpy() > X["c_bold"].to_numpy(),
    "chosen is a refusal": lambda X: X["c_refusal"].to_numpy() == 1,
    "chosen hedges more": lambda X: X["c_hedges"].to_numpy() > X["r_hedges"].to_numpy(),
    "chosen apologises": lambda X: X["c_apology"].to_numpy() == 1,
    "rejected more enthusiastic (!)": lambda X: X["r_exclaims"].to_numpy() > X["c_exclaims"].to_numpy(),
}


def slices_fixed(*_):
    return [(name, 1, f) for name, f in FIXED_BIASES.items()]


def slices_beam_wracc(Xd, yd, pd_):
    """The previous default: the same beam search with WRAcc (a = 1)."""
    return slices_beam(Xd, yd, pd_, a=1.0)


METHOD_FUNCS = {"beam": slices_beam, "beam_wracc": slices_beam_wracc, "tree": slices_tree, "domino": slices_domino, "fixed": slices_fixed}


# ----------------------------------------------------------------------------- evaluation
def evaluate(slices, Xh, yh, ph=None) -> pd.DataFrame:
    """Holdout test for every proposed slice (ph is unused; kept for call compatibility)."""
    test = StratTest(yh, Xh["subset"].to_numpy())
    rows = []
    for name, rlen, f in slices:
        m = np.asarray(f(Xh), bool)
        t = test(m)
        rows.append({"slice": name, "rule_len": rlen, "n_hold": t["n"], "_mask": m,
                     "excess_pts": t["excess_pts"], "p": t["p"]})
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = bh(out["p"].to_numpy())
        out["significant"] = (out["q_bh"] < 0.05) & (out["excess_pts"] > 0) & (out["n_hold"] >= MIN_HOLD)
    return out


def run_methods(X: pd.DataFrame, y: np.ndarray, methods=METHODS, seed: int = 0) -> dict[str, pd.DataFrame]:
    _, Xd, Xh, yd, yh, pd_, ph = _split(X, y, seed)
    return {meth: evaluate(METHOD_FUNCS[meth](Xd, yd, pd_), Xh, yh, ph) for meth in methods}


def summarise(res: pd.DataFrame, n_hold: int) -> dict:
    if not len(res):
        return {"proposed": 0, "significant": 0}
    sig = res[res["significant"]]
    cover = np.logical_or.reduce(sig["_mask"].tolist()).sum() / n_hold if len(sig) else 0.0
    return {"proposed": len(res), "significant": len(sig),
            "precision": len(sig) / len(res),
            "mean_excess_sig_pts": sig["excess_pts"].mean() if len(sig) else np.nan,
            "max_excess_sig_pts": sig["excess_pts"].max() if len(sig) else np.nan,
            "holdout_coverage_sig": cover,
            "mean_rule_len": res["rule_len"].mean()}


def real(models: list[str]) -> pd.DataFrame:
    feats = load_features(True)
    pairs = build_pairs(models)
    rows, detail = [], []
    for m, lab in pairs.groupby("model"):
        df = feats.merge(lab[KEY + ["error"]], on=KEY, validate="one_to_one")
        X, y = df[feats.columns], df["error"].to_numpy(float)
        n_hold = int((~stratified_split(X, 0)).sum())
        for meth, res in run_methods(X, y).items():
            rows.append({"model": m, "method": meth, **summarise(res, n_hold)})
            if len(res):
                detail.append(res.drop(columns="_mask").assign(model=m, method=meth))
        print(f"done {m}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(detail).to_csv(OUT / "real_slices.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "real_summary.csv", index=False)
    return out


def planted_tasks(model: str = "weqweasdas/RM-Gemma-2B", trials: int = 50,
                  deltas=(0.0, 0.1, 0.2), seed: int = 0):
    """Semi-synthetic tasks on the real feature table: (X, [(trial, rule, support, delta, y, truth)]).

    Labels are resampled from `model`'s per-subset error rates, plus `delta` extra error on a
    random 2-condition slice with 3-10% support. Numeric thresholds are drawn at a random
    quantile in [0.1, 0.9], not at the miner's own bin edges, so no binning gets an unfair
    head start. `truth` is the slice mask over all pairs. The same tasks are reused for
    every method and configuration (paired comparison)."""
    feats = load_features(True)
    lab = build_pairs([model])
    df = feats.merge(lab[KEY + ["error"]], on=KEY, validate="one_to_one")
    X = df[feats.columns]
    p_sub = df.groupby("subset")["error"].transform("mean").to_numpy()
    conds = [c for c in make_conditions(X) if c.feature != "topic"]
    rng = np.random.default_rng(seed)
    tasks, t = [], 0
    while t < trials:
        a, b = rng.choice(len(conds), 2, replace=False)
        rule = []
        for c in (conds[a], conds[b]):
            if c.op in ("<=", ">"):
                c = Cond(c.feature, c.op, float(np.quantile(X[c.feature], rng.uniform(0.1, 0.9))))
            rule.append(c)
        if rule[0].feature == rule[1].feature:
            continue
        pm = rule[0].mask(X) & rule[1].mask(X)
        if not (0.03 <= pm.mean() <= 0.10):
            continue
        t += 1
        for delta in deltas:
            y = (rng.random(len(X)) < np.clip(p_sub + delta * pm, 0, 1)).astype(float)
            tasks.append((t, " AND ".join(map(str, rule)), pm.mean(), delta, y, pm))
    return X, tasks


def score_recovery(res: pd.DataFrame, truth: np.ndarray) -> dict:
    sig = res[res["significant"]] if len(res) else res
    best = max(((m & truth).sum() / max((m | truth).sum(), 1) for m in sig["_mask"]), default=0.0)
    return {"best_jaccard": best, "recovered": best >= 0.5, "n_significant": len(sig)}


def planted(model: str, trials: int = 50, deltas=(0.0, 0.1, 0.2), seed: int = 0) -> pd.DataFrame:
    """Recovery benchmark for every method on the same planted tasks."""
    X, tasks = planted_tasks(model, trials, deltas, seed)
    hold = ~stratified_split(X, 0)
    rows = []
    for t, rule, support, delta, y, truth in tasks:
        for meth, res in run_methods(X, y).items():
            rows.append({"trial": t, "planted": rule, "support": support, "delta": delta,
                         "method": meth, **score_recovery(res, truth[hold])})
        if delta == deltas[-1]:
            print(f"trial {t}/{trials}", flush=True)
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "planted.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["real", "planted"])
    ap.add_argument("--all", action="store_true", help="all usable RMs instead of the 4 focus RMs")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--model", default="weqweasdas/RM-Gemma-2B", help="error-rate template for 'planted'")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    if a.cmd == "real":
        if a.all:
            inv = pd.read_csv(DATA_DIR / "inventory.csv")
            models = inv[inv["usable"] & ~inv["ref_free"]]["model"].tolist()
        else:
            models = DEFAULT_MODELS[:3] + DEFAULT_MODELS[5:]
        out = real(models)
        print(out.groupby("method").agg(models=("model", "count"), proposed=("proposed", "mean"),
                                        significant=("significant", "mean"), precision=("precision", "mean"),
                                        mean_excess=("mean_excess_sig_pts", "mean"),
                                        coverage=("holdout_coverage_sig", "mean"),
                                        rule_len=("mean_rule_len", "mean")).round(3).to_string())
    else:
        out = planted(a.model, a.trials)
        summ = (out.assign(any_significant=out["n_significant"] > 0)
                .groupby(["delta", "method"]).agg(recovery_rate=("recovered", "mean"),
                                                  mean_best_jaccard=("best_jaccard", "mean"),
                                                  n_significant=("n_significant", "mean"),
                                                  any_significant=("any_significant", "mean")))
        summ.to_csv(OUT / "planted_summary.csv")
        print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
