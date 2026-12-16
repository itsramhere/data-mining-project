"""Ablation of the miner's design choices (weeks 11-12).

One factor at a time is moved away from the default (a = 0.5, depth 2, min support 30,
5 quantile bins, beam width 30, split seed 0). Every configuration is scored three ways:

  planted   recovery of a planted slice (same 50 tasks x delta in {0, 0.1, 0.2} for every
            configuration, see baselines.planted_tasks); delta = 0 gives the false-alarm rate
  real      all usable RMs on RewardBench: significant slices, their excess error, coverage
  shuffled  the same RMs with error labels shuffled within subsets: share of RMs with any
            significant slice (should stay near 5%)

    python -m rmslices.ablation            # -> results/ablation/{runs,summary}.csv (~20 min, 4 cores)
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .baselines import _split, evaluate, planted_tasks, score_recovery, slices_beam, summarise
from .crossmodel import usable_models
from .data import KEY, build_pairs
from .mining import DEFAULT_A, RESULTS_DIR, _shuffle_within, load_features, stratified_split

OUT = RESULTS_DIR / "ablation"
DEFAULT = {"a": DEFAULT_A, "depth": 2, "min_support": 30, "n_bins": 5, "beam_width": 30, "seed": 0}
GRID = {
    "a": [0.25, 0.5, 0.75, 1.0],
    "depth": [1, 2, 3],
    "min_support": [15, 30, 60],
    "n_bins": [3, 5, 10],
    "beam_width": [10, 30, 100],
    "seed": [0, 1, 2],
}


def configs() -> list[tuple[str, dict]]:
    """(factor, config) pairs; the default appears once, as factor 'default'."""
    out = [("default", dict(DEFAULT))]
    for factor, values in GRID.items():
        for v in values:
            if v != DEFAULT[factor]:
                out.append((factor, {**DEFAULT, factor: v}))
    return out


def mine(X: pd.DataFrame, y: np.ndarray, cfg: dict) -> tuple[pd.DataFrame, int]:
    _, Xd, Xh, yd, yh, pd_, ph = _split(X, y, cfg["seed"])
    sl = slices_beam(Xd, yd, pd_, depth=cfg["depth"], min_support=cfg["min_support"], a=cfg["a"],
                     n_bins=cfg["n_bins"], beam_width=cfg["beam_width"])
    return evaluate(sl, Xh, yh, ph), int(len(Xh))


# ----------------------------------------------------------------------------- workers
_STATE: dict = {}


def _init(models: list[str], trials: int) -> None:
    feats = load_features(True)
    X, tasks = planted_tasks(trials=trials)
    pairs = build_pairs(models)
    real = {}
    for m, lab in pairs.groupby("model"):
        df = feats.merge(lab[KEY + ["error"]], on=KEY, validate="one_to_one")
        real[m] = (df[feats.columns], df["error"].to_numpy(float))
    _STATE.update(X=X, tasks=tasks, real=real)


def _run(job: tuple[str, dict]) -> list[dict]:
    factor, cfg = job
    t0 = time.time()
    rows = []
    X = _STATE["X"]
    hold = ~stratified_split(X, cfg["seed"])
    for t, rule, support, delta, y, truth in _STATE["tasks"]:
        res, _ = mine(X, y, cfg)
        rows.append({"kind": "planted", "trial": t, "delta": delta, **score_recovery(res, truth[hold])})
    rng = np.random.default_rng(123)
    for m, (Xm, ym) in _STATE["real"].items():
        res, n_hold = mine(Xm, ym, cfg)
        rows.append({"kind": "real", "model": m, **summarise(res, n_hold)})
        y0 = _shuffle_within(ym, Xm["subset"].to_numpy(), rng)
        res0, _ = mine(Xm, y0, cfg)
        rows.append({"kind": "shuffled", "model": m, "any_significant": bool(len(res0) and res0["significant"].any())})
    secs = time.time() - t0
    return [{"factor": factor, **{k: cfg[k] for k in DEFAULT}, "secs": secs, **r} for r in rows]


def summary(runs: pd.DataFrame) -> pd.DataFrame:
    keys = ["factor", *DEFAULT]
    p = runs[runs["kind"] == "planted"]
    p = p.assign(recovered=p["recovered"].astype(str).eq("True").astype(float),
                 n_significant=p["n_significant"].astype(float), delta=p["delta"].astype(float))
    pl = p.pivot_table(index=keys, columns="delta", values="recovered", aggfunc="mean")
    pl.columns = [f"recovery_d{c:g}" for c in pl.columns]
    jac = p[p["delta"] > 0].groupby(keys)["best_jaccard"].mean().rename("mean_jaccard_d>0")
    fa = p[p["delta"] == 0].assign(a_s=lambda d: d["n_significant"] > 0).groupby(keys)["a_s"].mean()
    r = runs[runs["kind"] == "real"].groupby(keys).agg(
        real_significant=("significant", "mean"), real_excess_pts=("mean_excess_sig_pts", "mean"),
        real_coverage=("holdout_coverage_sig", "mean"), real_rule_len=("mean_rule_len", "mean"),
        rms_with_any=("significant", lambda s: (s > 0).mean()))
    nl = runs[runs["kind"] == "shuffled"]
    n = (nl.assign(any_significant=nl["any_significant"].astype(str).eq("True").astype(float))
         .groupby(keys)["any_significant"].mean().rename("null_rms_with_any"))
    secs = runs.groupby(keys)["secs"].first().rename("minutes") / 60
    out = pl.join(jac).join(fa.rename("planted_false_alarm")).join(r).join(n).join(secs)
    return out.drop(columns=[c for c in out.columns if c == "recovery_d0"]).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--limit", type=int, default=None, help="first N usable RMs (default: all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report-only", action="store_true", help="re-summarise results/ablation/runs.csv")
    a = ap.parse_args()
    if a.report_only:
        report(pd.read_csv(OUT / "runs.csv", low_memory=False))
        return
    models = usable_models(False)[: a.limit]
    jobs = configs()
    print(f"{len(jobs)} configurations x ({a.trials} planted trials x 3 deltas + {len(models)} RMs x 2)")
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(models, a.trials)) as ex:
        for out in ex.map(_run, jobs):
            rows += out
            print(f"done {out[0]['factor']}={ {k: out[0][k] for k in DEFAULT} } in {out[0]['secs'] / 60:.1f} min",
                  flush=True)
    runs = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / "runs.csv", index=False)
    report(runs)


def report(runs: pd.DataFrame) -> pd.DataFrame:
    s = summary(runs)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    return s


if __name__ == "__main__":
    main()
