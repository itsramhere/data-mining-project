"""Tests for the holdout test, rule parsing, pref-set alignment and the baselines."""
import numpy as np
import pandas as pd
import pytest

from rmslices.baselines import evaluate, slices_fixed
from rmslices.mining import Cond, StratTest, beam_search, make_conditions, parse_rule
from rmslices.prefsets import align, replication_gap, replication_null


def test_parse_rule_roundtrip():
    rule = (Cond("d_words", "<=", -7.0), Cond("topic", "==", "t6:story"), Cond("r_lines", ">", 1.0))
    name = " AND ".join(map(str, rule))
    assert parse_rule(name) == rule
    assert Cond.parse("c_refusal == 0") == Cond("c_refusal", "==", 0.0)


def test_strat_test_matches_hand_computation():
    # two strata; slice takes 2 of 4 rows in stratum a (2 errors) and 1 of 2 in stratum b (1 error)
    y = np.array([1, 1, 0, 0, 1, 0], float)
    s = np.array(["a", "a", "a", "a", "b", "b"])
    m = np.array([1, 1, 0, 0, 1, 0], bool)
    t = StratTest(y, s)(m)
    exp = 2 * 0.5 + 1 * 0.5
    var = 2 * 0.25 * (4 - 2) / 3 + 1 * 0.25 * (2 - 1) / 1
    assert t["n"] == 3 and t["obs"] == 3 and t["expected"] == pytest.approx(exp)
    from scipy.stats import norm
    assert t["p"] == pytest.approx(norm.sf((3 - exp) / np.sqrt(var)))


def test_strat_test_ignores_nan_and_pure_subset_effects():
    rng = np.random.default_rng(0)
    s = np.repeat(["easy", "hard"], 500)
    y = (rng.random(1000) < np.where(s == "hard", 0.6, 0.05)).astype(float)
    y[:10] = np.nan
    t = StratTest(y, s)(s == "hard")  # the slice is exactly a subset: no excess
    assert t["n"] == 500 and abs(t["excess_pts"]) < 1e-9 and t["p"] > 0.4


def test_strat_test_calibrated_under_null():
    rng = np.random.default_rng(1)
    s = np.repeat(list("abcd"), 300)
    p = np.repeat([0.05, 0.2, 0.4, 0.7], 300)
    m = rng.random(1200) < 0.3  # fixed slice, independent of y
    ps = [StratTest((rng.random(1200) < p).astype(float), s)(m)["p"] for _ in range(1000)]
    assert 0.03 < np.mean(np.array(ps) < 0.05) < 0.07


def test_beam_generality_exponent_prefers_sharp_slice():
    # planted 5% slice with +0.5 error; its 50% superset ties it under WRAcc, wins only by noise
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({"a": rng.integers(0, 2, n).astype(float), "b": rng.random(n), "subset": "s"})
    planted = (X["a"] == 1) & (X["b"] > 0.9)
    y = (rng.random(n) < np.where(planted, 0.6, 0.1)).astype(float)
    top = beam_search(X, y, make_conditions(X), depth=2, top_k=1, a=0.5)[0]
    assert {c.feature for c in top[0]} == {"a", "b"}


def test_fixed_baseline_evaluate_flags_planted_bias():
    rng = np.random.default_rng(0)
    n = 2000
    X = pd.DataFrame({c: rng.integers(0, 3, n) for c in
                      ["r_bullets", "r_numbered", "c_bullets", "c_numbered", "r_bold", "c_bold",
                       "c_refusal", "c_hedges", "r_hedges", "c_apology", "r_exclaims", "c_exclaims"]})
    X["d_words"] = rng.normal(size=n)
    X["subset"] = "s"
    y = (rng.random(n) < np.where(X["d_words"] < 0, 0.4, 0.1)).astype(float)
    res = evaluate(slices_fixed(), X, y).set_index("slice")
    assert res.loc["chosen shorter (d_words < 0)", "significant"]
    assert res["significant"].sum() <= 2


def _toy_bench():
    return pd.DataFrame({"subset": ["x", "x", "x", "y", "y"], "pos": [0, 1, 2, 0, 1],
                         "chosen": ["alpha one", "beta two", "gamma three", "delta four", "eps five"]})


def test_align_without_ids_uses_row_order(monkeypatch):
    import rmslices.prefsets as P
    monkeypatch.setattr(P, "SPLITS", ["x", "y"])
    d = {"subset": ["x", "x", "x", "y", "y"], "results": [1, 0, 1, 1, 1],
         "text_chosen": ["<|user|>q<|assistant|>alpha one", "beta two", "gamma three", "delta four", "eps five"],
         "scores_chosen": [[1.0], 2.0, 3.0, 4.0, 5.0], "scores_rejected": [0.5, 2.5, 1.0, 1.0, 1.0]}
    r = align(d, _toy_bench())
    assert r["pos"].tolist() == [0, 1, 2, 0, 1] and r["margin"].tolist() == [0.5, -0.5, 2.0, 3.0, 4.0]
    d["text_chosen"] = d["text_chosen"][::-1]  # misaligned texts are caught
    with pytest.raises(ValueError):
        align(d, _toy_bench())


def test_align_with_global_ids_and_subsample(monkeypatch):
    import rmslices.prefsets as P
    monkeypatch.setattr(P, "SPLITS", ["x", "y"])
    d = {"id": [4, 0, 2], "subset": ["y", "x", "x"], "results": [1, 0, 1],
         "text_chosen": ["eps five", "alpha one", "gamma three"]}
    r = align(d, _toy_bench())
    assert list(zip(r["subset"], r["pos"])) == [("y", 1), ("x", 0), ("x", 2)]


def test_replication_null_destroys_gap():
    rng = np.random.default_rng(0)
    models, slices = np.repeat(np.arange(20), 30), np.tile(np.arange(30), 20)
    rb = rng.random(600) < 0.4
    both = pd.DataFrame({"model": models, "slice": slices, "rb_fails": rb, "fails": rb ^ (rng.random(600) < 0.1)})
    out = replication_null(both, "model", n_perm=200)
    assert out["observed_gap"] == pytest.approx(replication_gap(both["rb_fails"].values, both["fails"].values))
    assert out["p"] < 0.01 and abs(out["null_mean"]) < 0.05


def test_ablation_grid_is_one_factor_at_a_time():
    from rmslices.ablation import DEFAULT, GRID, configs

    cfgs = configs()
    assert cfgs[0] == ("default", DEFAULT)
    assert len(cfgs) == 1 + sum(len(v) - 1 for v in GRID.values())
    for factor, cfg in cfgs[1:]:
        assert [k for k in DEFAULT if cfg[k] != DEFAULT[k]] == [factor]


def test_mine_model_defaults_to_sharper_quality():
    import inspect

    from rmslices.mining import DEFAULT_A, mine_model

    assert DEFAULT_A == 0.5 and inspect.signature(mine_model).parameters["a"].default == DEFAULT_A
