import numpy as np
import pandas as pd

from rmslices.features import pair_features, text_features
from rmslices.mining import Cond, beam_search, bh, make_conditions


def test_text_features_counts():
    t = "Sure!\n- one\n- two\n1. first\n## Head\n**bold** ```x``` As an AI, I'm not sure. Sorry."
    f = text_features(t)
    assert f["bullets"] == 2 and f["numbered"] == 1 and f["headers"] == 1
    assert f["bold"] == 1 and f["code_blocks"] == 1
    assert f["as_ai"] == 1 and f["apology"] == 1 and f["hedges"] >= 1
    assert text_features("I can't help with that.")["refusal"] == 1
    assert text_features("")["words"] == 0


def test_pair_features_delta():
    bench = pd.DataFrame({"id": [1], "subset": ["s"], "prompt": ["q"],
                          "chosen": ["a b c d"], "rejected": ["a b"]})
    f = pair_features(bench)
    assert f.loc[0, "d_words"] == 2 and f.loc[0, "pair_jaccard"] == 0.5


def test_bh_monotone_and_bounded():
    p = np.array([0.001, 0.01, 0.03, 0.5])
    q = bh(p)
    assert (q >= p).all() and (q <= 1).all()
    assert np.all(np.diff(q[np.argsort(p)]) >= 0)


def test_beam_search_recovers_planted_slice():
    """Errors planted in the conjunction a > 0.7 AND b == 1 must be the top slice."""
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame({"a": rng.random(n), "b": rng.integers(0, 2, n), "c": rng.random(n),
                      "d": rng.integers(0, 2, n)})
    planted = (X["a"] > 0.7) & (X["b"] == 1)
    y = np.where(planted, rng.random(n) < 0.6, rng.random(n) < 0.1).astype(float)
    found = beam_search(X, y, make_conditions(X, n_bins=10), depth=2, min_support=30)
    top_rule, top_mask, _ = found[0]
    feats = {c.feature for c in top_rule}
    assert feats == {"a", "b"}
    overlap = (top_mask & planted.to_numpy()).sum() / planted.sum()
    assert overlap > 0.85


def test_cond_str():
    assert str(Cond("x", "<=", 3.0)) == "x <= 3"


def test_adjusted_quality_ignores_pure_subset_effect():
    """If errors depend only on the subset, the adjusted quality should find nothing,
    while plain WRAcc happily reports the subset as a slice."""
    rng = np.random.default_rng(1)
    n = 4000
    subset = rng.choice(["easy", "hard"], n)
    # feature f is a perfect proxy for the subset
    X = pd.DataFrame({"subset": subset, "f": (subset == "hard").astype(int), "g": rng.random(n)})
    y = np.where(subset == "hard", rng.random(n) < 0.5, rng.random(n) < 0.05).astype(float)
    p = pd.Series(y).groupby(subset).transform("mean").to_numpy()
    conds = make_conditions(X)
    plain = beam_search(X, y, conds, depth=1)
    adj = beam_search(X, y, conds, depth=1, baseline=p)
    assert str(plain[0][0][0]) == "f == 1"
    assert all(q < 0.01 for _, _, q in adj)


def test_categorical_conditions():
    X = pd.DataFrame({"subset": ["a"] * 4, "topic": ["x", "y", "x", "z"]})
    names = {str(c) for c in make_conditions(X)}
    assert names == {"topic == x", "topic == y", "topic == z"}
