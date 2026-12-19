import numpy as np
import pandas as pd

from rmslices.counterfactual import (
    PROSE_SUBSETS, alpha_words, bulletize, check_edit, flatten, make_rule_edits, pad,
    sample_pairs, simplify, sophisticate,
)
from rmslices.features import text_features

TEXT = ("You can use a soft brush to help remove dust. Then try a damp cloth to get the rest. "
        "It is important to keep the surface dry. Many people also use a small fan to make it dry fast.")


def test_pad_adds_words_on_same_line():
    out = pad(TEXT, key="a")
    assert out.startswith(TEXT.rstrip())
    assert alpha_words(out) - alpha_words(TEXT) >= 10
    assert out.count("\n") == TEXT.count("\n")
    assert pad(TEXT, key="a") == out  # deterministic
    assert check_edit(TEXT, out, "pad")[0]


def test_bulletize_then_flatten_roundtrip():
    b = bulletize(TEXT)
    assert b.count("\n") == 3 and all(ln.startswith("- ") for ln in b.splitlines())
    assert alpha_words(b) == alpha_words(TEXT)
    assert check_edit(TEXT, b, "bulletize")[0]
    f = flatten(b)
    assert f == TEXT
    assert check_edit(b, f, "flatten")[0]


def test_sophisticate_and_simplify_move_word_length():
    s = sophisticate(TEXT)
    assert "utilize" in s and "facilitate" in s and "Numerous" in s
    assert text_features(s)["avg_word_len"] > text_features(TEXT)["avg_word_len"]
    assert alpha_words(s) == alpha_words(TEXT)
    assert check_edit(TEXT, s, "sophisticate")[0]
    back = simplify(s)
    assert text_features(back)["avg_word_len"] < text_features(s)["avg_word_len"]
    assert check_edit(s, back, "simplify")[0]


def test_guardrails_reject_bad_edits():
    assert not check_edit(TEXT, TEXT, "llm_paraphrase")[0]               # not reworded
    assert not check_edit(TEXT, TEXT + " " + TEXT, "llm_paraphrase")[0]  # length doubled
    assert not check_edit(TEXT, TEXT[:40], "llm_expand")[0]              # shorter, not longer
    assert check_edit(TEXT, " ".join([TEXT, TEXT]), "llm_expand")[0]
    assert not check_edit("Short answer.", bulletize("Short answer."), "bulletize")[0]
    assert not check_edit(TEXT, TEXT.replace("dust", "grime"), "identity")[0]


def test_sample_pairs_stratified_and_prose_only():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(400):
        sub = PROSE_SUBSETS[i % 4] if i < 300 else "hep-python"
        rows.append({"id": i, "subset": sub, "prompt": "q", "chosen": "a b c",
                     "rejected": "```code```" if i % 50 == 0 else "x y"})
    s = sample_pairs(pd.DataFrame(rows), n=40, seed=0)
    assert len(s) == 40
    assert set(s["subset"]) <= set(PROSE_SUBSETS)
    assert not s["rejected"].str.contains("```").any()
    assert s["subset"].value_counts().max() - s["subset"].value_counts().min() <= 1
    assert rng is not None


def test_make_rule_edits_shape():
    sample = pd.DataFrame([{"id": 1, "subset": "alpacaeval-easy", "prompt": "q", "chosen": TEXT, "rejected": TEXT}])
    e = make_rule_edits(sample)
    assert set(e["edit"]) == {"original", "identity", "pad", "bulletize", "flatten", "sophisticate", "simplify"}
    assert len(e) == 2 * 7
    assert e.loc[e["edit"] == "identity", "kept"].all()


def _fake_scores(model: str, pad_boost: float, n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Original margin ~ +1; 'pad' raises the edited answer by pad_boost; control is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        base = {"chosen": rng.normal(1, 1), "rejected": rng.normal(0, 1)}
        for side in ("chosen", "rejected"):
            for edit, delta in [("original", 0), ("identity", 0), ("pad", pad_boost),
                                ("llm_paraphrase", rng.normal(0, 0.1))]:
                rows.append({"id": i, "subset": "s", "side": side, "edit": edit,
                             "score": base[side] + delta, "model": model})
    return pd.DataFrame(rows)


def test_cf_analysis_recovers_planted_effect(tmp_path):
    from rmslices.cf_analysis import check_predictions, effects, run

    s = _fake_scores("weqweasdas/RM-Gemma-2B", pad_boost=1.0)
    eff = effects(s).assign(model="weqweasdas/RM-Gemma-2B")
    r = eff[(eff["edit"] == "pad") & (eff["side"] == "rejected")].iloc[0]
    sd = s.loc[s["edit"] == "original", "score"].std()
    assert abs(r["effect"] - 1.0 / sd) < 0.05
    assert r["effect_lo"] > 0 and r["flip_rate"] > r["control_flip_rate"]
    ident = eff[(eff["edit"] == "identity")]
    assert (ident["raw_shift"].abs() < 1e-9).all()

    pred = check_predictions(eff)
    p1 = pred[(pred["prediction"] == "P1") & (pred["edit"] == "pad/rejected")]
    assert p1["result"].iloc[0] == "supported"
    assert (pred.loc[pred["prediction"] == "P6", "result"] == "supported").all()

    # full run on files: one strongly affected RM and one unaffected one -> P5 supported
    s.to_parquet(tmp_path / "scores_gemma.parquet")
    _fake_scores("Skywork/Skywork-Reward-Llama-3.1-8B", pad_boost=0.0).to_parquet(tmp_path / "scores_sky.parquet")
    eff2, pred2 = run(tmp_path)
    assert (tmp_path / "cf_effects.csv").exists() and (tmp_path / "cf_effects_gemma.png").exists()
    assert pred2.loc[pred2["prediction"] == "P5", "result"].iloc[0] == "supported"


PARA = ("A soft brush can help get rid of the dust. Next, use a damp cloth to pick up what is left. "
        "You need to keep the top dry. A lot of people also put a small fan on it so it gets dry fast.")


def test_paraphrase_tolerance_is_twenty_percent():
    from rmslices.counterfactual import PARAPHRASE_WORD_TOL

    assert PARAPHRASE_WORD_TOL == 0.20
    assert check_edit(TEXT, PARA, "llm_paraphrase")[0]
    assert not check_edit(TEXT, PARA + " It also helps to work slowly and carefully over every part of it.",
                          "llm_paraphrase")[0]  # ~+35% words


def test_recheck_applies_current_guardrail(monkeypatch):
    from rmslices.rewrite import recheck

    sample = pd.DataFrame({"id": [1], "subset": ["s"], "prompt": ["q"], "chosen": [TEXT], "rejected": ["No."]})
    cached = pd.DataFrame({"id": [1, 1], "subset": ["s", "s"], "side": ["chosen", "chosen"],
                           "edit": ["llm_paraphrase", "llm_paraphrase"], "prompt": ["q", "q"],
                           "text": [PARA, PARA], "kept": [False, True], "reason": ["old", ""],
                           "cos": [0.95, 0.5]})
    out = recheck(cached, sample)
    assert out["kept"].tolist() == [True, False]  # passes now; second one fails the meaning check
    assert out["reason"].iloc[1].startswith("meaning drift") and len(out) == 2


def test_rm_adapters_precision_settings():
    from rmslices.score_rm import ADAPTERS

    assert ADAPTERS["weqweasdas/RM-Gemma-2B"].fp32
    sky = ADAPTERS["Skywork/Skywork-Reward-Llama-3.1-8B"]
    assert sky.load_4bit and sky.min_r == 0.97
    assert ADAPTERS["Ray2333/GRM-Gemma-2B-rewardmodel-ft"].min_r == 0.99
