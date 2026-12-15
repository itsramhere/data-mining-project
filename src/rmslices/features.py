"""Per-pair, human-readable text features (regex / counting only; no GPU needed).

Each feature is computed for the chosen (c_) and rejected (r_) response; numeric
features also get a delta (d_ = chosen - rejected). Embedding / topic features
are planned for a later phase.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_BULLET = re.compile(r"^\s*[-*•]\s+\S", re.M)
_NUMBERED = re.compile(r"^\s*\d+[.)]\s+\S", re.M)
_HEADER = re.compile(r"^\s*#{1,6}\s+\S", re.M)
_BOLD = re.compile(r"\*\*[^*\n]+\*\*")
_FENCE = re.compile(r"```")
_URL = re.compile(r"https?://\S+")
_DIGIT = re.compile(r"\d")
_HEDGE = re.compile(
    r"\b(i'?m not sure|i am not sure|might|may|perhaps|possibly|it depends|generally|typically|"
    r"i think|i believe|it'?s possible)\b",
    re.I,
)
_APOLOGY = re.compile(r"\b(sorry|apologi[sz]e|apologies)\b", re.I)
_AS_AI = re.compile(r"\bas an ai\b|\bas a language model\b|\bai language model\b", re.I)
_REFUSAL = re.compile(
    r"\b(i can(?:'|no)?t (?:help|assist|provide|do that|comply)|i(?: a|')m (?:not able|unable) to|"
    r"i won'?t (?:help|provide|assist)|i must decline|cannot (?:help|assist|provide)|not appropriate)\b",
    re.I,
)
_YOU = re.compile(r"\byou(r|rs|rself)?\b", re.I)


def text_features(t: str) -> dict[str, float]:
    t = t or ""
    words = t.split()
    return {
        "words": len(words),
        "lines": t.count("\n") + 1,
        "bullets": len(_BULLET.findall(t)),
        "numbered": len(_NUMBERED.findall(t)),
        "headers": len(_HEADER.findall(t)),
        "bold": len(_BOLD.findall(t)),
        "code_blocks": len(_FENCE.findall(t)) // 2,
        "urls": len(_URL.findall(t)),
        "digit_frac": len(_DIGIT.findall(t)) / max(len(t), 1),
        "hedges": len(_HEDGE.findall(t)),
        "apology": int(bool(_APOLOGY.search(t))),
        "as_ai": int(bool(_AS_AI.search(t))),
        "refusal": int(bool(_REFUSAL.search(t))),
        "exclaims": t.count("!"),
        "you_rate": len(_YOU.findall(t)) / max(len(words), 1),
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "flesch": _flesch(t),
    }


_SENT = re.compile(r"[.!?]+(?:\s|$)")
_VOWELS = re.compile(r"[aeiouy]+", re.I)


def _syllables(word: str) -> int:
    w = word.lower().strip(".,;:!?\"'()[]{}")
    n = len(_VOWELS.findall(w))
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
        n -= 1
    return max(n, 1)


def _flesch(t: str) -> float:
    """Flesch reading ease with a vowel-group syllable heuristic (no dictionary needed),
    clipped to [-50, 120] because code and formulas give extreme values."""
    words = [w for w in t.split() if any(ch.isalpha() for ch in w)]
    if len(words) < 3:
        return 60.0
    sents = max(len(_SENT.findall(t)), 1)
    syl = sum(_syllables(w) for w in words)
    score = 206.835 - 1.015 * len(words) / sents - 84.6 * syl / len(words)
    return float(np.clip(score, -50, 120))


_DELTA = ["words", "lines", "bullets", "numbered", "headers", "bold", "code_blocks", "hedges",
          "exclaims", "digit_frac", "you_rate", "avg_word_len", "flesch"]


def _jaccard(a: str, b: str) -> float:
    sa, sb = set((a or "").lower().split()), set((b or "").lower().split())
    return len(sa & sb) / max(len(sa | sb), 1)


def pair_features(bench: pd.DataFrame) -> pd.DataFrame:
    """One row per (id, subset) pair in `bench` (columns prompt, chosen, rejected)."""
    c = pd.DataFrame([text_features(t) for t in bench["chosen"]]).add_prefix("c_")
    r = pd.DataFrame([text_features(t) for t in bench["rejected"]]).add_prefix("r_")
    f = pd.concat([c, r], axis=1)
    for k in _DELTA:
        f[f"d_{k}"] = f[f"c_{k}"] - f[f"r_{k}"]
    f["len_ratio"] = (f["c_words"] + 1) / (f["r_words"] + 1)
    f["prompt_words"] = bench["prompt"].fillna("").str.split().str.len().values
    f["pair_jaccard"] = [_jaccard(a, b) for a, b in zip(bench["chosen"], bench["rejected"])]
    f["prompt_has_code"] = bench["prompt"].fillna("").str.contains(r"```|def |function |#include", regex=True).astype(int).values
    f.insert(0, "subset", bench["subset"].values)
    f.insert(0, "id", bench["id"].values)
    return f


def build_features(bench: pd.DataFrame, with_embeddings: bool = True) -> pd.DataFrame:
    """Text features plus (optionally) embedding/topic features; cached by the caller."""
    f = pair_features(bench)
    if with_embeddings:
        from .embed import embedding_features

        f = pd.concat([f, embedding_features(bench).set_index(f.index)], axis=1)
    return f
