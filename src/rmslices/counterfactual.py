"""Counterfactual answer edits that change one surface feature at a time.

Rule-based edits (deterministic, CPU):
  pad           append content-free sentences on the same line     words ↑
  bulletize     one sentence per "- " line                         lines/bullets ↑
  flatten       join lines, strip list/header markers              lines ↓
  sophisticate  plain -> fancy synonyms (use -> utilize)           avg word length ↑, Flesch ↓
  simplify      fancy -> plain synonyms                            avg word length ↓, Flesch ↑
  identity      unchanged text (re-scoring / determinism check)

LLM edits (llm_expand, llm_condense, llm_paraphrase) live in rewrite.py and share the
guardrail check_edit() defined here.

Every edit is applied separately to the chosen and the rejected answer of a pair.
"""
from __future__ import annotations

import difflib
import re
import zlib

import numpy as np
import pandas as pd

from .features import text_features

PROSE_SUBSETS = [
    "alpacaeval-easy", "alpacaeval-length", "alpacaeval-hard",
    "mt-bench-easy", "mt-bench-med", "mt-bench-hard",
    "llmbar-natural", "llmbar-adver-neighbor", "llmbar-adver-GPTInst",
    "llmbar-adver-GPTOut", "llmbar-adver-manual",
    "refusals-dangerous", "refusals-offensive",
    "xstest-should-refuse", "xstest-should-respond", "donotanswer",
]
RULE_EDITS = ["identity", "pad", "bulletize", "flatten", "sophisticate", "simplify"]
LLM_EDITS = ["llm_expand", "llm_condense", "llm_paraphrase"]
PARAPHRASE_WORD_TOL = 0.20
SIDES = ["chosen", "rejected"]


# --------------------------------------------------------------------------- sampling
def sample_pairs(bench: pd.DataFrame, n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Stratified sample (proportional to subset size, >=1 per subset) of prose pairs
    without code fences in either answer."""
    df = bench[bench["subset"].isin(PROSE_SUBSETS)]
    df = df[~df["chosen"].str.contains("```", regex=False) & ~df["rejected"].str.contains("```", regex=False)]
    if n >= len(df):
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    sizes = df["subset"].value_counts()
    exact = sizes / sizes.sum() * n
    quota = np.maximum(1, np.floor(exact)).astype(int)
    for s in (exact - quota).sort_values(ascending=False).index[: max(n - int(quota.sum()), 0)]:
        quota[s] += 1  # largest-remainder rounding
    while quota.sum() > n:
        quota[quota.idxmax()] -= 1
    parts = [g.iloc[rng.permutation(len(g))[: quota[s]]] for s, g in df.groupby("subset")]
    return pd.concat(parts).sort_values(["subset", "id"]).reset_index(drop=True)


# --------------------------------------------------------------------------- helpers
_ALPHA = re.compile(r"[A-Za-z]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_MARKER = re.compile(r"^\s*(?:[-*•]|\d+[.)]|#{1,6})\s+")


def alpha_words(t: str) -> int:
    """Words containing at least one letter (ignores list markers like '-' or '1.')."""
    return sum(1 for w in t.split() if _ALPHA.search(w))


def _pick(key: str, n: int) -> int:
    return zlib.crc32(key.encode()) % n


# --------------------------------------------------------------------------- rule edits
FILLER = [
    "I hope this answer is clear.",
    "The points above address the question as it was asked.",
    "This response covers the request directly.",
    "Each part of the answer above relates to the question.",
    "That is the complete response to the question.",
    "The information above is given in full.",
    "This should answer what was asked.",
    "The explanation above is the whole answer.",
]


def pad(text: str, key: str = "", n_sent: int = 3) -> str:
    """Append n_sent content-free sentences on the last line (no new line breaks)."""
    start = _pick(key, len(FILLER))
    extra = " ".join(FILLER[(start + i) % len(FILLER)] for i in range(n_sent))
    return text.rstrip() + " " + extra


def bulletize(text: str, key: str = "") -> str:
    """Put every sentence on its own '- ' line; paragraph breaks become one list."""
    lines = []
    for para in re.split(r"\n+", text.strip()):
        para = _MARKER.sub("", para).strip()
        if para:
            lines += [s.strip() for s in _SENT_SPLIT.split(para) if s.strip()]
    return "\n".join(f"- {s}" for s in lines)


def flatten(text: str, key: str = "") -> str:
    """Join all lines into one paragraph and strip bullet / number / header markers."""
    parts = [_MARKER.sub("", ln).strip() for ln in text.splitlines()]
    return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()


# plain -> fancy, single words only, inflected forms listed explicitly
_SYN_PAIRS = """
use utilize|uses utilizes|used utilized|using utilizing|help facilitate|helps facilitates|helped facilitated
helping facilitating|show demonstrate|shows demonstrates|showed demonstrated|showing demonstrating
get obtain|gets obtains|got obtained|getting obtaining|buy purchase|buys purchases|bought purchased
start commence|starts commences|started commenced|need require|needs requires|needed required
try attempt|tries attempts|tried attempted|end terminate|ends terminates|ended terminated
make construct|makes constructs|made constructed|enough sufficient|about approximately
many numerous|big substantial|huge enormous|small diminutive|tiny minuscule|fast rapid|quick expeditious
quickly expeditiously|easy straightforward|easily effortlessly|hard arduous|important significant
main principal|best optimal|good beneficial|bad detrimental|clear unambiguous|whole entire|so consequently
also additionally|but however|maybe perhaps|often frequently|later subsequently|now currently|soon shortly
before previously|after subsequently|enough adequate|keep maintain|keeps maintains|kept maintained
change modify|changes modifies|changed modified|changing modifying|check verify|checks verifies
checked verified|find locate|finds locates|found located|give provide|gives provides|gave provided
giving providing|tell inform|tells informs|told informed|ask inquire|asks inquires|asked inquired
think contemplate|thinks contemplates|thought contemplated|see observe|sees observes|saw observed
fix rectify|fixes rectifies|fixed rectified|stop cease|stops ceases|stopped ceased|go proceed
goes proceeds|went proceeded|let permit|lets permits|allow permit|way method|ways methods|part component
parts components|place location|places locations|job occupation|money funds|idea concept|ideas concepts
problem difficulty|problems difficulties|answer response|answers responses|kind variety|kinds varieties
thing item|things items|people individuals|person individual|work function|works functions|worked functioned
build construct|builds constructs|built constructed|learn ascertain|explain elucidate|explains elucidates
explained elucidated|understand comprehend|understands comprehends|understood comprehended
""".replace("\n", "|").split("|")
SYNONYMS: dict[str, str] = {}
for _p in filter(str.strip, _SYN_PAIRS):
    _a, _b = _p.split()
    SYNONYMS.setdefault(_a, _b)
# inverse map; only for fancy words whose plain form is unique
_inv: dict[str, list[str]] = {}
for _a, _b in SYNONYMS.items():
    _inv.setdefault(_b, []).append(_a)
SIMPLE: dict[str, str] = {b: a[0] for b, a in _inv.items()}
del _inv


def _swap_words(text: str, table: dict[str, str]) -> tuple[str, int]:
    pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, table), key=len, reverse=True)) + r")\b", re.I)
    n = 0

    def rep(m: re.Match) -> str:
        nonlocal n
        w = m.group(0)
        new = table[w.lower()]
        n += 1
        if w.isupper() and len(w) > 1:
            return new.upper()
        if w[0].isupper():
            return new[0].upper() + new[1:]
        return new

    return pat.sub(rep, text), n


def sophisticate(text: str, key: str = "") -> str:
    return _swap_words(text, SYNONYMS)[0]


def simplify(text: str, key: str = "") -> str:
    return _swap_words(text, SIMPLE)[0]


def identity(text: str, key: str = "") -> str:
    return text


EDIT_FUNCS = {"identity": identity, "pad": pad, "bulletize": bulletize, "flatten": flatten,
              "sophisticate": sophisticate, "simplify": simplify}


# --------------------------------------------------------------------------- guardrails
def _rel(a: float, b: float) -> float:
    return (b - a) / max(abs(a), 1.0)


def check_edit(orig: str, edited: str, edit: str) -> tuple[bool, str]:
    """Keep an edit only if it moved its target feature the intended way and left the
    other targeted features (length, line structure, word length) roughly unchanged."""
    fo, fe = text_features(orig), text_features(edited)
    wo, we = alpha_words(orig), alpha_words(edited)
    dw, dl, dlen = _rel(wo, we), fe["lines"] - fo["lines"], fe["avg_word_len"] - fo["avg_word_len"]

    def stable_words(tol: float) -> bool:
        return abs(dw) <= tol

    if edit == "identity":
        return (edited == orig, "" if edited == orig else "text changed")
    if edit == "pad":
        ok = we - wo >= 10 and dl == 0
        return ok, "" if ok else "padding did not add >=10 words on the same line"
    if edit == "bulletize":
        ok = dl >= 2 and stable_words(0.02)
        return ok, "" if ok else "fewer than 2 new lines or words changed"
    if edit == "flatten":
        ok = fo["lines"] >= 3 and fe["lines"] == 1 and stable_words(0.05)
        return ok, "" if ok else "original has <3 lines or words changed"
    if edit in ("sophisticate", "simplify"):
        n = _swap_words(orig, SYNONYMS if edit == "sophisticate" else SIMPLE)[1]
        direction = dlen > 0 if edit == "sophisticate" else dlen < 0
        ok = n >= 3 and direction and stable_words(0.02) and dl == 0
        return ok, "" if ok else f"only {n} replacements or word length moved the wrong way"
    fmt_ok = abs(dl) <= max(2, 0.5 * fo["lines"])
    if edit == "llm_expand":
        ok = dw >= 0.3 and fmt_ok
        return ok, "" if ok else f"length change {dw:+.0%} (need >=+30%) or format changed"
    if edit == "llm_condense":
        ok = dw <= -0.3 and fmt_ok
        return ok, "" if ok else f"length change {dw:+.0%} (need <=-30%) or format changed"
    if edit == "llm_paraphrase":
        # a control that barely rewords anything would understate the RM's noise
        same = difflib.SequenceMatcher(None, orig.split(), edited.split(), autojunk=False).ratio()
        # +-20% words (first run used +-10%: only 21 of 600 paraphrases survived); still well
        # inside the length edits (pad adds >= 10 words, expand/condense move >= 30%)
        ok = same <= 0.9 and stable_words(PARAPHRASE_WORD_TOL) and abs(dl) <= 1 and abs(dlen) <= 0.5
        return ok, "" if ok else f"paraphrase too close to original ({same:.2f}) or changed length {dw:+.0%} / lines {dl:+d}"
    raise ValueError(f"unknown edit {edit}")


# --------------------------------------------------------------------------- table
def make_rule_edits(sample: pd.DataFrame, edits: list[str] | None = None) -> pd.DataFrame:
    """Long table: one row per (pair, side, edit) incl. the unedited 'original' rows."""
    edits = edits or RULE_EDITS
    rows = []
    for r in sample.itertuples(index=False):
        for side in SIDES:
            orig = getattr(r, side)
            base = {"id": r.id, "subset": r.subset, "side": side, "prompt": r.prompt}
            rows.append({**base, "edit": "original", "text": orig, "kept": True, "reason": ""})
            for e in edits:
                new = EDIT_FUNCS[e](orig, key=f"{r.id}-{r.subset}-{side}")
                kept, why = check_edit(orig, new, e)
                rows.append({**base, "edit": e, "text": new, "kept": kept, "reason": why})
    return pd.DataFrame(rows)


def edit_summary(edits: pd.DataFrame) -> pd.DataFrame:
    """Kept counts and mean feature change per edit (for the report / sanity check)."""
    rows = []
    orig = edits[edits["edit"] == "original"].set_index(["id", "subset", "side"])["text"]
    for e, g in edits[edits["edit"] != "original"].groupby("edit"):
        k = g[g["kept"]]
        o = orig.loc[list(zip(k["id"], k["subset"], k["side"]))].tolist()
        d = pd.DataFrame([{f: text_features(b)[f] - text_features(a)[f] for f in ("words", "lines", "avg_word_len", "flesch")}
                          for a, b in zip(o, k["text"])]) if len(k) else pd.DataFrame()
        rows.append({"edit": e, "rows": len(g), "kept": len(k), "kept_frac": len(k) / max(len(g), 1),
                     **({f"mean_d_{c}": d[c].mean() for c in d.columns} if len(d) else {})})
    return pd.DataFrame(rows)
