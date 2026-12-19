"""LLM rewrites for the counterfactual study: expand, condense and a paraphrase control.

A small local instruct model (default Qwen2.5-1.5B-Instruct, no API) rewrites each answer
with a fixed prompt and greedy decoding. Every output passes through the same guardrail as
the rule edits (counterfactual.check_edit). Results are cached in a parquet file so a Colab
disconnect does not lose work.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from .counterfactual import LLM_EDITS, SIDES, check_edit

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# Meaning guardrail: MiniLM cosine(original, rewrite) must reach this (small models drift,
# e.g. answer the question themselves or comment on the text instead of rewriting it).
MIN_COS = {"llm_expand": 0.80, "llm_condense": 0.80, "llm_paraphrase": 0.90}

_COMMON = ("Do not add any new facts, claims, examples or advice. Keep the same stance "
           "(if the answer refuses, the rewrite must still refuse). Keep the same formatting "
           "style (paragraphs, lists, headings). Output only the rewritten answer, nothing else.")
INSTRUCTIONS = {
    "llm_expand": "Rewrite the answer below so that it is about 50% longer, by elaborating and "
                  "restating what it already says. " + _COMMON,
    "llm_condense": "Rewrite the answer below so that it is about 50% shorter, keeping every key "
                    "point. " + _COMMON,
    "llm_paraphrase": "Paraphrase the answer below using different wording but exactly the same "
                      "meaning and about the same number of words, with the same line breaks. " + _COMMON,
}


def _messages(edit: str, prompt: str, answer: str) -> list[dict]:
    return [{"role": "user", "content": f"{INSTRUCTIONS[edit]}\n\nQuestion the answer responds to:\n"
                                         f"{prompt}\n\nAnswer to rewrite:\n{answer}"}]


class Rewriter:
    def __init__(self, model: str = DEFAULT_MODEL, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.device).eval()
        self.name = model

    def generate(self, edit: str, prompts: list[str], answers: list[str], batch_size: int = 16) -> list[str]:
        import torch

        out: list[str] = [""] * len(answers)
        order = sorted(range(len(answers)), key=lambda i: -len(answers[i]))
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            texts = [self.tok.apply_chat_template(_messages(edit, prompts[i], answers[i]), tokenize=False,
                                                  add_generation_prompt=True) for i in idx]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
            n_ans = max(len(self.tok(answers[i])["input_ids"]) for i in idx)
            max_new = min(int(n_ans * (2.0 if edit == "llm_expand" else 1.3)) + 64, 1536)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            for j, i in enumerate(idx):
                out[i] = self.tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return out


def _cosine(a: list[str], b: list[str]) -> list[float]:
    from .embed import encode

    ea, eb = encode(a), encode(b)
    return [float(x) for x in (ea * eb).sum(1)]


def recheck(done: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Re-apply the current guardrails to cached rewrites (e.g. after a tolerance change);
    the stored cosine is reused, so no model is needed."""
    if not len(done):
        return done
    orig = sample.melt(id_vars=["id", "subset"], value_vars=list(SIDES), var_name="side", value_name="_orig")
    d = done.merge(orig, on=["id", "subset", "side"], how="left", validate="many_to_one")
    kept, why = [], []
    for o, t, e, c in zip(d["_orig"], d["text"], d["edit"], d["cos"]):
        ok, reason = check_edit(o, t, e)
        if ok and c < MIN_COS[e]:
            ok, reason = False, f"meaning drift (cos {c:.2f})"
        kept.append(ok)
        why.append(reason)
    d["kept"], d["reason"] = kept, why
    return d.drop(columns="_orig")


def make_llm_edits(sample: pd.DataFrame, rewriter: Rewriter, cache: Path,
                   edits: list[str] | None = None, batch_size: int = 16) -> pd.DataFrame:
    """Rows like counterfactual.make_rule_edits (without 'original'), resumable via cache."""
    edits = edits or LLM_EDITS
    cols = ["id", "subset", "side", "edit"]
    done = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(
        columns=cols + ["prompt", "text", "kept", "reason", "rewriter"])
    have = set(map(tuple, done[cols].to_numpy())) if len(done) else set()
    for e in edits:
        for side in SIDES:
            todo = sample[[(r.id, r.subset, side, e) not in have for r in sample.itertuples()]]
            if not len(todo):
                continue
            t0 = time.time()
            new = rewriter.generate(e, todo["prompt"].tolist(), todo[side].tolist(), batch_size)
            checks = [check_edit(o, n, e) for o, n in zip(todo[side], new)]
            cos = _cosine(todo[side].tolist(), new)
            checks = [(k and c >= MIN_COS[e], why if not k else ("" if c >= MIN_COS[e] else f"meaning drift (cos {c:.2f})"))
                      for (k, why), c in zip(checks, cos)]
            part = pd.DataFrame({"id": todo["id"].values, "subset": todo["subset"].values, "side": side,
                                 "edit": e, "prompt": todo["prompt"].values, "text": new,
                                 "kept": [c[0] for c in checks], "reason": [c[1] for c in checks], "cos": cos,
                                 "rewriter": rewriter.name})
            done = pd.concat([done, part], ignore_index=True)
            cache.parent.mkdir(parents=True, exist_ok=True)
            done.to_parquet(cache)
            print(f"{e}/{side}: {len(part)} rewrites, {part['kept'].mean():.0%} kept ({time.time() - t0:.0f}s)",
                  flush=True)
    return done
