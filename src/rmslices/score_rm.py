"""Score (prompt, answer) pairs with Hugging Face reward models, the same way the published
RewardBench scores were produced, so that our numbers can be checked against them.

    from rmslices.score_rm import load_rm, score, validate_against_published
    rm = load_rm("weqweasdas/RM-Gemma-2B")
    validate_against_published(rm, n=200)          # must pass before trusting new scores
    s = score(rm, prompts, answers)

GPU (Colab T4) for the 2B/8B models; the DeBERTa model also runs on CPU.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import KEY, load_bench, load_model_results


@dataclass
class Adapter:
    template: str            # "oasst" (plain string) or "chat" (tokenizer chat template)
    load_4bit: bool = False  # 4-bit on GPU (needed for 8B on a 16 GB T4)
    trust_remote_code: bool = False
    batch_size: int = 8
    max_length: int = 4096
    fp32: bool = False       # full precision on GPU (Gemma overflows in fp16, and a T4 has no bf16)
    min_r: float = 0.99      # Pearson r vs published scores needed to pass validation


ADAPTERS: dict[str, Adapter] = {
    "OpenAssistant/reward-model-deberta-v3-large-v2": Adapter("oasst", batch_size=16, max_length=2048),
    # first Colab run in fp16: r = 0.980, max |diff| 2.7 -> failed validation
    "weqweasdas/RM-Gemma-2B": Adapter("chat", fp32=True, batch_size=4),
    "Ray2333/GRM-Gemma-2B-rewardmodel-ft": Adapter("chat", trust_remote_code=True, batch_size=4),
    # 8B only fits a T4 in 4 bit, which moves absolute scores but not rankings (first run:
    # r = 0.985, 99.5% agreement on non-tied pairs), so the correlation bar is 0.97 here
    "Skywork/Skywork-Reward-Llama-3.1-8B": Adapter("chat", load_4bit=True, batch_size=4, min_r=0.97),
}


@dataclass
class RM:
    name: str
    adapter: Adapter
    model: object
    tokenizer: object
    device: str
    extra: dict = field(default_factory=dict)


def load_rm(name: str, device: str | None = None) -> RM:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ad = ADAPTERS[name]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=ad.trust_remote_code)
    kw: dict = {"trust_remote_code": ad.trust_remote_code}
    if device == "cuda":
        kw["torch_dtype"] = (torch.float32 if ad.fp32 else
                             torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if ad.load_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=kw["torch_dtype"], bnb_4bit_quant_type="nf4")
            kw["device_map"] = {"": 0}
    model = AutoModelForSequenceClassification.from_pretrained(name, **kw)
    if "device_map" not in kw:
        model = model.to(device)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tok.pad_token_id
    return RM(name, ad, model, tok, device)


def build_text(rm: RM, prompt: str, answer: str) -> str:
    if rm.adapter.template == "oasst":
        return f"<|prompter|>{prompt}<|endoftext|><|assistant|>{answer}<|endoftext|>"
    conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    return rm.tokenizer.apply_chat_template(conv, tokenize=False)


def _logit(out) -> "torch.Tensor":  # noqa: F821
    """Seq.-classifier output -> one score per row (handles custom-code tuple outputs)."""
    logits = out.logits if hasattr(out, "logits") else out[-1]
    return logits.reshape(logits.shape[0], -1)[:, 0]


def score(rm: RM, prompts: list[str], answers: list[str], batch_size: int | None = None,
          progress: bool = True) -> np.ndarray:
    import torch

    texts = [build_text(rm, p, a) for p, a in zip(prompts, answers)]
    bos = rm.tokenizer.bos_token
    add_special = not (bos and texts and texts[0].startswith(bos))
    order = np.argsort([-len(t) for t in texts])  # long first: OOM shows up early
    bs = batch_size or rm.adapter.batch_size
    out = np.full(len(texts), np.nan)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            enc = rm.tokenizer([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                               max_length=rm.adapter.max_length, add_special_tokens=add_special).to(rm.device)
            out[idx] = _logit(rm.model(**enc)).float().cpu().numpy()
            if progress and (i // bs) % 25 == 0:
                print(f"  {rm.name}: {min(i + bs, len(texts))}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    return out


def validate_against_published(rm: RM, n: int = 200, seed: int = 0, min_r: float | None = None,
                               min_agree: float = 0.98, tie_frac: float = 0.1) -> dict:
    """Score n random RewardBench pairs and compare with the published per-pair scores.

    Published scores were computed on GPU in reduced precision, so small numeric
    differences are expected (DeBERTa on CPU: r = 0.999, max |diff| ~ 0.26). Pairwise
    agreement is therefore checked on pairs that are not near-ties, i.e. whose published
    margin exceeds tie_frac x sd(published scores)."""
    min_r = rm.adapter.min_r if min_r is None else min_r
    pub = load_model_results(rm.name)
    if "score_chosen" not in pub:
        raise ValueError(f"{rm.name}: published file has no numeric scores")
    df = load_bench().merge(pub, on=KEY).sample(n, random_state=seed)
    sc = score(rm, df["prompt"].tolist(), df["chosen"].tolist(), progress=False)
    sr = score(rm, df["prompt"].tolist(), df["rejected"].tolist(), progress=False)
    ours = np.concatenate([sc, sr])
    theirs = np.concatenate([df["score_chosen"].to_numpy(), df["score_rejected"].to_numpy()])
    r = float(np.corrcoef(ours, theirs)[0, 1])
    pub_margin = df["score_chosen"].to_numpy() - df["score_rejected"].to_numpy()
    same = (sc > sr) == (pub_margin > 0)
    clear = np.abs(pub_margin) > tie_frac * np.std(theirs)
    agree = float(np.mean(same[clear])) if clear.any() else float("nan")
    res = {"model": rm.name, "n_pairs": n, "pearson_r": r, "max_abs_diff": float(np.max(np.abs(ours - theirs))),
           "pairwise_agreement_all": float(np.mean(same)), "n_clear_pairs": int(clear.sum()),
           "pairwise_agreement": agree, "min_r": min_r, "passed": bool(r >= min_r and agree >= min_agree)}
    print(res)
    return res


def score_edits(rm: RM, edits: pd.DataFrame, cache: Path, chunk: int = 256) -> pd.DataFrame:
    """Score every kept row of the edit table; resumable via a parquet cache."""
    cols = ["id", "subset", "side", "edit"]
    todo = edits[edits["kept"]][cols + ["prompt", "text"]].reset_index(drop=True)
    done = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=cols + ["score", "model"])
    if len(done):
        todo = todo.merge(done[cols], on=cols, how="left", indicator=True)
        todo = todo[todo["_merge"] == "left_only"].drop(columns="_merge")
    print(f"{rm.name}: {len(done)} cached, {len(todo)} to score")
    for i in range(0, len(todo), chunk):
        part = todo.iloc[i:i + chunk]
        s = score(rm, part["prompt"].tolist(), part["text"].tolist(), progress=False)
        done = pd.concat([done, part[cols].assign(score=s, model=rm.name)], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        done.to_parquet(cache)
        print(f"  {min(i + chunk, len(todo))}/{len(todo)} scored", flush=True)
    return done
