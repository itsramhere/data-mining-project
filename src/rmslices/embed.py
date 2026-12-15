"""Embedding + topic features (CPU is fine: MiniLM on ~9k texts takes a few minutes).

Adds to the pair-feature table:
  emb_cos_cr   cosine(chosen, rejected)          - how similar the two answers are
  emb_rel_c    cosine(prompt, chosen)            - relevance of the chosen answer
  emb_rel_r    cosine(prompt, rejected)
  d_emb_rel    emb_rel_c - emb_rel_r             - is the chosen answer the more on-topic one?
  topic        KMeans cluster of the prompt embedding, labelled by its top TF-IDF terms
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DATA_DIR

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def encode(texts: list[str], batch_size: int = 64) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(MODEL, device="cpu")
    m.max_seq_length = 256
    return m.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 500)


def cached_embeddings(bench: pd.DataFrame) -> dict[str, np.ndarray]:
    path = DATA_DIR / "embeddings.npz"
    if path.exists():
        z = np.load(path)
        if len(z["prompt"]) == len(bench):
            return dict(z)
    out = {col: encode(bench[col].fillna("").tolist()) for col in ["prompt", "chosen", "rejected"]}
    np.savez_compressed(path, **out)
    return out


def topic_labels(prompts: pd.Series, labels: np.ndarray, n_terms: int = 3) -> dict[int, str]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = pd.Series(prompts.fillna("").values).groupby(labels).apply(" ".join)
    tf = TfidfVectorizer(stop_words="english", max_features=20000, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    X = tf.fit_transform(docs.values)
    vocab = np.array(tf.get_feature_names_out())
    names = {}
    for row, k in enumerate(docs.index):
        top = vocab[np.asarray(X[row].todense()).ravel().argsort()[::-1][:n_terms]]
        names[int(k)] = f"t{k}:" + "/".join(top)
    return names


def embedding_features(bench: pd.DataFrame, k_topics: int = 20, seed: int = 0) -> pd.DataFrame:
    from sklearn.cluster import KMeans

    e = cached_embeddings(bench)
    p, c, r = e["prompt"], e["chosen"], e["rejected"]
    f = pd.DataFrame({
        "emb_cos_cr": (c * r).sum(1),
        "emb_rel_c": (p * c).sum(1),
        "emb_rel_r": (p * r).sum(1),
    })
    f["d_emb_rel"] = f["emb_rel_c"] - f["emb_rel_r"]
    km = KMeans(k_topics, n_init=10, random_state=seed).fit(p)
    names = topic_labels(bench["prompt"], km.labels_)
    f["topic"] = [names[int(k)] for k in km.labels_]
    return f
