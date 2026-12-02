#!/usr/bin/env python3
"""
EG2 validation: can we index with one encoder config/precision and query with another?

Q1  Does the text-only (270M) config produce the same vectors as the full model?
Q2  Does bf16 vs fp32 matter?
Q3  End-to-end: index with A, query with B -> does retrieval agree?

EG2 activations are incompatible with float16 (per model card): bf16 or fp32 only.
"""
import json
import sys
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL = "google/embeddinggemma-2"
TEXT_ONLY = {"vision_config": None, "audio_config": None}
TEXT_IMAGE = {"audio_config": None}


def load(config, dtype, label):
    t0 = time.time()
    kw = dict(config_kwargs=config, device="mps")
    try:
        m = SentenceTransformer(MODEL, model_kwargs={"dtype": dtype}, **kw)
    except TypeError:
        m = SentenceTransformer(MODEL, model_kwargs={"torch_dtype": dtype}, **kw)
    n = sum(p.numel() for p in m.parameters())
    print(f"  [{label}] loaded in {time.time()-t0:.1f}s  params={n/1e6:.0f}M  dtype={next(m.parameters()).dtype}")
    return m


def encode(model, texts, prompt_name=None):
    t0 = time.time()
    with torch.no_grad():
        v = model.encode(texts, prompt_name=prompt_name, normalize_embeddings=True,
                         batch_size=8, show_progress_bar=False)
    print(f"    encoded {len(texts)} in {time.time()-t0:.1f}s")
    return np.asarray(v)


def cos(a, b):
    return float((a * b).sum(axis=1).mean())


def rank_agreement(docA, qB, docB):
    """Does querying A-docs with B-queries pick the same doc as B-docs with B-queries?"""
    sA, sB = docA @ qB.T, docB @ qB.T          # (n_docs, n_queries)
    topA, topB = sA.argmax(0), sB.argmax(0)
    agree = float((topA == topB).mean())
    # recall@1 against the diagonal (query i should retrieve doc i)
    r1A = float((topA == np.arange(len(topA))).mean())
    r1B = float((topB == np.arange(len(topB))).mean())
    return agree, r1A, r1B


def main():
    chunks = json.load(open("chunks.json"))
    docs = [c["text"] for c in chunks]
    # pseudo-queries: the first ~12 words of each document
    queries = [" ".join(d.split()[:12]) for d in docs]
    print(f"corpus: {len(docs)} chunks from {len(set(c['src'] for c in chunks))} documents\n")

    print("Q1/Q2 — encoder config + precision")
    variants = {
        "full-740M-bf16": (None, torch.bfloat16),
        "text+vision-440M-bf16": (TEXT_IMAGE, torch.bfloat16),
        "text-only-270M-bf16": (TEXT_ONLY, torch.bfloat16),
        "text-only-270M-fp32": (TEXT_ONLY, torch.float32),
    }
    vecs = {}
    for label, (cfg, dt) in variants.items():
        m = load(cfg, dt, label)
        vecs[label] = encode(m, docs, prompt_name="Document")
        del m
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    print("\nCosine agreement between document vectors")
    base = "text-only-270M-fp32"
    for label in vecs:
        print(f"  {label:26s} vs {base}: {cos(vecs[label], vecs[base]):.6f}")
    print(f"\n  full vs text+vision: {cos(vecs['full-740M-bf16'], vecs['text+vision-440M-bf16']):.6f}")

    print("\nQ3 — retrieval agreement (query embedded with text-only-270M-bf16)")
    qm = load(TEXT_ONLY, torch.bfloat16, "query-270M-bf16")
    q = encode(qm, queries, prompt_name="SearchQuery")
    for label in vecs:
        agree, r1A, r1B = rank_agreement(vecs[label], q, vecs["text-only-270M-bf16"])
        print(f"  docs={label:26s} top1-agreement={agree*100:5.1f}%  recall@1={r1A*100:5.1f}%")

    print("\nDone.")


if __name__ == "__main__":
    main()
