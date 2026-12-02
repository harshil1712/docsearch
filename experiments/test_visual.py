#!/usr/bin/env python3
"""
Cross-modal test: can a TEXT query retrieve a SCANNED PAGE that was never OCR'd?

Index = 5 scanned page images + 30 text chunks (distractors), all in one matrix.
Query = natural-language text. The correct page must rank #1.

Ground truth from visual inspection of the rendered pages (no OCR used anywhere).
"""
import json
import time

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

MODEL = "google/embeddinggemma-2"
TEXT_IMAGE = {"audio_config": None}          # 440M: text + vision, no audio
MAXW = 1100                                   # downscale big scans

# page file -> what it actually is (read off the image by eye)
PAGES = {
    "pages/p1.png": "German utility / service-charge statement",
    "pages/p2.png": "German income tax assessment, 2021",
    "pages/p3.png": "university employment contract",
    "pages/p4.png": "courier shipment / cash receipt",
    "pages/p5.png": "German grammar workbook",
}

QUERIES = [
    ("how much income tax did I owe in 2021", "pages/p2.png"),
    ("courier receipt tracking number for a parcel", "pages/p4.png"),
    ("utility costs and service charge statement for the apartment", "pages/p1.png"),
    ("university employment contract", "pages/p3.png"),
    ("German grammar exercises book", "pages/p5.png"),
]


def prep(path):
    im = Image.open(path).convert("RGB")
    if im.width > MAXW:
        im = im.resize((MAXW, int(im.height * MAXW / im.width)), Image.LANCZOS)
    return im


def main():
    print("loading text+vision 440M bf16 ...")
    m = SentenceTransformer(MODEL, config_kwargs=TEXT_IMAGE,
                            model_kwargs={"dtype": torch.bfloat16}, device="mps")
    print(f"  modalities: {m.modalities}")

    imgs = {p: prep(p) for p in PAGES}
    print(f"  page sizes: {[im.size for im in imgs.values()]}")

    t0 = time.time()
    with torch.no_grad():
        ivec = np.asarray(m.encode([{"image": im} for im in imgs.values()],
                                   normalize_embeddings=True, show_progress_bar=False))
    print(f"  {len(imgs)} pages embedded in {time.time()-t0:.1f}s "
          f"({(time.time()-t0)/len(imgs):.2f}s/page)")

    chunks = json.load(open("chunks.json"))[:30]
    with torch.no_grad():
        tvec = np.asarray(m.encode([c["text"] for c in chunks], prompt_name="Document",
                                   normalize_embeddings=True, batch_size=8,
                                   show_progress_bar=False))

    labels = list(imgs.keys()) + [c["src"] for c in chunks]
    index = np.vstack([ivec, tvec])
    print(f"  index: {ivec.shape[0]} images + {tvec.shape[0]} text chunks = {index.shape}")

    print("\ntext query -> scanned page retrieval")
    qtexts = [q for q, _ in QUERIES]
    with torch.no_grad():
        qvec = np.asarray(m.encode(qtexts, prompt_name="SearchQuery",
                                   normalize_embeddings=True, show_progress_bar=False))

    sims = qvec @ index.T
    hits = 0
    for (q, truth), row in zip(QUERIES, sims):
        order = np.argsort(-row)
        top = labels[order[0]]
        ok = top == truth
        hits += ok
        rank = int(np.where(np.array(labels)[order] == truth)[0][0]) + 1
        print(f"  {'PASS' if ok else 'FAIL'}  rank={rank}  {q!r}")
        print(f"        -> {top.split('/')[-1]}  (sim {row[order[0]]:.3f})")

    print(f"\n  cross-modal recall@1: {hits}/{len(QUERIES)}")


if __name__ == "__main__":
    main()
