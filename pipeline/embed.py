#!/usr/bin/env python3
"""
Embed the staged corpus on the Mac. Writes shards so a crash doesn't lose work.

  text chunks  -> 270M text-only slice, bf16   (identical vectors to 440M, proven)
  page renders -> 440M text+vision, bf16       (vision encoder required)
  images       -> 440M text+vision, bf16

Output: out/text_*.npy, out/img_*.npy, out/docs.jsonl
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

MODEL = "google/embeddinggemma-2"
TEXT_ONLY = {"vision_config": None, "audio_config": None}
TEXT_IMAGE = {"audio_config": None}
TEXT_BS = 16
IMG_BS = 4
SHARD = 1000
MAXW = 1400


def log(*a):
    print(*a, flush=True)


def embed_text(stage, out):
    rows = [json.loads(l) for l in open(os.path.join(stage, "chunks.jsonl"))]
    texts = [r["text"] for r in rows if r.get("text")]
    meta = [r for r in rows if r.get("text")]
    log(f"text: {len(texts)} chunks")

    m = SentenceTransformer(MODEL, config_kwargs=TEXT_ONLY,
                            model_kwargs={"dtype": torch.bfloat16}, device="mps")
    m.max_seq_length = 512

    shards, t0 = [], time.time()
    for i in range(0, len(texts), SHARD):
        p_done = os.path.join(out, f"text_{i//SHARD:04d}.npy")
        if os.path.exists(p_done):
            log(f"  text {i}..{i+SHARD} cached, skip"); continue
        chunk = texts[i:i + SHARD]
        with torch.no_grad():
            v = m.encode(chunk, prompt_name="Document", batch_size=TEXT_BS,
                         normalize_embeddings=True, show_progress_bar=False)
        v = np.asarray(v, dtype=np.float32)
        p = os.path.join(out, f"text_{i//SHARD:04d}.npy")
        np.save(p, v)
        shards.append(p)
        done = i + len(chunk)
        rate = done / (time.time() - t0)
        log(f"  text {done}/{len(texts)}  {rate:.1f} c/s  eta {(len(texts)-done)/rate/60:.1f} min")
    del m
    torch.mps.empty_cache()
    with open(os.path.join(out, "docs_text.jsonl"), "w") as f:
        for r in meta:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return shards


def prep(path):
    im = Image.open(path).convert("RGB")
    if im.width > MAXW:
        im = im.resize((MAXW, int(im.height * MAXW / im.width)), Image.LANCZOS)
    return im


def embed_images(stage, out):
    rows = []
    for l in open(os.path.join(stage, "chunks.jsonl")):
        r = json.loads(l)
        if r.get("kind") == "page":
            r["file"] = os.path.join(stage, r["file"])
            rows.append(r)
    for l in open(os.path.join(stage, "images.jsonl")):
        r = json.loads(l)
        r["file"] = os.path.join(stage, r["file"])
        rows.append(r)
    rows = [r for r in rows if os.path.exists(r["file"])]
    log(f"images: {len(rows)}")

    m = SentenceTransformer(MODEL, config_kwargs=TEXT_IMAGE,
                            model_kwargs={"dtype": torch.bfloat16}, device="mps")
    shards, t0 = [], time.time()
    for i in range(0, len(rows), 50):
        p_done = os.path.join(out, f"img_{i//50:04d}.npy")
        if os.path.exists(p_done):
            log(f"  img {i}..{i+50} cached, skip"); continue
        batch = rows[i:i + 50]
        imgs = []
        for r in batch:
            try:
                imgs.append(prep(r["file"]))
            except Exception:
                imgs.append(Image.new("RGB", (64, 64), "white"))
        with torch.no_grad():
            v = m.encode([{"image": im} for im in imgs], batch_size=IMG_BS,
                         normalize_embeddings=True, show_progress_bar=False)
        v = np.asarray(v, dtype=np.float32)
        p = os.path.join(out, f"img_{i//50:04d}.npy")
        np.save(p, v)
        shards.append(p)
        done = i + len(batch)
        rate = done / (time.time() - t0)
        log(f"  img {done}/{len(rows)}  {rate:.2f} img/s  eta {(len(rows)-done)/rate/60:.1f} min")
    with open(os.path.join(out, "docs_img.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("kind", "path", "page") if k in r},
                               ensure_ascii=False) + "\n")
    return shards


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "stage"
    out = sys.argv[2] if len(sys.argv) > 2 else "out"
    os.makedirs(out, exist_ok=True)
    log("=== text ===")
    embed_text(stage, out)
    log("=== images ===")
    embed_images(stage, out)
    log("DONE")


if __name__ == "__main__":
    main()
