#!/usr/bin/env python3
"""Merge embed shards into single arrays + build the FTS5 index."""
import glob, json, os, sqlite3, sys
import numpy as np
out = sys.argv[1] if len(sys.argv) > 1 else "out"
def merge(pat):
    fs = sorted(glob.glob(os.path.join(out, pat)))
    return np.vstack([np.load(f) for f in fs]) if fs else np.zeros((0, 768), np.float32)
tv, iv = merge("text_*.npy"), merge("img_*.npy")
np.save(os.path.join(out, "text_vecs.npy"), tv)
np.save(os.path.join(out, "img_vecs.npy"), iv)
docs = [json.loads(l) for l in open(os.path.join(out, "docs_text.jsonl"))]
assert len(docs) == len(tv), f"{len(docs)} docs vs {len(tv)} vecs"
db = os.path.join(out, "fts.db")
if os.path.exists(db): os.remove(db)
c = sqlite3.connect(db)
c.execute("CREATE VIRTUAL TABLE fts USING fts5(text, tokenize='unicode61 remove_diacritics 2')")
c.executemany("INSERT INTO fts(rowid, text) VALUES (?,?)",
              [(i, d.get("text") or "") for i, d in enumerate(docs)])
c.commit(); c.execute("INSERT INTO fts(fts) VALUES('optimize')"); c.commit(); c.close()
for f in glob.glob(os.path.join(out, "text_0*.npy")) + glob.glob(os.path.join(out, "img_0*.npy")): os.remove(f)
print(f"text {tv.shape}  img {iv.shape}  fts rows {len(docs)}")
