import json, os, sqlite3, numpy as np, torch
from sentence_transformers import SentenceTransformer
rows=[json.loads(l) for l in open("ocr_chunks.jsonl")]
print(f"appending {len(rows)} OCR chunks")
m=SentenceTransformer("google/embeddinggemma-2",
    config_kwargs={"vision_config":None,"audio_config":None},
    model_kwargs={"dtype":torch.bfloat16}, device="mps")
m.max_seq_length=512
with torch.no_grad():
    v=np.asarray(m.encode([r["text"] for r in rows], prompt_name="Document",
        batch_size=16, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
old=np.load("out/text_vecs.npy"); od=[json.loads(l) for l in open("out/docs_text.jsonl")]
print(f"before {old.shape} -> after {old.shape[0]+v.shape[0]}")
np.save("out/text_vecs.npy", np.vstack([old,v]))
with open("out/docs_text.jsonl","a") as f:
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
db="out/fts.db"; c=sqlite3.connect(db)
c.executemany("INSERT INTO fts(rowid,text) VALUES (?,?)",
              [(len(od)+i, r["text"]) for i,r in enumerate(rows)])
c.commit(); c.execute("INSERT INTO fts(fts) VALUES('optimize')"); c.commit(); c.close()
print("done")
