import json, time, torch, numpy as np
from sentence_transformers import SentenceTransformer
texts=[json.loads(l)["text"] for l in open("sample_chunks.jsonl")][:192]
print(f"{len(texts)} chunks, avg {np.mean([len(t) for t in texts]):.0f} chars\n")
def run(dev, cfg, label, bss):
    try:
        m=SentenceTransformer("google/embeddinggemma-2", config_kwargs=cfg,
                              model_kwargs={"dtype":torch.bfloat16}, device=dev)
    except Exception as e:
        print(f"  {label}: load failed {e}"); return
    for bs in bss:
        try:
            with torch.no_grad():
                m.encode(texts[:4],batch_size=4,normalize_embeddings=True,show_progress_bar=False)
                t=time.time(); m.encode(texts,batch_size=bs,normalize_embeddings=True,show_progress_bar=False)
                dt=time.time()-t
            print(f"  {label:12s} bs={bs:3d}  {len(texts)/dt:6.2f} c/s  -> 55856 in {55856/(len(texts)/dt)/3600:5.2f} h")
        except Exception as e:
            print(f"  {label:12s} bs={bs:3d}  FAIL {type(e).__name__}")
            if dev=="mps": torch.mps.empty_cache()
    del m
    if dev=="mps": torch.mps.empty_cache()
T={"vision_config":None,"audio_config":None}
run("mps",T,"270M mps",[8,16,32,64])
run("cpu",T,"270M cpu",[16,32])
