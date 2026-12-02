import json, numpy as np, torch
from PIL import Image
from sentence_transformers import SentenceTransformer
m=SentenceTransformer("google/embeddinggemma-2", config_kwargs={"audio_config":None},
                      model_kwargs={"dtype":torch.bfloat16}, device="mps")
def prep(p,w=1100):
    im=Image.open(p).convert("RGB")
    return im.resize((w,int(im.height*w/im.width)),Image.LANCZOS) if im.width>w else im
imgs=[prep(f"pages/p{i}.png") for i in (1,2,3,4,5)]
chunks=json.load(open("chunks.json"))[:30]
Q=["how much income tax did I owe in 2021","DHL courier receipt for a parcel",
   "utility costs statement","university employment contract","German grammar exercises",
   "rental deposit receipt","bank statement","insurance policy","travel booking confirmation",
   "phone bill monthly charges"]
with torch.no_grad():
    I=np.asarray(m.encode([{"image":i} for i in imgs],normalize_embeddings=True,show_progress_bar=False))
    T=np.asarray(m.encode([c["text"] for c in chunks],prompt_name="Document",normalize_embeddings=True,show_progress_bar=False))
    q=np.asarray(m.encode(Q,prompt_name="SearchQuery",normalize_embeddings=True,show_progress_bar=False))
si, st = q@I.T, q@T.T
print(f"{'query':45s} {'max→image':>10s} {'max→text':>9s} {'delta':>7s}")
for k,qq in enumerate(Q):
    print(f"{qq[:45]:45s} {si[k].max():10.3f} {st[k].max():9.3f} {st[k].max()-si[k].max():+7.3f}")
print(f"\nMEAN max sim  -> images {si.max(1).mean():.3f}   -> text {st.max(1).mean():.3f}")
print(f"global mean sim -> images {si.mean():.3f}   -> text {st.mean():.3f}")
print(f"\nIf we simply merge both lists and sort by cosine, text wins "
      f"{(st.max(1)>si.max(1)).mean()*100:.0f}% of the time.")
