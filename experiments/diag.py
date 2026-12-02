import numpy as np, torch
from PIL import Image
from sentence_transformers import SentenceTransformer
M="google/embeddinggemma-2"
m=SentenceTransformer(M, config_kwargs={"audio_config":None}, model_kwargs={"dtype":torch.bfloat16}, device="mps")
PAGES={"p1":"pages/p1.png","p2":"pages/p2.png","p3":"pages/p3.png","p4":"pages/p4.png","p5":"pages/p5.png"}
def prep(p,w):
    im=Image.open(p).convert("RGB")
    return im.resize((w,int(im.height*w/im.width)),Image.LANCZOS) if im.width>w else im
Q=[("en","how much income tax did I owe in 2021","p2"),
   ("de","Einkommensteuerbescheid 2021 Finanzamt","p2"),
   ("de","Nebenkostenabrechnung Heizkosten Wohnung","p1"),
   ("en","utility costs and heating statement","p1")]
for w in (1100,1600,2400):
    imgs=[prep(p,w) for p in PAGES.values()]
    with torch.no_grad():
        I=np.asarray(m.encode([{"image":i} for i in imgs],normalize_embeddings=True,show_progress_bar=False))
        qv=np.asarray(m.encode([q for _,q,_ in Q],prompt_name="SearchQuery",normalize_embeddings=True,show_progress_bar=False))
    S=qv@I.T
    print(f"\n--- width {w}px, images only (5 pages) ---")
    for (lang,q,truth),row in zip(Q,S):
        order=np.argsort(-row); top=list(PAGES.keys())[order[0]]
        rank=int(np.where(np.array(list(PAGES.keys()))[order]==truth)[0][0])+1
        print(f"  [{lang}] rank={rank} top={top} sim={row[order[0]]:.3f}  {q!r}")
