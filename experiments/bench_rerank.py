import time, torch, psutil, os
from sentence_transformers import CrossEncoder
q="how much did I pay for health insurance"
docs=[
 "Filing notes for the tax return. Attach the employer certificate and the policy document. Submit via the tax portal before the deadline.",
 "Contribution statement. Monthly health-insurance contribution 123.45 EUR, employer share 61.72 EUR, employee share 61.73 EUR.",
 "Payroll statement, June 2025. Health fund: Example Health Fund. Contribution: health 111.11 EUR, pension 222.22 EUR, unemployment 33.33 EUR.",
 "Docker - https://hub.docker.com/v2/repositories/n8nio/n8n GitHub -> Repository -> Get -> n8n-io.",
] * 5  # 20 pairs
for name in ["cross-encoder/mmarco-mMiniLMv2-L12-H384-v1","BAAI/bge-reranker-base"]:
    try:
        t0=time.time()
        m=CrossEncoder(name, max_length=512, device="cpu")
        load=time.time()-t0
        rss=psutil.Process(os.getpid()).memory_info().rss/1e6
        m.predict([(q,d) for d in docs[:2]], show_progress_bar=False)  # warm
        for n in (8,20):
            t=time.time(); s=m.predict([(q,d) for d in docs[:n]], show_progress_bar=False); dt=time.time()-t
            print(f"  {name.split('/')[-1]:38s} n={n:2d}  {dt*1000:6.0f}ms  ({dt*1000/n:.0f}ms/pair)  load {load:.1f}s  rss {rss:.0f}MB")
        print(f"      scores[:4] = {[round(float(x),3) for x in s[:4]]}")
        del m
    except Exception as e:
        print(f"  {name}: FAILED {type(e).__name__}: {str(e)[:90]}")
