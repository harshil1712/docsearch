import json, os, re
S = "/volume2/docker/docsearch/staging"
VOWELS = set("aeiouyäöüàáâãåæéèêëíìîïóòôõøúùûüýÿ")

def soup(t):
    toks = t.split()
    if len(toks) < 40: return False
    short = sum(1 for x in toks if len(x) <= 2)/len(toks)
    a = [c for c in t if c.isalpha()]
    if not a: return True
    lat = [c for c in a if ord(c) < 0x250]
    if len(lat) < 0.6*len(a): return short > 0.55
    return short > 0.50 or (sum(1 for c in lat if c.lower() in VOWELS)/len(lat)) < 0.20

def chunks(t, size=1400, ov=200):
    t = re.sub(r"\s+", " ", t).strip()
    out, i = [], 0
    while i < len(t):
        p = t[i:i+size].strip()
        if len(p) > 100 and not soup(p): out.append(p)
        step = len(p) - ov
        if step <= 0 or i + len(p) >= len(t): break
        i += step
    return out

# map rendered/staged file -> (source path, page)
src = {}
for l in open(os.path.join(S, "chunks.jsonl")):
    d = json.loads(l)
    if d.get("kind") == "page":
        src[os.path.basename(d["file"]).rsplit(".", 1)[0]] = (d["path"], d["page"])
for l in open(os.path.join(S, "images.jsonl")):
    d = json.loads(l)
    if d.get("file"):
        src[os.path.basename(d["file"]).rsplit(".", 1)[0]] = (d["path"], None)

n_out = n_skip = 0
with open(os.path.join(S, "ocr_chunks.jsonl"), "w") as f:
    for fn in sorted(os.listdir(os.path.join(S, "ocr"))):
        if not fn.endswith(".txt"): continue
        key = fn[:-4]
        if key not in src: continue
        path, page = src[key]
        try: t = open(os.path.join(S, "ocr", fn), encoding="utf-8", errors="ignore").read()
        except OSError: continue
        if len(t.strip()) < 60: n_skip += 1; continue
        cs = chunks(t)
        if not cs: n_skip += 1; continue
        for j, c in enumerate(cs):
            f.write(json.dumps({"kind": "text", "path": path, "page": page,
                                "chunk": j, "text": c, "ocr": True},
                               ensure_ascii=False) + "\n")
            n_out += 1
print(json.dumps({"ocr_chunks": n_out, "skipped_files": n_skip}))
