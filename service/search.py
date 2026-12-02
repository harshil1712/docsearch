#!/usr/bin/env python3
"""
Document search over the NAS corpus.

  query -> EG2 270M text-only (fp32) -> 768-d vector
        -> dense over text chunks  ─┐
        -> dense over page images  ─┼─ RRF (rank fusion, per-list weights)
        -> BM25 over text chunks   ─┘
        -> results

Why RRF and not raw cosine: a mixed text+image index has a measured ~0.033
cosine bias toward text (mean max-sim 0.674 vs 0.641). Fusing on ranks makes
the two modalities comparable without hand-tuning an offset.

Usage
  python search.py serve  [--port 8081]
  python search.py query "invoice 2024"
"""
import argparse
import hmac
import html
import json
import os
import sqlite3
import string
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.parse
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

INDEX = os.environ.get("DOCSEARCH_INDEX", "/index")
CORPUS = os.environ.get("DOCSEARCH_CORPUS", "/corpus")
MODEL = "google/embeddinggemma-2"
# RRF rank constant. 60 is the literature default. Swept 1..60 empirically: no
# measurable effect here, because the rank term below is normalised.
RRF_K = int(os.environ.get("RRF_K", "60"))
W_TEXT = float(os.environ.get("W_TEXT", "1.0"))
W_IMG = float(os.environ.get("W_IMG", "1.0"))
W_BM25 = float(os.environ.get("W_BM25", "0.8"))

# Stage 2: cross-encoder rerank. 118M multilingual MMARCO model — 20 ms/pair on
# this CPU vs 74 ms for bge-reranker-base, and it fixes the one semantic miss
# that rank fusion could not. RERANK_N trades latency for recall of the
# candidate pool; RERANK_MIN is the confidence floor that lets unanswerable
# queries return nothing instead of noise.
RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
# Off by default: measured worse on this corpus. The candidate pool (top 16 by
# fusion) did not contain the answer for the one failing query -- its document
# sits at dense rank 86 -- and the cross-encoder's score distribution did not
# transfer to German administrative documents (one query collapsed to 1 hit).
# Kept behind RERANK_N>0 for experimentation.
RERANK_N = int(os.environ.get("RERANK_N", "0"))
RERANK_MIN = float(os.environ.get("RERANK_MIN", "-2.0"))

# Confidence floor on the best dense cosine. Measured on 12 answerable queries
# (0.717-0.817) vs 6 unanswerable (0.590-0.699) -- a clean gap at 0.70, so
# "no answer" is detectable without a second model. Small calibration set.
MIN_SIM = float(os.environ.get("MIN_SIM", "0.70"))

# Optional bearer token. Empty = no auth (homelab default). Set DOCSEARCH_TOKEN
# for anything reachable beyond a trusted network.
TOKEN = os.environ.get("DOCSEARCH_TOKEN", "")
# Host header allowlist; empty disables the check (DNS-rebinding hardening).
ALLOWED_HOSTS = {h.strip() for h in os.environ.get("DOCSEARCH_ALLOWED_HOSTS", "").split(",") if h.strip()}
MAX_QUERY_CHARS = 500
MAX_FTS_TOKENS = 20
MAX_K = 50
SOCKET_TIMEOUT = 15

# Fusion mode. Pure RRF scores on rank alone, so a document BM25 finds at rank 5
# (0.8/65 = 0.0123) can never beat a dense rank-1 (1.0/61 = 0.0164) -- the answer
# is in the candidate pool and fusion discards it. "hybrid" blends a normalised
# rank term with each list's own normalised score, so an exceptional match in any
# list can win instead of merely contributing.
FUSION = os.environ.get("FUSION", "hybrid")
FUSION_ALPHA = float(os.environ.get("FUSION_ALPHA", "0.5"))


def is_identifier(q):
    """Identifier-shaped queries are answered by BM25, so the dense cosine is
    not a meaningful confidence signal for them (a bare number embeds to noise).
    """
    import re
    return any(len(re.sub(r"\D", "", t)) >= 6 for t in q.split()) or '"' in q


def weights_for(q):
    """Per-query list weights.

    Fixed weights have a structural flaw: RRF scores depend only on rank, so a
    perfect BM25 hit (w/(K+1)) can never outrank a dense rank-1 (W/(K+1)) unless
    the BM25 weight is higher. For identifier-shaped queries -- a long digit run
    like an AWB or invoice number, or an explicit quote -- dense retrieval is
    close to noise and exact matching is the whole answer, so the weights flip.
    """
    import re
    if is_identifier(q):
        return 0.4, 0.3, 3.0          # text, image, bm25
    return W_TEXT, W_IMG, W_BM25

_state = {}
_lock = threading.Lock()            # guards sqlite + model inference
_infer = threading.Semaphore(1)     # one embedding at a time (CPU-bound)
_active = threading.BoundedSemaphore(8)   # cap concurrent request handlers


def load():
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    m = SentenceTransformer(MODEL,
                            config_kwargs={"vision_config": None, "audio_config": None},
                            model_kwargs={"dtype": torch.float32}, device="cpu")
    m.max_seq_length = 512
    m.encode(["warmup"], prompt_name="SearchQuery", normalize_embeddings=True,
             show_progress_bar=False)

    tv = np.load(os.path.join(INDEX, "text_vecs.npy"))
    tdocs = [json.loads(l) for l in open(os.path.join(INDEX, "docs_text.jsonl"))]
    iv = np.load(os.path.join(INDEX, "img_vecs.npy"))
    idocs = [json.loads(l) for l in open(os.path.join(INDEX, "docs_img.jsonl"))]

    db = sqlite3.connect(f"file:{os.path.join(INDEX, 'fts.db')}?mode=ro",
                         uri=True, check_same_thread=False)

    # scanned pages have no text of their own; use the OCR chunk for the same
    # (path, page) so the cross-encoder has something to read.
    ocr = {}
    for d in tdocs:
        if d.get("ocr"):
            ocr.setdefault((d["path"], d.get("page")), d.get("text") or "")

    reranker = None
    if RERANK_N > 0:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(RERANK_MODEL, max_length=512, device="cpu")
        reranker.predict([("warm", "up")], show_progress_bar=False)

    # Only files that were actually indexed may be served by /file. Without
    # this, any readable file under CORPUS is downloadable -- including
    # .ssh/, .bash_history, .env and anything extract.py deliberately skipped.
    # Keyed by NFC so a client sending a precomposed umlaut matches a corpus
    # stored decomposed (and vice versa); the value is the on-disk spelling,
    # which is what must be used to resolve the file.
    servable = {}
    for d in tdocs + idocs:
        if d.get("path"):
            servable[unicodedata.normalize("NFC", d["path"])] = d["path"]

    _state.update(model=m, tv=tv, tdocs=tdocs, iv=iv, idocs=idocs, db=db,
                  servable=servable,
                  reranker=reranker, ocr=ocr, ready=True,
                  load_s=round(time.time() - t0, 1))
    print(f"ready in {time.time()-t0:.1f}s: {len(tdocs)} text chunks, "
          f"{len(idocs)} images", flush=True)


def embed_query(q):
    with _infer, torch.no_grad():
        return np.asarray(_state["model"].encode(
            [q], prompt_name="SearchQuery", normalize_embeddings=True,
            show_progress_bar=False))[0].astype(np.float32)


def search(q, k=10):
    t0 = time.time()
    qv = embed_query(q)
    w_text, w_img, w_bm25 = weights_for(q)
    lists = []

    tv = _state["tv"]
    best_sim = 0.0
    if len(tv):
        s = tv @ qv
        best_sim = float(s.max())
        top = np.argsort(-s)[:50]
        lists.append(("text", w_text, [(int(i), float(s[i])) for i in top]))

    iv = _state["iv"]
    if len(iv):
        s = iv @ qv
        top = np.argsort(-s)[:50]
        lists.append(("img", w_img, [(int(i), float(s[i])) for i in top]))

    try:
        # two columns: (path, text). The path is weighted higher because a
        # filename or folder ("health insurance docs/Employer Certificate")
        # carries strong type signal that the body text often lacks.
        with _lock:                       # sqlite3 connection is not thread-safe
            rows = _state["db"].execute(
                "SELECT rowid, bm25(fts, 2.0, 1.0) FROM fts WHERE fts MATCH ? "
                "ORDER BY bm25(fts, 2.0, 1.0) LIMIT 50", (_fts_query(q),)).fetchall()
        lists.append(("bm25", w_bm25, [(int(r[0]), -float(r[1])) for r in rows]))
    except sqlite3.Error:
        pass

    fused = {}
    for name, w, items in lists:
        if not items:
            continue
        raw = [sc for _, sc in items]
        lo, hi = min(raw), max(raw)
        span = hi - lo
        for rank, (idx, score) in enumerate(items):
            key = (name, idx)
            if FUSION == "rrf":
                fused[key] = fused.get(key, 0.0) + w / (RRF_K + rank + 1)
            else:
                rank_term = (RRF_K + 1) / (RRF_K + rank + 1)      # 1.0 at rank 0
                score_term = (score - lo) / span if span > 1e-9 else 1.0
                fused[key] = fused.get(key, 0.0) + w * (
                    FUSION_ALPHA * rank_term + (1 - FUSION_ALPHA) * score_term)

    if RERANK_N <= 0:
        # Ties are common in rank fusion and MUST be broken deliberately.
        # Sorting ties alphabetically by list name put "bm25" first and cost
        # 30 points of hit@1 (78% -> 48%) in testing.
        # Break by declared list priority instead, which is the intended order.
        prio = {"text": 0, "img": 1, "bm25": 2}
        cand = sorted(fused.items(),
                      key=lambda x: (-x[1], prio.get(x[0][0], 9), x[0][1]))[:k]
        out = []
        for (name, idx), rrf in cand:
            d = doc_of_simple(name, idx)
            out.append({"score": round(rrf, 5), "rrf": round(rrf, 5),
                        "kind": d["kind"], "path": d["path"], "page": d.get("page"),
                        "snippet": ("(scanned page)" if name == "img"
                                    else (d.get("text") or "")[:300])})
        return {"query": q, "took_ms": round((time.time() - t0) * 1000),
                "confident": is_identifier(q) or best_sim >= MIN_SIM,
                "best_sim": round(best_sim, 3),
                "hits": out, "lists": {n: len(i) for n, _, i in lists}}

    cand = sorted(fused.items(), key=lambda x: -x[1])[:RERANK_N]

    def doc_of(name, idx):
        return _state["idocs"][idx] if name == "img" else _state["tdocs"][idx]

    def text_of(name, idx, d):
        if name == "img":
            # page renders have no text; borrow the OCR of the same page
            t = _state["ocr"].get((d["path"], d.get("page")))
            return t or d["path"].rsplit("/", 1)[-1]
        return (d.get("text") or "")[:1500]

    pairs = [(q, text_of(n, i, doc_of(n, i))) for (n, i), _ in cand]
    try:
        scores = _state["reranker"].predict(pairs, show_progress_bar=False)
    except Exception:
        scores = [0.0] * len(pairs)

    ranked = sorted(zip(cand, scores), key=lambda x: -float(x[1]))
    out = []
    for ((name, idx), rrf), ce in ranked:
        if float(ce) < RERANK_MIN:
            continue
        d = doc_of(name, idx)
        out.append({"score": round(float(ce), 4), "rrf": round(rrf, 5),
                    "kind": d["kind"], "path": d["path"], "page": d.get("page"),
                    "snippet": ("(scanned page)" if name == "img"
                                else (d.get("text") or "")[:300])})
        if len(out) >= k:
            break
    return {"query": q, "took_ms": round((time.time() - t0) * 1000),
            "confident": is_identifier(q) or best_sim >= MIN_SIM,
            "best_sim": round(best_sim, 3),
            "hits": out, "candidates": len(cand),
            "lists": {n: len(i) for n, _, i in lists}}


def doc_of_simple(name, idx):
    return _state["idocs"][idx] if name == "img" else _state["tdocs"][idx]


def _fts_query(q):
    toks = [t for t in "".join(c if c.isalnum() or c.isspace() else " "
                               for c in q).split() if len(t) > 1][:MAX_FTS_TOKENS]
    return " OR ".join(f'"{t}"*' for t in toks) if toks else '""'


PAGE = """<!doctype html><meta charset=utf-8><title>Document search</title>
<style>
:root{color-scheme:dark}
body{font:15px/1.5 ui-sans-serif,system-ui,sans-serif;max-width:820px;margin:6vh auto;padding:0 20px;background:#111;color:#eee}
input{width:100%;padding:14px 16px;font-size:17px;border-radius:10px;border:1px solid #333;background:#1a1a1a;color:#eee}
.hit{border-bottom:1px solid #262626;padding:14px 0}
.p{font-weight:600;color:#9fd}
.s{color:#999;font-size:13px;margin:4px 0}
.m{color:#666;font-size:12px;margin-top:8px}
</style>
<h2>Document search</h2>
<form><input name=q autofocus placeholder="z.B. Einkommensteuer 2021, DHL receipt, Mietvertrag" value="$q"></form>
<div id=r>$rows</div>"""


class H(BaseHTTPRequestHandler):
    server_version = "docsearch"
    sys_version = ""

    # ---- hardening helpers -------------------------------------------------
    def setup(self):
        super().setup()
        self.request.settimeout(SOCKET_TIMEOUT)

    def version_string(self):
        return "docsearch"          # don't advertise the Python version

    def _hdr(self, ctype, extra=()):
        self.send_response(200)
        self.send_header("content-type", ctype)
        self.send_header("x-content-type-options", "nosniff")
        self.send_header("x-frame-options", "DENY")
        self.send_header("referrer-policy", "no-referrer")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()

    def _not_found(self):
        self.send_response(404)
        self.send_header("x-content-type-options", "nosniff")
        self.end_headers()

    def _authed(self):
        if not TOKEN:
            return True
        hdr = self.headers.get("authorization", "")
        got = hdr[7:] if hdr.lower().startswith("bearer ") else ""
        return hmac.compare_digest(got, TOKEN)

    def _host_ok(self):
        if not ALLOWED_HOSTS:
            return True
        host = (self.headers.get("host") or "").split(":")[0].lower()
        return host in ALLOWED_HOSTS

    def _params(self):
        try:
            return parse_qs(urlparse(self.path).query, max_num_fields=20)
        except Exception:
            return {}

    def _clamp_k(self, raw):
        try:
            return max(1, min(int(raw), MAX_K))
        except (TypeError, ValueError):
            return 10

    # ---- routes ------------------------------------------------------------
    def do_GET(self):
        if not _active.acquire(blocking=False):
            self.send_response(503); self.end_headers(); return
        try:
            self._route()
        finally:
            _active.release()

    def _route(self):
        u = urlparse(self.path)
        p = u.path

        if p == "/health":
            body = json.dumps({"ok": _state.get("ready", False),
                               "load_s": _state.get("load_s")}).encode()
            self._hdr("application/json")
            self.wfile.write(body)
            return

        if not self._host_ok():
            self.send_response(421); self.end_headers(); return
        if not self._authed():
            self.send_response(401)
            self.send_header("www-authenticate", 'Bearer realm="docsearch"')
            self.end_headers()
            return

        if p == "/file":
            self._send_file(self._params().get("path", [""])[0])
            return

        if p == "/api/search":
            q = self._params().get("q", [""])[0][:MAX_QUERY_CHARS]
            k = self._clamp_k(self._params().get("k", ["10"])[0])
            body = json.dumps(search(q, k), ensure_ascii=False).encode() if q else b"{}"
            self._hdr("application/json; charset=utf-8")
            self.wfile.write(body)
            return

        if p not in ("/", ""):
            self._not_found()
            return

        q = self._params().get("q", [""])[0][:MAX_QUERY_CHARS]
        hits = search(q)["hits"] if q else []
        # string.Template substitutes in ONE pass, so a query containing the
        # literal "$rows" cannot cause the results block to be expanded into
        # the input's value attribute (chained .replace() could).
        body = string.Template(PAGE).safe_substitute(
            q=html.escape(q, quote=True), rows=self._render(hits)).encode()
        self._hdr("text/html; charset=utf-8",
                  extra=[("content-security-policy",
                          "default-src 'none'; style-src 'unsafe-inline'; "
                          "form-action 'self'; frame-ancestors 'none'")])
        self.wfile.write(body)

    @staticmethod
    def _render(hits):
        out = []
        for h in hits:
            page = f' p.{html.escape(str(h["page"]))}' if h.get("page") else ""
            out.append(
                f'<div class=hit><div class=p>{html.escape(str(h["path"]))}{page}</div>'
                f'<div class=s>{html.escape(str(h["snippet"]))}</div>'
                f'<div class=m>{html.escape(str(h["kind"]))} · '
                f'{html.escape(str(h["score"]))}</div></div>')
        return "".join(out)

    # ---- /file -------------------------------------------------------------
    INLINE_OK = {"application/pdf", "image/png", "image/jpeg", "image/gif",
                 "image/webp", "text/plain"}

    def _send_file(self, rel):
        """Serve an *indexed* corpus file so the client can open it without SMB.

        Three independent guards, because the mount is the whole home dir:
          1. the path must be one we indexed (allowlist), never an arbitrary
             file such as .ssh/id_ed25519 or .bash_history;
          2. realpath containment under CORPUS (defense in depth);
          3. only a safe MIME set is served inline -- anything else is an
             attachment, so a stored .html/.svg cannot run in our origin.
        """
        import mimetypes

        if not rel or "\x00" in rel:
            return self._not_found()

        norm = rel.replace("\\", "/").lstrip("/")
        if any(part.startswith(".") for part in norm.split("/") if part):
            return self._not_found()
        actual = _state.get("servable", {}).get(unicodedata.normalize("NFC", norm))
        if actual is None:
            return self._not_found()

        try:
            root = os.path.realpath(CORPUS)
            target = os.path.realpath(os.path.join(root, actual))
        except (ValueError, OSError):
            return self._not_found()
        if not target.startswith(root + os.sep) or not os.path.isfile(target):
            return self._not_found()

        ctype = mimetypes.guess_type(target)[0] or "application/octet-stream"
        disp = "inline" if ctype in self.INLINE_OK else "attachment"
        size = os.path.getsize(target)

        name = os.path.basename(target)
        ascii_name = "".join(c for c in name if 32 <= ord(c) < 127 and c not in '"\\')
        quoted = urllib.parse.quote(name, safe="")

        self.send_response(200)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(size))
        rfc5987 = "filename*=UTF-8''" + quoted      # NB: not an f-string
        self.send_header("content-disposition",
                         f'{disp}; filename="{ascii_name}"; {rfc5987}')
        self.send_header("x-content-type-options", "nosniff")
        self.send_header("content-security-policy", "default-src 'none'; sandbox")
        self.send_header("referrer-policy", "no-referrer")
        self.end_headers()
        with open(target, "rb") as f:
            while True:
                b = f.read(65536)
                if not b:
                    break
                self.wfile.write(b)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve", "query", "load"])
    ap.add_argument("q", nargs="?")
    ap.add_argument("--port", type=int, default=8081)
    a = ap.parse_args()
    load()
    if a.cmd == "query":
        print(json.dumps(search(a.q, 10), indent=1, ensure_ascii=False))
    elif a.cmd == "serve":
        print(f"serving on 0.0.0.0:{a.port}", flush=True)
        ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
