#!/usr/bin/env python3
"""
End-to-end evaluation of docsearch.

Runs against the live service over the network (same path the Raycast extension
uses), with hand-written ground truth. Reports hit@1/3/5 and MRR, latency
percentiles, and a separate pass for edge cases and unanswerable queries.

Ground truth is a list of path substrings: any of them counts as correct, since
several files legitimately answer the same question (e.g. duplicate payroll PDFs).
"""
import json
import os
import statistics
import sys
import time
import urllib.parse
import urllib.request

BASE = os.environ.get("DOCSEARCH_URL", "http://localhost:8081")

# Ground truth is corpus-specific and therefore NOT in the repo.
# Put your own labels in eval/cases.local.json (gitignored):
#   [{"category": "...", "query": "...", "expected": ["path-substring", ...],
#     "evidence": "optional-regex"}]
# An "expected" entry is any substring of the returned path; several are allowed
# because multiple files legitimately answer the same question.
CASES_FILE = os.environ.get(
    "DOCSEARCH_CASES",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.local.json"))
EXAMPLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.example.json")


def load_cases():
    for path in (CASES_FILE, EXAMPLE_FILE):
        if os.path.exists(path):
            raw = json.load(open(path))
            if path is EXAMPLE_FILE:
                print(f"note: {os.path.basename(CASES_FILE)} not found -- "
                      f"using {os.path.basename(EXAMPLE_FILE)} (generic demo set)\n")
            return [(c["category"], c["query"], c["expected"], c.get("evidence"))
                    for c in raw]
    raise SystemExit("no cases file found")


CASES = load_cases()

# queries with no correct answer in the corpus
NEGATIVE = [
    "sourdough bread recipe with rye flour",
    "quantum chromodynamics lecture notes",
    "how to rebuild a carburettor on a 1972 motorcycle",
    "Kubernetes operator pattern tutorial",
]


def search(q, k=10, timeout=60):
    url = BASE + "/api/search?" + urllib.parse.urlencode({"q": q, "k": k})
    t0 = time.time()
    with urllib.request.urlopen(url, timeout=timeout) as r:
        d = json.load(r)
    return d, (time.time() - t0) * 1000


def main():
    print(f"target {BASE}\n")
    hits1 = hits3 = hits5 = rec10 = 0
    rr = []
    lat = []
    failures = []
    by_cat = {}

    for cat, q, expected, evidence in CASES:
        d, wall = search(q)
        lat.append(d.get("took_ms", wall))
        paths = [h["path"] for h in d["hits"]]
        rank = None
        for i, p in enumerate(paths[:10], 1):
            if any(x.lower() in p.lower() for x in expected):
                rank = i
                break
        hits1 += rank == 1
        hits3 += bool(rank and rank <= 3)
        hits5 += bool(rank and rank <= 5)
        rec10 += bool(rank and rank <= 10)
        rr.append(1.0 / rank if rank else 0.0)
        c = by_cat.setdefault(cat, [0, 0])
        c[0] += bool(rank and rank <= 3)
        c[1] += 1
        if not (rank and rank <= 3):
            failures.append((cat, q, rank, paths[:3]))
        top = d["hits"][0] if d["hits"] else {}
        ev = ""
        if evidence and top:
            import re
            ev = " evidence" if re.search(evidence, top.get("snippet") or "", re.I) else " NO-EVIDENCE"
        print(f"  {'OK ' if rank == 1 else 'r%-2s' % (rank or '-')} [{cat:12s}] {q[:52]:52s} "
              f"-> {paths[0].split('/')[-1][:34] if paths else '(none)'}{ev}")

    n = len(CASES)
    print(f"\n  hit@1 {hits1}/{n} ({hits1/n*100:.0f}%)   "
          f"hit@3 {hits3}/{n} ({hits3/n*100:.0f}%)   "
          f"hit@5 {hits5}/{n} ({hits5/n*100:.0f}%)   "
          f"recall@10 {rec10}/{n} ({rec10/n*100:.0f}%)   MRR {statistics.mean(rr):.3f}")
    print("\n  by category (hit@3)")
    for c, (ok, tot) in by_cat.items():
        print(f"    {c:14s} {ok}/{tot}")
    if failures:
        print("\n  misses (not in top 3):")
        for cat, q, rank, top3 in failures:
            print(f"    [{cat}] {q!r} rank={rank}")
            for p in top3:
                print(f"        {p}")

    lat.sort()
    print(f"\n  latency ms: p50 {lat[len(lat)//2]:.0f}  p95 {lat[int(len(lat)*0.95)]:.0f}  "
          f"max {lat[-1]:.0f}")

    # ---- negatives: a confident wrong answer is worse than no answer --------
    print("\n  unanswerable queries (top hit should be weakly related at best)")
    for q in NEGATIVE:
        d, _ = search(q)
        top = d["hits"][0] if d["hits"] else {}
        print(f"    {q[:46]:46s} -> {(top.get('path') or '(none)').split('/')[-1][:40]}")
        print(f"        {(top.get('snippet') or '')[:100]}")

    # ---- edge cases ---------------------------------------------------------
    print("\n  edge cases")
    edge = [
        ("empty", ""),
        ("one char", "a"),
        ("long", "Einkommensteuer " * 40),
        ("quotes", '"unterminated quote'),
        ("fts operators", "NEAR( invoice * )"),
        ("sql-ish", "'; DROP TABLE fts; --"),
        ("unicode", "Ärztliche Bescheinigung"),
        ("only punctuation", "?!..."),
    ]
    for name, q in edge:
        try:
            d, wall = search(q)
            print(f"    {name:16s} {wall:6.0f}ms  hits={len(d.get('hits', []))}  ok")
        except Exception as exc:
            print(f"    {name:16s} FAILED {type(exc).__name__}: {exc}")

    # ---- /file endpoint -----------------------------------------------------
    print("\n  /file endpoint")
    d, _ = search("residence permit", 3)
    for h in d["hits"][:3]:
        url = BASE + "/file?path=" + urllib.parse.quote(h["path"])
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                n = len(r.read(200000))
                print(f"    {r.status} {r.headers.get('content-type','?'):28s} "
                      f"{n:>7d}B  {h['path'][-46:]}")
        except Exception as exc:
            print(f"    FAILED {h['path'][-46:]} {exc}")
    for bad in ["../../etc/passwd", "/etc/passwd", "..%2f..%2fetc%2fpasswd"]:
        try:
            with urllib.request.urlopen(BASE + "/file?path=" + urllib.parse.quote(bad), timeout=20) as r:
                print(f"    TRAVERSAL NOT BLOCKED {bad} -> {r.status}")
        except urllib.error.HTTPError as exc:
            print(f"    traversal {bad!r:26s} -> {exc.code} (blocked)")
        except Exception as exc:
            print(f"    traversal {bad!r:26s} -> {type(exc).__name__}")


if __name__ == "__main__":
    main()
