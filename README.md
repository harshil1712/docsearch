# docsearch

Local document search over a personal document corpus — semantic + keyword, no
cloud, no GPU at query time, no OCR on the retrieval path.

> **Write-up:** the design decisions, the measurements behind every number below,
> and the four things that went wrong are in
> [Local document search on a NAS](https://harshil.dev/writings/local-document-search-on-a-nas).

```
Tinycast → "Search Documents"        native client, Enter opens the file
http://<nas-host>:8081               browser fallback + JSON API
```

| | |
|---|---|
| Corpus | `$DOCSEARCH_CORPUS` (default `/volume1/@home/user`) |
| Index | 5,362 text chunks + 338 page images, ~42 MB |
| Quality | hit@1 **78%**, hit@3 **100%**, recall@10 **100%**, MRR **0.891** |
| Latency | **~150 ms** p50 |
| Resources | 1.7 GB RAM on an 8 GB NAS, 0 restarts |

## Layout

```
pipeline/      indexing: extract → embed → merge (Mac + NAS)
service/       the NAS runtime: search.py, Dockerfile, compose
extension/     Tinycast / Raycast client
eval/          labelled regression check
experiments/   benchmarks and one-off experiments behind the design choices
```

## How it works

```
INDEXING (batch, ~25 min, on the Mac)
  text PDFs ──pdftotext──► chunks ─┐
  scanned   ──pdftoppm──► pages  ──┼──► EG2 440M text+vision, bf16 (M4/MPS)
  images    ─────────────► imgs  ──┘         │
                                             ▼
                              chunks + vectors  →  NAS $DOCSEARCH_DATA/index

QUERY (every search, on the NAS, no GPU, no internet)
  query ─► EG2 270M text-only fp32 ─► 768-d
              │
    ┌─────────┼──────────┐
    ▼         ▼          ▼
 dense text  dense img   BM25 (FTS5, path-weighted)
    └─────────┼──────────┘
              ▼
   fusion (rank + normalised score)  ─►  confidence gate  ─►  hits
```

The text backbone is the same weights whether or not the vision encoder is loaded —
verified at cosine 1.0003 with 100% top-1 retrieval agreement across configs. That is
what lets the Mac do the expensive indexing and the NAS do the cheap querying.

## What runs where

| | |
|---|---|
| **Mac** | `pipeline/embed.py` (needs `.venv`), `extension/`, `eval/` |
| **NAS** | `service/` — the container only. Nothing else lives there. |
| **outside the repo** | `~/docsearch-artifacts/out` — derived index, contains corpus text |
| **NAS, on demand** | `pipeline/extract.py`, `pipeline/mkocr.py`, `service/rebuild_fts.py` — copied over when re-indexing |

The NAS deployment is deliberately minimal:

```
$DOCSEARCH_DATA/
├── Dockerfile     build input
├── search.py      build input (baked into the image)
├── compose.yaml   runtime config
├── index/         data
└── models/        data
```

## Configuration

Nothing site-specific is committed. Copy the example and fill in your own values:

```bash
cp .env.example .env          # gitignored; read by docker compose
```

**Deployment**

| Variable | Used by | Meaning |
|---|---|---|
| `DOCSEARCH_DATA` | compose | deployment dir holding `index/` and `models/` |
| `DOCSEARCH_CORPUS` | compose, `extract.py` | the document tree to index |
| `DOCSEARCH_BIND` | compose | host interface to publish on (**default `127.0.0.1`**) |
| `DOCSEARCH_TOKEN` | service | if set, require `Authorization: Bearer …` on every route but `/health` |
| `DOCSEARCH_ALLOWED_HOSTS` | service | comma-separated `Host` allowlist (blocks DNS rebinding) |
| `DOCSEARCH_URL` | `eval/eval.py` | service base URL |
| `DOCSEARCH_CASES` | `eval/eval.py` | labelled query set (see below) |

The Tinycast extension keeps its own settings in Raycast preferences (server URL,
optional SMB mount point) — nothing is baked into the bundle.

**Retrieval tuning** (defaults in `service/compose.yaml`)

| Variable | Default | Why |
|---|---|---|
| `FUSION` | `hybrid` | blends normalised rank + score; pure RRF cannot express a strong keyword match |
| `FUSION_ALPHA` | `0.5` | rank/score blend |
| `RRF_K` | `60` | no effect under the normalised rank term; literature default |
| `W_BM25` | `0.8` | swept 0.8→2.5: higher collapses quality (78% → 57% hit@1) |
| `MIN_SIM` | `0.70` | answerable 0.717–0.817 vs unanswerable 0.590–0.699; identifier queries bypass |
| `RERANK_N` | `0` | a cross-encoder measured worse on every axis (hit@3 96%→83%, 150→4151 ms) |

**Evaluation labels are corpus-specific and not committed.** `eval/eval.py` reads
`eval/cases.local.json`; if it is absent it falls back to `eval/cases.example.json`
and says so. Build your own:

```json
[{"category": "en-semantic", "query": "how much did I pay for health insurance",
  "expected": ["payslip", "payroll"], "evidence": "(insurance|contribution)"}]
```

## Running it

```bash
# service
ssh "$NAS_USER@$NAS_HOST" 'cd /volume2/docker/docsearch && docker compose up -d'

# regression check (talks to the running service; stdlib only)
python3 eval/eval.py

# extension — installs into every Tinycast channel, smoke-tests, verifies md5
./extension/install.sh
```

## Re-indexing

Extraction runs on the NAS (it has `pdftotext`/`pdftoppm` and the corpus); embedding runs
on the Mac; the index ships back.

```bash
NAS="${DOCSEARCH_DATA:-/volume2/docker/docsearch}"
ssh "$NAS_USER@$NAS_HOST" "cat > $NAS/extract.py" < pipeline/extract.py
ssh "$NAS_USER@$NAS_HOST" "cd $NAS && DOCSEARCH_CORPUS=$CORPUS python3 extract.py"          # ~1.5 min

# pull the payload (scp fails on this NAS — SFTP is restricted)
cd ~/projects/docsearch && rm -rf stage && mkdir stage
# keep derived artifacts OUTSIDE the repo -- they contain corpus text
OUT="${OUT:-$HOME/docsearch-artifacts/out}" && mkdir -p "$OUT"
# stream straight over SSH -- never leave corpus text in a world-readable tarball
ssh "$NAS_USER@$NAS_HOST" "cd $NAS/staging && mkdir -p images && python3 -c '...' \
  && tar czf - chunks.jsonl images.jsonl pages images" | tar xzf - -C stage

.venv/bin/python pipeline/embed.py stage "$OUT"      # ~20 min text + ~6 min images, resumable
.venv/bin/python pipeline/merge_index.py "$OUT"
tar czf - -C "$OUT" . | ssh "$NAS_USER@$NAS_HOST" "tar xzf - -C $NAS/index"
ssh "$NAS_USER@$NAS_HOST" "cd $NAS && docker compose up -d --force-recreate"
```

Not incremental: a full re-embed is ~25 min, which is cheaper to run than content-hash
bookkeeping at this size.

## Gotchas

- **`docker compose up -d` does not rebuild the image.** `search.py` is baked in; edit
  then `docker compose build` or you will tune the old code. (This cost two sweeps.)
- **Compose only passes env vars listed in `environment:`.** A `VAR=x docker compose up`
  does nothing for an unlisted var.
- **`sentence-transformers[onnx]` downgrades ST 6.3.0 → 5.7.0** and breaks EG2. Don't.
- **torchvision is required** even with the audio encoder disabled.
- **EG2 is incompatible with fp16** — bf16 or fp32 only.
- **`scp` to the NAS fails** (SFTP restricted) — use `ssh 'cat > f' < local`.
- **Tinycast has two bundle ids** (`com.abueammar.tinycast` stable, `com.tinycast.app.dev`
  dev) with separate extension stores that silently diverge. `extension/install.sh`
  resolves the id from the app and writes to all of them.
- **Raycast's empty state is `List.EmptyView`, not `List.Empty`.** The latter is
  `undefined` and throws React #130. `extension/smoke.js` catches this class of bug.

## Security

There is **no authentication or TLS by default** — this is built for one person
on a private network. It publishes on loopback only, `/file` serves only indexed
paths, and the container runs non-root with a read-only rootfs. Read
[`SECURITY.md`](SECURITY.md) before exposing it beyond the host; the short
version is: put it behind a TLS proxy, set `DOCSEARCH_TOKEN`, and set
`DOCSEARCH_ALLOWED_HOSTS`.

## Licence

MIT — see [`LICENSE`](LICENSE).

## Known limits

- Not incremental (full re-embed ~25 min).
- 4 encrypted PDFs are skipped — they need passwords.
- `MIN_SIM` is calibrated on 18 queries; the margin (0.699 vs 0.717) is thin.
- The 23-query eval is saturated at 100% recall@10, so it **cannot discriminate further
  tuning**. Expanding to 150+ real queries is the prerequisite for any more work.
