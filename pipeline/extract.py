#!/usr/bin/env python3
"""
Stage the corpus for embedding. Runs ON THE NAS with system python3 + poppler.

  text PDFs   -> chunks.jsonl   (kind=text)
  scanned PDF -> pages/*.png    (kind=page, rendered, no OCR)
  images      -> images.jsonl   (kind=image, copied verbatim)

Output: /volume2/docker/docsearch/staging/
"""
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.environ.get("DOCSEARCH_CORPUS", "/volume1/@home/user")
OUT = os.environ.get("DOCSEARCH_STAGING", "/volume2/docker/docsearch/staging")
SKIP_DIRS = {"Projects", "_review", "node_modules"}
MAX_PAGES = 3          # per scanned PDF
SCALE_TO = 1600        # px on the long edge for rendered pages
CHUNK = 1400           # chars
OVERLAP = 200
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
MAX_TEXT_BYTES = 10_000_000
TEXT_EXT = {".md", ".txt", ".csv"}


VOWELS = set("aeiouyäöüàáâãåæéèêëíìîïóòôõøúùûüýÿ")


def is_glyph_soup(text):
    """A PDF can have a 'text layer' that is really glyph indices: no ToUnicode
    CMap, so pdftotext emits runs like 'GHH H G H IG H G F'. Detect it and treat
    the document as scanned instead -- visual embedding is the only thing that
    works on those. Vowel ratio is only meaningful for Latin script; for other
    scripts fall back to the short-token signal alone.
    """
    toks = text.split()
    if len(toks) < 40:
        return False
    short = sum(1 for t in toks if len(t) <= 2) / len(toks)
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return True
    latin = [c for c in alpha if ord(c) < 0x250]
    if len(latin) < 0.6 * len(alpha):
        return short > 0.55
    vowels = sum(1 for c in latin if c.lower() in VOWELS)
    return short > 0.50 or (vowels / len(latin)) < 0.20


def chunk_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 120:
        return []
    out, i = [], 0
    while i < len(text):
        piece = text[i:i + CHUNK]
        # try to break on a sentence boundary in the last 20%
        if len(piece) == CHUNK:
            cut = max(piece.rfind(". "), piece.rfind("? "), piece.rfind("! "))
            if cut > CHUNK * 0.8:
                piece = piece[:cut + 1]
        piece = piece.strip()
        # drop chunks that are glyph soup: unsearchable, and they pollute BM25
        if len(piece) > 100 and not is_glyph_soup(piece):
            out.append(piece)
        # advance past the emitted piece, minus overlap. The step MUST be
        # positive: if len(piece) <= OVERLAP the old `max(1, ...)` walked the
        # text one character at a time and emitted a near-duplicate per step.
        step = len(piece) - OVERLAP
        if step <= 0 or i + len(piece) >= len(text):
            break
        i += step
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    pages_dir = os.path.join(OUT, "pages")
    os.makedirs(pages_dir, exist_ok=True)

    chunks_f = open(os.path.join(OUT, "chunks.jsonl"), "w")
    images_f = open(os.path.join(OUT, "images.jsonl"), "w")

    n_text_pdf = n_scan_pdf = n_page = n_img = n_chunk = n_md = 0
    encrypted = []

    for dp, dn, fn in os.walk(ROOT):
        dn[:] = [d for d in dn if not d.startswith(".") and d not in SKIP_DIRS]
        for f in sorted(fn):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, ROOT)
            ext = os.path.splitext(f)[1].lower()
            try:
                size = os.path.getsize(p)
            except OSError:
                continue

            if ext == ".pdf":
                try:
                    txt = subprocess.run(["pdftotext", "-q", p, "-"],
                                         capture_output=True, text=True, timeout=60).stdout
                except Exception:
                    continue
                if len(txt.strip()) >= 80 and not is_glyph_soup(txt):
                    n_text_pdf += 1
                    for j, c in enumerate(chunk_text(txt)):
                        chunks_f.write(json.dumps(
                            {"kind": "text", "path": rel, "page": None, "chunk": j,
                             "text": c}, ensure_ascii=False) + "\n")
                        n_chunk += 1
                else:
                    # no usable text layer (absent OR glyph soup) -> render pages
                    n_scan_pdf += 1
                    if not txt.strip() and size == 0:
                        encrypted.append(rel)
                        continue
                    try:
                        subprocess.run(
                            ["pdftoppm", "-png", "-scale-to", str(SCALE_TO),
                             "-f", "1", "-l", str(MAX_PAGES), p,
                             os.path.join(pages_dir, f"scan_{n_scan_pdf:03d}")],
                            capture_output=True, timeout=120)
                    except Exception:
                        continue
                    for pf in sorted(os.listdir(pages_dir)):
                        if pf.startswith(f"scan_{n_scan_pdf:03d}-"):
                            n_page += 1
                            chunks_f.write(json.dumps(
                                {"kind": "page", "path": rel, "page": int(
                                    re.search(r"-(\d+)\.png$", pf).group(1)),
                                 "file": f"pages/{pf}", "text": None},
                                ensure_ascii=False) + "\n")

            elif ext in TEXT_EXT:
                try:
                    with open(p, encoding="utf-8", errors="ignore") as fh:
                        txt = fh.read(MAX_TEXT_BYTES)
                except OSError:
                    continue
                n_md += 1
                for j, c in enumerate(chunk_text(txt)):
                    chunks_f.write(json.dumps(
                        {"kind": "text", "path": rel, "page": None, "chunk": j,
                         "text": c}, ensure_ascii=False) + "\n")
                    n_chunk += 1

            elif ext in IMAGE_EXT and size > 20_000:
                n_img += 1
                images_f.write(json.dumps(
                    {"kind": "image", "path": rel, "page": None, "text": None},
                    ensure_ascii=False) + "\n")

    chunks_f.close()
    images_f.close()
    print(json.dumps({
        "text_pdfs": n_text_pdf, "scanned_pdfs": n_scan_pdf,
        "rendered_pages": n_page, "standalone_images": n_img,
        "text_chunks": n_chunk, "markdown_txt_csv": n_md,
        "possibly_encrypted": encrypted,
    }, indent=1))


if __name__ == "__main__":
    main()
