# Base image pinned by digest so a rebuild cannot silently pick up new contents.
# Refresh deliberately: docker pull python:3.11-slim && docker image inspect \
#   python:3.11-slim --format '{{index .RepoDigests 0}}'
FROM python@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

ENV HF_HOME=/models \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Versions are pinned: this service runs unattended on a NAS and a silent
# transitive upgrade is a supply-chain event, not a feature.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --index-url https://download.pytorch.org/whl/cpu \
      torch==2.15.0+cpu torchvision==0.29.2+cpu \
 && pip install \
      sentence-transformers==6.3.0 \
      transformers==5.25.0 \
      numpy==2.4.6 \
      pillow==13.0.0

# NOTE on the user: this stays root because the HuggingFace cache volume is
# populated by the first run and ends up root-owned; a non-root user cannot read
# HF's refs/ and the model will not load without a manual chown. The privilege
# that actually mattered -- CAP_DAC_OVERRIDE, which let it read 0600 files in the
# mounted home directory -- is dropped in compose.yaml (`cap_drop: [ALL]`), and
# /file only serves indexed paths. If you own the volume, switch to
# `USER 10001:10001` after `chown -R 10001:10001 models index`.
WORKDIR /app
COPY search.py /app/search.py

EXPOSE 8081
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8081/health', timeout=4).status==200 else 1)"

CMD ["python", "search.py", "serve", "--port", "8081"]
