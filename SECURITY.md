# Security

## Threat model — read this first

`docsearch` is designed to run on a **private network, for one person**. It is a
personal document search service, not a multi-tenant system.

It has **no authentication and no TLS by default**, and its `/file` endpoint
serves the documents it has indexed. Anyone who can reach the port can read
everything in the index. Treat it as being as sensitive as the document folder
itself.

Defaults chosen with that in mind:

- Compose binds to **`127.0.0.1`** only. Publishing on `0.0.0.0` is an explicit
  opt-in (`DOCSEARCH_BIND`).
- `/file` serves **only paths that were indexed**, never arbitrary files from the
  mounted tree.
- Only a safe MIME set is served `inline`; everything else is an attachment,
  with `X-Content-Type-Options: nosniff` and a restrictive CSP.
- The container runs as a non-root user with a read-only rootfs, no capabilities
  and `no-new-privileges`.

If you need to reach it from outside the host:

1. Put it behind a reverse proxy that terminates TLS (Caddy, nginx), or use
   Tailscale/WireGuard — do not expose the port directly to the internet.
2. Set `DOCSEARCH_TOKEN` to require a bearer token on every route except
   `/health`.
3. Set `DOCSEARCH_ALLOWED_HOSTS` to the hostname(s) you actually use, which
   blocks DNS-rebinding attempts from a browser.

## Known limitations

- No rate limiting beyond a bounded thread pool and per-socket timeout.
- The query model is loaded from HuggingFace on first start unless
  `HF_HUB_OFFLINE=1` is set with a pre-populated `models/` volume.
- Indexed content is trusted: a document you index can influence the snippets
  shown in the UI (they are HTML-escaped, but the text itself is not vetted).

## Reporting a vulnerability

Please email the maintainer rather than opening a public issue. Include the
version/commit, a minimal reproduction, and the impact you believe it has.
Expect an acknowledgement within a few days.

## Scope

In scope: the service (`service/`), the indexing pipeline (`pipeline/`) and the
Raycast/Tinycast extension (`extension/`).

Out of scope: misconfiguration of your own deployment (binding to `0.0.0.0`
without a proxy or token), and anything requiring prior access to the host.
