#!/bin/bash
# Install into every Tinycast app-support dir that has an extensions folder,
# resolving the bundle id from the app instead of hardcoding it.
# NOTE: paths contain spaces -- never use $(...) word splitting here.
set -euo pipefail

# Resolve APP *before* cd, so a relative $1 is relative to the caller's cwd.
APP="${1:-/Applications/Tinycast.app}"
case "$APP" in /*) ;; *) APP="$(pwd)/$APP" ;; esac
cd "$(dirname "$0")"

BID=$(defaults read "$APP/Contents/Info.plist" CFBundleIdentifier 2>/dev/null || true)
# The bundle id is interpolated into a path below, so it must not be able to
# contain separators or traversal. A crafted .app could otherwise write anywhere.
if [ -n "${BID:-}" ] && ! printf '%s' "$BID" | grep -qE '^[A-Za-z0-9][A-Za-z0-9._-]*$'; then
  echo "refusing: unsafe CFBundleIdentifier '$BID'" >&2
  exit 1
fi
case "${BID:-}" in *..*) echo "refusing: traversal in bundle id" >&2; exit 1 ;; esac
echo "running app bundle id: ${BID:-<none>}"

TARGETS=()
if [ -n "${BID:-}" ]; then
  TARGETS+=("$HOME/Library/Application Support/$BID/extensions/docsearch")
fi
for d in "$HOME/Library/Application Support"/*inycast*/extensions/docsearch; do
  # -L check: don't follow a symlinked extension dir
  [ -d "$d" ] && [ ! -L "$d" ] && TARGETS+=("$d")
done
if [ ${#TARGETS[@]} -eq 0 ]; then echo "no Tinycast extensions dir found"; exit 1; fi

# de-duplicate, preserving order
declare -a UNIQ=()
for D in "${TARGETS[@]}"; do
  skip=0
  for U in "${UNIQ[@]:-}"; do [ "$U" = "$D" ] && skip=1; done
  [ $skip -eq 0 ] && UNIQ+=("$D")
done

for D in "${UNIQ[@]}"; do
  mkdir -p "$D/assets"
  cp package.json search-documents.js icon.png "$D"/
  cp assets/icon.png "$D/assets"/
  if grep -q 'List\.Empty,' "$D/search-documents.js"; then
    echo "FAIL: $D still contains List.Empty"; exit 1
  fi
  echo "installed -> $D"
done

node smoke.js
echo
echo "md5 (source + each install):"
md5 -q search-documents.js
for D in "${UNIQ[@]}"; do md5 -q "$D/search-documents.js"; done
