/**
 * Document Search — Raycast extension for the NAS docsearch service.
 * Hand-written CommonJS so it needs no `ray build`: react and @raycast/api
 * stay external and are supplied by the host runtime.
 */
const {
  List,
  ActionPanel,
  Action,
  Icon,
  showToast,
  Toast,
  getPreferenceValues,
  open,
  showInFinder,
  Clipboard,
} = require("@raycast/api");
const React = require("react");
const fs = require("fs");
const path = require("path");

const e = React.createElement;

// Only these extensions may be handed to the OS "open" handler. Anything else
// (a .terminal plist, .command, .inetloc, .workflow) can execute code, and the
// filename comes from the server -- so a compromised or spoofed server would
// otherwise get arbitrary command execution on Enter.
const SAFE_EXT = new Set([
  ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".txt", ".md", ".csv",
  ".docx", ".xlsx", ".pptx", ".pages", ".numbers", ".key", ".rtf",
]);
const MAX_DOWNLOAD = 100 * 1024 * 1024;   // 100 MB
const TIMEOUT_MS = 15000;
const _sessions = new Map();              // hit.path -> temp file, per session

function base() {
  const p = getPreferenceValues() || {};
  return (p.server || "http://localhost:8081").replace(/\/+$/, "");
}

function mountRoot() {
  const p = getPreferenceValues() || {};
  return (p.mount || "").replace(/\/+$/, "");
}

function safeName(rel) {
  const raw = String(rel || "file").replace(/^\/+/, "");
  const ext = path.extname(raw).toLowerCase();
  // Keep the whole relative path, flattened, so 2023/x.pdf and 2024/x.pdf do
  // not collide in the temp dir.
  const stem = raw.slice(0, raw.length - ext.length)
    .replace(/[^A-Za-z0-9._-]+/g, "_").slice(-120) || "file";
  const name = stem + ext;
  return SAFE_EXT.has(ext) ? name : name + ".download";
}

/** Local path if the share is mounted AND the result stays inside it. */
function localPath(hit) {
  const m = mountRoot();
  if (!m) return null;
  try {
    const root = fs.realpathSync(m);
    const target = fs.realpathSync(
      path.resolve(root, String(hit.path || "").replace(/^\/+/, "")));
    // containment: a server-supplied "../../.." must not escape the mount
    if (!target.startsWith(root + path.sep)) return null;
    return fs.existsSync(target) ? target : null;
  } catch (_) {
    return null;
  }
}

/** Download to a private per-session temp dir; bounded in size and time. */
async function fetchToTemp(hit) {
  if (_sessions.has(hit.path)) return _sessions.get(hit.path);

  const url = base() + "/file?path=" + encodeURIComponent(hit.path);
  const res = await fetch(url, { signal: AbortSignal.timeout(TIMEOUT_MS) });
  if (!res.ok) throw new Error("HTTP " + res.status);

  const len = Number(res.headers.get("content-length") || 0);
  if (len > MAX_DOWNLOAD) throw new Error("file too large (" + len + " bytes)");

  const buf = Buffer.from(await res.arrayBuffer());
  if (buf.length > MAX_DOWNLOAD) throw new Error("file too large");

  // mkdtemp gives a 0700 directory owned by this user: no symlink pre-creation,
  // no world-readable copies of tax returns sitting in /tmp.
  const dir = fs.mkdtempSync(path.join("/tmp", "docsearch-"));
  const dest = path.join(dir, safeName(hit.path));
  // wx: exclusive create, refuses to follow a pre-existing path
  fs.writeFileSync(dest, buf, { mode: 0o600, flag: "wx" });
  _sessions.set(hit.path, dest);
  return dest;
}

function openable(hit) {
  return SAFE_EXT.has(path.extname(String(hit.path || "")).toLowerCase());
}

async function withToast(title, fn) {
  const toast = await showToast({ style: Toast.Style.Animated, title });
  try {
    await fn();
    toast.style = Toast.Style.Success;
    toast.title = title + " ✓";
  } catch (err) {
    toast.style = Toast.Style.Failure;
    toast.title = "Failed";
    toast.message = String(err && err.message ? err.message : err);
  }
}

async function doOpen(hit) {
  const local = localPath(hit);
  if (local) {
    if (!openable(hit)) return showInFinder(local);   // never exec unknown types
    return open(local);
  }
  if (!openable(hit)) {
    await withToast("Not a document type", async () => {
      await showInFinder(await fetchToTemp(hit));
    });
    return;
  }
  await withToast("Opening " + path.basename(hit.path), async () => {
    const p = await fetchToTemp(hit);
    await open(p);
  });
}

async function doReveal(hit) {
  const local = localPath(hit);
  if (local) return showInFinder(local);
  await withToast("Revealing " + path.basename(hit.path), async () => {
    const p = await fetchToTemp(hit);
    await showInFinder(p);
  });
}

function useSearch(query) {
  const [state, set] = React.useState({
    loading: false,
    hits: [],
    took: 0,
    confident: true,
  });
  React.useEffect(() => {
    let dead = false;
    const q = (query || "").trim();
    if (q.length < 2) {
      set({ loading: false, hits: [], took: 0, confident: true });
      return;
    }
    set((s) => ({ ...s, loading: true }));
    const t = setTimeout(async () => {
      try {
        const r = await fetch(
          base() + "/api/search?q=" + encodeURIComponent(q) + "&k=25",
          { signal: AbortSignal.timeout(TIMEOUT_MS) }
        );
        if (!r.ok) throw new Error("HTTP " + r.status);
        const d = await r.json();
        if (!dead)
          set({
            loading: false,
            hits: d.hits || [],
            took: d.took_ms || 0,
            confident: d.confident !== false,
            bestSim: d.best_sim,
          });
      } catch (err) {
        if (!dead) set({ loading: false, hits: [], took: 0, error: String(err) });
      }
    }, 200);
    return () => {
      dead = true;
      clearTimeout(t);
    };
  }, [query]);
  return state;
}

function item(hit) {
  const name = path.basename(hit.path);
  const dir = path.dirname(hit.path);
  const isImage = hit.kind === "page" || hit.kind === "image";
  const sub = hit.kind === "page" ? dir + " · p." + hit.page : dir;
  return e(
    List.Item,
    {
      key: hit.path + ":" + (hit.page || "") + ":" + hit.score,
      title: name,
      subtitle: sub,
      icon: isImage ? Icon.Image : Icon.Document,
      accessories: [
        { text: hit.kind === "text" ? "text" : "image" },
        { text: String(hit.score) },
      ],
      actions: e(
        ActionPanel,
        null,
        e(Action, {
          title: "Open",
          icon: Icon.Eye,
          onAction: () => doOpen(hit),
        }),
        e(Action, {
          title: "Show in Finder",
          icon: Icon.Finder,
          onAction: () => doReveal(hit),
        }),
        e(Action, {
          title: "Copy Path",
          icon: Icon.Clipboard,
          onAction: () => Clipboard.copy(hit.path),
        }),
        e(Action, {
          title: "Copy Snippet",
          icon: Icon.Text,
          onAction: () => Clipboard.copy(hit.snippet || hit.path),
        })
      ),
    },
    hit.snippet
      ? e(List.Item.Detail, {
          markdown: "**" + hit.path + "**\n\n---\n\n" + hit.snippet,
        })
      : undefined
  );
}

function Command() {
  const [q, setQ] = React.useState("");
  const { loading, hits, took, error, confident, bestSim } = useSearch(q);

  const empty = loading
    ? e(List.EmptyView, {
        title: "Searching…",
        description: "Semantic + keyword over the NAS corpus",
      })
    : error
    ? e(List.EmptyView, { title: "Cannot reach the search server", description: error })
    : !confident
    ? e(List.EmptyView, {
        title: "No confident match",
        description:
          "Nothing in the corpus is close enough (best similarity " +
          (bestSim != null ? bestSim : "?") +
          "). Try different words, or a distinctive name or number.",
      })
    : e(List.EmptyView, {
        title: "Search your documents",
        description:
          "Type at least 2 characters. Try: Einkommensteuer 2021 · DHL receipt · Mietvertrag",
      });

  return e(
    List,
    {
      isLoading: loading,
      searchBarPlaceholder: "Search documents…",
      onSearchTextChange: setQ,
      throttle: true,
    },
    hits.length ? hits.map(item) : empty
  );
}

module.exports = { default: Command };
