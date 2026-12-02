// Executes the command module with stubbed react + @raycast/api and renders the
// tree once. Catches React error #130 (undefined element type) without Tinycast.
const Module = require("module");
const path = require("path");

const seen = [];
function el(type, props, ...children) {
  if (type === undefined || type === null) {
    throw new Error("React #130: undefined element type (a component you referenced does not exist)");
  }
  seen.push(typeof type === "string" ? type : type.__name || "component");
  return { type, props: props || {}, children: children.flat() };
}
function named(name) {
  const f = (props, ...kids) => el(f, props, ...kids);
  f.__name = name;
  return f;
}
let useStateCall = 0;
const HITS = [
  { score: 0.0164, kind: "text", path: "finance/payslip-2025-06.pdf", page: null, snippet: "health-insurance contribution 100.00" },
  { score: 0.0161, kind: "page", path: "personal/docs/payslips.pdf", page: 2, snippet: "(scanned page)" },
  { score: 0.0158, kind: "image", path: "personal/docs/scan-0001.jpg", page: null, snippet: "(scanned page)" },
];
const React = {
  createElement: (t, p, ...c) => el(t, p, ...c),
  useState: (init) => {
    const i = useStateCall++;
    // 0 = search text, 1 = useSearch state
    if (i === 1) return [{ loading: false, hits: HITS, took: 142, confident: true, bestSim: 0.78 }, () => {}];
    return [typeof init === "function" ? init() : init, () => {}];
  },
  useEffect: () => {},
  useMemo: (f) => f(),
  useRef: (v) => ({ current: v }),
};

const List = named("List");
List.Item = named("List.Item");
List.Item.Detail = named("List.Item.Detail");
List.EmptyView = named("List.EmptyView");

const Icon = new Proxy({}, { get: (_, k) => "icon:" + String(k) });
const Toast = { Style: { Animated: "a", Success: "s", Failure: "f" } };

const api = {
  List,
  ActionPanel: named("ActionPanel"),
  Action: named("Action"),
  Icon,
  Toast,
  showToast: async () => ({ style: null, title: "", message: "" }),
  getPreferenceValues: () => ({ server: "http://127.0.0.1:8081", mount: "" }),
  open: async () => {},
  showInFinder: async () => {},
  Clipboard: { copy: async () => {} },
};

const orig = Module._load;
Module._load = function (req, parent, isMain) {
  if (req === "react") return React;
  if (req === "@raycast/api") return api;
  return orig.apply(this, arguments);
};

const mod = require(path.resolve(__dirname, "search-documents.js"));
const Command = mod.default || mod;
if (typeof Command !== "function") throw new Error("no default export function");

// Render the initial state (empty query) and a simulated results state.
useStateCall = 0;
Command({});
console.log("empty state OK; types:", [...new Set(seen)].join(", "));
seen.length = 0; useStateCall = 0;
const t2 = Command({});
console.log("results state OK; types:", [...new Set(seen)].join(", "));

// sanity: every List.* referenced must be a stub we defined
const missing = seen.filter((s) => s === "component");
if (missing.length) throw new Error("undefined components present");
console.log("no undefined element types");
