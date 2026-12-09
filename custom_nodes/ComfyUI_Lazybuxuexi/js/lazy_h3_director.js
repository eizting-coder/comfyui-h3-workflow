/**
 * Lazy H3 导演台。时间线 UI 由 wan_director.js 挂载。
 * 1) 只把旧的自动标题换成新名字，用户自己改过的标题不动。
 * 2) 「分辨率」下拉：schema 追加在末尾；前端不写入 widgets_values，
 *    并搬到宽度上方。选预设只改宽度/高度；手改宽高若不匹配则回到「自定义」。
 */
import { app } from "../../scripts/app.js";

const H3_TITLE = "lazy minimaxH3导演台";
const H3_AUTO_TITLES = new Set([
  "",
  "LazyH3Director",
  "Lazy H3 导演台",
  "Lazy MinimaxH3 导演台",
  "Lazy MinimaxH3 导演台 · 分镜",
  "Lazy MinimaxH3 导演台 · 多参",
  "lazy minimaxH3导演台",
]);

const RES_CUSTOM = "自定义";
// 仅收录本地导演台 custom_width×custom_height 实际出现过的尺寸，不编通用清单。
const RES_PRESET_LABELS = [
  "864 × 480",
  "928 × 512",
  "1280 × 704",
  "480 × 864",
  "512 × 928",
  "704 × 1280",
];
const RES_OPTS = [RES_CUSTOM, ...RES_PRESET_LABELS];
const RES_NAMES = ["resolution_preset", "分辨率"];
const WIDTH_NAMES = ["custom_width", "宽度"];
const HEIGHT_NAMES = ["custom_height", "高度"];

function findW(node, names) {
  const list = Array.isArray(names) ? names : [names];
  return node.widgets?.find((w) => list.includes(w.name));
}

function parseResLabel(v) {
  const m = String(v || "").trim().match(/^(\d+)\s*[×xX*]\s*(\d+)$/);
  if (!m) return null;
  const w = Number(m[1]);
  const h = Number(m[2]);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) return null;
  return [w, h];
}

function labelForSize(w, h) {
  const want = `${Number(w)} × ${Number(h)}`;
  return RES_PRESET_LABELS.includes(want) ? want : RES_CUSTOM;
}

function markNotSerialized(w) {
  if (!w) return;
  w.serialize = false;
  try {
    w.options = w.options || {};
    w.options.serialize = false;
  } catch (_) {}
}

function setNumWidget(node, names, value) {
  const w = findW(node, names);
  if (!w) return false;
  const n = Number(value);
  if (!Number.isFinite(n)) return false;
  const old = w.value;
  w.value = n;
  try {
    if (typeof w.callback === "function") w.callback(n);
  } catch (_) {}
  try {
    node.onWidgetChanged?.(w.name, n, old, w);
  } catch (_) {}
  try {
    if (!node.properties) node.properties = {};
    if (names.includes("custom_width") || names.includes("宽度")) {
      node.properties.custom_width = n;
    }
    if (names.includes("custom_height") || names.includes("高度")) {
      node.properties.custom_height = n;
    }
  } catch (_) {}
  return true;
}

function placeBeforeWidth(node, wRes) {
  const widgets = node.widgets;
  if (!widgets || !wRes) return;
  const wW = findW(node, WIDTH_NAMES);
  const from = widgets.indexOf(wRes);
  if (from < 0) return;
  const to = wW ? widgets.indexOf(wW) : 0;
  if (to < 0 || from === to) return;
  widgets.splice(from, 1);
  const insertAt = wW ? widgets.indexOf(wW) : 0;
  widgets.splice(insertAt < 0 ? 0 : insertAt, 0, wRes);
}

function syncResFromWH(node, wRes) {
  if (!wRes) return;
  const wW = findW(node, WIDTH_NAMES);
  const wH = findW(node, HEIGHT_NAMES);
  if (!wW || !wH) return;
  const label = labelForSize(wW.value, wH.value);
  if (String(wRes.value) !== label) wRes.value = label;
}

function applyResPreset(node, v) {
  const s = String(v ?? "");
  if (!s || s === RES_CUSTOM) return;
  const pair = parseResLabel(s);
  if (!pair) return;
  node._lazyH3ResLock = true;
  try {
    setNumWidget(node, WIDTH_NAMES, pair[0]);
    setNumWidget(node, HEIGHT_NAMES, pair[1]);
  } finally {
    node._lazyH3ResLock = false;
  }
  node.setDirtyCanvas?.(true, true);
}

function wrapManual(node, w) {
  if (!w || w._lazyH3ResWrapped) return;
  const prev = w.callback;
  w.callback = function () {
    try {
      prev?.apply(this, arguments);
    } catch (_) {}
    if (node._lazyH3ResLock) return;
    syncResFromWH(node, node._lazyH3ResWidget);
  };
  w._lazyH3ResWrapped = true;
}

function setupResPreset(node) {
  if (!node) return;
  const wW = findW(node, WIDTH_NAMES);
  const wH = findW(node, HEIGHT_NAMES);
  if (!wW || !wH) return;

  let wRes = findW(node, RES_NAMES);
  if (!wRes && node._lazyH3ResWidget && node.widgets?.includes(node._lazyH3ResWidget)) {
    wRes = node._lazyH3ResWidget;
  }
  if (!wRes) {
    wRes = node.addWidget("combo", "分辨率", RES_CUSTOM, (v) => applyResPreset(node, v), {
      values: RES_OPTS,
    });
  }

  markNotSerialized(wRes);
  wRes._lazyH3ResUi = true;
  wRes.tooltip = "选预设会填入宽度和高度。选「自定义」不改当前宽高，仍可手改两个数字框。";
  try {
    wRes.options = wRes.options || {};
    const vals = Array.isArray(wRes.options.values) ? wRes.options.values.map(String) : [];
    const missing = RES_OPTS.some((x) => !vals.includes(x));
    if (!vals.length || missing) wRes.options.values = RES_OPTS.slice();
  } catch (_) {}

  if (!wRes._lazyH3ResCbHooked) {
    const prev = wRes.callback;
    wRes.callback = function (v) {
      try {
        prev?.apply(this, arguments);
      } catch (_) {}
      applyResPreset(node, v);
    };
    wRes._lazyH3ResCbHooked = true;
  }

  placeBeforeWidth(node, wRes);
  wrapManual(node, wW);
  wrapManual(node, wH);
  syncResFromWH(node, wRes);
  node._lazyH3ResWidget = wRes;
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "Lazy.H3.Director.Workbench",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "LazyH3Director") return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
      try {
        const cur = String(this.title || "").trim();
        if (H3_AUTO_TITLES.has(cur)) this.title = H3_TITLE;
      } catch (e) {
        console.warn("[LazyH3] workbench hook:", e);
      }
      requestAnimationFrame(() => {
        try {
          setupResPreset(this);
        } catch (e) {
          console.warn("[LazyH3] resolution preset hook:", e);
        }
      });
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
      requestAnimationFrame(() => {
        try {
          setupResPreset(this);
        } catch (_) {}
      });
      return r;
    };
  },
});
