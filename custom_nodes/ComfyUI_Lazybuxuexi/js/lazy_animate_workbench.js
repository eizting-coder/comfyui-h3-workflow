/**
 * Lazy 迁移模仿工作台：左图右视频，主轨剪辑。
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "LazyAnimateWorkbench";
const RULER = 24;
const TRACK = 120;
const ICON_PLAY = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>';
const ICON_PAUSE = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M6 5h4v14H6zm8 0h4v14h-4z"/></svg>';
const ICON_LOOP = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z"/></svg>';
const ICON_CUT = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><line x1="20" y1="4" x2="8.12" y2="15.88"/><line x1="14.47" y1="14.48" x2="20" y2="20"/><line x1="8.12" y1="8.12" x2="12" y2="12"/></svg>';

function findW(node, name) {
  return node.widgets?.find((w) => w && w.name === name);
}

function hideWidget(w) {
  if (!w) return;
  w.hidden = true;
  if (!w.options) w.options = {};
  w.options.hidden = true;
  if (!window.LiteGraph || !window.LiteGraph.vueNodesMode) {
    w.computeSize = () => [0, -4];
    w.draw = () => {};
  }
  if (w.element) w.element.style.display = "none";
}

function uid() {
  return Math.random().toString(36).slice(2, 10);
}

function viewUrl(name, subfolder) {
  const q = new URLSearchParams({
    filename: name,
    type: "input",
    subfolder: subfolder || "",
  });
  return api.apiURL(`/view?${q.toString()}`);
}

async function uploadFile(file) {
  const body = new FormData();
  body.append("image", file);
  body.append("overwrite", "false");
  body.append("type", "input");
  const resp = await api.fetchApi("/upload/image", { method: "POST", body });
  if (!resp.ok) throw new Error("上传失败");
  return resp.json();
}

function fileDuration(file) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const el = document.createElement("video");
    el.preload = "metadata";
    el.onloadedmetadata = () => {
      const d = Number(el.duration) || 0;
      URL.revokeObjectURL(url);
      resolve(d > 0 ? d : 1);
    };
    el.onerror = () => {
      URL.revokeObjectURL(url);
      resolve(1);
    };
    el.src = url;
  });
}

app.registerExtension({
  name: "Lazy.Animate.Workbench",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated ? onCreated.apply(this, arguments) : undefined;
      build(this);
      return r;
    };
  },
});

function build(node) {
  const state = {
    mode: "动作迁移",
    width: 480,
    height: 832,
    fps: 16,
    startSec: 0,
    endSec: 0,
    durationSec: 0,
    followTrack: true,
    positive: "",
    negative: "",
    segments: [],
    refs: [],
    pointsPositive: [],
    pointsNegative: [],
    media: {
      动作迁移: { segments: [], refs: [], pointsPositive: [], pointsNegative: [] },
      角色替换: { segments: [], refs: [], pointsPositive: [], pointsNegative: [] },
    },
  };
  let selected = null;
  let pps = 40;
  let drag = null;
  let writing = false;
  let specToken = 0;
  let playhead = 0;
  let playing = false;
  let looping = false;
  let raf = 0;

  const hiddenNames = new Set(["模式", "时间线"]);
  for (const w of node.widgets || []) {
    if (hiddenNames.has(w.name)) hideWidget(w);
  }
  const oldTitle = String(node.title || "");
  if (
    oldTitle === "Lazy 动作台" || oldTitle.startsWith("Lazy 动作台 ·")
    || oldTitle === "Lazy 工作台" || oldTitle.startsWith("Lazy 工作台 ·")
  ) {
    node.title = "Lazy 迁移模仿工作台";
  }

  const root = document.createElement("div");
  root.className = "lazy-animate-wb";
  root.style.cssText = "display:flex;flex-direction:column;gap:8px;padding:8px;background:#141414;color:#ddd;font:12px sans-serif;box-sizing:border-box;height:100%;";

  const bar = document.createElement("div");
  bar.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;align-items:center;";
  root.appendChild(bar);

  function btn(label, title) {
    const b = document.createElement("button");
    b.textContent = label;
    b.title = title || label;
    b.style.cssText = "background:#1e1e1e;color:#ddd;border:1px solid #333;border-radius:4px;padding:4px 8px;cursor:pointer;";
    return b;
  }

  const modeMotion = btn("动作迁移", "动作迁移。");
  const modeReplace = btn("角色替换", "角色替换。");
  const delBtn = btn("删除", "删除。");
  bar.append(modeMotion, modeReplace, delBtn);

  function pane(title) {
    const box = document.createElement("div");
    box.style.cssText = "flex:1 1 0;min-width:0;display:flex;flex-direction:column;gap:6px;border:1px solid #2a2a2a;border-radius:6px;padding:8px;background:#181818;box-sizing:border-box;";
    const head = document.createElement("div");
    head.style.cssText = "display:flex;gap:6px;align-items:center;";
    const label = document.createElement("span");
    label.textContent = title;
    label.style.cssText = "color:#aaa;flex:1;";
    head.appendChild(label);
    box.appendChild(head);
    return { box, head };
  }

  const split = document.createElement("div");
  split.style.cssText = "display:flex;gap:8px;flex:1 1 auto;min-height:260px;";
  const imgPane = pane("图片");
  const vidPane = pane("视频");
  const addImg = btn("添加图片", "图片。");
  const addVid = btn("添加视频", "视频。");
  imgPane.head.appendChild(addImg);
  vidPane.head.appendChild(addVid);
  const imgBody = document.createElement("div");
  imgBody.style.cssText = "flex:1;min-height:220px;display:flex;flex-wrap:wrap;align-items:stretch;justify-content:center;gap:6px;background:#111;border-radius:4px;overflow:auto;";
  imgPane.box.appendChild(imgBody);
  const vidBody = document.createElement("div");
  vidBody.style.cssText = "flex:1;min-height:220px;position:relative;background:#111;border-radius:4px;overflow:hidden;";
  const stage = document.createElement("div");
  stage.style.cssText = "position:absolute;overflow:visible;background:#111;";
  const videoEl = document.createElement("video");
  videoEl.muted = false;
  videoEl.volume = 1;
  videoEl.playsInline = true;
  videoEl.preload = "metadata";
  videoEl.style.cssText = "width:100%;height:100%;object-fit:contain;object-position:center;display:none;background:#111;pointer-events:none;";
  const overlay = document.createElement("canvas");
  overlay.style.cssText = "position:absolute;inset:0;width:100%;height:100%;display:none;pointer-events:auto;";
  const vidEmpty = document.createElement("div");
  vidEmpty.textContent = "添加视频";
  vidEmpty.style.cssText = "position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#666;";
  stage.append(videoEl, overlay);
  vidBody.append(stage, vidEmpty);
  vidPane.box.appendChild(vidBody);
  split.append(imgPane.box, vidPane.box);
  root.appendChild(split);

  const pointRow = document.createElement("div");
  pointRow.style.cssText = "display:none;gap:8px;align-items:center;";
  const pointTip = document.createElement("span");
  pointTip.textContent = "左键点角色，右键排除。";
  pointTip.style.color = "#9cf";
  const clearPts = btn("清空选点", "选点。");
  pointRow.append(pointTip, clearPts);
  root.appendChild(pointRow);

  const canvas = document.createElement("canvas");
  canvas.style.cssText = "width:100%;height:144px;flex:0 0 144px;background:#111;border-radius:4px;cursor:default;";
  canvas.height = RULER + TRACK;
  root.appendChild(canvas);

  const skin = document.createElement("style");
  skin.textContent = ".lazy-animate-wb .lazy-seek{-webkit-appearance:none;appearance:none;height:4px;border-radius:2px;background:linear-gradient(#e44,#e44) 0/var(--p,0%) no-repeat #3a3a3a;outline:none;flex:1;min-width:80px;}"
    + ".lazy-animate-wb .lazy-seek::-webkit-slider-thumb{-webkit-appearance:none;width:12px;height:12px;border-radius:50%;background:#e44;border:none;cursor:pointer;}";
  root.appendChild(skin);

  const transport = document.createElement("div");
  transport.style.cssText = "display:flex;gap:8px;align-items:center;";
  const timeLabel = document.createElement("span");
  timeLabel.textContent = "0.00s";
  timeLabel.style.cssText = "color:#ddd;min-width:52px;";
  function iconBtn(html, title) {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = html;
    b.title = title;
    b.style.cssText = "background:#1e1e1e;color:#ddd;border:1px solid #333;border-radius:4px;width:28px;height:28px;padding:0;cursor:pointer;display:flex;align-items:center;justify-content:center;";
    return b;
  }
  const playBtn = iconBtn(ICON_PLAY, "播放。");
  const loopBtn = iconBtn(ICON_LOOP, "循环。");
  const seekBar = document.createElement("input");
  seekBar.type = "range";
  seekBar.className = "lazy-seek";
  seekBar.min = "0";
  seekBar.max = "1000";
  seekBar.value = "0";
  seekBar.title = "进度。";
  transport.append(timeLabel, playBtn, loopBtn, seekBar);
  root.appendChild(transport);

  const infoRow = document.createElement("div");
  infoRow.style.cssText = "display:flex;align-items:center;gap:8px;min-height:22px;";
  const info = document.createElement("div");
  info.style.cssText = "color:#9cf;flex:1;min-width:0;";
  const cutBtn = iconBtn(ICON_CUT, "剪切。");
  cutBtn.style.width = "22px";
  cutBtn.style.height = "22px";
  infoRow.append(info, cutBtn);
  root.appendChild(infoRow);

  function num(v, d) {
    const n = Number(v);
    return Number.isFinite(n) ? n : d;
  }

  function segSpan(seg) {
    return Math.max(1 / state.fps, seg.outSec - seg.inSec);
  }

  function frameAt(t) {
    let cursor = 0;
    const list = state.segments;
    for (let i = 0; i < list.length; i++) {
      const seg = list[i];
      const span = segSpan(seg);
      const last = i === list.length - 1;
      if (last || t < cursor + span - 1e-4) {
        const local = Math.max(0, Math.min(span, t - cursor));
        return { seg, time: Math.min(seg.outSec, seg.inSec + local) };
      }
      cursor += span;
    }
    return null;
  }

  function totalSec() {
    return state.segments.reduce((n, s) => n + segSpan(s), 0);
  }

  function round2(v) {
    return Math.round(num(v, 0) * 100) / 100;
  }

  function emptyBag() {
    return { segments: [], refs: [], pointsPositive: [], pointsNegative: [] };
  }

  function copyBag(b) {
    const src = b && typeof b === "object" ? b : {};
    return {
      segments: Array.isArray(src.segments) ? src.segments : [],
      refs: Array.isArray(src.refs) ? src.refs : [],
      pointsPositive: Array.isArray(src.pointsPositive) ? src.pointsPositive : [],
      pointsNegative: Array.isArray(src.pointsNegative) ? src.pointsNegative : [],
    };
  }

  function ensureMedia() {
    if (!state.media || typeof state.media !== "object") state.media = {};
    for (const m of ["动作迁移", "角色替换"]) {
      state.media[m] = copyBag(state.media[m]);
    }
  }

  function stashMedia() {
    ensureMedia();
    state.media[state.mode] = {
      segments: state.segments,
      refs: state.refs,
      pointsPositive: state.pointsPositive,
      pointsNegative: state.pointsNegative,
    };
  }

  function applyMedia(mode) {
    ensureMedia();
    const b = copyBag(state.media[mode]);
    state.segments = b.segments;
    state.refs = b.refs;
    state.pointsPositive = b.pointsPositive;
    state.pointsNegative = b.pointsNegative;
  }

  function syncRangeFromTrack() {
    if (!state.segments.length) state.followTrack = true;
    if (!state.followTrack) return;
    const sec = totalSec();
    state.startSec = 0;
    state.endSec = round2(sec);
    state.durationSec = state.endSec;
  }

  function paintMode() {
    modeMotion.style.background = state.mode === "动作迁移" ? "#2a4a6a" : "#1e1e1e";
    modeMotion.style.color = state.mode === "动作迁移" ? "#9cf" : "#ddd";
    modeReplace.style.background = state.mode === "角色替换" ? "#2a4a6a" : "#1e1e1e";
    modeReplace.style.color = state.mode === "角色替换" ? "#9cf" : "#ddd";
    pointRow.style.display = state.mode === "角色替换" ? "flex" : "none";
    overlay.style.cursor = state.mode === "角色替换" ? "crosshair" : "default";
    fit();
  }

  function pullWidgets() {
    const read = (name) => findW(node, name)?.value;
    state.width = Math.max(64, Math.round(num(read("宽度"), state.width)));
    state.height = Math.max(64, Math.round(num(read("高度"), state.height)));
    state.fps = Math.max(1, num(read("帧率"), state.fps));
    const pos = read("正向");
    const neg = read("负向");
    if (pos != null) state.positive = String(pos);
    if (neg != null) state.negative = String(neg);
    const start = round2(read("起始秒"));
    const end = round2(read("结束秒"));
    const dur = round2(read("总时长(秒)"));
    const same = start === round2(state.startSec) && end === round2(state.endSec) && dur === round2(state.durationSec);
    if (!same) {
      state.followTrack = false;
      state.startSec = Math.max(0, start);
      if (dur !== round2(state.durationSec) && end === round2(state.endSec)) {
        state.durationSec = Math.max(0, dur);
        state.endSec = round2(state.startSec + state.durationSec);
      } else {
        state.endSec = Math.max(state.startSec, end);
        state.durationSec = round2(state.endSec - state.startSec);
      }
    }
  }

  function clamp01(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return 0;
    return Math.min(1, Math.max(0, n));
  }

  function contentBox(srcW, srcH, dstW, dstH) {
    const sw = Math.max(1, srcW);
    const sh = Math.max(1, srcH);
    const dw = Math.max(1, dstW);
    const dh = Math.max(1, dstH);
    const scale = Math.min(dw / sw, dh / sh);
    const newW = Math.max(1, Math.min(dw, Math.round(sw * scale)));
    const newH = Math.max(1, Math.min(dh, Math.round(sh * scale)));
    return {
      x0: Math.max(0, Math.floor((dw - newW) / 2)),
      y0: Math.max(0, Math.floor((dh - newH) / 2)),
      newW,
      newH,
    };
  }

  function normOf(p, srcW, srcH) {
    if (p && typeof p.nx === "number" && typeof p.ny === "number") {
      return { nx: clamp01(p.nx), ny: clamp01(p.ny) };
    }
    const gw = Math.max(1, Number(p && p.refW) || state.width || srcW);
    const gh = Math.max(1, Number(p && p.refH) || state.height || srcH);
    const box = contentBox(srcW, srcH, gw, gh);
    return {
      nx: clamp01((Number(p && p.x) - box.x0) / Math.max(1, box.newW)),
      ny: clamp01((Number(p && p.y) - box.y0) / Math.max(1, box.newH)),
    };
  }

  function tagStoredPoints(gw, gh) {
    const tag = (list) => {
      if (!Array.isArray(list)) return;
      for (let i = 0; i < list.length; i++) {
        const p = list[i];
        if (!p || typeof p !== "object") continue;
        if (typeof p.nx === "number" && typeof p.ny === "number") {
          list[i] = { nx: clamp01(p.nx), ny: clamp01(p.ny) };
          continue;
        }
        const x = Number(p.x);
        const y = Number(p.y);
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        list[i] = { x, y, refW: Number(p.refW) || gw, refH: Number(p.refH) || gh };
      }
    };
    tag(state.pointsPositive);
    tag(state.pointsNegative);
    const media = state.media && typeof state.media === "object" ? state.media : {};
    for (const bag of Object.values(media)) {
      if (!bag) continue;
      tag(bag.pointsPositive);
      tag(bag.pointsNegative);
    }
  }

  function bakePoints() {
    const vw = videoEl.videoWidth || 0;
    const vh = videoEl.videoHeight || 0;
    if (!vw || !vh) return;
    const at = frameAt(playhead) || frameAt(0);
    const seg = at ? at.seg : state.segments[0];
    if (!seg) return;
    if (videoEl.dataset.src !== viewUrl(seg.fileName, seg.subfolder)) return;
    const bake = (list) => {
      if (!Array.isArray(list)) return;
      for (let i = 0; i < list.length; i++) {
        const p = list[i];
        if (!p || typeof p !== "object") continue;
        const n = normOf(p, vw, vh);
        list[i] = { nx: n.nx, ny: n.ny };
      }
    };
    bake(state.pointsPositive);
    bake(state.pointsNegative);
  }

  function commit() {
    pullWidgets();
    syncRangeFromTrack();
    bakePoints();
    stashMedia();
    const text = JSON.stringify(state);
    const map = {
      模式: state.mode,
      时间线: text,
      起始秒: round2(state.startSec),
      结束秒: round2(state.endSec),
      "总时长(秒)": round2(state.durationSec),
      宽度: Math.round(state.width),
      高度: Math.round(state.height),
      帧率: state.fps,
      正向: state.positive,
      负向: state.negative,
    };
    writing = true;
    for (const [name, value] of Object.entries(map)) {
      const w = findW(node, name);
      if (w) w.value = value;
    }
    writing = false;
    const frames = state.segments.reduce((n, s) => n + Math.max(1, Math.round(segSpan(s) * state.fps)), 0);
    info.textContent = `${state.mode} · 主轨 ${state.segments.length} 段 · ${frames} 帧`;
    playhead = clampPlayhead(playhead);
    if (!state.segments.length) stopPlay();
    paintMode();
    draw();
    drawRefs();
    if (!playing) showVideo();
    updateTransport();
  }

  async function applySpec(mode) {
    const token = ++specToken;
    try {
      const resp = await api.fetchApi(`/lazy_animate/spec?mode=${encodeURIComponent(mode)}`);
      const data = await resp.json();
      if (token !== specToken || !data || !data.ok) return;
      const next = data.mode || mode;
      if (next !== state.mode) {
        stopPlay();
        stashMedia();
        selected = null;
        playhead = 0;
        state.followTrack = true;
      }
      state.mode = next;
      applyMedia(state.mode);
      state.width = data.width || state.width;
      state.height = data.height || state.height;
      state.fps = data.fps || state.fps;
      state.positive = data.positive || "";
      state.negative = data.negative || "";
      commit();
    } catch (e) {
      console.warn("[Lazy动作] 读取工作流失败", e);
    }
  }

  function loadState() {
    const raw = findW(node, "时间线")?.value;
    if (!raw) return false;
    try {
      const data = JSON.parse(raw);
      if (!data || typeof data !== "object") return false;
      Object.assign(state, data);
      state.mode = data.mode === "角色替换" ? "角色替换" : "动作迁移";
      state.followTrack = data.followTrack !== false;
      state.startSec = num(data.startSec, 0);
      state.endSec = num(data.endSec, 0);
      state.durationSec = num(data.durationSec, 0);
      if (data.media && typeof data.media === "object") {
        state.media = data.media;
        ensureMedia();
        applyMedia(state.mode);
      } else {
        state.segments = Array.isArray(data.segments) ? data.segments : [];
        state.refs = Array.isArray(data.refs) ? data.refs : [];
        state.pointsPositive = Array.isArray(data.pointsPositive) ? data.pointsPositive : [];
        state.pointsNegative = Array.isArray(data.pointsNegative) ? data.pointsNegative : [];
        ensureMedia();
        state.media["动作迁移"] = emptyBag();
        state.media["角色替换"] = emptyBag();
        stashMedia();
      }
      tagStoredPoints(
        Math.max(64, Math.round(num(data.width, state.width))),
        Math.max(64, Math.round(num(data.height, state.height))),
      );
      return true;
    } catch (_) {
      return false;
    }
  }

  function layout() {
    const sec = Math.max(totalSec(), 1);
    const w = canvas.clientWidth || 640;
    pps = Math.max(8, (w - 16) / sec);
    const items = [];
    let x = 8;
    for (const seg of state.segments) {
      const width = Math.max(12, segSpan(seg) * pps);
      items.push({ seg, x, width });
      x += width;
    }
    return items;
  }

  function clampPlayhead(t) {
    const sec = totalSec();
    if (sec <= 0) return 0;
    return Math.max(0, Math.min(sec, t));
  }

  function playheadX() {
    return 8 + clampPlayhead(playhead) * pps;
  }

  function timeFromX(x) {
    return clampPlayhead((x - 8) / Math.max(pps, 1e-6));
  }

  function timeBefore(seg) {
    let t = 0;
    for (const s of state.segments) {
      if (s.id === seg.id) break;
      t += segSpan(s);
    }
    return t;
  }

  function fmtTick(t) {
    if (Math.abs(t) < 1e-6) return "0";
    return t.toFixed(2);
  }

  function rulerStep() {
    const steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60];
    for (const s of steps) {
      if (s * pps >= 56) return s;
    }
    return 60;
  }

  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 640;
    const h = RULER + TRACK;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#141414";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#1e1e1e";
    ctx.fillRect(0, 0, w, RULER);
    ctx.fillStyle = "#1a1a1a";
    ctx.fillRect(0, RULER, w, TRACK);
    const items = layout();
    const sec = Math.max(totalSec(), 1);
    const major = rulerStep();
    let minor = major;
    if (major <= 1) minor = major / 5;
    else if (major <= 5) minor = 1;
    else if (major <= 15) minor = 5;
    else minor = 10;
    ctx.fillStyle = "#444";
    for (let t = 0; t <= sec + 1e-6; t += minor) {
      const x = 8 + t * pps;
      if (x > w - 4) break;
      const isMajor = Math.abs((t / major) - Math.round(t / major)) < 1e-6;
      ctx.fillRect(Math.floor(x), isMajor ? RULER - 8 : RULER - 3, 1, isMajor ? 8 : 3);
    }
    ctx.fillStyle = "#aaa";
    ctx.font = "10px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let t = 0; t <= sec + 1e-6; t += major) {
      const x = 8 + t * pps;
      if (x > w - 4) break;
      ctx.fillText(fmtTick(t), x, 10);
    }
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    if (!items.length) {
      ctx.fillStyle = "#666";
      ctx.font = "14px sans-serif";
      ctx.fillText("添加视频", 24, RULER + TRACK / 2);
    } else {
      const pad = items.length > 1 ? 1 : 0;
      for (const item of items) {
        const on = selected && selected.kind === "seg" && selected.id === item.seg.id;
        const bx = item.x + pad;
        const bw = Math.max(2, item.width - pad * 2);
        ctx.fillStyle = on ? "rgba(100,170,255,0.35)" : "#243044";
        ctx.fillRect(bx, RULER + 16, bw, TRACK - 32);
        ctx.strokeStyle = on ? "#9cf" : "#3a4a5a";
        ctx.strokeRect(bx, RULER + 16, bw, TRACK - 32);
        ctx.fillStyle = "#eee";
        ctx.font = "12px sans-serif";
        ctx.fillText(item.seg.fileName, item.x + 6, RULER + 40, Math.max(10, item.width - 12));
        const frames = Math.max(1, Math.round(segSpan(item.seg) * state.fps));
        ctx.fillStyle = "#9cf";
        ctx.fillText(frames + "帧", item.x + 6, RULER + 60, Math.max(10, item.width - 12));
      }
    }
    const hx = playheadX();
    ctx.strokeStyle = "#ff4444";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(hx, 14);
    ctx.lineTo(hx, h);
    ctx.stroke();
    ctx.fillStyle = "#ff4444";
    ctx.beginPath();
    ctx.moveTo(hx - 6, 0);
    ctx.lineTo(hx + 6, 0);
    ctx.lineTo(hx + 6, 8);
    ctx.lineTo(hx, 14);
    ctx.lineTo(hx - 6, 8);
    ctx.closePath();
    ctx.fill();
  }

  function hit(ev) {
    const rect = canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    const items = layout();
    for (let i = items.length - 1; i >= 0; i--) {
      const item = items[i];
      const top = RULER + 16;
      const bot = RULER + TRACK - 16;
      if (x < item.x || x > item.x + item.width || y < top || y > bot) continue;
      let edge = "body";
      if (x < item.x + 8) edge = "l";
      else if (x > item.x + item.width - 8) edge = "r";
      return { item, edge, x };
    }
    return null;
  }

  canvas.addEventListener("pointerdown", (ev) => {
    ev.stopPropagation();
    const rect = canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    if (y < RULER || Math.abs(x - playheadX()) <= 8) {
      stopPlay();
      playhead = timeFromX(x);
      drag = { kind: "head" };
      canvas.setPointerCapture(ev.pointerId);
      showVideo();
      draw();
      updateTransport();
      return;
    }
    const h = hit(ev);
    if (!h) {
      stopPlay();
      playhead = timeFromX(x);
      selected = null;
      showVideo();
      draw();
      updateTransport();
      return;
    }
    selected = { kind: "seg", id: h.item.seg.id };
    drag = { kind: "clip", edge: h.edge, id: h.item.seg.id, x: ev.clientX, inSec: h.item.seg.inSec, outSec: h.item.seg.outSec };
    canvas.setPointerCapture(ev.pointerId);
    commit();
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!drag) return;
    if (drag.kind === "head") {
      const rect = canvas.getBoundingClientRect();
      playhead = timeFromX(ev.clientX - rect.left);
      showVideo();
      draw();
      updateTransport();
      return;
    }
    const seg = state.segments.find((s) => s.id === drag.id);
    if (!seg) return;
    const dx = (ev.clientX - drag.x) / pps;
    const minLen = 1 / state.fps;
    if (drag.edge === "l") {
      seg.inSec = Math.min(drag.outSec - minLen, Math.max(0, drag.inSec + dx));
    } else if (drag.edge === "r") {
      seg.outSec = Math.max(drag.inSec + minLen, Math.min(seg.duration || drag.outSec, drag.outSec + dx));
    }
    draw();
  });
  canvas.addEventListener("pointerup", () => {
    if (drag) {
      if (drag.kind === "head") {
        playhead = clampPlayhead(playhead);
        showVideo();
        draw();
        updateTransport();
      } else {
        commit();
      }
    }
    drag = null;
  });
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
  }, { passive: false });

  function containRect(boxW, boxH, mediaW, mediaH) {
    const bw = Math.max(1, boxW);
    const bh = Math.max(1, boxH);
    const mw = Math.max(1, mediaW);
    const mh = Math.max(1, mediaH);
    const br = bw / bh;
    const mr = mw / mh;
    if (mr > br) {
      const w = bw;
      const h = bw / mr;
      return { x: 0, y: (bh - h) / 2, w, h };
    }
    const h = bh;
    const w = bh * mr;
    return { x: (bw - w) / 2, y: 0, w, h };
  }

  function drawRefs() {
    imgBody.innerHTML = "";
    if (!state.refs.length) {
      const empty = document.createElement("div");
      empty.textContent = "添加图片";
      empty.style.cssText = "color:#666;margin:auto;";
      imgBody.appendChild(empty);
      return;
    }
    for (const ref of state.refs) {
      const wrap = document.createElement("div");
      const n = state.refs.length;
      wrap.style.cssText = `flex:1 1 ${n === 1 ? "100%" : "46%"};min-width:120px;height:${n <= 2 ? "100%" : "50%"};display:flex;align-items:center;justify-content:center;padding:4px;box-sizing:border-box;cursor:pointer;overflow:hidden;`;
      if (selected && selected.kind === "ref" && selected.id === ref.id) {
        wrap.style.outline = "1px solid #9cf";
      }
      const img = document.createElement("img");
      img.src = viewUrl(ref.fileName, ref.subfolder);
      img.title = ref.fileName;
      img.style.cssText = "max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain;display:block;";
      wrap.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        selected = { kind: "ref", id: ref.id };
        drawRefs();
      });
      wrap.appendChild(img);
      imgBody.appendChild(wrap);
    }
  }

  function seekVideo(el, t) {
    return new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        el.onseeked = null;
        el.onloadeddata = null;
        el.onerror = null;
        resolve();
      };
      el.onerror = finish;
      const go = () => {
        try { el.currentTime = Math.max(0, Number(t) || 0); } catch (_) { finish(); }
      };
      if (el.readyState >= 2) {
        el.onseeked = finish;
        go();
      } else {
        el.onloadeddata = () => {
          el.onseeked = finish;
          go();
        };
      }
      setTimeout(finish, 1500);
    });
  }

  function viewToPoint(px, py, viewW, viewH) {
    return {
      nx: clamp01(px / Math.max(1, viewW)),
      ny: clamp01(py / Math.max(1, viewH)),
    };
  }

  function pointToView(p, viewW, viewH) {
    const vw = videoEl.videoWidth || 0;
    const vh = videoEl.videoHeight || 0;
    let n = null;
    if (p && typeof p.nx === "number" && typeof p.ny === "number") {
      n = { nx: clamp01(p.nx), ny: clamp01(p.ny) };
    } else if (vw > 0 && vh > 0) {
      n = normOf(p, vw, vh);
    }
    if (!n) return null;
    return { x: n.nx * viewW, y: n.ny * viewH };
  }

  function placeStage() {
    const bw = vidBody.clientWidth || 1;
    const bh = vidBody.clientHeight || 1;
    const vw = videoEl.videoWidth || 0;
    const vh = videoEl.videoHeight || 0;
    const r = containRect(bw, bh, vw > 0 ? vw : 9, vh > 0 ? vh : 16);
    stage.style.left = r.x + "px";
    stage.style.top = r.y + "px";
    stage.style.width = Math.max(1, r.w) + "px";
    stage.style.height = Math.max(1, r.h) + "px";
  }

  function drawOverlay() {
    placeStage();
    const dpr = window.devicePixelRatio || 1;
    const w = overlay.clientWidth || stage.clientWidth || 1;
    const h = overlay.clientHeight || stage.clientHeight || 1;
    overlay.width = Math.round(w * dpr);
    overlay.height = Math.round(h * dpr);
    const ctx = overlay.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (state.mode !== "角色替换") return;
    const dots = (pts, color) => {
      ctx.fillStyle = color;
      for (const p of pts) {
        const v = pointToView(p, w, h);
        if (!v) continue;
        ctx.beginPath();
        ctx.arc(v.x, v.y, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    };
    dots(state.pointsPositive, "#3d3");
    dots(state.pointsNegative, "#e55");
  }

  async function showVideo() {
    const at = frameAt(playhead) || frameAt(0);
    const seg = at ? at.seg : state.segments[0];
    if (!seg) {
      videoEl.pause();
      videoEl.style.display = "none";
      overlay.style.display = "none";
      vidEmpty.style.display = "flex";
      videoEl.removeAttribute("src");
      videoEl.dataset.src = "";
      drawOverlay();
      return;
    }
    vidEmpty.style.display = "none";
    videoEl.style.display = "block";
    overlay.style.display = "block";
    const url = viewUrl(seg.fileName, seg.subfolder);
    if (videoEl.dataset.src !== url) {
      videoEl.dataset.src = url;
      videoEl.src = url;
    }
    const t = at ? at.time : (seg.inSec || 0);
    if (playing) {
      videoEl.muted = false;
      videoEl.volume = 1;
      if (videoEl.readyState < 2 || Math.abs((videoEl.currentTime || 0) - t) > 0.2) {
        await seekVideo(videoEl, t);
      }
      try { await videoEl.play(); } catch (_) {}
    } else {
      videoEl.pause();
      await seekVideo(videoEl, t);
    }
    drawOverlay();
  }

  function updateTransport() {
    const total = totalSec();
    timeLabel.textContent = playhead.toFixed(2) + "s";
    const p = total > 0 ? (clampPlayhead(playhead) / total) * 100 : 0;
    seekBar.value = String(Math.round(p * 10));
    seekBar.style.setProperty("--p", p + "%");
    playBtn.innerHTML = playing ? ICON_PAUSE : ICON_PLAY;
    loopBtn.style.color = looping ? "#e44" : "#ddd";
  }

  function stopPlay() {
    playing = false;
    if (raf) {
      cancelAnimationFrame(raf);
      raf = 0;
    }
    videoEl.pause();
    playBtn.innerHTML = ICON_PLAY;
  }

  function startPlay() {
    if (!state.segments.length) return;
    const total = totalSec();
    if (total <= 0) return;
    if (playhead >= total - 1e-3) playhead = 0;
    playing = true;
    videoEl.muted = false;
    videoEl.volume = 1;
    playBtn.innerHTML = ICON_PAUSE;
    showVideo();
    if (raf) cancelAnimationFrame(raf);
    raf = requestAnimationFrame(onPlayFrame);
  }

  function togglePlay() {
    if (playing) stopPlay();
    else startPlay();
    updateTransport();
  }

  function onPlayFrame() {
    if (!playing) return;
    const at = frameAt(playhead);
    if (!at) {
      stopPlay();
      updateTransport();
      draw();
      return;
    }
    const url = viewUrl(at.seg.fileName, at.seg.subfolder);
    if (videoEl.dataset.src !== url) {
      showVideo();
    } else {
      playhead = clampPlayhead(timeBefore(at.seg) + (videoEl.currentTime - at.seg.inSec));
    }
    const reachedEnd = videoEl.readyState >= 2 && (videoEl.ended || videoEl.currentTime >= at.seg.outSec - 0.02);
    if (reachedEnd) {
      const idx = state.segments.findIndex((s) => s.id === at.seg.id);
      if (idx >= 0 && idx < state.segments.length - 1) {
        playhead = timeBefore(state.segments[idx + 1]);
        showVideo();
      } else if (looping) {
        playhead = 0;
        showVideo();
      } else {
        playhead = totalSec();
        stopPlay();
        draw();
        updateTransport();
        return;
      }
    }
    draw();
    updateTransport();
    drawOverlay();
    raf = requestAnimationFrame(onPlayFrame);
  }

  playBtn.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    togglePlay();
  });
  loopBtn.addEventListener("click", () => {
    looping = !looping;
    updateTransport();
  });
  seekBar.addEventListener("input", () => {
    const total = totalSec();
    playhead = total > 0 ? (Number(seekBar.value) / 1000) * total : 0;
    showVideo();
    draw();
    updateTransport();
  });

  videoEl.addEventListener("loadedmetadata", () => {
    bakePoints();
    drawOverlay();
  });
  videoEl.addEventListener("loadeddata", () => {
    bakePoints();
    drawOverlay();
  });
  overlay.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    if (state.mode !== "角色替换") return;
    if (!videoEl.videoWidth || !videoEl.videoHeight) return;
    const rect = overlay.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    if (x < 0 || y < 0 || x > rect.width || y > rect.height) return;
    const pt = viewToPoint(x, y, rect.width, rect.height);
    if (ev.button === 2) state.pointsNegative.push(pt);
    else state.pointsPositive.push(pt);
    commit();
  });
  overlay.addEventListener("contextmenu", (ev) => ev.preventDefault());
  clearPts.addEventListener("click", () => {
    state.pointsPositive = [];
    state.pointsNegative = [];
    commit();
  });

  async function onAdd(file, kind) {
    const up = await uploadFile(file);
    const name = up.name || file.name;
    const subfolder = up.subfolder || "";
    if (kind === "video") {
      const duration = await fileDuration(file);
      state.segments.push({
        id: uid(),
        fileName: name,
        subfolder,
        duration,
        inSec: 0,
        outSec: duration,
      });
      selected = { kind: "seg", id: state.segments[state.segments.length - 1].id };
    } else {
      state.refs.push({ id: uid(), fileName: name, subfolder });
    }
    commit();
  }

  function pick(accept, kind) {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    input.onchange = () => {
      const file = input.files && input.files[0];
      if (file) onAdd(file, kind).catch((e) => console.warn(e));
    };
    input.click();
  }

  function splitAt(t) {
    const minLen = 1 / Math.max(1, state.fps);
    let cursor = 0;
    for (let i = 0; i < state.segments.length; i++) {
      const seg = state.segments[i];
      const span = segSpan(seg);
      const local = t - cursor;
      if (local > minLen - 1e-6 && span - local > minLen - 1e-6) {
        const lo = seg.inSec + minLen;
        const hi = seg.outSec - minLen;
        if (!(hi > lo)) {
          cursor += span;
          continue;
        }
        const cut = Math.min(hi, Math.max(lo, seg.inSec + local));
        const right = { ...seg, id: uid(), inSec: cut, outSec: seg.outSec };
        seg.outSec = cut;
        state.segments.splice(i + 1, 0, right);
        selected = { kind: "seg", id: seg.id };
        playhead = clampPlayhead(cursor + (cut - seg.inSec));
        return true;
      }
      cursor += span;
    }
    return false;
  }

  addVid.addEventListener("click", () => pick("video/*", "video"));
  addImg.addEventListener("click", () => pick("image/*", "image"));
  cutBtn.addEventListener("click", () => {
    stopPlay();
    if (!splitAt(clampPlayhead(playhead))) return;
    commit();
  });
  delBtn.addEventListener("click", () => {
    if (!selected) return;
    stopPlay();
    if (selected.kind === "seg") {
      const idx = state.segments.findIndex((s) => s.id === selected.id);
      if (idx >= 0) {
        const seg = state.segments[idx];
        const start = timeBefore(seg);
        const span = segSpan(seg);
        state.segments.splice(idx, 1);
        if (!state.segments.length || idx === 0) {
          playhead = 0;
        } else if (playhead >= start + span - 1e-4) {
          playhead = Math.max(0, playhead - span);
        } else if (playhead >= start) {
          playhead = start;
        }
      }
    }
    if (selected.kind === "ref") state.refs = state.refs.filter((s) => s.id !== selected.id);
    selected = null;
    commit();
  });
  modeMotion.addEventListener("click", () => { if (state.mode !== "动作迁移") applySpec("动作迁移"); });
  modeReplace.addEventListener("click", () => { if (state.mode !== "角色替换") applySpec("角色替换"); });

  let hover = false;
  root.addEventListener("pointerenter", () => { hover = true; });
  root.addEventListener("pointerleave", () => { hover = false; });
  function nodeActive() {
    if (hover) return true;
    if (node.selected || node.is_selected) return true;
    try {
      const sel = app.canvas?.selected_nodes;
      if (sel && (sel[node.id] || Object.values(sel).includes(node))) return true;
    } catch (_) {}
    return false;
  }
  function onSpace(ev) {
    if (ev.code !== "Space" && ev.key !== " ") return;
    if (ev.repeat) return;
    const tag = String(ev.target?.tagName || "");
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || ev.target?.isContentEditable) return;
    if (!nodeActive()) return;
    ev.preventDefault();
    ev.stopPropagation();
    togglePlay();
  }
  window.addEventListener("keydown", onSpace, true);

  function bindDrop(el, kind) {
    el.addEventListener("dragover", (ev) => { ev.preventDefault(); ev.stopPropagation(); });
    el.addEventListener("drop", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      const file = ev.dataTransfer?.files?.[0];
      if (!file) return;
      if (kind === "image" && !String(file.type || "").startsWith("image/")) return;
      if (kind === "video" && !String(file.type || "").startsWith("video/")) return;
      onAdd(file, kind).catch((e) => console.warn(e));
    });
  }
  bindDrop(imgPane.box, "image");
  bindDrop(vidPane.box, "video");
  bindDrop(canvas, "video");

  const dom = node.addDOMWidget("lazy_animate_wb", "div", root, { serialize: false });
  if (node.widgets) {
    const idx = node.widgets.indexOf(dom);
    if (idx > 0) {
      node.widgets.splice(idx, 1);
      node.widgets.unshift(dom);
    }
  }
  function hook(name, fn) {
    const w = findW(node, name);
    if (!w || w._lazyAnimateHook) return;
    w._lazyAnimateHook = true;
    const prev = w.callback;
    w.callback = function () {
      if (prev) prev.apply(this, arguments);
      if (writing) return;
      fn(w.value);
    };
  }
  hook("起始秒", () => { commit(); });
  hook("结束秒", () => { commit(); });
  hook("总时长(秒)", () => { commit(); });
  hook("宽度", () => { commit(); });
  hook("高度", () => { commit(); });
  hook("帧率", () => { commit(); });
  hook("正向", () => { commit(); });
  hook("负向", () => { commit(); });
  function fit() {
    const h = 600;
    if (dom) dom.computeSize = (width) => [Math.max(width || 900, 900), h];
    try {
      const sz = node.computeSize();
      node.setSize([Math.max(node.size?.[0] || 900, 900), sz[1]]);
    } catch (_) {}
  }

  const tl = findW(node, "时间线");
  if (tl) {
    tl.serializeValue = () => {
      commit();
      return JSON.stringify(state);
    };
  }

  const prevConfigure = node.onConfigure;
  node.onConfigure = function () {
    if (prevConfigure) prevConfigure.apply(this, arguments);
    specToken++;
    if (loadState()) {
      commit();
    }
  };

  const had = loadState();
  paintMode();
  fit();
  if (!had) applySpec(state.mode);
  else commit();
  node.onResize = function () {
    draw();
    drawRefs();
    if (!playing) showVideo();
    else drawOverlay();
    updateTransport();
  };
  const prevRemoved = node.onRemoved;
  node.onRemoved = function () {
    window.removeEventListener("keydown", onSpace, true);
    stopPlay();
    if (prevRemoved) prevRemoved.apply(this, arguments);
  };
}
