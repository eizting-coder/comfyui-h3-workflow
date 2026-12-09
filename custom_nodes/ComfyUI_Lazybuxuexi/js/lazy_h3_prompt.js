/**
 * lazy H3提示词。
 * 生成走本节点接口，从 ComfyUI/models/LLM 加载模型，不跑视频采样。
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
  bindDomWidgetWidthToNode,
  configureFullWidthDomWidget,
} from "./dom_widget_layout.js";

const NODE_NAME = "LazyH3Prompt";
const FIELD_NAMES = ["故事文本", "身份图名", "场景图名", "局部图名", "模型", "模式", "执行生成", "检查数据", "文件夹", "最长段", "密钥", "接口", "接口模型"];
const TAKE_ID = "lazy_h3_prompt_take";
const API_PRESETS = [
  ["通义千问", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"],
  ["深度求索", "https://api.deepseek.com/v1/chat/completions"],
  ["智谱", "https://open.bigmodel.cn/api/paas/v4/chat/completions"],
  ["月之暗面", "https://api.moonshot.cn/v1/chat/completions"],
  ["豆包", "https://ark.cn-beijing.volces.com/api/v3/chat/completions"],
  ["腾讯混元", "https://api.hunyuan.cloud.tencent.com/v1/chat/completions"],
  ["硅基流动", "https://api.siliconflow.cn/v1/chat/completions"],
  ["阶跃星辰", "https://api.stepfun.com/v1/chat/completions"],
  ["百川", "https://api.baichuan-ai.com/v1/chat/completions"],
  ["零一万物", "https://api.lingyiwanwu.com/v1/chat/completions"],
  ["讯飞星火", "https://spark-api-open.xf-yun.com/v1/chat/completions"],
  ["MiniMax", "https://api.minimaxi.com/v1/chat/completions"],
  ["GPT", "https://api.openai.com/v1/chat/completions"],
  ["Grok", "https://api.x.ai/v1/chat/completions"],
  ["Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"],
  ["Groq", "https://api.groq.com/openai/v1/chat/completions"],
  ["Mistral", "https://api.mistral.ai/v1/chat/completions"],
  ["OpenRouter", "https://openrouter.ai/api/v1/chat/completions"],
  ["Together", "https://api.together.xyz/v1/chat/completions"],
  ["Perplexity", "https://api.perplexity.ai/chat/completions"],
  ["Fireworks", "https://api.fireworks.ai/inference/v1/chat/completions"],
  ["Cerebras", "https://api.cerebras.ai/v1/chat/completions"],
  ["Cohere", "https://api.cohere.ai/compatibility/v1/chat/completions"],
  ["英伟达", "https://integrate.api.nvidia.com/v1/chat/completions"],
  ["lazy", "https://www.lazyexe.com/v1"],
];

function providerName(saved) {
  const text = String(saved || "").trim();
  if (!text) return API_PRESETS[0][0];
  const named = API_PRESETS.find((item) => item[0] === text);
  if (named) return named[0];
  let host = "";
  try {
    host = new URL(text.includes("://") ? text : "https://" + text).host;
  } catch (_) {}
  if (host) {
    const hit = API_PRESETS.find((item) => {
      try { return new URL(item[1]).host === host; } catch (_) { return false; }
    });
    if (hit) return hit[0];
  }
  return API_PRESETS[0][0];
}

function isCapValue(value) {
  const n = typeof value === "number" ? value : (typeof value === "string" && /^\d+$/.test(value) ? Number(value) : NaN);
  return n >= 1 && n <= 10;
}

function scrubRunFlag(info) {
  if (!info || typeof info !== "object") return;
  const named = info.widgets_values_named;
  if (named && typeof named === "object" && typeof named["执行生成"] !== "boolean") {
    named["执行生成"] = false;
  }
  const values = info.widgets_values;
  const idx = FIELD_NAMES.indexOf("执行生成");
  if (Array.isArray(values) && idx >= 0 && idx < values.length && typeof values[idx] !== "boolean") {
    values[idx] = false;
  }
}

function scrubRunWidget(node) {
  const flag = widget(node, "执行生成");
  if (flag && typeof flag.value !== "boolean") flag.value = false;
}

function fixApiWidgetShift(info) {
  const values = info && info.widgets_values;
  if (!Array.isArray(values)) return;
  if (values.length !== FIELD_NAMES.length + 1) return;
  const last = values[values.length - 1];
  if (last !== "" && last != null) return;
  if (isCapValue(values[8]) && !isCapValue(values[9])) {
    const cap = values[8];
    const key = values[9];
    const apiName = values[10];
    const model = values[11];
    values[8] = "";
    values[9] = cap;
    values[10] = key;
    values[11] = apiName;
    values[12] = model;
  }
  values.pop();
}

function widget(node, name) {
  return node?.widgets?.find((item) => item?.name === name) || null;
}

function hideWidget(w) {
  if (!w) return;
  w.hidden = true;
  if (!w.options) w.options = {};
  w.options.hidden = true;
  w.computeSize = () => [0, -4];
  w.draw = () => {};
  if (w.element) w.element.style.display = "none";
}

function fieldValue(node, name) {
  const value = widget(node, name)?.value;
  return value == null ? "" : String(value);
}

function setField(node, name, value) {
  const w = widget(node, name);
  if (w) w.value = value;
}

function modeOf(node) {
  return fieldValue(node, "模式") === "叙事" ? "叙事" : "快节奏";
}

function collectPromptNames(segments) {
  const people = [];
  const scenes = [];
  const props = [];
  const used = new Set();
  const add = (list, name) => {
    const text = String(name || "").trim();
    if (!text || used.has(text)) return;
    used.add(text);
    list.push(text);
  };
  (segments || []).forEach((seg) => {
    const blob = [seg?.prompt, seg?.zh, seg?.next].filter(Boolean).join("\n");
    for (const m of blob.matchAll(/Character\s+@<([^>]+)>/gi)) add(people, m[1]);
    for (const m of blob.matchAll(/in scene\s+@<([^>]+)>/gi)) add(scenes, m[1]);
    for (const m of blob.matchAll(/@<([^>]+)>[^.;\n]{0,80}is used only for\s+([^.;\n]+)/gi)) {
      const role = String(m[2] || "").toLowerCase();
      if (/identity|character|person|身份|人物/.test(role)) add(people, m[1]);
      else if (/scene|空间|场景/.test(role)) add(scenes, m[1]);
      else if (/prop|weapon|item|sword|道具/.test(role)) add(props, m[1]);
    }
  });
  (segments || []).forEach((seg) => {
    const blob = [seg?.prompt, seg?.zh, seg?.next].filter(Boolean).join("\n");
    for (const m of blob.matchAll(/@<([^>]+)>/g)) {
      if (!used.has(String(m[1] || "").trim())) add(props, m[1]);
    }
  });
  return { people, scenes, props };
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function brief(err) {
  const text = String(err || "生成失败").replace(/\s+/g, " ").trim();
  return text.length > 180 ? text.slice(0, 180) + "…" : text;
}

function fmtSec(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "?";
  return String(Math.round(n * 100) / 100);
}

async function fetchJson(path, options) {
  const res = await api.fetchApi(path, options || {});
  let data = {};
  try {
    data = await res.json();
  } catch (_) {
    data = {};
  }
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || "请求失败");
  }
  return data;
}

async function postJson(path, body) {
  return fetchJson(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
}

async function waitGenerate(job, onProgress, stillMine) {
  if (!job) throw new Error("没有返回文字");
  for (;;) {
    if (stillMine && !stillMine()) throw new Error("已停止");
    const data = await fetchJson("/lazy/h3_prompt/generate?job=" + encodeURIComponent(job));
    if (onProgress) onProgress(data);
    if (data.status === "done") {
      const text = String(data.text || "").trim();
      if (!text) throw new Error("没有返回文字");
      return { text: text, warn: String(data.warn || "").trim() };
    }
    if (data.status === "cancelled") throw new Error("已停止");
    if (data.status === "error") throw new Error(data.error || "生成失败");
    await sleep(500);
  }
}

function nearestNode(node, className) {
  const list = (app.graph?._nodes || []).filter((item) =>
    item && (item.comfyClass === className || item.type === className)
  );
  if (!list.length) return null;
  const x = Number(node.pos?.[0] || 0);
  const y = Number(node.pos?.[1] || 0);
  list.sort((a, b) => {
    const da = (Number(a.pos?.[0] || 0) - x) ** 2 + (Number(a.pos?.[1] || 0) - y) ** 2;
    const db = (Number(b.pos?.[0] || 0) - x) ** 2 + (Number(b.pos?.[1] || 0) - y) ** 2;
    return da - db;
  });
  return list[0];
}

function findDirector(node) {
  return nearestNode(node, "LazyH3Director");
}

function clipUrl(clip) {
  if (!clip?.filename) return "";
  const q = new URLSearchParams({
    filename: clip.filename,
    folder: clip.subfolder || "",
  });
  const rev = String(clip.mtime || 0) + "-" + String(clip.size || 0);
  if (rev !== "0-0") q.set("v", rev);
  const path = "/lazy/h3_prompt/clip?" + q.toString();
  try {
    if (typeof api?.apiURL === "function") return api.apiURL(path);
  } catch (_) {}
  return path;
}

function clipSign(clips) {
  return (clips || []).map((item) => String(item.index || "") + ":" + String(item.filename || "")).join("|");
}

const BOX_H_KEY = "lazy_h3_prompt_boxh";
const BOX_H_DEF = { story: 200, en: 110, zh: 72 };

function loadBoxH() {
  try {
    const raw = JSON.parse(localStorage.getItem(BOX_H_KEY) || "{}") || {};
    return {
      story: Math.max(120, Number(raw.story) || BOX_H_DEF.story),
      en: Math.max(64, Number(raw.en) || BOX_H_DEF.en),
      zh: Math.max(48, Number(raw.zh) || BOX_H_DEF.zh),
    };
  } catch (_) {
    return { ...BOX_H_DEF };
  }
}

function saveBoxH(h) {
  try {
    localStorage.setItem(BOX_H_KEY, JSON.stringify(h));
  } catch (_) {}
}

function makeGrip(area, minH, getH, setH) {
  const wrap = document.createElement("div");
  wrap.style.cssText = "display:flex;flex-direction:column;width:100%;min-width:0;";
  area.style.resize = "none";
  area.style.overflow = "auto";
  area.style.height = getH() + "px";
  const grip = document.createElement("div");
  grip.title = "高度。";
  grip.style.cssText = "width:48px;height:6px;margin:3px auto 0;background:#567;border-radius:2px;cursor:row-resize;flex:none;touch-action:none;";
  grip.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    const startY = e.clientY;
    const startH = getH();
    const pid = e.pointerId;
    let ended = false;
    try { grip.setPointerCapture(pid); } catch (_) {}
    const end = (ev) => {
      if (ended) return;
      if (ev && ev.pointerId != null && ev.pointerId !== pid) return;
      ended = true;
      window.removeEventListener("pointermove", move, true);
      window.removeEventListener("pointerup", end, true);
      window.removeEventListener("pointercancel", end, true);
      try { grip.releasePointerCapture(pid); } catch (_) {}
    };
    const move = (ev) => {
      if (ended || (ev.pointerId != null && ev.pointerId !== pid)) return;
      if (ev.buttons != null && (ev.buttons & 1) === 0) {
        end(ev);
        return;
      }
      ev.preventDefault?.();
      ev.stopPropagation?.();
      setH(Math.max(minH, startH + (ev.clientY - startY)));
    };
    window.addEventListener("pointermove", move, true);
    window.addEventListener("pointerup", end, true);
    window.addEventListener("pointercancel", end, true);
  });
  wrap.appendChild(area);
  wrap.appendChild(grip);
  return wrap;
}

function directorFps(node) {
  const fps = findDirector(node)?._timelineEditor?.getFrameRate?.();
  return fps > 0 ? fps : 24;
}

function pullText(outputs) {
  const bag = outputs?.[TAKE_ID] || Object.values(outputs || {})[0];
  if (!bag) return "";
  let text = bag.text ?? bag.string ?? "";
  if (Array.isArray(text) && Array.isArray(text[0])) text = text[0];
  if (Array.isArray(text)) return text.map((item) => String(item ?? "")).join("\n").trim();
  return String(text || "").trim();
}

async function listModels() {
  const res = await api.fetchApi("/lazy/h3_prompt/models");
  let data = {};
  try {
    data = await res.json();
  } catch (_) {
    data = {};
  }
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || "模型列表失败");
  }
  const models = Array.isArray(data.models) ? data.models : [];
  return models.length ? models : ["无"];
}

function emptyState(folder) {
  return { segments: [], folder: folder || "", selected: 0, clips: [], raw: "" };
}

function loadState(node) {
  const raw = fieldValue(node, "检查数据");
  const fallback = emptyState(fieldValue(node, "文件夹"));
  if (!raw.trim()) return fallback;
  try {
    const data = JSON.parse(raw);
    if (Array.isArray(data)) return { ...fallback, segments: data };
    if (data && typeof data === "object") {
      return {
        segments: Array.isArray(data.segments) ? data.segments : [],
        folder: String(data.folder || fallback.folder || ""),
        selected: Math.max(0, Number(data.selected) || 0),
        clips: Array.isArray(data.clips) ? data.clips : [],
        raw: String(data.raw || ""),
      };
    }
  } catch (_) {}
  return fallback;
}

function saveState(node, state) {
  setField(node, "检查数据", JSON.stringify({
    segments: state.segments || [],
    folder: state.folder || "",
    selected: state.selected || 0,
    clips: state.clips || [],
    raw: state.raw || "",
  }));
  setField(node, "文件夹", state.folder || "");
}

function makeInput(value, title) {
  const input = document.createElement("input");
  input.type = "text";
  input.value = value || "";
  input.title = title;
  input.style.cssText = "width:100%;box-sizing:border-box;background:#111;color:#ddd;border:1px solid #345;padding:4px 6px;";
  return input;
}

function makeArea(value, title, rows) {
  const area = document.createElement("textarea");
  area.value = value || "";
  area.title = title;
  area.rows = rows;
  area.style.cssText = "width:100%;box-sizing:border-box;background:#111;color:#ddd;border:1px solid #345;padding:4px 6px;resize:none;";
  return area;
}

function makeButton(text) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.textContent = text;
  btn.title = text + "。";
  btn.style.cssText = "background:#1d4c4c;color:#fff;border:1px solid #3a8;padding:6px 10px;cursor:pointer;";
  const stop = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  btn.addEventListener("pointerdown", stop);
  return btn;
}

function mount(node) {
  if (node._lazyH3Prompt) return;
  node._lazyH3Prompt = true;
  FIELD_NAMES.forEach((name) => hideWidget(widget(node, name)));
  setField(node, "身份图名", "");
  setField(node, "场景图名", "");
  setField(node, "局部图名", "");

  const root = document.createElement("div");
  root.style.cssText = "display:flex;flex-direction:column;gap:6px;padding:6px;color:#ddd;font-size:12px;box-sizing:border-box;width:100%;";
  configureFullWidthDomWidget(root);

  const boxH = loadBoxH();
  let dom = null;
  function refreshDomSize() {
    const total = 620 + Number(boxH.story || 120) + Number(boxH.en || 110) + Number(boxH.zh || 72);
    const w = Math.max(Number(node.size?.[0]) || 560, 560);
    if (dom) dom.computeSize = () => [w, Math.max(420, total)];
    try {
      const w = Math.max(node.size?.[0] || 560, 560);
      node.setSize?.([w, Math.max(total + 40, 560)]);
      node.setDirtyCanvas?.(true, true);
    } catch (_) {}
  }
  function setBoxH(key, minH, area, value) {
    boxH[key] = Math.max(minH, Math.round(value));
    area.style.height = boxH[key] + "px";
    saveBoxH(boxH);
    refreshDomSize();
  }

  const outBox = makeArea("", "生成内容。", 6);
  function storyCol(labelText, area) {
    const col = document.createElement("div");
    col.style.cssText = "flex:1;min-width:0;display:flex;flex-direction:column;gap:2px;height:100%;";
    const lab = document.createElement("div");
    lab.textContent = labelText;
    lab.title = labelText + "。";
    lab.style.flex = "none";
    area.style.flex = "1";
    area.style.height = "auto";
    area.style.minHeight = "0";
    area.style.width = "100%";
    col.appendChild(lab);
    col.appendChild(area);
    return col;
  }
  const storyPair = document.createElement("div");
  storyPair.style.cssText = "display:flex;gap:6px;width:100%;min-width:0;align-items:stretch;";
  storyPair.appendChild(storyCol("生成内容", outBox));
  const storyWrap = makeGrip(storyPair, 120, () => boxH.story, (h) => setBoxH("story", 120, storyPair, h));

  const modelWrap = document.createElement("div");
  modelWrap.style.cssText = "display:flex;flex-direction:column;gap:2px;";
  const modelLab = document.createElement("span");
  modelLab.textContent = "模型";
  modelLab.title = "模型。";
  const modelRow = document.createElement("div");
  modelRow.style.cssText = "display:flex;align-items:center;gap:8px;padding-right:8px;box-sizing:border-box;";
  const modelSelect = document.createElement("select");
  modelSelect.title = "模型。";
  modelSelect.style.cssText = "flex:1;min-width:0;box-sizing:border-box;background:#111;color:#ddd;border:1px solid #345;padding:4px 6px;";
  modelSelect.addEventListener("change", () => {
    setField(node, "模型", modelSelect.value);
    paintApi();
  });
  modelSelect.addEventListener("pointerdown", () => {
    loadModels();
  });
  const modeSelect = document.createElement("select");
  modeSelect.title = "模式。";
  modeSelect.style.cssText = "flex:none;background:#111;color:#ddd;border:1px solid #345;padding:4px 6px;";
  ["快节奏", "叙事"].forEach((name) => {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    modeSelect.appendChild(opt);
  });
  function paintMode() {
    const next = modeOf(node);
    modeSelect.value = next;
    setField(node, "模式", next);
  }
  modeSelect.addEventListener("change", () => setField(node, "模式", modeSelect.value));
  modelRow.appendChild(modelSelect);
  modelRow.appendChild(modeSelect);
  modelWrap.appendChild(modelLab);
  modelWrap.appendChild(modelRow);
  const apiBox = document.createElement("div");
  apiBox.style.cssText = "display:none;flex-direction:column;gap:4px;";
  const keyInput = makeInput(fieldValue(node, "密钥"), "密钥。");
  keyInput.type = "password";
  keyInput.autocomplete = "off";
  const apiSelect = document.createElement("select");
  apiSelect.title = "接口。";
  apiSelect.style.cssText = "width:100%;box-sizing:border-box;background:#111;color:#ddd;border:1px solid #345;padding:4px 6px;";
  API_PRESETS.forEach((item) => {
    const opt = document.createElement("option");
    opt.value = item[0];
    opt.textContent = item[0];
    apiSelect.appendChild(opt);
  });
  function paintProvider() {
    const saved = fieldValue(node, "接口");
    const name = providerName(saved);
    apiSelect.value = name;
    if (saved !== name) setField(node, "接口", name);
  }
  apiSelect.addEventListener("change", () => setField(node, "接口", apiSelect.value));
  paintProvider();
  const apiModelInput = makeInput(fieldValue(node, "接口模型"), "接口模型。");
  function bindText(input, name) {
    input.addEventListener("input", () => setField(node, name, input.value));
  }
  bindText(keyInput, "密钥");
  bindText(apiModelInput, "接口模型");
  [["密钥", keyInput], ["接口", apiSelect], ["接口模型", apiModelInput]].forEach((pair) => {
    const lab = document.createElement("span");
    lab.textContent = pair[0];
    lab.title = pair[0] + "。";
    apiBox.appendChild(lab);
    apiBox.appendChild(pair[1]);
  });
  modelWrap.appendChild(apiBox);
  function paintApi() {
    const on = (modelSelect.value || fieldValue(node, "模型")) === "API";
    apiBox.style.display = on ? "flex" : "none";
  }
  paintMode();
  paintApi();

  function applyModels(models) {
    const current = fieldValue(node, "模型") || modelSelect.value || "无";
    const values = Array.isArray(models) && models.length ? models.slice() : ["无"];
    if (!values.includes("无")) values.unshift("无");
    if (!values.includes("API")) values.splice(values.indexOf("无") + 1, 0, "API");
    if (current && !values.includes(current)) values.push(current);
    const w = widget(node, "模型");
    if (w) {
      if (!w.options) w.options = {};
      w.options.values = values;
    }
    modelSelect.replaceChildren();
    values.forEach((name) => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      modelSelect.appendChild(opt);
    });
    const next = values.includes(current) ? current : "无";
    modelSelect.value = next;
    setField(node, "模型", next);
    paintApi();
  }

  async function loadModels() {
    try {
      applyModels(await listModels());
    } catch (_) {
      applyModels(["无"]);
    }
  }

  const genBtn = makeButton("生成提示词");
  const stopBtn = makeButton("停止生成");
  stopBtn.title = "停止生成。";
  stopBtn.style.background = "#8a1f1f";
  stopBtn.style.borderColor = "#e55";
  stopBtn.style.color = "#fff";
  const overwriteBtn = makeButton("一键覆盖提示词");
  overwriteBtn.title = "清空导演台原有全部提示词，再按生成内容全部重新填入。";
  const modifyBtn = makeButton("一键修改提示词");
  modifyBtn.title = "只修改生成内容里【第N段】囊括的段落；若有新段落超出当前段数，会自动新增文本框并填入（其余段落和时长不动）。";
  const syncBtn = makeButton("同步文件夹");
  const clearPromptBtn = makeButton("清除提示词");
  clearPromptBtn.title = "清除提示词。";
  const clearVideoBtn = makeButton("清除视频");
  clearVideoBtn.title = "清除视频。";
  const status = document.createElement("div");
  status.style.cssText = "min-height:16px;color:#bbb;white-space:pre-wrap;";
  const meter = document.createElement("div");
  meter.title = "生成进度。";
  meter.style.cssText = "min-height:16px;color:#9cd;";

  const trackHead = document.createElement("div");
  trackHead.style.cssText = "display:flex;align-items:center;gap:8px;flex-wrap:wrap;";
  const folderLabel = document.createElement("div");
  folderLabel.title = "文件夹。";
  folderLabel.style.cssText = "color:#9ab;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
  const capBox = document.createElement("label");
  capBox.style.cssText = "display:flex;align-items:center;gap:4px;flex:none;";
  const capLab = document.createElement("span");
  capLab.textContent = "最长段";
  capLab.title = "最长段。";
  const capInput = document.createElement("input");
  capInput.type = "number";
  capInput.min = "1";
  capInput.max = "10";
  capInput.step = "1";
  capInput.title = "最长段。";
  capInput.style.cssText = "width:52px;background:#111;color:#ddd;border:1px solid #345;padding:4px 6px;";
  function capSeconds() {
    const raw = capInput.value || fieldValue(node, "最长段") || "10";
    let n = parseInt(raw, 10);
    if (!Number.isFinite(n)) n = 10;
    return Math.max(1, Math.min(10, n));
  }
  function paintCap() {
    const raw = fieldValue(node, "最长段") || capInput.value || "10";
    let n = parseInt(raw, 10);
    if (!Number.isFinite(n)) n = 10;
    n = Math.max(1, Math.min(10, n));
    capInput.value = String(n);
    setField(node, "最长段", n);
  }
  capInput.addEventListener("change", () => {
    const n = capSeconds();
    capInput.value = String(n);
    setField(node, "最长段", n);
  });
  capBox.appendChild(capLab);
  capBox.appendChild(capInput);
  trackHead.appendChild(syncBtn);
  trackHead.appendChild(clearPromptBtn);
  trackHead.appendChild(clearVideoBtn);
  trackHead.appendChild(folderLabel);
  trackHead.appendChild(capBox);
  paintCap();

  const trackBox = document.createElement("div");
  trackBox.title = "轨道。";
  trackBox.style.cssText = "border:1px solid #345;background:#10201e;padding:6px;display:flex;flex-direction:column;gap:6px;";
  const nameBar = document.createElement("div");
  nameBar.title = "名字。";
  nameBar.style.cssText = "color:#cde;line-height:1.5;min-height:18px;white-space:normal;";
  const lanes = document.createElement("div");
  lanes.style.cssText = "display:flex;flex-direction:column;gap:6px;min-width:0;width:100%;";
  const promptLane = document.createElement("div");
  promptLane.style.cssText = "display:flex;align-items:flex-start;gap:6px;min-height:36px;min-width:0;width:100%;";
  const videoLane = document.createElement("div");
  videoLane.style.cssText = "display:flex;align-items:flex-start;gap:6px;min-height:56px;min-width:0;width:100%;";
  const promptTag = document.createElement("div");
  promptTag.textContent = "提示词";
  promptTag.title = "提示词。";
  promptTag.style.cssText = "width:44px;height:32px;flex:none;color:#8cc;display:flex;align-items:center;";
  const videoTag = document.createElement("div");
  videoTag.textContent = "视频";
  videoTag.title = "视频。";
  videoTag.style.cssText = "width:44px;height:54px;flex:none;color:#8cc;display:flex;align-items:center;";
  const promptWrap = document.createElement("div");
  promptWrap.style.cssText = "flex:1;min-width:0;display:flex;flex-direction:column;";
  const promptRow = document.createElement("div");
  promptRow.className = "lazy-h3-prompt-row";
  promptRow.style.cssText = "display:flex;gap:4px;min-width:0;overflow-x:auto;overflow-y:hidden;scrollbar-width:none;";
  const videoWrap = document.createElement("div");
  videoWrap.style.cssText = "flex:1;min-width:0;display:flex;flex-direction:column;gap:4px;";
  const videoRow = document.createElement("div");
  videoRow.className = "lazy-h3-prompt-row";
  videoRow.style.cssText = "display:flex;gap:4px;min-width:0;overflow-x:auto;overflow-y:hidden;scrollbar-width:none;";
  const promptBar = document.createElement("input");
  promptBar.type = "range";
  promptBar.min = "0";
  promptBar.max = "0";
  promptBar.value = "0";
  promptBar.title = "滚动。";
  promptBar.style.cssText = "display:none;width:100%;height:14px;margin:0;accent-color:#3a8;";
  if (!document.getElementById("lazy-h3-prompt-scroll-style")) {
    const scrollStyle = document.createElement("style");
    scrollStyle.id = "lazy-h3-prompt-scroll-style";
    scrollStyle.textContent = ".lazy-h3-prompt-row::-webkit-scrollbar{height:0;display:none;}";
    document.head.appendChild(scrollStyle);
  }
  promptWrap.appendChild(promptRow);
  promptLane.appendChild(promptTag);
  promptLane.appendChild(promptWrap);
  videoWrap.appendChild(videoRow);
  videoWrap.appendChild(promptBar);
  videoLane.appendChild(videoTag);
  videoLane.appendChild(videoWrap);
  lanes.appendChild(promptLane);
  lanes.appendChild(videoLane);
  trackBox.style.maxWidth = "100%";
  trackBox.style.minWidth = "0";
  trackBox.appendChild(nameBar);
  trackBox.appendChild(lanes);
  trackBox.addEventListener("pointerdown", (e) => e.stopPropagation());
  trackBox.addEventListener("wheel", (e) => e.stopPropagation());
  function trackMax() {
    return Math.max(
      promptRow.scrollWidth - promptRow.clientWidth,
      videoRow.scrollWidth - videoRow.clientWidth,
      0
    );
  }
  function syncPromptBar() {
    const max = trackMax();
    const left = Math.min(max, promptRow.scrollLeft || 0);
    promptBar.max = String(max);
    promptBar.value = String(left);
    promptBar.style.display = max > 1 ? "block" : "none";
  }
  function setTrackScroll(left) {
    const max = trackMax();
    const next = Math.max(0, Math.min(max, left || 0));
    if (promptRow.scrollLeft !== next) promptRow.scrollLeft = next;
    if (videoRow.scrollLeft !== next) videoRow.scrollLeft = next;
    syncPromptBar();
  }
  promptBar.addEventListener("input", () => {
    setTrackScroll(Number(promptBar.value) || 0);
  });
  promptRow.addEventListener("scroll", () => {
    if (videoRow.scrollLeft !== promptRow.scrollLeft) videoRow.scrollLeft = promptRow.scrollLeft;
    syncPromptBar();
  });
  videoRow.addEventListener("scroll", () => {
    if (promptRow.scrollLeft !== videoRow.scrollLeft) promptRow.scrollLeft = videoRow.scrollLeft;
    syncPromptBar();
  });
  function onTrackWheel(e) {
    const max = trackMax();
    if (max <= 1) return;
    let delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
    if (e.deltaMode === 1) delta *= 16;
    else if (e.deltaMode === 2) delta *= (promptRow.clientWidth || 0);
    if (!delta) return;
    setTrackScroll((promptRow.scrollLeft || 0) + delta);
    e.preventDefault();
    e.stopPropagation();
  }
  promptWrap.addEventListener("wheel", onTrackWheel, { passive: false });
  videoWrap.addEventListener("wheel", onTrackWheel, { passive: false });
  const promptSizeWatch = new ResizeObserver(() => syncPromptBar());
  promptSizeWatch.observe(lanes);

  const review = document.createElement("div");
  review.style.cssText = "display:flex;flex-direction:column;gap:8px;";

  const loaded = loadState(node);
  const state = { ...loaded, busy: false };
  outBox.value = state.raw || "";
  let rawTimer = 0;
  async function applyRawToTrack(text) {
    const raw = String(text || "");
    state.raw = raw;
    if (outBox.value !== raw) return;
    if (!raw.trim()) {
      state.segments = [];
      state.selected = 0;
      saveState(node, state);
      renderTracks();
      renderDetail();
      return;
    }
    const body = {
      "身份图名": fieldValue(node, "身份图名"),
      "场景图名": fieldValue(node, "场景图名"),
      "局部图名": fieldValue(node, "局部图名"),
      "最长段": capSeconds(),
      fps: directorFps(node),
    };
    let data = null;
    try {
      data = await postJson("/lazy/h3_prompt/check", Object.assign({ raw: raw }, body));
    } catch (err) {
      const trimmed = raw.trim();
      if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
        status.style.color = "#f88";
        status.textContent = brief(err.message || err);
        return;
      }
      const blocks = trimmed.split(/\n\s*\n/).map((item) => item.trim()).filter(Boolean);
      const segments = (blocks.length ? blocks : [trimmed]).map((prompt) => ({ prompt: prompt }));
      try {
        data = await postJson("/lazy/h3_prompt/check", Object.assign({ segments: segments }, body));
      } catch (err2) {
        status.style.color = "#f88";
        status.textContent = brief(err2.message || err2);
        return;
      }
    }
    if (outBox.value !== raw) return;
    state.segments = data.segments || [];
    state.selected = 0;
    saveState(node, state);
    renderTracks();
    renderDetail();
  }
  outBox.addEventListener("input", () => {
    state.raw = outBox.value;
    saveState(node, state);
    if (rawTimer) clearTimeout(rawTimer);
    const text = outBox.value;
    rawTimer = setTimeout(() => { applyRawToTrack(text); }, 400);
  });
  let runToken = 0;
  let elapsed = 0;
  let clock = null;
  let shownDone = 0;
  let shownTotal = 0;
  let meterMode = "";

  function paintMeter() {
    if (!meterMode) {
      meter.textContent = "";
      return;
    }
    const head = { run: "正在生成", done: "生成完成", stop: "已停止", fail: "生成失败" }[meterMode] || "正在生成";
    const totalText = shownTotal > 0 ? String(shownTotal) : "…";
    meter.textContent = head + " " + shownDone + "/" + totalText + " " + elapsed + "秒";
  }

  function startClock() {
    elapsed = 0;
    if (clock) clearInterval(clock);
    clock = setInterval(() => {
      elapsed += 1;
      paintMeter();
    }, 1000);
    paintMeter();
  }

  function stopClock() {
    if (clock) clearInterval(clock);
    clock = null;
  }

  function clipAt(index) {
    const n = index + 1;
    return (state.clips || []).find((item) => Number(item.index) === n) || null;
  }

  function trackCount() {
    const maxClip = (state.clips || []).reduce((acc, item) => Math.max(acc, Number(item.index) || 0), 0);
    return Math.max((state.segments || []).length, maxClip);
  }

  function clipWidth(seg) {
    const frames = Number(seg?.frames) || 124;
    return Math.max(48, Math.round(frames / 2));
  }

  function selectClip(index) {
    state.selected = index;
    saveState(node, state);
    renderTracks();
    renderDetail();
  }

  function closePreview() {
    node._lazyH3PreviewUrl = "";
    node._lazyH3PreviewIndex = -1;
    const overlay = node._lazyH3Preview;
    if (!overlay) return;
    try {
      const media = overlay.querySelector("video");
      if (media) {
        media.pause();
        media.removeAttribute("src");
        media.load?.();
      }
    } catch (_) {}
    overlay.remove();
    node._lazyH3Preview = null;
  }

  function openPreview(url, index) {
    closePreview();
    if (!url) return;
    const overlay = document.createElement("div");
    Object.assign(overlay.style, {
      position: "fixed",
      inset: "0",
      background: "rgba(0,0,0,0.72)",
      zIndex: "100003",
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      padding: "24px",
    });
    const media = document.createElement("video");
    media.src = url;
    media.controls = true;
    media.autoplay = true;
    media.style.cssText = "max-width:90vw;max-height:90vh;background:#111;";
    media.addEventListener("click", (e) => e.stopPropagation());
    overlay.appendChild(media);
    overlay.addEventListener("click", () => closePreview());
    document.body.appendChild(overlay);
    node._lazyH3Preview = overlay;
    node._lazyH3PreviewUrl = url;
    node._lazyH3PreviewIndex = index;
  }

  function makeCell(index, width, on, height, onClick) {
    const cell = document.createElement("button");
    cell.type = "button";
    cell.title = "分段。";
    cell.style.cssText = [
      "flex:none",
      "width:" + width + "px",
      "height:" + height + "px",
      "padding:0",
      "margin:0",
      "border:1px solid " + (on ? "#6fd" : "#456"),
      "background:" + (on ? "#1a4a44" : "#163330"),
      "color:#eee",
      "cursor:pointer",
      "position:relative",
      "overflow:hidden",
    ].join(";");
    cell.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (onClick) onClick();
      else selectClip(index);
    });
    return cell;
  }

  function renderNames() {
    const found = collectPromptNames(state.segments);
    const parts = [
      "人物：" + (found.people.join(" ") || ""),
      "场景：" + (found.scenes.join(" ") || ""),
    ];
    if (found.props.length) parts.push("道具：" + found.props.join(" "));
    nameBar.textContent = parts.join("  ");
  }

  function renderTracks() {
    renderNames();
    promptRow.replaceChildren();
    videoRow.replaceChildren();
    folderLabel.textContent = state.folder || "";
    const count = trackCount();
    if (count && state.selected >= count) state.selected = count - 1;
    if (!count) {
      const empty = document.createElement("div");
      empty.textContent = "暂无分段";
      empty.style.cssText = "color:#888;padding:6px;";
      promptRow.appendChild(empty);
      syncPromptBar();
      return;
    }
    for (let i = 0; i < count; i++) {
      const seg = state.segments[i];
      const width = clipWidth(seg);
      const on = i === state.selected;
      const promptCell = makeCell(i, width, on, 32);
      promptCell.textContent = String(i + 1);
      promptRow.appendChild(promptCell);

      const clip = clipAt(i);
      const url = clipUrl(clip);
      const videoCell = makeCell(i, width, on, 54, () => {
        selectClip(i);
        const latest = clipUrl(clipAt(i));
        if (latest) openPreview(latest, i);
      });
      if (url) {
        const video = document.createElement("video");
        video.src = url;
        video.muted = true;
        video.preload = "metadata";
        video.draggable = false;
        video.dataset.clip = String(i);
        video.dataset.src = url;
        video.style.cssText = "width:100%;height:100%;object-fit:cover;pointer-events:none;";
        videoCell.appendChild(video);
        const num = document.createElement("div");
        num.textContent = String(i + 1);
        num.style.cssText = "position:absolute;left:4px;top:2px;font-size:11px;text-shadow:0 0 3px #000;";
        videoCell.appendChild(num);
      } else {
        videoCell.textContent = String(i + 1);
        videoCell.style.color = "#678";
      }
      videoRow.appendChild(videoCell);
    }
    syncPromptBar();
  }

  function renderDetail() {
    review.replaceChildren();
    const index = state.selected;
    const seg = state.segments[index];
    if (!seg) return;
    const box = document.createElement("div");
    const bad = Array.isArray(seg.issues) && seg.issues.length;
    box.style.cssText = "border:1px solid " + (bad ? "#e55" : "#345") + ";padding:6px;display:flex;flex-direction:column;gap:4px;background:" + (bad ? "#3a1515" : "transparent") + ";";

    const head = document.createElement("div");
    head.textContent = (index + 1) + "  建议 " + fmtSec(seg.seconds) + " 秒 → 主轨 " + fmtSec(seg.track_seconds) + " 秒（" + (seg.frames || 0) + " 帧）";
    head.title = "建议时长。";
    box.appendChild(head);

    const secRow = document.createElement("label");
    secRow.style.cssText = "display:flex;align-items:center;gap:6px;";
    const secLab = document.createElement("span");
    secLab.textContent = "秒数";
    secLab.title = "秒数。";
    const sec = document.createElement("input");
    sec.type = "number";
    sec.min = "0.2";
    sec.max = String(capSeconds());
    sec.step = "0.1";
    sec.value = seg.seconds === "" || seg.seconds == null ? "" : String(seg.seconds);
    sec.title = "秒数。";
    sec.style.cssText = "width:80px;background:#111;color:#ddd;border:1px solid #345;";
    sec.addEventListener("input", () => {
      seg.seconds = sec.value;
      saveState(node, state);
    });
    sec.addEventListener("change", () => refreshOne(index));
    secRow.appendChild(secLab);
    secRow.appendChild(sec);
    box.appendChild(secRow);

    const en = makeArea(seg.prompt || "", "英文提示词。", 5);
    en.addEventListener("input", () => {
      seg.prompt = en.value;
      saveState(node, state);
    });
    en.addEventListener("blur", () => refreshOne(index));
    const zh = makeArea(seg.zh || "", "中文对照。", 3);
    zh.addEventListener("input", () => {
      seg.zh = zh.value;
      saveState(node, state);
    });
    zh.addEventListener("blur", () => refreshOne(index));
    box.appendChild(makeGrip(en, 64, () => boxH.en, (h) => setBoxH("en", 64, en, h)));
    box.appendChild(makeGrip(zh, 48, () => boxH.zh, (h) => setBoxH("zh", 48, zh, h)));

    if (seg.next) {
      const next = document.createElement("div");
      next.textContent = "下一段：" + seg.next;
      next.title = "下一段。";
      box.appendChild(next);
    }
    if (bad) {
      const err = document.createElement("div");
      err.style.color = "#f66";
      err.textContent = seg.issues.join("、");
      box.appendChild(err);
    }
    review.appendChild(box);
  }

  function syncFromWidgets() {
    const picked = fieldValue(node, "模型");
    if ([...modelSelect.options].some((opt) => opt.value === picked)) modelSelect.value = picked;
    paintMode();
    keyInput.value = fieldValue(node, "密钥");
    paintProvider();
    apiModelInput.value = fieldValue(node, "接口模型");
    paintApi();
    paintCap();
    const next = loadState(node);
    state.segments = next.segments;
    state.folder = next.folder;
    state.selected = next.selected;
    state.clips = next.clips;
    state.raw = next.raw || "";
    outBox.value = state.raw;
    renderTracks();
    renderDetail();
  }

  async function refreshOne(index) {
    try {
      const data = await postJson("/lazy/h3_prompt/check", {
        segments: state.segments,
        "身份图名": fieldValue(node, "身份图名"),
        "场景图名": fieldValue(node, "场景图名"),
        "局部图名": fieldValue(node, "局部图名"),
        "最长段": capSeconds(),
        fps: directorFps(node),
      });
      state.segments = data.segments || [];
      state.selected = index;
      saveState(node, state);
      renderTracks();
      renderDetail();
    } catch (err) {
      status.style.color = "#f88";
      status.textContent = brief(err.message || err);
    }
  }

  async function loadClips(folder) {
    const name = String(folder || "").trim();
    if (!name) {
      state.clips = [];
      return;
    }
    const data = await fetchJson("/lazy/h3_prompt/clips?folder=" + encodeURIComponent(name));
    state.folder = data.folder || name;
    state.clips = data.clips || [];
  }

  function liveFolder() {
    const seq = nearestNode(node, "LazyH3SequentialGenerate");
    const fromSeq = String(widget(seq, "保存名称")?.value || "").trim();
    return fromSeq || String(state.folder || fieldValue(node, "文件夹") || "").trim();
  }

  function refreshThumbs() {
    videoRow.querySelectorAll("video").forEach((video) => {
      const index = Number(video.dataset.clip);
      const url = clipUrl(clipAt(index));
      if (!url || url === video.dataset.src) return;
      if (video.error || video.readyState < 1) {
        video.dataset.src = url;
        video.src = url;
      }
    });
  }

  function syncOpenPreview() {
    const index = node._lazyH3PreviewIndex;
    if (index == null || index < 0 || !node._lazyH3Preview) return;
    const url = clipUrl(clipAt(index));
    if (!url) {
      closePreview();
      return;
    }
    if (url === node._lazyH3PreviewUrl) return;
    const media = node._lazyH3Preview.querySelector("video");
    if (media && !media.error) return;
    openPreview(url, index);
  }

  let watchBusy = false;
  async function watchClips() {
    if (watchBusy) return;
    const folder = liveFolder();
    if (!folder) return;
    watchBusy = true;
    try {
      const before = clipSign(state.clips);
      const oldFolder = state.folder;
      await loadClips(folder);
      if (clipSign(state.clips) !== before || state.folder !== oldFolder) {
        saveState(node, state);
        renderTracks();
      } else {
        refreshThumbs();
      }
      syncOpenPreview();
    } catch (_) {
    } finally {
      watchBusy = false;
    }
  }

  function startWatch() {
    if (node._lazyH3ClipTimer) return;
    node._lazyH3ClipTimer = setInterval(watchClips, 1000);
    watchClips();
  }

  function stopWatch() {
    if (node._lazyH3ClipTimer) {
      clearInterval(node._lazyH3ClipTimer);
      node._lazyH3ClipTimer = null;
    }
  }

  async function syncFolder() {
    try {
      const seq = nearestNode(node, "LazyH3SequentialGenerate");
      let folder = String(widget(seq, "保存名称")?.value || "").trim();
      if (!folder) folder = String(state.folder || fieldValue(node, "文件夹") || "").trim();
      if (!folder) throw new Error("找不到逐段生成");
      await loadClips(folder);
      saveState(node, state);
      renderTracks();
      renderDetail();
      status.style.color = "#8d8";
      status.textContent = "已同步 " + (state.clips.length || 0) + " 段视频";
    } catch (err) {
      status.style.color = "#f88";
      status.textContent = brief(err.message || err);
    }
  }

  function clearPrompts() {
    state.segments = [];
    state.selected = 0;
    saveState(node, state);
    renderTracks();
    renderDetail();
    status.style.color = "#8d8";
    status.textContent = "已清除提示词";
  }

  async function clearVideos() {
    const folder = String(state.folder || fieldValue(node, "文件夹") || "").trim();
    if (!folder) {
      status.style.color = "#f88";
      status.textContent = "先同步文件夹";
      return;
    }
    try {
      const data = await postJson("/lazy/h3_prompt/clear_videos", { folder: folder });
      state.folder = data.folder || folder;
      state.clips = data.clips || [];
      saveState(node, state);
      renderTracks();
      renderDetail();
      status.style.color = "#8d8";
      status.textContent = "已清除视频 " + (data.removed || 0);
    } catch (err) {
      status.style.color = "#f88";
      status.textContent = brief(err.message || err);
    }
  }

  async function stopGenerate() {
    runToken += 1;
    stopClock();
    meterMode = "stop";
    paintMeter();
    state.busy = false;
    genBtn.disabled = false;
    status.style.color = "#f88";
    status.textContent = "";
    try {
      await postJson("/lazy/h3_prompt/stop", {});
    } catch (err) {
      status.textContent = brief(err.message || err);
    }
  }

  async function generate() {
    if (state.busy) return;
    const storyText = fieldValue(node, "故事文本").trim();
    if (!storyText) {
      status.style.color = "#f88";
      status.textContent = "先写故事文本";
      return;
    }
    const my = ++runToken;
    state.busy = true;
    genBtn.disabled = true;
    shownDone = 0;
    shownTotal = 0;
    meterMode = "run";
    startClock();
    status.style.color = "#bbb";
    status.textContent = "";
    try {
      await loadModels();
      if (my !== runToken) return;
      const model = (modelSelect.value || fieldValue(node, "模型")).trim();
      const mode = modeSelect.value === "叙事" ? "叙事" : "快节奏";
      setField(node, "模型", model);
      setField(node, "模式", mode);
      setField(node, "密钥", keyInput.value);
      setField(node, "接口", apiSelect.value);
      setField(node, "接口模型", apiModelInput.value);
      if (!model || model === "无") throw new Error("先选择模型");
      if (model === "API") {
        if (!keyInput.value.trim()) throw new Error("先填写密钥");
        if (!apiSelect.value.trim()) throw new Error("先填写接口");
        if (!apiModelInput.value.trim()) throw new Error("先填写接口模型");
      }
      const generated = await postJson("/lazy/h3_prompt/generate", {
        "故事文本": fieldValue(node, "故事文本"),
        "身份图名": fieldValue(node, "身份图名"),
        "场景图名": fieldValue(node, "场景图名"),
        "局部图名": fieldValue(node, "局部图名"),
        "模型": model,
        "模式": mode,
        "密钥": keyInput.value,
        "接口": apiSelect.value,
        "接口模型": apiModelInput.value,
        "最长段": capSeconds(),
      });
      if (my !== runToken) {
        try { await postJson("/lazy/h3_prompt/stop", {}); } catch (_) {}
        return;
      }
      let packed = null;
      const immediate = String(generated.text || "").trim();
      if (immediate) packed = { text: immediate, warn: "" };
      else {
        packed = await waitGenerate(generated.job, (data) => {
          if (my !== runToken) return;
          const done = Number(data.done);
          const total = Number(data.total);
          if (Number.isFinite(done) && done >= 0) shownDone = done;
          if (Number.isFinite(total) && total > 0) shownTotal = total;
          paintMeter();
        }, () => my === runToken);
      }
      const text = packed.text;
      if (my !== runToken) return;
      outBox.value = text;
      state.raw = text;
      saveState(node, state);
      const checked = await postJson("/lazy/h3_prompt/check", {
        raw: text,
        "身份图名": fieldValue(node, "身份图名"),
        "场景图名": fieldValue(node, "场景图名"),
        "局部图名": fieldValue(node, "局部图名"),
        "最长段": capSeconds(),
        fps: directorFps(node),
      });
      if (my !== runToken) return;
      state.segments = checked.segments || [];
      state.selected = 0;
      if (state.folder) {
        try {
          await loadClips(state.folder);
        } catch (_) {}
      }
      saveState(node, state);
      renderTracks();
      renderDetail();
      const total = state.segments.length;
      shownDone = total;
      shownTotal = total;
      stopClock();
      meterMode = "done";
      paintMeter();
      const bad = state.segments.filter((seg) => seg.issues?.length).length;
      const note = String(packed.warn || "").trim();
      const parts = [];
      if (bad) parts.push("有段需要看");
      if (note) parts.push(note);
      status.style.color = parts.length ? "#f88" : "#8d8";
      status.textContent = parts.join(" ");
    } catch (err) {
      if (my !== runToken) return;
      const msg = brief(err.message || err);
      stopClock();
      if (msg === "已停止") {
        meterMode = "stop";
        paintMeter();
        status.textContent = "";
        return;
      }
      meterMode = "fail";
      paintMeter();
      status.style.color = "#f88";
      status.textContent = msg;
    } finally {
      if (my !== runToken) return;
      state.busy = false;
      genBtn.disabled = false;
    }
  }


  function syncDirectorDurationAndSegments(editor, items, fps) {
    if (!editor?.timeline) return 0;
    const f = Number(fps) > 0 ? Number(fps) : 24;
    const textSegs = (editor.timeline.segments || [])
      .filter((seg) => seg && seg.type === "text")
      .sort((a, b) => (a.start || 0) - (b.start || 0));
    const frames = textSegs.reduce((acc, seg) => acc + Math.max(0, Math.round(Number(seg.length) || 0)), 0);
    const start = editor.getStartFrames?.() || 0;
    const end = start + frames;
    if (editor.durationFramesWidget) editor.durationFramesWidget.value = Math.max(1, frames);
    if (editor.durationSecondsWidget) editor.durationSecondsWidget.value = Math.round((frames / f) * 1000) / 1000;
    if (editor.endFramesWidget) editor.endFramesWidget.value = end;
    if (editor.endSecondsWidget) editor.endSecondsWidget.value = Math.round((end / f) * 1000) / 1000;
    if (editor.segmentLengthsWidget) {
      const lens = textSegs.map((seg) => Math.max(0, Math.round(Number(seg.length) || 0)));
      editor.segmentLengthsWidget.value = lens.join(",");
    }
    editor.growTimelineIfNeeded?.(frames);
    return frames;
  }

  async function fill(mode = "overwrite") {
    const editor = findDirector(node)?._timelineEditor;
    if (!editor?.timeline) {
      status.style.color = "#f88";
      status.textContent = "找不到导演台";
      return;
    }
    try {
      const checked = await postJson("/lazy/h3_prompt/check", {
        segments: state.segments,
        "身份图名": fieldValue(node, "身份图名"),
        "场景图名": fieldValue(node, "场景图名"),
        "局部图名": fieldValue(node, "局部图名"),
        "最长段": capSeconds(),
        fps: editor.getFrameRate?.() || directorFps(node),
      });
      state.segments = checked.segments || state.segments;
      saveState(node, state);
      renderTracks();
      renderDetail();
    } catch (_) {}
    const rawItems = (state.segments || [])
      .filter((seg) => String(seg?.prompt || "").trim())
      .map((seg, idx) => ({
        idx: idx + 1,
        seconds: seg.seconds,
        prompt: seg.prompt || "",
        frames: seg.frames || 0,
        track_seconds: seg.track_seconds,
        slot: Number(seg?.slot) || 0,
        issues: Array.isArray(seg?.issues) ? seg.issues : [],
      }));
    const items = rawItems.map(({ idx, issues, ...rest }) => rest);
    if (!items.length) {
      status.style.color = "#f88";
      status.textContent = "没有可填的提示词";
      return;
    }
    try {
      // 定点填入：任一段带【第N段】标记时，更新对应格子的词和时长；其他格、衔接档一律不动。
      const marked = rawItems.filter((it) => it.slot > 0);
      if (mode === "modify" && !marked.length) {
        status.style.color = "#f88";
        status.textContent = "格式不对：生成内容里没有【第N段】标记，已拦截";
        return;
      }
      if (mode === "modify" && marked.length) {
        const unmarked = rawItems.filter((it) => it.slot <= 0);
        if (unmarked.length) {
          status.style.color = "#f88";
          status.textContent = "格式不对：存在未带【第N段】标记的内容（第 " + unmarked.map((u) => u.idx).join("、") + " 块），已拦截";
          return;
        }
        const seenSlots = new Set();
        const dupSlots = [];
        for (const it of marked) {
          if (seenSlots.has(it.slot)) dupSlots.push(it.slot);
          seenSlots.add(it.slot);
        }
        if (dupSlots.length) {
          status.style.color = "#f88";
          status.textContent = "格式不对：存在重复的【第" + [...new Set(dupSlots)].join("、") + "段】标记，已拦截";
          return;
        }
        const badItems = marked.filter((it) => it.issues.length > 0);
        if (badItems.length) {
          status.style.color = "#f88";
          status.textContent = "格式校验未通过，已拦截：" + badItems.map((it) => "第" + it.slot + "段（" + it.issues.join("、") + "）").join("；");
          return;
        }
        const fps = editor.getFrameRate?.() || directorFps(node);
        const textSegs = (editor.timeline.segments || [])
          .map((seg, idx) => ({ seg, idx }))
          .filter((o) => o.seg && o.seg.type === "text")
          .sort((a, b) => (a.seg.start || 0) - (b.seg.start || 0));
        const ordered = [...marked].sort((a, b) => a.slot - b.slot);
        const existingCount = textSegs.length;
        let simCount = existingCount;
        for (const it of ordered) {
          if (it.slot > simCount + 1) {
            status.style.color = "#f88";
            status.textContent = "格式不对：不能跳段新增（当前共 " + existingCount + " 段，缺少第 " + (simCount + 1) + " 段却写了第 " + it.slot + " 段），已拦截";
            return;
          }
          if (it.slot === simCount + 1) simCount++;
        }
        let cursorEnd = textSegs.reduce(
          (acc, o) => Math.max(acc, (Number(o.seg.start) || 0) + (Number(o.seg.length) || 0)),
          0
        );
        let done = 0;
        let added = 0;
        for (const it of ordered) {
          const f = Math.max(0, Math.round(Number(it.frames) || 0));
          const defLen = f > 0 ? f : Math.max(24, Math.round((Number(it.seconds) || 5.17) * (fps || 24)));
          if (it.slot <= existingCount) {
            const cell = textSegs[it.slot - 1];
            cell.seg.prompt = it.prompt; // 换词
            if (f > 0) cell.seg.length = f; // 同时写入该段时长；start/衔接档不动
            done++;
            continue;
          }
          while (textSegs.length < it.slot) {
            const isTarget = textSegs.length + 1 === it.slot;
            const segLen = isTarget ? defLen : Math.max(24, Math.round(5.17 * (fps || 24)));
            const newSeg = {
              id: Date.now().toString() + Math.random().toString(36).slice(2, 7),
              start: cursorEnd,
              length: segLen,
              prompt: isTarget ? it.prompt : "",
              type: "text",
              transitionToNext: "cut",
              h3Join: "cut",
            };
            cursorEnd += segLen;
            if (!Array.isArray(editor.timeline.segments)) editor.timeline.segments = [];
            editor.timeline.segments.push(newSeg);
            textSegs.push({ seg: newSeg, idx: editor.timeline.segments.length - 1 });
            if (isTarget) added++;
          }
        }
        if (done || added) {
          syncDirectorDurationAndSegments(editor, items, fps); // 总时长/结束帧/段帧数跟着重算
          editor.updateUIFromSelection?.();
          editor.commitChanges?.();
          editor.render?.();
          app.graph?.setDirtyCanvas?.(true, true);
        }
        const parts = [];
        if (done) parts.push("定点修改 " + done + " 段");
        if (added) parts.push("自动新增 " + added + " 段");
        status.style.color = "#8d8";
        status.textContent = (parts.length ? parts.join("，") : "无变更") + "（含时长）";
        return;
      }
      const planned = await postJson("/lazy/h3_prompt/layout", {
        existing: (editor.timeline.segments || []).map((seg) => ({
          type: seg?.type || "",
          start: seg?.start || 0,
          length: seg?.length || 0,
        })),
        items,
        fps: editor.getFrameRate?.() || 24,
      });
      const kept = (editor.timeline.segments || []).filter((seg) => seg && seg.type !== "text"); // 覆盖模式：清掉全部旧text段
      const made = (planned.segments || []).map((item) => ({
        id: Date.now().toString() + Math.random().toString(36).slice(2, 7),
        start: item.start,
        length: item.length,
        prompt: item.prompt,
        type: "text",
        transitionToNext: "cut",
        h3Join: "cut",
      }));
      editor.timeline.segments = kept.concat(made).sort((a, b) => (a.start || 0) - (b.start || 0));
      const mediaEnd = kept.reduce((acc, seg) => Math.max(acc, (Number(seg.start) || 0) + (Number(seg.length) || 0)), 0);
      const end = Math.max(Number(planned.total_frames) || 0, mediaEnd);
      const fps = editor.getFrameRate?.() || 24;
      syncDirectorDurationAndSegments(editor, items, fps);
      if (made[0]) {
        editor.selectionType = "image";
        editor.selectedIndex = editor.timeline.segments.findIndex((seg) => seg.id === made[0].id);
        editor.selectedSegmentIds = [made[0].id];
      }
      editor.updateUIFromSelection?.();
      editor.commitChanges?.();
      editor.render?.();
      app.graph?.setDirtyCanvas?.(true, true);
      status.style.color = "#8d8";
      status.textContent = "已覆盖填入 " + made.length + " 段";
    } catch (err) {
      status.style.color = "#f88";
      status.textContent = brief(err.message || err);
    }
  }

  genBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    generate();
  });
  overwriteBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    fill("overwrite");
  });
  modifyBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    fill("modify");
  });
  syncBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    syncFolder();
  });
  clearPromptBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    clearPrompts();
  });
  clearVideoBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    clearVideos();
  });
  stopBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    stopGenerate();
  });

  root.appendChild(storyWrap);
  root.appendChild(status);
  root.appendChild(trackHead);
  root.appendChild(trackBox);
  root.appendChild(review);
  const actionRow = document.createElement("div");
  actionRow.style.cssText = "display:flex;gap:6px;width:100%;";
  actionRow.appendChild(overwriteBtn);
  actionRow.appendChild(modifyBtn);
  root.appendChild(actionRow);

  dom = node.addDOMWidget("lazy_h3_prompt_ui", "div", root, { serialize: false });
  bindDomWidgetWidthToNode(dom, node);
  dom.serialize = false;
  if (!dom.options) dom.options = {};
  dom.options.serialize = false;
  refreshDomSize();
  renderTracks();
  renderDetail();
  startWatch();
  if ((state.segments || []).some((seg) => seg?.issues?.length)) {
    refreshOne(state.selected || 0);
  }
  node._lazyH3PromptSync = syncFromWidgets;
  const onRemoved = node.onRemoved;
  node.onRemoved = function () {
    stopWatch();
    closePreview();
    try { promptSizeWatch.disconnect(); } catch (_) {}
    return onRemoved?.apply(this, arguments);
  };

  api.addEventListener("executed", (ev) => {
    const detail = ev?.detail || {};
    if (String(detail.node) !== String(node.id)) return;
    const text = pullText({ x: detail.output || {} });
    if (!text || text.length < 2) return;
    outBox.value = text;
    state.raw = text;
    saveState(node, state);
    postJson("/lazy/h3_prompt/check", {
      raw: text,
      "身份图名": fieldValue(node, "身份图名"),
      "场景图名": fieldValue(node, "场景图名"),
      "局部图名": fieldValue(node, "局部图名"),
      "最长段": capSeconds(),
      fps: directorFps(node),
    }).then((data) => {
      state.segments = data.segments || [];
      saveState(node, state);
      renderTracks();
      renderDetail();
    }).catch(() => {});
  });
}

app.registerExtension({
  name: "Lazy.H3.Prompt",
  async setup() {
    if (app._lazyH3PromptQueuePatched) return;
    app._lazyH3PromptQueuePatched = true;
    const orig = app.graphToPrompt?.bind(app);
    if (!orig) return;
    app.graphToPrompt = async function () {
      const packed = await orig.apply(this, arguments);
      const output = packed?.output;
      if (output && typeof output === "object") {
        Object.keys(output).forEach((id) => {
          if (output[id]?.class_type === NODE_NAME) delete output[id];
        });
      }
      return packed;
    };
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;
    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const ret = onCreated?.apply(this, arguments);
      try {
        this.color = "#008181";
        this.bgcolor = "#1c3330";
        mount(this);
      } catch (err) {
        console.warn("[LazyH3] 提示词面板:", err);
      }
      return ret;
    };
    const onConfigured = nodeType.prototype.onConfigure;
    const origConfigure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (info) {
      try { fixApiWidgetShift(info); scrubRunFlag(info); } catch (_) {}
      return origConfigure ? origConfigure.apply(this, arguments) : undefined;
    };
    nodeType.prototype.onConfigure = function (info) {
      const ret = onConfigured?.apply(this, arguments);
      try {
        mount(this);
        scrubRunWidget(this);
        this._lazyH3PromptSync?.();
      } catch (err) {
        console.warn("[LazyH3] 提示词恢复:", err);
      }
      return ret;
    };
  },
  nodeCreated(node) {
    if (node.comfyClass === NODE_NAME || node.type === NODE_NAME) {
      node.color = "#008181";
      node.bgcolor = "#1c3330";
    }
  },
});
