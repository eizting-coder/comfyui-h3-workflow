/**
 * Lazy 动作加载：旧工作流少了两个模型控件时，按文件类型把参数放回原位。
 */
import { app } from "../../scripts/app.js";

const DTYPES = new Set(["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"]);
const ORDER = ["动作模型", "动作精度", "替换模型", "替换精度", "CLIP", "CLIP类型", "VAE", "视觉"];

function low(v) {
  return String(v ?? "").replace(/\\/g, "/").toLowerCase();
}
function isText(v) {
  const s = low(v);
  return s.includes("umt5") || s.includes("t5xxl") || s.includes("text_enc");
}
function isVision(v) {
  return low(v).includes("clip_vision");
}
function isVae(v) {
  const s = low(v);
  return s.includes("vae") && !s.includes("clip_vision");
}
function isUnet(v) {
  const s = low(v);
  if (!s || isText(s) || isVision(s) || isVae(s)) return false;
  return /\.(gguf|safetensors|sft|pt|ckpt)$/.test(s);
}
function isDtype(v) {
  return DTYPES.has(String(v ?? ""));
}
function isClipType(v) {
  const s = String(v ?? "");
  if (!s || isDtype(s)) return false;
  return !s.includes("\\") && !s.includes("/") && !s.includes(".");
}
function misplaced(v) {
  if (!isDtype(v["动作精度"]) || !isDtype(v["替换精度"])) return true;
  const repl = v["替换模型"];
  const clip = v["CLIP"];
  if (isText(repl) || isVae(repl) || isVision(repl)) return true;
  if (isVae(clip) || isVision(clip) || isUnet(clip)) return true;
  if (v["CLIP类型"] && !isClipType(v["CLIP类型"])) return true;
  return false;
}
function pick(list, hints) {
  const vals = Array.isArray(list) ? list : [];
  for (const h of hints) {
    const hl = h.toLowerCase();
    const hit = vals.find((x) => low(x).includes(hl));
    if (hit) return String(hit);
  }
  return "";
}
function resolve(list, value) {
  if (!value) return value;
  const vals = Array.isArray(list) ? list : [];
  if (!vals.length) return value;
  const exact = vals.find((x) => x === value);
  if (exact != null) return String(exact);
  const n = low(value);
  const slash = vals.find((x) => low(x) === n);
  if (slash) return String(slash);
  const base = n.split("/").pop();
  const byBase = vals.find((x) => low(x).split("/").pop() === base);
  return byBase ? String(byBase) : value;
}

export function planAlign(values, options = {}) {
  if (!values || !misplaced(values)) return null;
  const bag = ORDER.map((k) => String(values[k] ?? "")).filter(Boolean);
  const texts = bag.filter(isText);
  const visions = bag.filter(isVision);
  const vaes = bag.filter(isVae);
  const dtypes = bag.filter(isDtype);
  const unets = bag.filter(isUnet);
  const motions = unets.filter((x) => low(x).endsWith(".gguf"));
  const replaces = unets.filter((x) => !low(x).endsWith(".gguf"));
  const ctypes = bag.filter(isClipType);
  const modelOpts = options["动作模型"] || options["替换模型"] || [];
  let motion = motions[0] || pick(modelOpts, ["q4_k_s", "wan2.2-animate-14b-q4"]);
  if (!motion) motion = "Animate\\Wan2.2-Animate-14B-Q4_K_S.gguf";
  let replace = replaces.find((x) => x !== motion) || "";
  if (!replace) replace = pick(options["替换模型"] || modelOpts, ["fp8_e4m3fn_scaled_kj", "wan2_2-animate-14b_fp8"]);
  if (!replace) replace = "Animate\\Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors";
  const next = {
    动作模型: resolve(options["动作模型"], motion),
    动作精度: dtypes[0] || "default",
    替换模型: resolve(options["替换模型"], replace),
    替换精度: dtypes[1] || dtypes[0] || "default",
    CLIP: resolve(options["CLIP"], texts[0] || pick(options["CLIP"], ["umt5", "wan"])),
    CLIP类型: ctypes[0] || "wan",
    VAE: resolve(options["VAE"], vaes[0] || pick(options["VAE"], ["wan_2.1_vae", "wan"])),
    视觉: resolve(options["视觉"], visions[0] || pick(options["视觉"], ["clip_vision_h", "clip_vision"])),
  };
  return next;
}

function readValues(node) {
  const out = {};
  for (const name of ORDER) {
    const w = node.widgets?.find((x) => x && x.name === name);
    out[name] = w ? String(w.value ?? "") : "";
  }
  return out;
}
function readOptions(node) {
  const out = {};
  for (const name of ORDER) {
    const w = node.widgets?.find((x) => x && x.name === name);
    out[name] = Array.isArray(w?.options?.values) ? w.options.values.map(String) : [];
  }
  return out;
}
function setWidget(node, name, value) {
  const w = node.widgets?.find((x) => x && x.name === name);
  if (!w || value == null || value === "" || w.value === value) return;
  w.value = value;
  try {
    w.callback?.(value);
  } catch (_) {}
  if (w.value !== value) w.value = value;
}
function alignLoader(node) {
  if (!node?.widgets?.length) return;
  const next = planAlign(readValues(node), readOptions(node));
  if (!next) return;
  for (const name of ORDER) setWidget(node, name, next[name]);
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "Lazy.Animate.Loader",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "LazyAnimateLoader") return;
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
      try {
        alignLoader(this);
      } catch (e) {
        console.warn("[Lazy动作] 对齐失败", e);
      }
      return r;
    };
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
      requestAnimationFrame(() => {
        try {
          alignLoader(this);
        } catch (_) {}
      });
      return r;
    };
  },
});
