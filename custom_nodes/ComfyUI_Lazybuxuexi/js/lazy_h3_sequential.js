/**
 * Lazy H3 逐段生成
 * 1) 加速开关：只改推荐默认（步数/调度偏移），不锁死；音频偏移不自动改
 * 2) 旧工作流控件错位时，按名称校验并回正脏值
 * 3) 界面分成公用 / 分镜 / 多参三组可折叠（仅视觉分组；不改 INPUT_TYPES 顺序，
 *    序列化时仍按原控件顺序写 widgets_values）
 */
import { app } from "../../scripts/app.js";
import { markWorkflowChanged } from "./widget_visibility_state.js";

function findW(node, names) {
  const list = Array.isArray(names) ? names : [names];
  return node.widgets?.find((w) => list.includes(w.name));
}

function setWidget(node, names, value) {
  const w = findW(node, names);
  if (!w) return false;
  // COMBO：非法值不写
  if (Array.isArray(w.options?.values) && w.options.values.length) {
    if (!w.options.values.includes(value) && value !== w.value) {
      // 允许 number/string 宽松匹配
      const ok = w.options.values.some((x) => String(x) === String(value));
      if (!ok) return false;
    }
  }
  const old = w.value;
  w.value = value;
  try {
    if (typeof w.callback === "function") w.callback(value);
  } catch (_) {}
  try {
    node.onWidgetChanged?.(w.name, value, old, w);
  } catch (_) {}
  node.setDirtyCanvas?.(true, true);
  return true;
}

function fixAccelLora(node, loraNames, strengthNames) {
  const loraW = findW(node, loraNames);
  if (loraW != null) {
    const lv = String(loraW.value ?? "");
    if (lv && lv !== "none" && !Number.isNaN(Number(lv)) && String(Number(lv)) === lv) {
      setWidget(node, loraNames, "none");
    }
  }
  const stW = findW(node, strengthNames);
  if (stW != null) {
    const st = Number(stW.value);
    if (Number.isNaN(st) || Math.abs(st) > 99) {
      setWidget(node, strengthNames, 0.75);
    }
  }
}

/** 旧图没有多参这组时，先照分镜抄一份，避免参考生突然换成默认采样。 */
function copyFlSampleToRefIfLegacy(node, info) {
  const values = info && info.widgets_values;
  if (!Array.isArray(values) || !node.widgets) return;
  // 用 INPUT_TYPES 序号判断，不受视觉重排或折叠标题影响
  const refStart = SERIALIZE_ORDER.indexOf("多参采样器");
  if (refStart >= 0 && values.length > refStart) return;
  const pairs = [
    [["采样器", "sampler_name"], ["多参采样器", "ref_sampler"]],
    [["调度器", "scheduler"], ["多参调度器", "ref_scheduler"]],
    [["加速模式", "accel_mode", "use_accel"], ["多参加速", "ref_accel"]],
    [["加速LoRA", "accel_lora"], ["多参加速LoRA", "ref_accel_lora"]],
    [["加速LoRA强度", "accel_lora_strength"], ["多参加速强度", "ref_accel_lora_strength"]],
    [["步数", "steps"], ["多参步数", "ref_steps"]],
  ];
  for (const [srcNames, dstNames] of pairs) {
    const src = findW(node, srcNames);
    if (!src || !findW(node, dstNames)) continue;
    setWidget(node, dstNames, src.value);
  }
}

/** 纠正旧图错位导致的脏默认 */
function sanitizeH3SequentialWidgets(node) {
  const accel = !!findW(node, ["加速模式", "accel_mode"])?.value;

  // 参考图精度：只能是 max/match
  const refW = findW(node, ["参考图精度", "ref_image_size"]);
  if (refW) {
    const v = String(refW.value ?? "");
    if (v !== "max" && v !== "match") {
      setWidget(node, ["参考图精度", "ref_image_size"], "max");
    }
  }

  // 视频偏移
  const sv = findW(node, ["视频偏移", "shift_video"]);
  if (sv != null && (Number(sv.value) < 0.5 || Number.isNaN(Number(sv.value)))) {
    setWidget(node, ["视频偏移", "shift_video"], 12);
  }

  // 音频偏移：脏值回标准默认，不跟加速开关联动
  const sa = findW(node, ["音频偏移", "shift_audio"]);
  if (sa != null && (Number(sa.value) < 0.5 || Number.isNaN(Number(sa.value)))) {
    setWidget(node, ["音频偏移", "shift_audio"], 3);
  }

  // 加速 LoRA：不能是纯数字（错位成偏移）。分镜、多参各查一次。
  fixAccelLora(node, ["加速LoRA", "accel_lora"], ["加速LoRA强度", "accel_lora_strength"]);
  fixAccelLora(node, ["多参加速LoRA", "ref_accel_lora"], ["多参加速强度", "ref_accel_lora_strength"]);

  // 调度偏移：加速建议开
  if (accel) {
    const sh = findW(node, ["启用调度偏移", "apply_sigma_shift"]);
    if (sh && !sh.value) setWidget(node, ["启用调度偏移", "apply_sigma_shift"], true);
  }

  // 续接长度：仅允许 5/22/39/56（INT，兼容旧 COMBO 字符串）
  const mcLen = findW(node, ["续接长度", "context_length", "motion_context_length"]);
  if (mcLen) {
    const allowed = [22, 5, 39, 56];
    let n = Number(mcLen.value);
    if (Number.isNaN(n)) n = 22;
    if (!allowed.includes(n)) {
      n = allowed.reduce((best, x) => (Math.abs(x - n) < Math.abs(best - n) ? x : best), 22);
      setWidget(node, ["续接长度", "context_length", "motion_context_length"], n);
    } else if (mcLen.value !== n) {
      setWidget(node, ["续接长度", "context_length", "motion_context_length"], n);
    }
  }
}

function applyAccelDefaults(node, on) {
  setWidget(node, ["步数", "steps"], on ? 8 : 20);
  setWidget(node, ["视频偏移", "shift_video"], 12);
  if (on) setWidget(node, ["启用调度偏移", "apply_sigma_shift"], true);
}

/** 多参加速只改「多参步数」推荐值，绝不改共用的「步数」。不锁死。 */
function applyRefAccelDefaults(node, on) {
  setWidget(node, ["多参步数", "ref_steps"], on ? 8 : 20);
}

/** 旧图没有「多参步数」时，先抄「步数」，与后端缺省回退一致。 */
function copyStepsToRefIfLegacy(node, info) {
  const values = info && info.widgets_values;
  if (!Array.isArray(values) || !node.widgets) return;
  const dst = findW(node, ["多参步数", "ref_steps"]);
  if (!dst) return;
  const origIndex = SERIALIZE_ORDER.indexOf("多参步数");
  if (origIndex >= 0 && origIndex < values.length) return;
  const src = findW(node, ["步数", "steps"]);
  if (src != null) setWidget(node, ["多参步数", "ref_steps"], src.value);
}

/** INPUT_TYPES 控件顺序（序列化必须保持这个顺序，避免旧工作流错位） */
const SERIALIZE_ORDER = [
  "种子",
  "步数",
  "采样器",
  "调度器",
  "CFG",
  "每段递增种子",
  "前裁帧",
  "尾裁帧",
  "运动续接",
  "续接长度",
  "自动保存",
  "保存名称",
  "启用调度偏移",
  "视频偏移",
  "音频偏移",
  "参考图精度",
  "加速模式",
  "加速LoRA",
  "加速LoRA强度",
  "触发词",
  "多参采样器",
  "多参调度器",
  "多参加速",
  "多参加速LoRA",
  "多参加速强度",
  "多参步数",
];

const FOLD_PROP = "lazyH3SeqFold";
const HEADER_PREFIX = "_lazy_fold_";
const HEADER_TYPE = "lazy_fold_header";

const FOLD_GROUPS = [
  {
    id: "公用",
    widgets: [
      "种子",
      "每段递增种子",
      "前裁帧",
      "尾裁帧",
      "运动续接",
      "续接长度",
      "自动保存",
      "保存名称",
      "启用调度偏移",
      "视频偏移",
      "音频偏移",
      "参考图精度",
      "触发词",
    ],
  },
  {
    id: "分镜",
    widgets: ["步数", "采样器", "调度器", "CFG", "加速模式", "加速LoRA", "加速LoRA强度"],
  },
  {
    id: "多参",
    widgets: ["多参采样器", "多参调度器", "多参加速", "多参加速LoRA", "多参加速强度", "多参步数"],
  },
];

function headerName(groupId) {
  return HEADER_PREFIX + groupId;
}

function isFoldHeader(w) {
  return !!(w && (w.type === HEADER_TYPE || String(w.name || "").startsWith(HEADER_PREFIX)));
}

function defaultFoldState() {
  return { 公用: true, 分镜: true, 多参: true };
}

/** true = 展开。缺省全部展开，不把默认值写进旧图 properties。 */
function getFoldState(node) {
  const raw = node?.properties?.[FOLD_PROP];
  const out = defaultFoldState();
  if (!raw || typeof raw !== "object") return out;
  for (const id of Object.keys(out)) {
    if (raw[id] === false) out[id] = false;
  }
  return out;
}

function setFoldState(node, next) {
  node.properties = node.properties || {};
  node.properties[FOLD_PROP] = {
    公用: next.公用 !== false,
    分镜: next.分镜 !== false,
    多参: next.多参 !== false,
  };
}

function isConvertedWidget(w) {
  const typ = String(w?.type || "");
  return typ === "converted-widget" || typ.startsWith("converted-widget:");
}

/** ComfyUI 已经藏起来的控件（转换/连接等），展开时不能强行显示。 */
function isComfyManagedHidden(w) {
  if (!w || w._lazySeqFolded) return false;
  if (isConvertedWidget(w)) return true;
  const typ = String(w.type || "").toLowerCase();
  if (typ.includes("hidden") || typ.startsWith("tschide")) return true;
  if (w.hidden === true) return true;
  if (w.options?.hidden === true) return true;
  return false;
}

function hideWidgetEl(w) {
  if (!w) return;
  try {
    if (w.element) {
      w.element.style.display = "none";
      w.element.hidden = true;
      w.element.style.height = "0";
      w.element.style.overflow = "hidden";
      w.element.style.margin = "0";
      w.element.style.padding = "0";
    }
  } catch (_) {}
  try {
    if (w.options?.element) w.options.element.style.display = "none";
  } catch (_) {}
}

function showWidgetEl(w) {
  if (!w) return;
  try {
    if (w.element) {
      w.element.style.display = "";
      w.element.hidden = false;
      w.element.style.height = "";
      w.element.style.overflow = "";
      w.element.style.margin = "";
      w.element.style.padding = "";
    }
  } catch (_) {}
  try {
    if (w.options?.element) w.options.element.style.display = "";
  } catch (_) {}
}

/** 与 wan_sequencer / lazy_h3_lora_stack 一致的显隐，并打上本节点折叠标记。 */
function toggleFoldWidget(widget, visible) {
  if (!widget) return;
  if (visible) {
    if (isConvertedWidget(widget)) {
      delete widget._lazySeqFolded;
      return;
    }
    if (!widget._lazySeqFolded && !isComfyManagedHidden(widget) && widget.type !== "hidden") {
      return;
    }
    if (widget.origType !== undefined) {
      widget.type = widget.origType;
      widget.computeSize = widget.origComputeSize;
      delete widget.origType;
      delete widget.origComputeSize;
    }
    try {
      widget.hidden = false;
    } catch (_) {}
    if (widget.options && widget.options.hidden === true && widget._lazySeqFolded) {
      try {
        widget.options.hidden = false;
      } catch (_) {}
    }
    showWidgetEl(widget);
    delete widget._lazySeqFolded;
  } else {
    if (isComfyManagedHidden(widget)) return;
    widget._lazySeqFolded = true;
    if (widget.type !== "hidden") {
      widget.origType = widget.type;
      widget.origComputeSize = widget.computeSize;
      widget.type = "hidden";
      widget.computeSize = () => [0, -4];
    }
    try {
      widget.hidden = true;
    } catch (_) {}
    hideWidgetEl(widget);
  }
}

function refreshNodeSize(node, forceShrink) {
  if (!node || typeof node.computeSize !== "function") return;
  try {
    const sz = node.computeSize();
    if (!Array.isArray(sz) || sz.length < 2) return;
    const width = node.size?.[0] || sz[0];
    const needH = sz[1];
    const curH = node.size?.[1];
    if (forceShrink || curH == null || needH > curH) {
      node.setSize([width, needH]);
    }
  } catch (_) {}
  try {
    node.setDirtyCanvas?.(true, true);
  } catch (_) {}
}

function applyVisualOrder(node) {
  if (!node?.widgets?.length) return;
  const byName = new Map();
  for (const w of node.widgets) {
    if (w?.name && !byName.has(w.name)) byName.set(w.name, w);
  }
  const used = new Set();
  const out = [];
  for (const group of FOLD_GROUPS) {
    const header = byName.get(headerName(group.id));
    if (header) {
      out.push(header);
      used.add(header.name);
    }
    for (const name of group.widgets) {
      const w = byName.get(name);
      if (!w) continue;
      out.push(w);
      used.add(name);
    }
  }
  for (const w of node.widgets) {
    if (!w || used.has(w.name)) continue;
    out.push(w);
    used.add(w.name);
  }
  node.widgets = out;
}

function applyFold(node, { resize } = {}) {
  if (!node?.widgets) return;
  const state = getFoldState(node);
  for (const group of FOLD_GROUPS) {
    const expanded = state[group.id] !== false;
    for (const name of group.widgets) {
      const w = node.widgets.find((x) => x && x.name === name);
      if (!w) continue;
      toggleFoldWidget(w, expanded);
    }
  }
  const anyCollapsed = Object.values(state).some((v) => v === false);
  refreshNodeSize(node, resize === true || anyCollapsed);
}

function rewriteSerializedWidgetValues(node, data) {
  if (!data || !node?.widgets) return;
  const skip = (w) => !w || w.serialize === false || isFoldHeader(w);
  const byName = new Map();
  for (const w of node.widgets) {
    if (skip(w)) continue;
    if (!byName.has(w.name)) byName.set(w.name, w);
  }
  const values = [];
  const seen = new Set();
  for (const name of SERIALIZE_ORDER) {
    const w = byName.get(name);
    if (!w) continue;
    values.push(w.value);
    seen.add(name);
  }
  for (const w of node.widgets) {
    if (skip(w) || seen.has(w.name)) continue;
    values.push(w.value);
    seen.add(w.name);
  }
  data.widgets_values = values;
}

function toggleGroup(node, groupId) {
  const state = getFoldState(node);
  state[groupId] = state[groupId] === false;
  setFoldState(node, state);
  applyFold(node, { resize: true });
  try {
    markWorkflowChanged(app, node);
  } catch (_) {}
}

function makeHeaderWidget(groupId) {
  const name = headerName(groupId);
  return {
    name,
    type: HEADER_TYPE,
    value: groupId,
    label: "",
    serialize: false,
    options: { serialize: false },
    _groupId: groupId,
    draw(ctx, node, width, y, height) {
      const expanded = getFoldState(node)[groupId] !== false;
      const arrow = expanded ? "▼" : "▶";
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.12)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(8, y + 1);
      ctx.lineTo(Math.max(8, width - 8), y + 1);
      ctx.stroke();
      ctx.fillStyle = "rgba(230,230,230,0.92)";
      const lg = globalThis.LiteGraph;
      const size = lg?.NODE_SUBTEXT_SIZE || 12;
      const font = lg?.NODE_FONT || "Arial";
      ctx.font = `bold ${size}px ${font}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(`${arrow}  ${groupId}`, 14, y + height * 0.55);
      ctx.restore();
    },
    computeSize(width) {
      return [width || 200, 22];
    },
    mouse(event, _pos, node) {
      const typ = event?.type || "";
      if (typ === "pointerdown" || typ === "mousedown") {
        toggleGroup(node, groupId);
        return true;
      }
      return false;
    },
    onPointerDown(_pointer, node) {
      toggleGroup(node, groupId);
      return true;
    },
  };
}

function ensureFoldHeaders(node) {
  if (!node.widgets) node.widgets = [];
  if (typeof node.addCustomWidget !== "function") return;
  for (const group of FOLD_GROUPS) {
    const name = headerName(group.id);
    if (node.widgets.some((w) => w && w.name === name)) continue;
    const w = node.addCustomWidget(makeHeaderWidget(group.id));
    if (w) {
      w.serialize = false;
      w.options = w.options || {};
      w.options.serialize = false;
      w.type = HEADER_TYPE;
    }
  }
}

function installFoldLayout(node) {
  ensureFoldHeaders(node);
  applyVisualOrder(node);
  applyFold(node);
}

app.registerExtension({
  name: "Lazy.H3.Sequential.AccelDefaults",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "LazyH3SequentialGenerate") return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
      try {
        const accelW = findW(this, ["加速模式", "accel_mode", "use_accel"]);
        if (accelW) {
          const prev = accelW.callback;
          accelW.callback = (v) => {
            if (prev) prev.call(this, v);
            applyAccelDefaults(this, !!v);
          };
        }
        const refAccelW = findW(this, ["多参加速", "ref_accel"]);
        if (refAccelW) {
          const prevRef = refAccelW.callback;
          refAccelW.callback = (v) => {
            if (prevRef) prevRef.call(this, v);
            applyRefAccelDefaults(this, !!v);
          };
        }
        // 先把分组标题追加在末尾，等 configure 按原顺序写入 widgets_values 后再重排。
        ensureFoldHeaders(this);
        requestAnimationFrame(() => {
          try {
            sanitizeH3SequentialWidgets(this);
          } catch (e) {
            console.warn("[LazyH3] sanitize widgets:", e);
          }
          try {
            if (!this._lazySeqDidConfigure) installFoldLayout(this);
          } catch (e) {
            console.warn("[LazyH3] fold layout:", e);
          }
        });
      } catch (e) {
        console.warn("[LazyH3] accel defaults hook:", e);
      }
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
      this._lazySeqDidConfigure = true;
      // 先追加标题（不影响已按原顺序写入的值），等纠错过后再视觉重排。
      try {
        ensureFoldHeaders(this);
      } catch (e) {
        console.warn("[LazyH3] fold headers:", e);
      }
      requestAnimationFrame(() => {
        try {
          copyFlSampleToRefIfLegacy(this, info);
          copyStepsToRefIfLegacy(this, info);
          sanitizeH3SequentialWidgets(this);
        } catch (_) {}
        try {
          installFoldLayout(this);
        } catch (e) {
          console.warn("[LazyH3] fold layout:", e);
        }
      });
      return r;
    };

    const onSerialize = nodeType.prototype.onSerialize;
    nodeType.prototype.onSerialize = function (data) {
      const r = onSerialize ? onSerialize.apply(this, arguments) : undefined;
      try {
        rewriteSerializedWidgetValues(this, data);
      } catch (e) {
        console.warn("[LazyH3] serialize widget order:", e);
      }
      return r;
    };
  },
});
