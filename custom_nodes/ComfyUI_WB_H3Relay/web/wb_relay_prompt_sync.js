import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const STAGE_TYPES = [
    "H3RelayChain",
    "H3RelayCopyBridge",
    "H3RelayLatentSave",
    "H3RelayLatentLoad",
    "H3RelayAudioSeam",
    "WBH3CutGate",
];

const DEST_STORE_KEY = "wb.h3relay.concat_dest";

function widgetByName(node, name) {
    return (node?.widgets || []).find((w) => w && w.name === name);
}

function directorSegmentList(dir) {
    const w = widgetByName(dir, "timeline_data");
    if (!w || w.value == null || w.value === "") return [];
    let td = w.value;
    if (typeof td === "string") {
        try { td = JSON.parse(td); } catch { return []; }
    }
    if (!td || typeof td !== "object") return [];
    const mode = td.workspace_mode || widgetByName(dir, "workspace_mode")?.value;
    let segs = null;
    if (mode && td.h3Tracks && td.h3Tracks[mode] && Array.isArray(td.h3Tracks[mode].segments)) {
        segs = td.h3Tracks[mode].segments;
    } else if (Array.isArray(td.segments)) {
        segs = td.segments;
    }
    return Array.isArray(segs) ? segs : [];
}

function setWidget(node, name, value) {
    const w = widgetByName(node, name);
    if (!w) return false;
    if (w.value === value) return false;
    w.value = value;
    if (typeof w.callback === "function") {
        try { w.callback(value); } catch (e) { /* ignore */ }
    }
    node.setDirtyCanvas?.(true, true);
    return true;
}

function originNode(graph, nodes, node, inputName) {
    const inp = (node.inputs || []).find((i) => i.name === inputName);
    const linkId = inp?.link;
    if (linkId == null) return null;
    const link = graph.getLink?.(linkId) ?? graph.links?.get?.(linkId) ?? graph.links?.[linkId];
    const st = link?._state ?? link;
    const originId = st?.originNodeId ?? st?.origin_node_id ?? link?.origin_id ?? link?.originId;
    return graph.getNodeById?.(originId) || nodes.find((n) => String(n.id) === String(originId)) || null;
}

function rootGraph() {
    // 装箱后用户可能正打开子图，app.graph 不是根图。官方连跑读的是根上的
    // Chain / Copy Bridge；glue 若只扫 app.graph，段号同步和过期清零都会漏掉。
    return app.rootGraph || app.graph;
}

function graphNodes() {
    const graph = rootGraph();
    return graph?._nodes || graph?.nodes || [];
}

function stageOf(node) {
    const w = widgetByName(node, "stage_index");
    if (!w) return 0;
    const n = Math.round(Number(w.value));
    return Number.isFinite(n) && n > 0 ? n : 0;
}

function isChainBusy(ch) {
    const st = String(widgetByName(ch, "status")?.value || "");
    return /连跑中|已排队|采样中|queued|chaining|running/i.test(st);
}

// Reset / 手动把段号改回 0 之后，禁止用「第一幕已经跑完」再把段号抬回去。
// 只有用户在复位之后又成功跑完一段，才允许再次抬到下一段入口。
let stageHold = false;
let applyingStage = false;
let queueAfterHold = false;

function pinStageHold() {
    stageHold = true;
    queueAfterHold = false;
}

function showToast(summary, detail, severity) {
    const msg = String(detail || summary || "");
    try {
        const toast = app.extensionManager?.toast;
        if (toast && typeof toast.add === "function") {
            toast.add({
                severity: severity || "info",
                summary: String(summary || ""),
                detail: msg,
                life: 8000,
            });
            return true;
        }
        if (typeof app?.ui?.dialog?.show === "function") {
            app.ui.dialog.show(`${summary}\n${detail || ""}`.trim());
            return true;
        }
    } catch (e) { /* fall through */ }
    console.info("[WB.H3Relay]", summary, msg);
    return false;
}

function writeSegFramesStage(nodes, stage) {
    // #4000「当前段号」接到 WBH3SegFrames；官方 Chain 没有 stage_index 输出口，
    // 所以画布段号变化时把同一值写到这个格子。≥0 时节点优先用它，报告解析只作兜底。
    const v = Math.max(0, Math.round(Number(stage) || 0));
    let changed = false;
    for (const n of (nodes || graphNodes())) {
        const w = widgetByName(n, "当前段号");
        if (!w) continue;
        const cur = Math.round(Number(w.value));
        if (Number.isFinite(cur) && cur === v) continue;
        if (!setWidget(n, "当前段号", v)) w.value = v;
        changed = true;
    }
    return changed;
}

function applyStageToAll(nodes, stage) {
    const v = Math.max(0, Math.round(Number(stage) || 0));
    const prev = applyingStage;
    applyingStage = true;
    let changed = false;
    try {
        const list = nodes || graphNodes();
        const ch = list.find((x) => x && x.type === "H3RelayChain");
        const rid = ch ? String(widgetByName(ch, "run_id")?.value || "").trim() : "";
        for (const n of list.filter((x) => STAGE_TYPES.includes(x.type))) {
            const w = widgetByName(n, "stage_index");
            if (w) {
                const cur = Math.round(Number(w.value));
                if (!Number.isFinite(cur) || cur !== v) {
                    if (!setWidget(n, "stage_index", v)) w.value = v;
                    changed = true;
                }
            }
            if (rid && n.type === "WBH3CutGate") {
                const wr = widgetByName(n, "run_id");
                if (wr && String(wr.value || "").trim() !== rid) {
                    if (!setWidget(n, "run_id", rid)) wr.value = rid;
                    changed = true;
                }
            }
        }
        if (writeSegFramesStage(list, v)) changed = true;
        if (changed) rootGraph()?.change?.();
    } finally {
        applyingStage = prev;
    }
    return changed;
}

function markResetStatus(nodes, text) {
    for (const ch of (nodes || graphNodes()).filter((n) => n.type === "H3RelayChain")) {
        setWidget(ch, "status", text);
    }
}

function forceStageZero(nodes) {
    pinStageHold();
    return applyStageToAll(nodes, 0);
}

function userResetStages() {
    forceStageZero();
    markResetStatus(graphNodes(), "已复位：从第 1 段开始。再运行会重跑第一幕。");
    showToast("已复位", "段号已回到第 1 段。再点运行会重跑第一幕。第一幕已落盘的文件还在。", "info");
}

function hookStageWidgets() {
    for (const n of graphNodes().filter((x) => STAGE_TYPES.includes(x.type))) {
        const w = widgetByName(n, "stage_index");
        if (!w || w.__wbStageHooked) continue;
        const orig = typeof w.callback === "function" ? w.callback : null;
        w.callback = function (value, ...rest) {
            const ret = orig ? orig.apply(this, [value, ...rest]) : undefined;
            if (applyingStage) return ret;
            const v = Math.max(0, Math.round(Number(value) || 0));
            pinStageHold();
            applyStageToAll(graphNodes(), v);
            if (v === 0) {
                markResetStatus(graphNodes(), "已复位：从第 1 段开始。再运行会重跑第一幕。");
                showToast("段号已回到第 1 段", "已同步到连跑、拷贝桥、落盘和音频缝。再点运行会重跑第一幕。要续第二幕请先写好词，再把段号设到 1 或直接 连跑 / 续跑。", "info");
            } else {
                showToast(`段号已设为第 ${v + 1} 段`, "已同步到连跑、拷贝桥、落盘和音频缝。", "info");
            }
            return ret;
        };
        w.__wbStageHooked = true;
    }
}

function filledPromptState() {
    const directors = graphNodes().filter((n) => n.type === "LazyH3Director");
    const segs = directors[0] ? directorSegmentList(directors[0]) : [];
    const blocks = splitPromptBlocks(directorPromptText(segs));
    return { segs, blocks, text: blocks.join("\n---\n"), count: blocks.length };
}

function clearStaleChainStatus(nodes) {
    const toastRe = /目标已经跑过|连跑没有排队|画布段号已在第/;
    for (const ch of (nodes || graphNodes()).filter((n) => n.type === "H3RelayChain")) {
        const st = widgetByName(ch, "status");
        if (st && toastRe.test(String(st.value || ""))) {
            setWidget(ch, "status", "已就绪：段号已对齐，可重新连跑。");
        }
    }
}

// 官方 splitPromptBlocks：按单独一行的 --- 分块，并丢掉空块。
function splitPromptBlocks(text) {
    if (typeof text !== "string" || !text.trim()) return [];
    const sep = /^\s*-{3,}\s*$/;
    const blocks = [];
    let cur = [];
    for (const line of text.split(/\r?\n/)) {
        if (sep.test(line)) {
            blocks.push(cur.join("\n"));
            cur = [];
        } else {
            cur.push(line);
        }
    }
    blocks.push(cur.join("\n"));
    return blocks.map((b) => b.trim()).filter((b) => b.length > 0);
}

function directorPromptText(segs) {
    return segs.map((s) => String((s && s.prompt) || "").trim()).join("\n---\n");
}

function filledPromptCount(segs) {
    return splitPromptBlocks(directorPromptText(segs)).length;
}

function setStageAtLeast(nodes, stage) {
    if (stageHold) return false;
    const v = Math.max(0, Math.round(Number(stage) || 0));
    const prev = applyingStage;
    applyingStage = true;
    let changed = false;
    try {
        const stageNodes = (nodes || graphNodes()).filter((n) => STAGE_TYPES.includes(n.type));
        for (const n of stageNodes) {
            if (stageOf(n) >= v) continue;
            if (!setWidget(n, "stage_index", v)) {
                const w = widgetByName(n, "stage_index");
                if (w) w.value = v;
            }
            changed = true;
        }
        if (writeSegFramesStage(nodes, v)) changed = true;
        if (changed) rootGraph()?.change?.();
    } finally {
        applyingStage = prev;
    }
    return changed;
}

function resetStaleStages(_nodes, _segCount) {
    // 断点续幕：第一幕跑完后段号要停在第 2 段入口，不能因为后面的分镜还没写词、
    // 或导演台段数后来变多，就自动归 0。只有用户点 Reset 才清零。
    return false;
}

/** 点「⏩ 连跑」时不再自动归 0。已经跑完的段靠段号接着往下，不要从头再来。 */
function prepareLianpao(_ch) {
    return;
}

/** ▶ Run / 连跑因后段没词停住之后：把段号推到「下一段入口」，方便补词后续跑。连跑进行中不动。 */
function armBreakpointContinue(nodes) {
    if (stageHold) return;
    nodes = nodes || graphNodes();
    const chains = nodes.filter((n) => n.type === "H3RelayChain");
    if (!chains.length || chains.some(isChainBusy)) return;
    const directors = nodes.filter((n) => n.type === "LazyH3Director");
    const segs = directors[0] ? directorSegmentList(directors[0]) : [];
    for (const ch of chains) {
        const st = String(widgetByName(ch, "status")?.value || "");
        const keep = st.match(/段号保持\s*(\d+)/);
        if (keep) {
            const done = parseInt(keep[1], 10);
            if (Number.isFinite(done) && done >= 0) {
                if (setStageAtLeast(nodes, done + 1)) {
                    setWidget(ch, "status", `已落盘：下一段是第 ${done + 2} 段，补词后可 连跑 / ▶ Run / 续跑（不必 Reset）。`);
                }
            }
            continue;
        }
        if (/这一段跑完了（▶|✔/.test(st) || /单段模式/.test(st)) {
            const cur = stageOf(ch);
            if (setStageAtLeast(nodes, cur + 1)) {
                setWidget(ch, "status", `已落盘：下一段是第 ${cur + 2} 段，补词后可 连跑 / ▶ Run / 续跑（不必 Reset）。`);
            }
        }
    }
}

function hookChainButtons() {
    for (const ch of graphNodes().filter((n) => n.type === "H3RelayChain")) {
        for (const w of ch.widgets || []) {
            const name = String(w.name || w.label || w.value || "");
            const isLian = /⏩|连跑/.test(name) && !/续跑/.test(name);
            const isReset = /↺|Reset|归 0|归0/.test(name);
            if (!isLian && !isReset) continue;
            if (typeof w.callback !== "function" || w.callback.__wbHooked) continue;
            const orig = w.callback;
            if (isLian) {
                w.callback = function (...args) {
                    try { prepareLianpao(ch); } catch (e) {
                        console.warn("[WB.H3Relay] 连跑前对齐段号失败：", e);
                    }
                    return orig.apply(this, args);
                };
            } else {
                w.callback = function (...args) {
                    const ret = orig.apply(this, args);
                    try {
                        // 官方 Reset 依赖 findPair；装箱或分组变化时可能提前 return。
                        // 这里强制写 0、钉住段号，并给出可见提示，避免被后续同步抬回去。
                        userResetStages();
                    } catch (e) {
                        console.warn("[WB.H3Relay] Reset 强制归 0 失败：", e);
                    }
                    return ret;
                };
            }
            w.callback.__wbHooked = true;
        }
    }
}

function clampNegativeStageIndex(nodes) {
    // 官方 stage_index 的合法范围是 ≥0（第 1 段=0）。-1 只属于
    // Copy Bridge 的 外观参考段号 / 声音参考段号（表示「关」）。
    // 若 段号 被写成 -1，连跑/续跑会乱，这里只夹 stage_index，不动那两个参考档。
    let changed = false;
    for (const n of (nodes || graphNodes()).filter((x) => STAGE_TYPES.includes(x.type))) {
        const w = widgetByName(n, "stage_index");
        if (!w) continue;
        const cur = Number(w.value);
        if (!Number.isFinite(cur) || cur >= 0) continue;
        if (!setWidget(n, "stage_index", 0)) w.value = 0;
        changed = true;
    }
    if (changed) rootGraph()?.change?.();
    return changed;
}

function syncAll() {
    const graph = rootGraph();
    if (!graph) return;
    const nodes = graphNodes();
    try { clampNegativeStageIndex(nodes); } catch (e) { /* ignore */ }
    try {
        const chains = nodes.filter((n) => n.type === "H3RelayChain");
        const stageSrc = chains[0] || nodes.find((n) => STAGE_TYPES.includes(n.type));
        if (stageSrc) writeSegFramesStage(nodes, stageOf(stageSrc));
    } catch (e) { /* ignore */ }
    const directors = nodes.filter((n) => n.type === "LazyH3Director");
    const bridges = nodes.filter((n) => n.type === "WBH3RelayBridge");
    const chains = nodes.filter((n) => n.type === "H3RelayChain");

    for (const br of bridges) {
        let dir = originNode(graph, nodes, br, "分镜数据") || directors[0];
        if (!dir) continue;
        const segs = directorSegmentList(dir);
        const text = segs.map((s) => String((s && s.prompt) || "").trim()).join("\n---\n");
        setWidget(br, "prompt", text);

        const linkedChains = chains.filter((ch) => {
            const srcSeg = originNode(graph, nodes, ch, "segments");
            const srcPrompt = originNode(graph, nodes, ch, "prompts");
            return srcSeg === br || srcPrompt === br;
        });
        const targets = linkedChains.length ? linkedChains : chains;
        if (segs.length > 0) {
            const filled = filledPromptCount(segs);
            for (const ch of targets) {
                // 只按已写词的块数设 segments，与官方 splitPromptBlocks 一致。
                // 若把空的后段也算进去，连跑会因「词不够」直接拒跑，用户只能 ▶ Run 第一幕，
                // 段号停在 0，补第二幕词后再连跑就会重跑第一幕、接不上已落盘的尾帧。
                if (filled > 0) setWidget(ch, "segments", filled);
                setWidget(ch, "prompts", text);
                ensureDestWidget(ch);
                rememberConcatDest(widgetByName(ch, "wb_concat_dir")?.value);
                rememberConcatDest(widgetByName(ch, "concat_result")?.value);
            }
            const busy = targets.some(isChainBusy);
            if (!busy) {
                resetStaleStages(nodes, segs.length);
                // 段号抬升只在一段真正跑完之后做，不在 800ms 同步里做。
                // 否则 Reset / 手动改回 0 会被「第一幕已跑完」立刻抬回 1，看起来像没反应。
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 段视频文件名：去掉前缀末尾斜杠，并按段号分开写。
//
// ComfyUI folder_paths.get_save_image_path 用 os.path.basename(filename_prefix)
// 去扫已有文件的序号。前缀若是「片段/合并工作流/」（末尾带 / 或 \），basename 是空串，
// 序号过滤永远对不上，counter 一直是 1 ⇒ 第二段把 合并工作流_00001_.mp4 覆盖掉。
// 只在提交的 prompt 里改前缀，不改画布上用户写好的格子，避免路径「跳回去」。
// ---------------------------------------------------------------------------
function stripTrailingSlashes(s) {
    return String(s ?? "").replace(/[/\\]+$/, "");
}

function stageTag(stage) {
    const n = Math.round(Number(stage));
    const idx = Number.isFinite(n) && n >= 0 ? n : 0;
    return "段" + String(idx + 1).padStart(2, "0");
}

function uniqueSavePrefix(base, stage) {
    let b = stripTrailingSlashes(base);
    if (!b) b = "video/ComfyUI";
    b = b.replace(/[/\\]段\d{2}$/, "");
    return `${b}/${stageTag(stage)}`;
}

function asNodeMap(obj) {
    if (!obj || typeof obj !== "object") return null;
    if (obj.output && typeof obj.output === "object") return obj.output;
    if (obj.prompt && typeof obj.prompt === "object" && !obj.class_type) return obj.prompt;
    const vals = Object.values(obj);
    if (vals.some((v) => v && typeof v === "object" && v.class_type)) return obj;
    return null;
}

function readStageFromNodes(nodeMap) {
    if (!nodeMap) return 0;
    for (const typ of ["H3RelayChain", "H3RelayCopyBridge", "H3RelayLatentSave", "H3RelayLatentLoad"]) {
        for (const node of Object.values(nodeMap)) {
            if (!node || node.class_type !== typ) continue;
            const v = node.inputs?.stage_index;
            const n = Math.round(Number(v));
            if (Number.isFinite(n) && n >= 0) return n;
        }
    }
    return 0;
}

function patchSaveVideoPrefixes(nodeMap) {
    if (!nodeMap) return;
    const stage = readStageFromNodes(nodeMap);
    for (const node of Object.values(nodeMap)) {
        if (!node || node.class_type !== "SaveVideo") continue;
        if (!node.inputs || typeof node.inputs !== "object") continue;
        if (node.inputs.filename_prefix == null) continue;
        node.inputs.filename_prefix = uniqueSavePrefix(node.inputs.filename_prefix, stage);
    }
}

function patchChainPromptInputs(nodeMap, text, filled) {
    if (!nodeMap) return;
    for (const node of Object.values(nodeMap)) {
        if (!node || node.class_type !== "H3RelayChain") continue;
        if (!node.inputs || typeof node.inputs !== "object") continue;
        // Chain.segments / prompts 在图上接到了桥的「段数 / 分段词」。
        // 桥的段数按导演台分镜槽计数（空槽也算），官方 pick_prompt_block 会丢掉空块。
        // 提交时改成字面量，避免 segments=2 但只有 1 块词、第 2 段直接炸。
        if (filled > 0) node.inputs.segments = filled;
        if (text) node.inputs.prompts = text;
    }
}

function readSubmittedStage(args) {
    let stage = 0;
    for (const n of graphNodes().filter((x) => STAGE_TYPES.includes(x.type))) {
        stage = Math.max(stage, stageOf(n));
    }
    for (const arg of args || []) {
        const nodeMap = asNodeMap(arg);
        if (!nodeMap) continue;
        for (const node of Object.values(nodeMap)) {
            if (!node || !STAGE_TYPES.includes(node.class_type)) continue;
            const raw = node.inputs?.stage_index;
            if (raw == null || Array.isArray(raw)) continue;
            const n = Math.round(Number(raw));
            if (Number.isFinite(n) && n > stage) stage = n;
        }
    }
    return stage;
}

function patchCutGateStage(nodeMap, stage) {
    // 硬切门需要当前段号：段续时原样转给桥，段切时门自己把桥段号打成 0。
    if (!nodeMap) return;
    const v = Math.max(0, Math.round(Number(stage) || 0));
    for (const node of Object.values(nodeMap)) {
        if (!node || node.class_type !== "WBH3CutGate" || !node.inputs) continue;
        node.inputs.stage_index = v;
    }
}

function patchSegFramesStage(nodeMap, stage) {
    // WBH3SegFrames 用「当前段号」而不是 stage_index。官方 setStageAll 只改
    // 带 stage_index 的节点，连跑第 2 段起提交的 widget 会停在 0。
    // ≥0 时节点优先用显式段号、不再解析连跑报告，于是每段都按第 1 段拷贝 0 帧、硬切。
    // 提交时把当前段号改成和 Chain 同一段，并回写画布，避免和报告兜底打架。
    if (!nodeMap) return;
    const v = Math.max(0, Math.round(Number(stage) || 0));
    for (const node of Object.values(nodeMap)) {
        if (!node || node.class_type !== "WBH3SegFrames" || !node.inputs) continue;
        // 已接线就不要改成字面量，避免打断连跑报告之类的输入。
        if (Array.isArray(node.inputs["当前段号"])) continue;
        node.inputs["当前段号"] = v;
    }
}

function guardChainPrompt(args) {
    const filled = filledPromptState();
    const stage = readSubmittedStage(args);
    for (const arg of args) {
        const map = asNodeMap(arg);
        if (!map) continue;
        patchChainPromptInputs(map, filled.text, filled.count);
        patchSaveVideoPrefixes(map);
        patchCutGateStage(map, stage);
        patchSegFramesStage(map, stage);
    }
    try { writeSegFramesStage(graphNodes(), stage); } catch (e) { /* ignore */ }
    if (filled.count > 0 && stage >= filled.count) {
        const msg = `第 ${stage + 1} 段还没有提示词（当前只有 ${filled.count} 块）。请先填写第 ${stage + 1} 幕，再 连跑 / ▶ Run / 续跑。第一幕的结果还在，不必 Reset。`;
        markResetStatus(graphNodes(), `⚠ ${msg}`);
        showToast(`未排队：请先写第 ${stage + 1} 幕的词`, msg, "warn");
        return Promise.reject(new Error(msg));
    }
    if (stageHold) queueAfterHold = true;
    return null;
}

function wrapQueuePrompt() {
    if (!api || typeof api.queuePrompt !== "function" || api.queuePrompt.__wbPatched) return;
    const orig = api.queuePrompt.bind(api);
    const wrapped = function (...args) {
        try {
            if (isMergeGraph()) {
                for (const arg of args) patchJoinKeysInPrompt(asNodeMap(arg));
                const blocked = guardChainPrompt(args);
                if (blocked) return blocked;
            } else {
                for (const arg of args) patchSaveVideoPrefixes(asNodeMap(arg));
            }
        } catch (e) {
            console.warn("[WB.H3Relay] 排队前检查失败（已拦下，未提交）：", e);
            showToast("未排队", "提交前检查出错，已拦下以免跑错段。", "warn");
            return Promise.reject(e);
        }
        return orig(...args);
    };
    wrapped.__wbPatched = true;
    api.queuePrompt = wrapped;
}

// ---------------------------------------------------------------------------
// 成片目录：用户把路径写在「成片路径 / concat_result」里（官方标了「不用填」）。
// 官方拼接固定写到 output/<run_id>.mp4，成功后再把 concat_result 改成这个文件，
// 看起来就是「写好的路径跳回原来的位置」。这里记住用户目录，拼接成功后把成片挪过去。
// ---------------------------------------------------------------------------
function looksLikeDir(value) {
    const s = String(value ?? "").trim();
    if (!s) return false;
    if (/^失败[:：]/.test(s)) return false;
    if (/\.mp4$/i.test(s) && !/[\\/]$/.test(s)) return false;
    return /[\\/]/.test(s);
}

function normWinPath(value) {
    return stripTrailingSlashes(String(value ?? "").trim()).replace(/\//g, "\\");
}

/** 官方拼接落在 output 根目录的 demo-N.mp4，不能当成用户指定的成片目录。 */
function isComfyOutputRoot(dir) {
    const n = normWinPath(dir);
    if (!n) return false;
    return /\\output$/i.test(n);
}

function destDirOf(value) {
    const s = String(value ?? "").trim();
    if (!s) return "";
    let dir = "";
    if (looksLikeDir(s)) dir = stripTrailingSlashes(s);
    else if (/\.mp4$/i.test(s) && /[\\/]/.test(s)) {
        dir = stripTrailingSlashes(s.replace(/[^\\/]+$/, ""));
    }
    if (!dir || isComfyOutputRoot(dir)) return "";
    return dir;
}

function loadStoredDest() {
    try { return destDirOf(localStorage.getItem(DEST_STORE_KEY) || ""); } catch { return ""; }
}

function saveStoredDest(dir) {
    const d = destDirOf(dir);
    if (!d) return "";
    try { localStorage.setItem(DEST_STORE_KEY, d); } catch { /* ignore */ }
    return d;
}

function rememberConcatDest(value) {
    const d = destDirOf(value);
    if (d) saveStoredDest(d);
    return d;
}

function currentConcatDest() {
    const nodes = graphNodes();
    for (const ch of nodes.filter((n) => n.type === "H3RelayChain")) {
        ensureDestWidget(ch);
        const fromDedicated = rememberConcatDest(widgetByName(ch, "wb_concat_dir")?.value);
        if (fromDedicated) return fromDedicated;
        const fromResult = rememberConcatDest(widgetByName(ch, "concat_result")?.value);
        if (fromResult) return fromResult;
    }
    return loadStoredDest();
}

function ensureDestWidget(node) {
    if (!node || node.type !== "H3RelayChain") return null;
    let w = widgetByName(node, "wb_concat_dir");
    if (w) return w;
    const seeded = destDirOf(widgetByName(node, "concat_result")?.value) || loadStoredDest() || "";
    try {
        w = node.addWidget("text", "wb_concat_dir", seeded, (v) => {
            rememberConcatDest(v);
        });
        if (w) {
            w.label = "成片目录";
            w.serialize = true;
            if (!w.value) w.value = seeded;
        }
        node.setDirtyCanvas?.(true, true);
    } catch (e) {
        console.warn("[WB.H3Relay] 无法加上成片目录格：", e);
        return null;
    }
    return w;
}

function notifyFinalPath(path) {
    const msg = String(path || "");
    if (!msg) return;
    try {
        const toast = app.extensionManager?.toast;
        if (toast && typeof toast.add === "function") {
            toast.add({
                severity: "success",
                summary: "成片已保存到指定目录",
                detail: msg,
                life: 10000,
            });
            return;
        }
    } catch (e) { /* fall through */ }
    console.info("[WB.H3Relay] 成片已保存到", msg);
}

function applyConcatResult(path, destDir) {
    const nodes = graphNodes();
    for (const ch of nodes.filter((n) => n.type === "H3RelayChain")) {
        const dw = ensureDestWidget(ch);
        if (dw && destDir && destDirOf(dw.value) !== destDirOf(destDir)) {
            dw.value = destDir;
        }
        if (destDir) rememberConcatDest(destDir);
        setWidget(ch, "concat_result", path);
        const st = widgetByName(ch, "status");
        if (st && typeof st.value === "string" && /拼接成功/.test(st.value)) {
            setWidget(ch, "status", `✅ 拼接成功：${path}`);
        }
    }
}

async function relocateConcat(srcPath, destDir) {
    destDir = destDirOf(destDir) || currentConcatDest();
    if (!destDir || !srcPath) {
        console.warn("[WB.H3Relay] 没有可用的成片目录，成片仍留在", srcPath);
        return;
    }
    const srcNorm = normWinPath(srcPath);
    const destNorm = normWinPath(destDir);
    if (srcNorm.toLowerCase().startsWith(destNorm.toLowerCase() + "\\")) {
        applyConcatResult(srcPath, destDir);
        notifyFinalPath(srcPath);
        return;
    }
    if (typeof api?.fetchApi !== "function") return;
    try {
        const res = await api.fetchApi("/wbh3relay/relocate_concat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ src: srcPath, dest_dir: destDir }),
        });
        const data = await res.json();
        if (data && data.ok && data.out) {
            rememberConcatDest(destDir);
            applyConcatResult(data.out, destDir);
            notifyFinalPath(data.out);
            console.info("[WB.H3Relay] 成片已挪到", data.out);
        } else {
            console.warn("[WB.H3Relay] 成片未能挪到指定目录：", data);
        }
    } catch (e) {
        console.warn("[WB.H3Relay] 成片挪目录失败：", e);
    }
}

function wrapFetchApi() {
    if (!api || typeof api.fetchApi !== "function" || api.fetchApi.__wbPatched) return;
    const orig = api.fetchApi.bind(api);
    const wrapped = function (url, opts) {
        const urlText = String(url || "");
        const isConcat = urlText.includes("/h3relay/concat");
        const isClear = /\/lazy\/h3_prompt\/clear_videos/i.test(urlText);
        // 必须在官方把 concat_result 改成 output\demo-N.mp4 之前记下用户目录。
        const frozenDest = isConcat ? currentConcatDest() : "";
        // 拼成一条前先等段视频改写 history、删掉存档，避免拼到已删路径。
        const p = isConcat
            ? Promise.resolve(waitPendingTrackInstalls()).then(() => orig(url, opts))
            : orig(url, opts);
        if (isConcat) {
            Promise.resolve(p).then((res) => {
                let dataP;
                try {
                    const clone = typeof res?.clone === "function" ? res.clone() : res;
                    dataP = clone.json();
                } catch (e) {
                    console.warn("[WB.H3Relay] 读拼接结果失败：", e);
                    return null;
                }
                return dataP;
            }).then((data) => {
                if (data && data.ok && data.out) {
                    setTimeout(() => relocateConcat(data.out, frozenDest), 0);
                }
            }).catch((e) => {
                console.warn("[WB.H3Relay] 拼接后处理失败：", e);
            });
        }
        if (isClear) {
            return Promise.resolve(p).then(async (res) => {
                try {
                    if (isMergeGraph()) {
                        await api.fetchApi("/wbh3relay/clear_segment_archives", {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({}),
                        });
                    }
                } catch (e) {
                    console.warn("[WB.H3Relay] 清除旧段存档失败：", e);
                }
                return res;
            });
        }
        return p;
    };
    wrapped.__wbPatched = true;
    api.fetchApi = wrapped;
}

// ---------------------------------------------------------------------------
// 导演台视频轨：把合并工作流生成的段视频，复制成 output/片段/N.mp4
// 让 LazyH3Prompt 的「同步文件夹 / 清除视频」能直接用。
// ---------------------------------------------------------------------------
const PROMPT_TRACK_FOLDER = "片段";

const pendingTrackInstalls = [];

function trackPendingInstall(promise) {
    const p = Promise.resolve(promise).finally(() => {
        const i = pendingTrackInstalls.indexOf(p);
        if (i >= 0) pendingTrackInstalls.splice(i, 1);
    });
    pendingTrackInstalls.push(p);
    return p;
}

async function waitPendingTrackInstalls() {
    if (!pendingTrackInstalls.length) return;
    await Promise.allSettled(pendingTrackInstalls.slice());
}


function isMergeGraph(nodes) {
    nodes = nodes || graphNodes();
    return nodes.some((n) => n.type === "WBH3RelayBridge")
        && nodes.some((n) => n.type === "H3RelayChain")
        && nodes.some((n) => n.type === "LazyH3Director");
}

function setPromptTrackFolder() {
    if (!isMergeGraph()) return;
    for (const node of graphNodes().filter((n) => n.type === "LazyH3Prompt")) {
        const wFolder = widgetByName(node, "文件夹");
        if (wFolder && String(wFolder.value || "").trim() !== PROMPT_TRACK_FOLDER) {
            setWidget(node, "文件夹", PROMPT_TRACK_FOLDER);
        }
        const wData = widgetByName(node, "检查数据");
        if (!wData || wData.value == null || wData.value === "") continue;
        try {
            const raw = String(wData.value);
            const data = JSON.parse(raw);
            if (!data || typeof data !== "object" || Array.isArray(data)) continue;
            let changed = false;
            if (data.folder !== PROMPT_TRACK_FOLDER) {
                data.folder = PROMPT_TRACK_FOLDER;
                changed = true;
            }
            if (Array.isArray(data.clips)) {
                const next = data.clips.filter((c) => String((c && c.subfolder) || "") === PROMPT_TRACK_FOLDER);
                if (next.length !== data.clips.length) {
                    data.clips = next;
                    changed = true;
                }
            }
            if (changed) setWidget(node, "检查数据", JSON.stringify(data));
        } catch (e) { /* 检查数据不是 JSON 就不动 */ }
    }
}

function parseSegIndex(filename, subfolder) {
    const text = `${subfolder || ""}/${filename || ""}`;
    const m = String(text).match(/段(\d{1,3})/);
    if (!m) return 0;
    const n = parseInt(m[1], 10);
    return Number.isFinite(n) && n >= 1 ? n : 0;
}

function extractSavedVideos(output) {
    const found = [];
    const seen = new Set();
    const consider = (item) => {
        if (!item || typeof item !== "object") return;
        const filename = item.filename || item.file || item.name;
        if (!filename || !/\.(mp4|webm|mkv|mov)$/i.test(String(filename))) return;
        const rec = {
            filename: String(filename),
            subfolder: String(item.subfolder || ""),
            type: String(item.type || "output"),
        };
        const key = `${rec.subfolder}/${rec.filename}`;
        if (seen.has(key)) return;
        seen.add(key);
        found.push(rec);
    };
    const walk = (val, depth) => {
        if (depth > 4 || val == null) return;
        if (Array.isArray(val)) {
            for (const item of val) {
                consider(item);
                if (item && typeof item === "object") walk(item, depth + 1);
            }
            return;
        }
        if (typeof val === "object") {
            consider(val);
            for (const v of Object.values(val)) walk(v, depth + 1);
        }
    };
    walk(output, 0);
    return found;
}

function isMergeSegmentVideo(info) {
    const place = `${info.subfolder || ""}/${info.filename || ""}`;
    if (/[\\/]z视频[\\/]|[\\/]demo/i.test(place) && !/段\d+/.test(place)) return false;
    return /合并工作流/.test(place) || /段\d{1,3}/.test(place);
}

async function installPromptClip(info, index, promptId) {
    if (typeof api?.fetchApi !== "function") return;
    const res = await api.fetchApi("/wbh3relay/install_prompt_clip", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            filename: info.filename,
            subfolder: info.subfolder,
            type: info.type || "output",
            index,
            folder: PROMPT_TRACK_FOLDER,
            prompt_id: promptId || "",
        }),
    });
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!data || !data.ok) {
        const err = (data && data.error) || (`HTTP ${res.status}`);
        throw new Error(err);
    }
    return data;
}

function noteSuccessfulSegment(index) {
    if (index < 1) return;
    // 复位之后、新的一轮还没提交前，迟到的旧段落盘不得把段号再抬起来。
    if (stageHold && !queueAfterHold) return;
    if (graphNodes().filter((n) => n.type === "H3RelayChain").some(isChainBusy)) return;
    if (queueAfterHold) {
        stageHold = false;
        queueAfterHold = false;
    }
    // 段视频接到导演台后不再抬段号。▶ Run 要停在本段，方便改词/种子再跑同一段；
    // 下一段只由官方 ✔ Approve（先加段号再排队）或 连跑 的 chain-mode stepDone 推进。
}

function handleExecutedVideos(detail) {
    if (!isMergeGraph()) return;
    const output = detail?.output || detail;
    const promptId = detail?.prompt_id || detail?.promptId || "";
    const videos = extractSavedVideos(output);
    for (const info of videos) {
        if (!isMergeSegmentVideo(info)) continue;
        // 已经在视频轨上的 N.mp4 不必再复制。
        if (String(info.subfolder || "").replace(/\\/g, "/") === PROMPT_TRACK_FOLDER) continue;
        const index = parseSegIndex(info.filename, info.subfolder);
        if (index < 1) continue;
        trackPendingInstall(
            installPromptClip(info, index, promptId).then((data) => {
                console.info("[WB.H3Relay] 段视频已接到导演台视频轨", data && data.out, data && data.removed_src ? "（存档已删）" : "");
                if (data && data.warning) console.warn("[WB.H3Relay]", data.warning);
                try {
                    noteSuccessfulSegment(index);
                } catch (e) { /* ignore */ }
                return data;
            }).catch((e) => {
                console.warn("[WB.H3Relay] 段视频未能复制到视频轨（若刚改过 glue，请先完全退出再打开 ComfyUI）：", e);
            })
        );
    }
}

function wrapExecuted() {
    if (!api || typeof api.addEventListener !== "function" || api.__wbClipInstallPatched) return;
    api.addEventListener("executed", (ev) => {
        try {
            handleExecutedVideos(ev?.detail || ev);
        } catch (e) {
            console.warn("[WB.H3Relay] 处理已执行输出失败：", e);
        }
    });
    api.__wbClipInstallPatched = true;
}

// ---------------------------------------------------------------------------
// 衔接菜单（仅本合并工作流）：段续 / 段切 / 首帧 / 尾帧。
// 不改官方 Lazy 文件，只包一层 TimelineEditor。官方导演台图里没有
// WBH3RelayBridge，仍走原来的五项菜单。
// 段续=mc5（5 帧 latent 尾拷贝）。段切 / 首帧 / 尾帧在 Copy Bridge 上都是
// 拷贝 0 帧、走硬切门直通（官方 首帧是钉上一段尾帧作首帧图、尾帧是上一段
// 锁尾；本图参考条件节点没有独立首帧图槽，不能在不改官方包的情况下落实图钉）。
// 旧图里的 mc22 仍显示为「段续」，并在画布同步 / 提交时改写成 mc5。
// ---------------------------------------------------------------------------
const WB_JOIN_ITEMS = [
    ["mc5", "段续"],
    ["cut", "段切"],
    ["head", "首帧"],
    ["tail", "尾帧"],
];

function normalizeJoinKey(key) {
    const k = String(key == null ? "" : key).trim();
    if (k === "mc22") return "mc5";
    return k || "cut";
}

function wbJoinLabel(key) {
    const k = normalizeJoinKey(key);
    if (k === "mc5") return "段续";
    if (k === "cut") return "段切";
    if (k === "head") return "首帧";
    if (k === "tail") return "尾帧";
    return "段切";
}

function remapJoinFields(seg) {
    if (!seg || typeof seg !== "object") return false;
    let changed = false;
    if (seg.h3Join === "mc22") { seg.h3Join = "mc5"; changed = true; }
    if (seg.link === "mc22") { seg.link = "mc5"; changed = true; }
    return changed;
}

function remapJoinsInTimeline(td) {
    if (!td || typeof td !== "object") return false;
    let changed = false;
    const walk = (segs) => {
        if (!Array.isArray(segs)) return;
        for (const s of segs) {
            if (remapJoinFields(s)) changed = true;
        }
    };
    walk(td.segments);
    if (td.h3Tracks && typeof td.h3Tracks === "object") {
        for (const tr of Object.values(td.h3Tracks)) {
            if (tr && typeof tr === "object") walk(tr.segments);
        }
    }
    return changed;
}

function normalizeDirectorJoins(nodes) {
    let any = false;
    for (const dir of (nodes || graphNodes()).filter((n) => n.type === "LazyH3Director")) {
        const w = widgetByName(dir, "timeline_data");
        if (!w || w.value == null || w.value === "") continue;
        let td = w.value;
        const asString = typeof td === "string";
        if (asString) {
            try { td = JSON.parse(td); } catch (e) { continue; }
        }
        if (!remapJoinsInTimeline(td)) {
            // 时间线对象可能已在编辑器里改过，或 widget 已是 mc5
        } else if (asString) {
            setWidget(dir, "timeline_data", JSON.stringify(td));
            any = true;
        } else {
            w.value = td;
            dir.setDirtyCanvas?.(true, true);
            any = true;
        }
        const segs = dir._timelineEditor?.timeline?.segments;
        if (Array.isArray(segs)) {
            for (const s of segs) {
                if (remapJoinFields(s)) any = true;
            }
        }
    }
    return any;
}

function patchJoinKeysInPrompt(nodeMap) {
    if (!nodeMap) return;
    const joinInput = /衔接|h3Join|^link$|timeline_data|分镜数据/;
    for (const node of Object.values(nodeMap)) {
        if (!node || !node.inputs || typeof node.inputs !== "object") continue;
        for (const [name, val] of Object.entries(node.inputs)) {
            if (typeof val === "string" && joinInput.test(name) && /\bmc22\b/.test(val)) {
                if (name === "timeline_data" || name === "分镜数据") {
                    try {
                        const td = JSON.parse(val);
                        if (remapJoinsInTimeline(td)) node.inputs[name] = JSON.stringify(td);
                    } catch (e) {
                        node.inputs[name] = val.replace(/\bmc22\b/g, "mc5");
                    }
                } else {
                    node.inputs[name] = val.replace(/\bmc22\b/g, "mc5");
                }
            } else if (val && typeof val === "object" && !Array.isArray(val) && joinInput.test(name)) {
                remapJoinsInTimeline(val);
                remapJoinFields(val);
            }
        }
    }
}

function showWbJoinMenu(ed, segId, clientX, clientY) {
    if (typeof ed._closeH3JoinMenu === "function") ed._closeH3JoinMenu();
    const seg = (ed.timeline?.segments || []).find((s) => s.id === segId);
    if (!seg) return;
    const menu = document.createElement("div");
    Object.assign(menu.style, {
        position: "fixed",
        left: clientX + "px",
        top: clientY + "px",
        zIndex: "100001",
        background: "#2a2a2a",
        border: "1px solid #555",
        borderRadius: "6px",
        padding: "4px",
        display: "flex",
        flexDirection: "column",
        minWidth: "96px",
    });
    const raw = typeof ed._h3JoinOf === "function" ? ed._h3JoinOf(seg) : (seg.h3Join || "cut");
    const cur = normalizeJoinKey(raw);
    for (const [key, label] of WB_JOIN_ITEMS) {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = label;
        b.title = "段与段的衔接";
        Object.assign(b.style, {
            background: key === cur ? "#3a5a9a" : "transparent",
            color: "#eee",
            border: "none",
            textAlign: "left",
            padding: "4px 8px",
            cursor: "pointer",
            borderRadius: "4px",
            fontSize: "12px",
        });
        b.addEventListener("click", (ev) => {
            ev.stopPropagation();
            seg.h3Join = key;
            seg.transitionToNext = (key === "cut" || key === "head") ? "cut" : "flf";
            ed.commitChanges?.(true);
            ed.render?.();
            ed._closeH3JoinMenu?.();
        });
        menu.appendChild(b);
    }
    document.body.appendChild(menu);
    ed._h3JoinMenu = menu;
    const closer = (ev) => {
        if (menu.contains(ev.target)) return;
        ed._closeH3JoinMenu?.();
    };
    ed._h3JoinMenuCloser = closer;
    setTimeout(() => document.addEventListener("pointerdown", closer, true), 0);
}

function patchTimelineEditor(ed) {
    if (!ed) return;
    const proto = Object.getPrototypeOf(ed);
    if (!proto || typeof proto.showH3JoinMenu !== "function") return;
    if (proto.__wbJoinPatched) return;
    const origShow = proto.showH3JoinMenu;
    proto.showH3JoinMenu = function (segId, clientX, clientY) {
        if (this.isH3Director && isMergeGraph()) {
            return showWbJoinMenu(this, segId, clientX, clientY);
        }
        return origShow.apply(this, arguments);
    };
    const origLabel = proto._h3JoinLabel;
    proto._h3JoinLabel = function (key) {
        if (this.isH3Director && isMergeGraph()) return wbJoinLabel(key);
        return origLabel ? origLabel.call(this, key) : wbJoinLabel(key);
    };
    proto.__wbJoinPatched = true;
}

function patchDirectorJoinMenus() {
    if (!isMergeGraph()) return;
    for (const node of graphNodes().filter((n) => n.type === "LazyH3Director")) {
        patchTimelineEditor(node._timelineEditor);
    }
}

function tickWbUi() {
    try { setPromptTrackFolder(); } catch (e) { /* ignore */ }
    try { patchDirectorJoinMenus(); } catch (e) { /* ignore */ }
    try { hookChainButtons(); } catch (e) { /* ignore */ }
    try { hookStageWidgets(); } catch (e) { /* ignore */ }
    try { normalizeDirectorJoins(); } catch (e) { /* ignore */ }
}

app.registerExtension({
    name: "WB.H3Relay.PromptSync",
    async setup() {
        wrapQueuePrompt();
        wrapFetchApi();
        wrapExecuted();
        setInterval(() => {
            syncAll();
            tickWbUi();
        }, 800);
        syncAll();
        tickWbUi();
    },
    async afterConfigureGraph() {
        wrapQueuePrompt();
        wrapFetchApi();
        wrapExecuted();
        for (const ch of graphNodes().filter((n) => n.type === "H3RelayChain")) {
            ensureDestWidget(ch);
        }
        syncAll();
        tickWbUi();
        currentConcatDest();
        // 导演台 timeline_data 有时在 afterConfigureGraph 之后才灌进 widget，补几次同步。
        for (const ms of [200, 800, 2000]) {
            setTimeout(() => {
                try {
                    syncAll();
                    tickWbUi();
                } catch (e) { /* ignore */ }
            }, ms);
        }
    },
});
