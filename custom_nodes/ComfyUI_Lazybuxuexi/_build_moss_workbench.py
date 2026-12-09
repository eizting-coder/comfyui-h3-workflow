# -*- coding: utf-8 -*-
"""生成干净的 Lazy MOSS 工作台工作流。"""
from __future__ import annotations

import json
import os
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = r"C:\Users\Administrator\AppData\Roaming\Lazy Grok Build\data\attachments\6f9d3350-8882-45aa-bedb-cdb2175827dc\1792590278117_moss sft全能工作流.json"
OUTS = [
    os.path.join(HERE, "example_workflows", "Lazy_MOSS_工作台.json"),
    r"C:\Users\Administrator\Documents\ComfyUI\user\default\workflows\Lazy_MOSS_工作台.json",
]


def w(nid):
    return ORIG[nid]["widgets_values"]


def node(i, typ, pos, size, widgets, inputs, outputs, title=None, mode=0, flags=None, color=None, bgcolor=None):
    n = {
        "id": i,
        "type": typ,
        "pos": pos,
        "size": size,
        "flags": flags or {},
        "order": i,
        "mode": mode,
        "inputs": inputs,
        "outputs": outputs,
        "properties": {"Node name for S&R": typ},
        "widgets_values": widgets,
    }
    if title:
        n["title"] = title
    if color:
        n["color"] = color
        n["bgcolor"] = bgcolor or color
    return n


def inp(name, typ, link=None, widget=None, shape=None):
    d = {"name": name, "type": typ, "link": link}
    if widget:
        d["widget"] = {"name": widget}
    if shape is not None:
        d["shape"] = shape
    return d


def out(name, typ, links=None, slot=0):
    return {"name": name, "type": typ, "links": links if links is not None else [], "slot_index": slot}


with open(SRC, "r", encoding="utf-8") as f:
    raw = json.load(f)
ORIG = {n["id"]: n for n in raw["nodes"]}

fashion = w(63)[0]
negative = w(4)[0]
system_prompt = w(55)[0]
llama_instruct = list(w(50))
llama_instruct[1] = fashion

# 1 UNET  2 CLIP  3 VAE  4 WB  5 GEN
# 6 llama loader 7 params 8 instruct 9 system 10 preview 11 purge_llm
# 12 switch
# 13 emptyimg 14 bbox 15 moss layout 16 preview layout 17 preview bbox
# 18 dit 19 svr vae 20 upscaler 21 sharpen 22 save 23 compare 24 purge_vr
# 25 note
# 26-30 templates
# 31 muter

nodes = []
links = []
lid = 1


def add_link(src, src_slot, dst, dst_slot, typ):
    global lid
    links.append([lid, src, src_slot, dst, dst_slot, typ])
    cur = lid
    lid += 1
    return cur


# —— 模型 ——
nodes.append(node(1, "UNETLoader", [40, 80], [360, 82], w(5), [
    inp("unet_name", "COMBO", widget="unet_name"),
    inp("weight_dtype", "COMBO", widget="weight_dtype"),
], [out("MODEL", "MODEL", [], 0)]))
nodes.append(node(2, "CLIPLoader", [40, 200], [360, 110], w(1), [
    inp("clip_name", "COMBO", widget="clip_name"),
    inp("type", "COMBO", widget="type"),
    inp("device", "COMBO", widget="device"),
], [out("CLIP", "CLIP", [], 0)]))
nodes.append(node(3, "VAELoader", [40, 350], [360, 60], w(2), [
    inp("vae_name", "COMBO", widget="vae_name"),
], [out("VAE", "VAE", [], 0)]))

# —— 工作台 / 生成 ——
wb_widgets = [
    fashion, negative, "工作台",
    "16:9 (Widescreen)", 2.0, 8,
    "", "22", 0.0, 0.5,
]
nodes.append(node(4, "LazyMossWorkbench", [440, 80], [420, 560], wb_widgets, [
    inp("提示词", "STRING", None),
    inp("布局提示", "STRING", None),
    inp("提示词文本", "STRING", widget="提示词文本"),
    inp("负向提示", "STRING", widget="负向提示"),
    inp("提示来源", "COMBO", widget="提示来源"),
    inp("宽高比", "COMBO", widget="宽高比"),
    inp("目标像素", "FLOAT", widget="目标像素"),
    inp("倍数", "INT", widget="倍数"),
    inp("双层", "STRING", widget="双层"),
    inp("单层", "STRING", widget="单层"),
    inp("开始百分比", "FLOAT", widget="开始百分比"),
    inp("结束百分比", "FLOAT", widget="结束百分比"),
], [
    out("MOSS包", "MOSS_PACK", [], 0),
    out("正向提示", "STRING", [], 1),
    out("宽度", "INT", [], 2),
    out("高度", "INT", [], 3),
    out("运行信息", "STRING", None, 4),
]))

gen_widgets = [
    w(23)[0], 1.0,
    666, 8, 1.0, "er_sde", "simple", 1.0,
    0.4, True, 0.01, 0.2, True, 10.0, True, 20.0,
    False,
]
nodes.append(node(5, "LazyMossGenerate", [900, 80], [360, 560], gen_widgets, [
    inp("模型", "MODEL", None),
    inp("文本编码", "CLIP", None),
    inp("VAE", "VAE", None),
    inp("MOSS包", "MOSS_PACK", None),
    inp("提示词", "STRING", None),
    inp("LoRA", "COMBO", widget="LoRA"),
    inp("LoRA强度", "FLOAT", widget="LoRA强度"),
    inp("种子", "INT", widget="种子"),
    inp("步数", "INT", widget="步数"),
    inp("CFG", "FLOAT", widget="CFG"),
    inp("采样器", "COMBO", widget="采样器"),
    inp("调度器", "COMBO", widget="调度器"),
    inp("降噪", "FLOAT", widget="降噪"),
    inp("缩放像素", "FLOAT", widget="缩放像素"),
    inp("颗粒", "BOOLEAN", widget="颗粒"),
    inp("颗粒强度", "FLOAT", widget="颗粒强度"),
    inp("饱和混合", "FLOAT", widget="饱和混合"),
    inp("抖动", "BOOLEAN", widget="抖动"),
    inp("抖动强度", "FLOAT", widget="抖动强度"),
    inp("色彩噪声", "BOOLEAN", widget="色彩噪声"),
    inp("色彩强度", "FLOAT", widget="色彩强度"),
    inp("随机种子", "BOOLEAN", widget="随机种子"),
], [
    out("图像", "IMAGE", [], 0),
    out("底图", "IMAGE", [], 1),
    out("运行信息", "STRING", None, 2),
]))

# —— 提示增强 ——
nodes.append(node(6, "llama_cpp_model_loader", [40, 720], [400, 280], w(51), [
    inp("model", "COMBO", widget="model"),
    inp("mmproj", "COMBO", widget="mmproj"),
    inp("chat_handler", "COMBO", widget="chat_handler"),
    inp("n_ctx", "INT", widget="n_ctx"),
    inp("vram_limit", "INT", widget="vram_limit"),
    inp("image_min_tokens", "INT", widget="image_min_tokens"),
    inp("image_max_tokens", "INT", widget="image_max_tokens"),
    inp("load_mtp", "BOOLEAN", widget="load_mtp"),
], [out("llama_model", "LLAMACPPMODEL", [], 0)]))

nodes.append(node(7, "llama_cpp_parameters", [40, 1040], [400, 360], w(52), [
    inp("max_tokens", "INT", widget="max_tokens"),
    inp("top_k", "INT", widget="top_k"),
    inp("top_p", "FLOAT", widget="top_p"),
    inp("min_p", "FLOAT", widget="min_p"),
    inp("typical_p", "FLOAT", widget="typical_p"),
    inp("temperature", "FLOAT", widget="temperature"),
    inp("repeat_penalty", "FLOAT", widget="repeat_penalty"),
    inp("frequency_penalty", "FLOAT", widget="frequency_penalty"),
    inp("present_penalty", "FLOAT", widget="present_penalty"),
    inp("mirostat_mode", "INT", widget="mirostat_mode"),
    inp("mirostat_eta", "FLOAT", widget="mirostat_eta"),
    inp("mirostat_tau", "FLOAT", widget="mirostat_tau"),
    inp("state_uid", "INT", widget="state_uid"),
], [out("parameters", "LLAMACPPARAMS", [], 0)]))

nodes.append(node(9, "JjkText", [460, 720], [420, 280], [system_prompt], [
    inp("text", "STRING", widget="text"),
], [out("text", "STRING", [], 0)], title="系统提示"))

nodes.append(node(8, "llama_cpp_instruct_adv", [900, 720], [400, 420], llama_instruct, [
    inp("llama_model", "LLAMACPPMODEL", None),
    inp("parameters", "LLAMACPPARAMS", None),
    inp("images", "IMAGE", None),
    inp("queue_handler", "*", None),
    inp("preset_prompt", "COMBO", widget="preset_prompt"),
    inp("custom_prompt", "STRING", None, widget="custom_prompt"),
    inp("system_prompt", "STRING", None, widget="system_prompt"),
    inp("inference_mode", "COMBO", widget="inference_mode"),
    inp("max_frames", "INT", widget="max_frames"),
    inp("max_size", "INT", widget="max_size"),
    inp("seed", "INT", widget="seed"),
    inp("force_offload", "BOOLEAN", widget="force_offload"),
    inp("save_states", "BOOLEAN", widget="save_states"),
], [
    out("output", "STRING", [], 0),
    out("output_list", "STRING", [], 1),
    out("state_uid", "INT", None, 2),
]))

nodes.append(node(10, "PreviewAny", [1340, 720], [400, 420], [], [
    inp("source", "*", None),
], [out("STRING", "STRING", [], 0)]))

nodes.append(node(11, "LayerUtility: PurgeVRAM", [1340, 1180], [270, 90], [True, True], [
    inp("anything", "*", None),
    inp("purge_cache", "BOOLEAN", widget="purge_cache"),
    inp("purge_models", "BOOLEAN", widget="purge_models"),
], [], title="图层工具：清除VRAM"))

nodes.append(node(12, "Any Switch (rgthree)", [900, 1180], [210, 110], None, [
    inp("any_01", "STRING", None),
    inp("any_02", "STRING", None),
    inp("any_03", "STRING", None),
    inp("any_04", "STRING", None),
    inp("any_05", "STRING", None),
], [out("输出", "STRING", [], 0)]))

# —— 布局框（默认旁路，与原流一致）——
nodes.append(node(13, "EmptyImage", [40, 1520], [270, 130], [512, 512, 1, 0], [
    inp("width", "INT", None, widget="width"),
    inp("height", "INT", None, widget="height"),
    inp("batch_size", "INT", widget="batch_size"),
    inp("color", "INT", widget="color"),
], [out("IMAGE", "IMAGE", [], 0)], mode=4))

bbox_w = w(39)
nodes.append(node(14, "CreateBoundingBoxes", [340, 1520], [720, 520], bbox_w, [
    inp("background", "IMAGE", None),
    inp("bboxes", "BOUNDING_BOX,ARRAY,STRING", None),
    inp("width", "INT", widget="width"),
    inp("height", "INT", widget="height"),
    inp("editor_state", "BOUNDING_BOXES", widget="editor_state"),
    inp("last_incoming", "BOUNDING_BOXES", widget="last_incoming"),
], [
    out("preview", "IMAGE", [], 0),
    out("bboxes", "BOUNDING_BOX", None, 1),
    out("elements", "ARRAY", [], 2),
], mode=4))

nodes.append(node(15, "MOSSImageLayoutPrompt", [1080, 1520], [300, 190], w(13), [
    inp("element", "ARRAY", None),
    inp("prompt", "STRING", None, widget="prompt"),
    inp("width", "INT", None, widget="width"),
    inp("height", "INT", None, widget="height"),
    inp("character_boxes", "STRING", widget="character_boxes"),
], [out("prompt", "STRING", [], 0)], mode=4))

nodes.append(node(16, "PreviewAny", [1420, 1520], [360, 280], [], [
    inp("source", "*", None),
], [out("STRING", "STRING", None, 0)], mode=4))

nodes.append(node(17, "PreviewImage", [1800, 1520], [420, 320], [], [
    inp("images", "IMAGE", None),
], [out("images", "IMAGE", None, 0)], mode=4))

# —— 超分 ——
nodes.append(node(18, "SeedVR2LoadDiTModel", [1320, 80], [310, 210], w(27), [
    inp("torch_compile_args", "TORCH_COMPILE_ARGS", None),
    inp("model", "COMBO", widget="model"),
    inp("device", "COMBO", widget="device"),
    inp("blocks_to_swap", "INT", widget="blocks_to_swap"),
    inp("swap_io_components", "BOOLEAN", widget="swap_io_components"),
    inp("offload_device", "COMBO", widget="offload_device"),
    inp("cache_model", "BOOLEAN", widget="cache_model"),
    inp("attention_mode", "COMBO", widget="attention_mode"),
], [out("SEEDVR2_DIT", "SEEDVR2_DIT", [], 0)]))

nodes.append(node(19, "SeedVR2LoadVAEModel", [1320, 330], [320, 300], w(28), [
    inp("torch_compile_args", "TORCH_COMPILE_ARGS", None),
    inp("model", "COMBO", widget="model"),
    inp("device", "COMBO", widget="device"),
    inp("encode_tiled", "BOOLEAN", widget="encode_tiled"),
    inp("encode_tile_size", "INT", widget="encode_tile_size"),
    inp("encode_tile_overlap", "INT", widget="encode_tile_overlap"),
    inp("decode_tiled", "BOOLEAN", widget="decode_tiled"),
    inp("decode_tile_size", "INT", widget="decode_tile_size"),
    inp("decode_tile_overlap", "INT", widget="decode_tile_overlap"),
    inp("tile_debug", "COMBO", widget="tile_debug"),
    inp("offload_device", "COMBO", widget="offload_device"),
    inp("cache_model", "BOOLEAN", widget="cache_model"),
], [out("SEEDVR2_VAE", "SEEDVR2_VAE", [], 0)]))

nodes.append(node(20, "SeedVR2VideoUpscaler", [1680, 80], [320, 390], w(29), [
    inp("image", "IMAGE", None),
    inp("dit", "SEEDVR2_DIT", None),
    inp("vae", "SEEDVR2_VAE", None),
    inp("seed", "INT", widget="seed"),
    inp("resolution", "INT", widget="resolution"),
    inp("max_resolution", "INT", widget="max_resolution"),
    inp("batch_size", "INT", widget="batch_size"),
    inp("uniform_batch_size", "BOOLEAN", widget="uniform_batch_size"),
    inp("color_correction", "COMBO", widget="color_correction"),
    inp("temporal_overlap", "INT", widget="temporal_overlap"),
    inp("prepend_frames", "INT", widget="prepend_frames"),
    inp("input_noise_scale", "FLOAT", widget="input_noise_scale"),
    inp("latent_noise_scale", "FLOAT", widget="latent_noise_scale"),
    inp("offload_device", "COMBO", widget="offload_device"),
    inp("enable_debug", "BOOLEAN", widget="enable_debug"),
], [out("IMAGE", "IMAGE", [], 0)]))

nodes.append(node(21, "ImageCASharpening+", [2040, 80], [280, 80], w(32), [
    inp("image", "IMAGE", None),
    inp("amount", "FLOAT", widget="amount"),
], [out("IMAGE", "IMAGE", [], 0)]))

nodes.append(node(22, "SaveImage", [2360, 80], [380, 400], ["MOSS"], [
    inp("images", "IMAGE", None),
    inp("filename_prefix", "STRING", widget="filename_prefix"),
], [out("images", "IMAGE", None, 0)]))

nodes.append(node(23, "ImageCompare", [2360, 520], [520, 360], [], [
    inp("image_a", "IMAGE", None),
    inp("image_b", "IMAGE", None),
], []))

nodes.append(node(24, "LayerUtility: PurgeVRAM", [2040, 200], [270, 90], [True, True], [
    inp("anything", "*", None),
    inp("purge_cache", "BOOLEAN", widget="purge_cache"),
    inp("purge_models", "BOOLEAN", widget="purge_models"),
], [], title="图层工具：清除VRAM"))

nodes.append(node(
    25, "Note", [40, 460], [360, 200],
    [""], [], [],
    color="#432", bgcolor="#653",
))
nodes[-1]["properties"]["text"] = (
    "Lazy MOSS 工作台\n\n"
    "左边填模型：UNET=moss_image_sft，CLIP 类型 moss_image，VAE=flux2\n"
    "工作台写提示词，生成节点出图（含颗粒/抖动）\n"
    "提示增强：把工作台正向提示接到 llama，再经开关进生成\n"
    "布局框默认旁路；超分接在生成图像之后"
)

# 提示词库
templates = [
    (26, 22, "星际海报"),
    (27, 34, "穿搭长文"),
    (28, 49, "沙滩三人"),
    (29, 58, "动漫风"),
    (30, 60, "牛马海报"),
]
x0 = 2280
for i, (nid, src, title) in enumerate(templates):
    nodes.append(node(
        nid, "JjkText", [x0 + (i % 3) * 420, 1520 + (i // 3) * 240], [400, 220],
        w(src), [inp("text", "STRING", widget="text")],
        [out("text", "STRING", None, 0)], title=title,
    ))

nodes.append(node(31, "Fast Groups Muter (rgthree)", [1680, 500], [280, 110], None, [], [
    out("OPT_CONNECTION", "*", None, 0),
]))

# —— 连线 ——
# 模型 → 生成
L = {}
L["unet"] = add_link(1, 0, 5, 0, "MODEL")
L["clip"] = add_link(2, 0, 5, 1, "CLIP")
L["vae"] = add_link(3, 0, 5, 2, "VAE")
L["pack"] = add_link(4, 0, 5, 3, "MOSS_PACK")
# 工作台正向提示 → llama custom_prompt + switch any_03
L["wb_prompt_llm"] = add_link(4, 1, 8, 5, "STRING")
L["wb_prompt_sw"] = add_link(4, 1, 12, 2, "STRING")
L["wb_w"] = add_link(4, 2, 13, 0, "INT")
L["wb_h"] = add_link(4, 3, 13, 1, "INT")
L["wb_w2"] = add_link(4, 2, 15, 2, "INT")
L["wb_h2"] = add_link(4, 3, 15, 3, "INT")
# llama
L["llm_m"] = add_link(6, 0, 8, 0, "LLAMACPPMODEL")
L["llm_p"] = add_link(7, 0, 8, 1, "LLAMACPPARAMS")
L["sys"] = add_link(9, 0, 8, 6, "STRING")
L["llm_out"] = add_link(8, 0, 10, 0, "*")
L["llm_list"] = add_link(8, 1, 11, 0, "*")
L["llm_sw"] = add_link(10, 0, 12, 0, "STRING")
# 布局
L["emp"] = add_link(13, 0, 14, 0, "IMAGE")
L["el"] = add_link(14, 2, 15, 0, "ARRAY")
L["wb_to_layout"] = add_link(4, 1, 15, 1, "STRING")
L["lay_prev"] = add_link(15, 0, 16, 0, "*")
L["lay_sw"] = add_link(15, 0, 12, 1, "STRING")
L["bbox_prev"] = add_link(14, 0, 17, 0, "IMAGE")
# 开关 → 生成覆盖提示
L["sw_gen"] = add_link(12, 0, 5, 4, "STRING")
# 超分
L["gen_up"] = add_link(5, 0, 20, 0, "IMAGE")
L["dit"] = add_link(18, 0, 20, 1, "SEEDVR2_DIT")
L["sv"] = add_link(19, 0, 20, 2, "SEEDVR2_VAE")
L["up_sh"] = add_link(20, 0, 21, 0, "IMAGE")
L["sh_save"] = add_link(21, 0, 22, 0, "IMAGE")
L["sh_cmp"] = add_link(21, 0, 23, 0, "IMAGE")
L["base_cmp"] = add_link(5, 1, 23, 1, "IMAGE")
L["up_purge"] = add_link(20, 0, 24, 0, "*")

# 回填 links 到节点 outputs/inputs
by_id = {n["id"]: n for n in nodes}
for item in links:
    i, s, ss, d, ds, _t = item
    so = by_id[s]["outputs"][ss]
    if so["links"] is None:
        so["links"] = []
    so["links"].append(i)
    by_id[d]["inputs"][ds]["link"] = i

groups = [
    {"id": 1, "title": "模型", "bounding": [20, 40, 400, 640], "color": "#3f789e", "flags": {}},
    {"id": 2, "title": "工作台", "bounding": [420, 40, 860, 640], "color": "#3f789e", "flags": {}},
    {"id": 3, "title": "提示增强", "bounding": [20, 680, 1760, 780], "color": "#8A8", "flags": {}},
    {"id": 4, "title": "布局框", "bounding": [20, 1480, 2220, 580], "color": "#88A", "flags": {}},
    {"id": 5, "title": "超分", "bounding": [1280, 40, 1500, 900], "color": "#A88", "flags": {}},
    {"id": 6, "title": "提示词库", "bounding": [2260, 1480, 1280, 520], "color": "#3f789e", "flags": {}},
]

wf = {
    "id": str(uuid.uuid4()),
    "revision": 0,
    "last_node_id": 31,
    "last_link_id": lid - 1,
    "nodes": nodes,
    "links": links,
    "groups": groups,
    "config": {},
    "extra": {
        "info": "Lazy MOSS 工作台：提示增强 / 布局框 / 超分分组，主链路从左到右",
        "ue_links": [],
        "links_added_by_ue": [],
        "ds": {"scale": 0.55, "offset": [80, 40]},
        "frontendVersion": "1.55.17",
    },
    "version": 0.4,
}

for path in OUTS:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(wf, f, ensure_ascii=False)
    print("wrote", path, "nodes", len(nodes), "links", len(links))
