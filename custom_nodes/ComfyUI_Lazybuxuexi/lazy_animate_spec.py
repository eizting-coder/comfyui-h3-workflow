"""按模式读取动作迁移 / 角色替换工作流里的采样与拼接参数。"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
WORKFLOW_DIR = os.path.join(HERE, "animate_workflows")

MODE_MOTION = "动作迁移"
MODE_REPLACE = "角色替换"
MODES = (MODE_MOTION, MODE_REPLACE)

NEG_DEFAULT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

_FILES = {
    MODE_MOTION: os.path.join(WORKFLOW_DIR, "动作迁移.json"),
    MODE_REPLACE: os.path.join(WORKFLOW_DIR, "角色替换.json"),
}

_BASE = {
    MODE_MOTION: {
        "mode": MODE_MOTION,
        "length": 81,
        "overlap": 5,
        "batch": 1,
        "width": 480,
        "height": 832,
        "fps": 16,
        "steps": 6,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
        "denoise": 1.0,
        "shift": 8.0,
        "seed": 77,
        "crop": "none",
        "resize": "crop",
        "upscale": "area",
        "pad_color": "0, 0, 0",
        "crop_position": "center",
        "divisible_by": 16,
        "positive": "注意地上的光影也要同步",
        "negative": NEG_DEFAULT,
        "dw_pose": {
            "detect_hand": "enable",
            "detect_body": "enable",
            "detect_face": "disable",
            "bbox_detector": "yolox_l.torchscript.pt",
            "pose_estimator": "dw-ll_ucoco_384_bs5.torchscript.pt",
            "scale_stick_for_xinsr_cn": "disable",
        },
        "dw_face": {
            "detect_hand": "disable",
            "detect_body": "disable",
            "detect_face": "enable",
            "bbox_detector": "yolox_l.torchscript.pt",
            "pose_estimator": "dw-ll_ucoco_384_bs5.torchscript.pt",
            "scale_stick_for_xinsr_cn": "disable",
        },
    },
    MODE_REPLACE: {
        "mode": MODE_REPLACE,
        "length": 81,
        "overlap": 5,
        "batch": 1,
        "width": 720,
        "height": 1280,
        "fps": 16,
        "steps": 6,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
        "denoise": 1.0,
        "shift": 8.0,
        "seed": 77,
        "crop": "center",
        "resize": "pad_edge_pixel",
        "upscale": "area",
        "pad_color": "0, 0, 0",
        "crop_position": "center",
        "divisible_by": 16,
        "positive": "The character is dancing",
        "negative": NEG_DEFAULT,
        "grow": 10,
        "tapered": True,
        "block": 32,
        "mask_color": "0, 0, 0",
        "face_padding": 0,
        "retarget_padding": 16,
        "body_stick_width": -1,
        "hand_stick_width": -1,
        "draw_head": True,
        "vitpose": "vitpose-l-wholebody.onnx",
        "yolo": "yolov10m.onnx",
        "onnx_device": "CUDAExecutionProvider",
        "sam_model": "sam2_hiera_base_plus.safetensors",
        "sam_segmentor": "video",
        "sam_device": "cuda",
        "sam_precision": "fp16",
    },
}

_cache: dict[str, tuple[float, dict]] = {}


def normalize_mode(raw) -> str:
    text = str(raw or "").strip()
    if text in (MODE_REPLACE, "替换", "角色", "replace"):
        return MODE_REPLACE
    return MODE_MOTION


def workflow_path(mode: str) -> str:
    return _FILES[normalize_mode(mode)]


def plan_chunks(total: int, length: int = 81, overlap: int = 5) -> list[dict]:
    """
    与参考图同一条偏移链：首段不接续，之后 video_frame_offset 回退 overlap 再加 length。
    非末段只留 length-overlap 帧（工作流里的 a-5），末段留到源片结束，总帧数与源片一致。
    """
    total = int(total)
    length = int(length)
    overlap = int(overlap)
    if total < 1:
        return []
    if length < 5:
        raise ValueError("段长过短。")
    if overlap < 1 or overlap >= length:
        raise ValueError("重叠帧数无效。")
    stride = length - overlap
    chunks = []
    offset = 0
    covered = 0
    first = True
    guard = 0
    while covered < total:
        guard += 1
        if guard > total + 8:
            raise RuntimeError("分段规划无法结束。")
        seek = 0 if first else max(0, offset - overlap)
        remaining = total - covered
        # 一窗最多 length 帧。装得下就一段做完，重叠只在后面还有窗时才丢掉。
        keep = remaining if remaining <= length else stride
        keep = max(1, min(int(keep), length))
        chunks.append({
            "offset": int(offset),
            "seek": int(seek),
            "keep": int(keep),
            "length": int(length),
            "first": first,
        })
        covered += keep
        if first:
            offset = length
            first = False
        else:
            offset = max(0, offset - overlap) + length
    return chunks


def _load_graph(path: str) -> dict | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _index(graph: dict):
    nodes = {int(n["id"]): n for n in graph.get("nodes") or [] if "id" in n}
    links = {}
    for item in graph.get("links") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 5:
            links[int(item[0])] = item
    return nodes, links


def _widgets(node: dict):
    wv = node.get("widgets_values")
    return wv if isinstance(wv, list) else []


def _follow(nodes, links, link_id):
    item = links.get(int(link_id))
    if not item:
        return None
    src = nodes.get(int(item[1]))
    if not src:
        return None
    if src.get("type") == "INTConstant":
        wv = _widgets(src)
        if wv:
            try:
                return int(wv[0])
            except Exception:
                return None
    if src.get("type") == "CLIPTextEncode":
        wv = _widgets(src)
        if wv:
            return str(wv[0])
    return None


def _linked(node, nodes, links, name: str):
    for inp in node.get("inputs") or []:
        if inp.get("name") == name and inp.get("link") is not None:
            return _follow(nodes, links, inp["link"])
    return None


def _as_bool(v, default=True):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "enable")
    if isinstance(v, (int, float)):
        return bool(v)
    return default


def _read_graph(mode: str, graph: dict) -> dict:
    spec = dict(_BASE[mode])
    nodes, links = _index(graph)
    wan = None
    for n in nodes.values():
        if n.get("type") == "WanAnimateToVideo" and n.get("mode", 0) == 0:
            wan = n
            break
    if wan is None:
        for n in nodes.values():
            if n.get("type") == "WanAnimateToVideo":
                wan = n
                break
    if wan is not None:
        wv = _widgets(wan)
        length = _linked(wan, nodes, links, "length")
        width = _linked(wan, nodes, links, "width")
        height = _linked(wan, nodes, links, "height")
        if length:
            spec["length"] = int(length)
        elif len(wv) >= 3:
            spec["length"] = int(wv[2])
        if width:
            spec["width"] = int(width)
        if height:
            spec["height"] = int(height)
        if len(wv) >= 4:
            try:
                spec["batch"] = int(wv[3])
            except Exception:
                pass
        if len(wv) >= 5:
            try:
                spec["overlap"] = int(wv[4])
            except Exception:
                pass
        pos = _linked(wan, nodes, links, "positive")
        neg = _linked(wan, nodes, links, "negative")
        if isinstance(pos, str) and pos.strip():
            spec["positive"] = pos
        if isinstance(neg, str) and neg.strip():
            spec["negative"] = neg

    for n in nodes.values():
        if n.get("type") != "KSampler" or n.get("mode", 0) != 0:
            continue
        wv = _widgets(n)
        if len(wv) >= 7:
            try:
                spec["seed"] = int(wv[0])
            except Exception:
                pass
            try:
                spec["steps"] = int(wv[2])
            except Exception:
                pass
            try:
                spec["cfg"] = float(wv[3])
            except Exception:
                pass
            spec["sampler"] = str(wv[4] or spec["sampler"])
            spec["scheduler"] = str(wv[5] or spec["scheduler"])
            try:
                spec["denoise"] = float(wv[6])
            except Exception:
                pass
        break

    for n in nodes.values():
        if n.get("type") != "ModelSamplingSD3":
            continue
        wv = _widgets(n)
        if wv:
            try:
                spec["shift"] = float(wv[0])
            except Exception:
                pass
        break

    for n in nodes.values():
        if n.get("type") != "CLIPVisionEncode":
            continue
        wv = _widgets(n)
        if wv and str(wv[0]) in ("none", "center"):
            spec["crop"] = str(wv[0])
        break

    for n in nodes.values():
        if n.get("type") != "ImageResizeKJv2":
            continue
        wv = _widgets(n)
        # width, height, upscale, keep, pad, crop_pos, divisible, device
        if len(wv) >= 7:
            spec["upscale"] = str(wv[2] or spec["upscale"])
            spec["resize"] = str(wv[3] or spec["resize"])
            spec["pad_color"] = str(wv[4] or spec["pad_color"])
            spec["crop_position"] = str(wv[5] or spec["crop_position"])
            try:
                spec["divisible_by"] = int(wv[6])
            except Exception:
                pass
        break

    for n in nodes.values():
        if n.get("type") != "VHS_LoadVideo":
            continue
        wv = n.get("widgets_values")
        if isinstance(wv, dict) and wv.get("force_rate"):
            try:
                fps = float(wv["force_rate"])
                if fps > 0:
                    spec["fps"] = fps
            except Exception:
                pass
        break

    pose_done = False
    face_done = False
    for n in nodes.values():
        if n.get("type") != "DWPreprocessor":
            continue
        wv = _widgets(n)
        if len(wv) < 7:
            continue
        item = {
            "detect_hand": str(wv[0]),
            "detect_body": str(wv[1]),
            "detect_face": str(wv[2]),
            "bbox_detector": str(wv[4]),
            "pose_estimator": str(wv[5]),
            "scale_stick_for_xinsr_cn": str(wv[6]),
        }
        if str(wv[1]) == "enable" and not pose_done:
            spec["dw_pose"] = item
            pose_done = True
        elif str(wv[2]) == "enable" and not face_done:
            spec["dw_face"] = item
            face_done = True

    for n in nodes.values():
        if n.get("type") == "GrowMask":
            wv = _widgets(n)
            if wv:
                try:
                    spec["grow"] = int(wv[0])
                except Exception:
                    pass
            if len(wv) > 1:
                spec["tapered"] = _as_bool(wv[1], True)
        elif n.get("type") == "BlockifyMask":
            wv = _widgets(n)
            if wv:
                try:
                    spec["block"] = int(wv[0])
                except Exception:
                    pass
        elif n.get("type") == "DrawMaskOnImage":
            wv = _widgets(n)
            if wv and str(wv[0]).strip():
                spec["mask_color"] = str(wv[0])
        elif n.get("type") == "PoseAndFaceDetection":
            wv = _widgets(n)
            if len(wv) >= 3:
                try:
                    spec["face_padding"] = int(wv[2])
                except Exception:
                    pass
        elif n.get("type") == "DrawViTPose":
            wv = _widgets(n)
            if len(wv) >= 6:
                try:
                    spec["retarget_padding"] = int(wv[2])
                    spec["body_stick_width"] = int(wv[3])
                    spec["hand_stick_width"] = int(wv[4])
                except Exception:
                    pass
                spec["draw_head"] = _as_bool(wv[5], True)
        elif n.get("type") == "OnnxDetectionModelLoader":
            wv = _widgets(n)
            if len(wv) >= 3:
                spec["vitpose"] = str(wv[0])
                spec["yolo"] = str(wv[1])
                spec["onnx_device"] = str(wv[2])
        elif n.get("type") == "DownloadAndLoadSAM2Model":
            wv = _widgets(n)
            if len(wv) >= 4:
                spec["sam_model"] = str(wv[0])
                spec["sam_segmentor"] = str(wv[1])
                spec["sam_device"] = str(wv[2])
                spec["sam_precision"] = str(wv[3])
    return spec


def load_spec(mode: str) -> dict:
    """读取该模式对应的工作流。文件缺失时用参考流程里的默认值。"""
    mode = normalize_mode(mode)
    path = workflow_path(mode)
    mtime = 0.0
    try:
        mtime = os.path.getmtime(path)
    except Exception:
        mtime = 0.0
    hit = _cache.get(mode)
    if hit and hit[0] == mtime and mtime > 0:
        return dict(hit[1])
    graph = _load_graph(path)
    spec = _read_graph(mode, graph) if graph else dict(_BASE[mode])
    spec["mode"] = mode
    spec["workflow"] = os.path.basename(path) if graph else ""
    _cache[mode] = (mtime, dict(spec))
    return dict(spec)


def public_spec(mode: str) -> dict:
    spec = load_spec(mode)
    keys = (
        "mode", "width", "height", "fps", "steps", "cfg", "sampler", "scheduler",
        "positive", "negative", "length", "overlap", "shift", "crop", "resize",
        "workflow",
    )
    return {k: spec.get(k) for k in keys}
