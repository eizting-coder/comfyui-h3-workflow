"""Lazy 迁移模仿工作台：主轨视频，按模式读取动作迁移或角色替换工作流。"""
from __future__ import annotations

import hashlib
import json
import logging

from aiohttp import web

from .lazy_animate_spec import MODES, load_spec, normalize_mode, public_spec

log = logging.getLogger("Lazy")

_routes_ready = False
_route_keys: set[tuple[str, str]] = set()


def _num(v, default, lo, hi, cast=float):
    try:
        n = cast(v)
    except Exception:
        n = default
    return max(lo, min(hi, n))


def _snap16(v: int) -> int:
    v = int(v)
    if v < 16:
        return 16
    return max(16, (v // 16) * 16)


def _clip_segments(segments: list[dict], start: float, end: float) -> list[dict]:
    """按工作台起止时间截主轨。起止无效时用整段。"""
    if end <= start:
        return segments
    out = []
    cursor = 0.0
    for seg in segments:
        span = float(seg["outSec"]) - float(seg["inSec"])
        seg_a = cursor
        seg_b = cursor + span
        cursor = seg_b
        lo = max(seg_a, start)
        hi = min(seg_b, end)
        if hi - lo <= 1e-4:
            continue
        item = dict(seg)
        item["inSec"] = float(seg["inSec"]) + (lo - seg_a)
        item["outSec"] = float(seg["inSec"]) + (hi - seg_a)
        out.append(item)
    return out


def normalize_job(raw, fallback: dict | None = None) -> dict:
    """时间线 JSON 缺项时，用控件值和该模式工作流补齐。"""
    if isinstance(raw, str):
        try:
            data = json.loads(raw) if raw.strip() else {}
        except Exception:
            data = {}
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        data = {}
    if not isinstance(data, dict):
        data = {}
    fb = fallback or {}
    mode = normalize_mode(data.get("mode") or fb.get("模式") or fb.get("mode"))
    spec = load_spec(mode)

    def pick(key, widget_key, default, lo, hi, cast):
        if key in data and data.get(key) not in (None, ""):
            src = data.get(key)
        elif widget_key and fb.get(widget_key) not in (None, ""):
            src = fb.get(widget_key)
        else:
            src = spec.get(key, default)
        return _num(src, default, lo, hi, cast)

    width = _snap16(pick("width", "宽度", int(spec["width"]), 64, 2048, int))
    height = _snap16(pick("height", "高度", int(spec["height"]), 64, 2048, int))
    def pick_time(json_key, widget_key, zero_unset=False):
        # 控件上的起止时间优先。结束秒、总时长为 0 表示没填，再看时间线。
        if fb.get(widget_key) not in (None, ""):
            widget_val = _num(fb.get(widget_key), 0, 0, 100000, float)
            if not (zero_unset and widget_val <= 0):
                return widget_val
        if json_key in data and data.get(json_key) not in (None, ""):
            return _num(data.get(json_key), 0, 0, 100000, float)
        return 0.0

    start_sec = pick_time("startSec", "起始秒")
    end_sec = pick_time("endSec", "结束秒", True)
    duration_sec = pick_time("durationSec", "总时长(秒)", True)
    if end_sec <= start_sec and duration_sec > 0:
        end_sec = start_sec + duration_sec
    job = {
        "mode": mode,
        "width": width,
        "height": height,
        "fps": pick("fps", "帧率", float(spec["fps"]), 1, 60, float),
        "startSec": start_sec,
        "endSec": end_sec,
        "durationSec": duration_sec if duration_sec > 0 else max(0.0, end_sec - start_sec),
        "positive": str(data.get("positive") if data.get("positive") not in (None, "") else fb.get("正向") or spec["positive"]),
        "negative": str(data.get("negative") if data.get("negative") not in (None, "") else fb.get("负向") or spec["negative"]),
        "segments": [],
        "refs": [],
        "pointsPositive": [],
        "pointsNegative": [],
    }
    bag = {}
    media = data.get("media")
    if isinstance(media, dict):
        raw_bag = media.get(mode)
        if isinstance(raw_bag, dict):
            bag = raw_bag
    segs_src = bag.get("segments") if isinstance(bag.get("segments"), list) else data.get("segments")
    refs_src = bag.get("refs") if isinstance(bag.get("refs"), list) else data.get("refs")
    pts_pos_src = bag.get("pointsPositive") if isinstance(bag.get("pointsPositive"), list) else data.get("pointsPositive")
    pts_neg_src = bag.get("pointsNegative") if isinstance(bag.get("pointsNegative"), list) else data.get("pointsNegative")
    for seg in segs_src or []:
        if not isinstance(seg, dict):
            continue
        name = str(seg.get("fileName") or seg.get("name") or "").strip()
        if not name:
            continue
        try:
            in_sec = max(0.0, float(seg.get("inSec") or 0))
            duration = float(seg.get("duration") or 0)
            out_sec = float(seg.get("outSec") if seg.get("outSec") not in (None, "") else duration or 0)
        except Exception:
            continue
        if duration <= 0 and out_sec > in_sec:
            duration = out_sec
        if out_sec <= in_sec:
            continue
        job["segments"].append({
            "fileName": name,
            "subfolder": str(seg.get("subfolder") or ""),
            "duration": max(out_sec, duration),
            "inSec": in_sec,
            "outSec": out_sec,
        })
    for ref in refs_src or []:
        if isinstance(ref, str) and ref.strip():
            job["refs"].append({"fileName": ref.strip(), "subfolder": ""})
        elif isinstance(ref, dict):
            name = str(ref.get("fileName") or ref.get("name") or "").strip()
            if name:
                job["refs"].append({
                    "fileName": name,
                    "subfolder": str(ref.get("subfolder") or ""),
                })
    for key, src in (("pointsPositive", pts_pos_src), ("pointsNegative", pts_neg_src)):
        pts = []
        for p in src or []:
            if not isinstance(p, dict):
                continue
            item = {}
            try:
                if p.get("nx") not in (None, "") and p.get("ny") not in (None, ""):
                    item["nx"] = max(0.0, min(1.0, float(p.get("nx"))))
                    item["ny"] = max(0.0, min(1.0, float(p.get("ny"))))
                if p.get("x") not in (None, "") and p.get("y") not in (None, ""):
                    item["x"] = float(p.get("x"))
                    item["y"] = float(p.get("y"))
                if p.get("refW") not in (None, "") and p.get("refH") not in (None, ""):
                    item["refW"] = float(p.get("refW"))
                    item["refH"] = float(p.get("refH"))
            except Exception:
                continue
            if "nx" in item or "x" in item:
                pts.append(item)
        job[key] = pts
    job["segments"] = _clip_segments(job["segments"], start_sec, end_sec)
    return job


class LazyAnimateWorkbench:
    """主轨加视频。模式决定读取哪一套工作流。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "起始秒": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01,
                    "tooltip": "起始时间。",
                }),
                "结束秒": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01,
                    "tooltip": "结束时间。",
                }),
                "总时长(秒)": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01,
                    "tooltip": "总时长。",
                }),
                "宽度": ("INT", {
                    "default": 480, "min": 64, "max": 2048, "step": 16,
                    "tooltip": "画面宽度。",
                }),
                "高度": ("INT", {
                    "default": 832, "min": 64, "max": 2048, "step": 16,
                    "tooltip": "画面高度。",
                }),
                "帧率": ("FLOAT", {
                    "default": 16, "min": 1, "max": 60, "step": 1,
                    "tooltip": "帧率。",
                }),
                "正向": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "正向提示词。",
                }),
                "负向": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "负向提示词。",
                }),
                "模式": (list(MODES), {
                    "default": MODES[0],
                    "tooltip": "工作模式。",
                }),
                "时间线": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "时间线数据。",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("任务",)
    FUNCTION = "build"
    CATEGORY = "Lazy/动作"
    DESCRIPTION = "Lazy 迁移模仿工作台"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        raw = str(kwargs.get("时间线") or "") + "|" + str(kwargs.get("模式") or "")
        raw += "|" + str(kwargs.get("宽度") or "") + "x" + str(kwargs.get("高度") or "")
        raw += "|" + str(kwargs.get("起始秒") or "") + "-" + str(kwargs.get("结束秒") or "")
        raw += "|" + str(kwargs.get("总时长(秒)") or "") + "|" + str(kwargs.get("帧率") or "")
        raw += "|" + str(kwargs.get("正向") or "") + "|" + str(kwargs.get("负向") or "")
        return hashlib.md5(raw.encode("utf-8", errors="ignore")).hexdigest()

    def build(self, **kwargs):
        ensure_animate_routes()
        job = normalize_job(kwargs.get("时间线"), kwargs)
        text = json.dumps(job, ensure_ascii=False, separators=(",", ":"))
        log.info(
            "[Lazy动作] %s %sx%s %.0ffps 主轨%d段",
            job["mode"], job["width"], job["height"], job["fps"], len(job["segments"]),
        )
        return (text,)


def _json(payload, status=200):
    resp = web.json_response(payload, status=status)
    resp.headers["Cache-Control"] = "no-store"
    return resp


async def _spec_route(request):
    mode = request.query.get("mode", MODES[0])
    try:
        return _json({"ok": True, **public_spec(mode)})
    except Exception as e:
        log.warning("[Lazy动作] 读取工作流失败: %s", e)
        return _json({"ok": False, "error": str(e)}, 400)


def _try_route(method: str, path: str, fn) -> bool:
    key = (method, path)
    if key in _route_keys:
        return True
    try:
        from server import PromptServer

        server = getattr(PromptServer, "instance", None)
        if server is None or not hasattr(server, "routes"):
            return False
        getattr(server.routes, method)(path)(fn)
        _route_keys.add(key)
        return True
    except Exception as e:
        log.warning("[Lazy动作] 注册路由失败 %s %s: %s", method, path, e)
        return False


def ensure_animate_routes() -> None:
    global _routes_ready
    ok = _try_route("get", "/lazy_animate/spec", _spec_route)
    _routes_ready = ok
