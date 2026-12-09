"""
Lazy MOSS 生成：LoRA + SLG + 采样解码，再按开关做缩放/颗粒/抖动。
"""
from __future__ import annotations

import logging
import random

import folder_paths
import comfy.samplers

from .lazy_h3_common import resolve_h3_node, call_node_function
from .lazy_krea_lora_stack import _apply_model_lora

log = logging.getLogger(__name__)


def _as_list(out):
    if out is None:
        return []
    if isinstance(out, (tuple, list)):
        return list(out)
    for attr in ("args", "result", "outputs"):
        if hasattr(out, attr):
            try:
                return list(getattr(out, attr))
            except Exception:
                pass
    return [out]


def _as_float(v, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _as_int(v, default: int) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


def _as_bool(v, default: bool = False) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v or "").strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    return default


def _call(name: str, **kwargs):
    node = resolve_h3_node(name)
    if node is None:
        raise RuntimeError(f"找不到节点 {name}")
    out = call_node_function(node, **kwargs)
    args = _as_list(out)
    if not args:
        raise RuntimeError(f"{name} 无输出")
    return args[0]


def _try_call(name: str, **kwargs):
    try:
        return _call(name, **kwargs)
    except Exception as e:
        log.warning("[LazyMOSS] %s 跳过: %s", name, e)
        return None


def _lora_names():
    try:
        names = list(folder_paths.get_filename_list("loras") or [])
    except Exception:
        names = []
    return ["none"] + names


class LazyMossGenerate:
    """按 MOSS 包采样出图。"""

    @classmethod
    def INPUT_TYPES(cls):
        samplers = list(comfy.samplers.KSampler.SAMPLERS)
        schedulers = list(comfy.samplers.KSampler.SCHEDULERS)
        loras = _lora_names()
        default_lora = "lora_latest.safetensors"
        if default_lora not in loras:
            default_lora = loras[0]
        return {
            "required": {
                "模型": ("MODEL", {"tooltip": "模型。"}),
                "文本编码": ("CLIP", {"tooltip": "文本编码器。"}),
                "VAE": ("VAE", {"tooltip": "VAE。"}),
                "MOSS包": ("MOSS_PACK", {"tooltip": "工作台输出。"}),
                "LoRA": (loras, {"default": default_lora, "tooltip": "LoRA。"}),
                "LoRA强度": ("FLOAT", {
                    "default": 1.0, "min": -2.0, "max": 2.0, "step": 0.01,
                    "tooltip": "LoRA 强度。",
                }),
                "种子": ("INT", {
                    "default": 666, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "随机种子。",
                }),
                "步数": ("INT", {
                    "default": 8, "min": 1, "max": 150, "tooltip": "采样步数。",
                }),
                "CFG": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1,
                    "tooltip": "CFG。",
                }),
                "采样器": (samplers, {
                    "default": "er_sde" if "er_sde" in samplers else samplers[0],
                    "tooltip": "采样器。",
                }),
                "调度器": (schedulers, {
                    "default": "simple" if "simple" in schedulers else schedulers[0],
                    "tooltip": "调度器。",
                }),
                "降噪": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "降噪。",
                }),
                "缩放像素": ("FLOAT", {
                    "default": 0.4, "min": 0.0, "max": 16.0, "step": 0.1,
                    "tooltip": "采样后缩放到该百万像素；0 为关闭。",
                }),
                "颗粒": ("BOOLEAN", {"default": True, "tooltip": "胶片颗粒。"}),
                "颗粒强度": ("FLOAT", {
                    "default": 0.01, "min": 0.0, "max": 1.0, "step": 0.001,
                    "tooltip": "颗粒强度。",
                }),
                "饱和混合": ("FLOAT", {
                    "default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "颗粒饱和。",
                }),
                "抖动": ("BOOLEAN", {"default": True, "tooltip": "照片抖动。"}),
                "抖动强度": ("FLOAT", {
                    "default": 10.0, "min": 0.0, "max": 100.0, "step": 0.01,
                    "tooltip": "抖动强度。",
                }),
                "色彩噪声": ("BOOLEAN", {"default": True, "tooltip": "色彩噪声。"}),
                "色彩强度": ("FLOAT", {
                    "default": 20.0, "min": 0.0, "max": 100.0, "step": 0.01,
                    "tooltip": "色彩噪声强度。",
                }),
            },
            "optional": {
                "提示词": ("STRING", {
                    "forceInput": True,
                    "default": "",
                    "multiline": True,
                    "tooltip": "覆盖正向提示词。",
                }),
                "随机种子": ("BOOLEAN", {"default": False, "tooltip": "每次随机种子。"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("图像", "底图", "运行信息")
    FUNCTION = "generate"
    CATEGORY = "Lazy/MOSS"
    DESCRIPTION = "Lazy MOSS 生成"

    def generate(self, **kwargs):
        g = kwargs.get
        pack = g("MOSS包") or {}
        if not isinstance(pack, dict):
            raise RuntimeError("MOSS包无效")
        prompt = str(g("提示词", "") or "") or str(pack.get("prompt") or "")
        negative = str(pack.get("negative") or "")
        width = _as_int(pack.get("width"), 1920)
        height = _as_int(pack.get("height"), 1088)
        seed = _as_int(g("种子"), 666)
        if _as_bool(g("随机种子"), False):
            seed = random.randint(0, 0xFFFFFFFFFFFFFFFF)

        model = g("模型")
        clip = g("文本编码")
        vae = g("VAE")
        model = _apply_model_lora(model, str(g("LoRA", "none") or "none"), _as_float(g("LoRA强度"), 1.0))

        slg = _try_call(
            "SkipLayerGuidanceDiTSimple",
            model=model,
            double_layers=str(pack.get("double_layers") or ""),
            single_layers=str(pack.get("single_layers") or "22"),
            start_percent=_as_float(pack.get("start_percent"), 0.0),
            end_percent=_as_float(pack.get("end_percent"), 0.5),
        )
        if slg is not None:
            model = slg

        positive = _call("CLIPTextEncode", clip=clip, text=prompt)
        negative_c = _call("CLIPTextEncode", clip=clip, text=negative)
        latent = _call("EmptyLatentImage", width=width, height=height, batch_size=1)
        sampled = _call(
            "KSampler",
            model=model,
            positive=positive,
            negative=negative_c,
            latent_image=latent,
            seed=seed,
            steps=_as_int(g("步数"), 8),
            cfg=_as_float(g("CFG"), 1.0),
            sampler_name=str(g("采样器") or "er_sde"),
            scheduler=str(g("调度器") or "simple"),
            denoise=_as_float(g("降噪"), 1.0),
        )
        image = _call("VAEDecode", samples=sampled, vae=vae)

        scale_mp = _as_float(g("缩放像素"), 0.4)
        base = image
        if scale_mp > 0:
            scaled = _try_call(
                "ImageScaleToTotalPixels",
                image=image,
                upscale_method="lanczos",
                megapixels=scale_mp,
                resolution_steps=1,
            )
            if scaled is not None:
                image = scaled
                base = scaled

        if _as_bool(g("颗粒"), True) and _as_float(g("颗粒强度"), 0.01) > 0:
            grained = _try_call(
                "FastFilmGrain",
                images=image,
                grain_intensity=max(0.001, _as_float(g("颗粒强度"), 0.01)),
                saturation_mix=_as_float(g("饱和混合"), 0.2),
                batch_size=4,
            )
            if grained is not None:
                image = grained

        if _as_bool(g("抖动"), True) or _as_bool(g("色彩噪声"), True):
            shook = _try_call(
                "PhotoShakeNode",
                image=image,
                enable_shake=_as_bool(g("抖动"), True),
                shake_strength=max(0.01, _as_float(g("抖动强度"), 10.0)),
                enable_color_noise=_as_bool(g("色彩噪声"), True),
                color_noise_strength=max(0.01, _as_float(g("色彩强度"), 20.0)),
            )
            if shook is not None:
                image = shook

        info = f"{width}x{height} seed={seed} steps={_as_int(g('步数'), 8)}"
        return (image, base, info)
