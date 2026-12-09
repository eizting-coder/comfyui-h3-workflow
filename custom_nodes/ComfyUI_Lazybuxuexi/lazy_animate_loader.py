"""Lazy 动作加载：Animate 模型、文本、VAE、视觉。LoRA 交给 Lazy H3 多LoRA。"""
from __future__ import annotations

import logging
import os

import folder_paths

log = logging.getLogger("Lazy")


def _names(folder: str) -> list[str]:
    try:
        return list(folder_paths.get_filename_list(folder) or [])
    except Exception:
        return []


def _model_list() -> list[str]:
    seen = []
    for folder in ("diffusion_models", "unet", "unet_gguf"):
        for name in _names(folder):
            if name not in seen:
                seen.append(name)
    prefer = [n for n in seen if "animate" in n.lower()]
    rest = [n for n in seen if n not in prefer]
    out = prefer + rest
    return out or ["none"]


def _pick(names: list[str], hints: tuple[str, ...], fallback: str = "none") -> str:
    for hint in hints:
        h = hint.lower()
        for name in names:
            if h in name.lower():
                return name
    return names[0] if names else fallback


_DTYPES = ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")


def _low(name: str) -> str:
    return str(name or "").replace("\\", "/").lower()


def _is_text(name: str) -> bool:
    s = _low(name)
    return "umt5" in s or "t5xxl" in s or "text_enc" in s


def _is_vision(name: str) -> bool:
    return "clip_vision" in _low(name)


def _is_vae(name: str) -> bool:
    s = _low(name)
    return "vae" in s and "clip_vision" not in s


def _is_unet(name: str) -> bool:
    s = _low(name)
    if _is_text(s) or _is_vision(s) or _is_vae(s):
        return False
    return s.endswith((".gguf", ".safetensors", ".sft", ".pt", ".ckpt"))


def _is_dtype(name: str) -> bool:
    return str(name or "") in _DTYPES


def _is_clip_type(name: str) -> bool:
    s = str(name or "")
    if not s or _is_dtype(s):
        return False
    return "\\" not in s and "/" not in s and "." not in s


def _misplaced(motion: str, md: str, repl: str, rd: str, clip: str, ct: str) -> bool:
    if not _is_dtype(md) or not _is_dtype(rd):
        return True
    if _is_text(repl) or _is_vae(repl) or _is_vision(repl):
        return True
    if _is_vae(clip) or _is_vision(clip) or _is_unet(clip):
        return True
    if ct and not _is_clip_type(ct):
        return True
    return False


def align_loader_args(
    motion: str,
    md: str,
    repl: str,
    rd: str,
    clip: str,
    ct: str,
    vae: str,
    vision: str,
    models: list[str],
    clips: list[str],
    vaes: list[str],
    visions: list[str],
) -> tuple[str, str, str, str, str, str, str, str]:
    """旧图只有一套模型时，按文件类型把参数放回对应控件。"""
    cur = (str(motion or ""), str(md or ""), str(repl or ""), str(rd or ""),
           str(clip or ""), str(ct or ""), str(vae or ""), str(vision or ""))
    if not _misplaced(cur[0], cur[1], cur[2], cur[3], cur[4], cur[5]):
        return cur
    bag = [x for x in cur if x]
    texts = [x for x in bag if _is_text(x)]
    vis = [x for x in bag if _is_vision(x)]
    vae_hits = [x for x in bag if _is_vae(x)]
    dtypes = [x for x in bag if _is_dtype(x)]
    unets = [x for x in bag if _is_unet(x)]
    motions = [x for x in unets if _low(x).endswith(".gguf")]
    replaces = [x for x in unets if x not in motions]
    ctypes = [x for x in bag if _is_clip_type(x)]
    motion_name = motions[0] if motions else _pick(models, ("q4_k_s", "wan2.2-animate-14b-q4"))
    replace_name = next((x for x in replaces if x != motion_name), "")
    if not replace_name:
        replace_name = _pick(models, ("fp8_e4m3fn_scaled_kj", "wan2_2-animate-14b_fp8"))
    if replace_name == motion_name:
        replace_name = _pick(
            [n for n in models if n != motion_name],
            ("fp8_e4m3fn_scaled_kj", "wan2_2-animate-14b_fp8"),
        )
    return (
        motion_name,
        dtypes[0] if dtypes else "default",
        replace_name,
        dtypes[1] if len(dtypes) > 1 else (dtypes[0] if dtypes else "default"),
        texts[0] if texts else _pick(clips, ("umt5", "wan")),
        ctypes[0] if ctypes else "wan",
        vae_hits[0] if vae_hits else _pick(vaes, ("wan_2.1_vae", "wan")),
        vis[0] if vis else _pick(visions, ("clip_vision_h", "clip_vision")),
    )


class LazyAnimateLoader:
    """动作迁移、角色替换各加载一套模型，文本和 VAE 共用。"""

    @classmethod
    def INPUT_TYPES(cls):
        models = _model_list()
        clips = _names("text_encoders") or ["none"]
        vaes = _names("vae") or ["none"]
        visions = _names("clip_vision") or ["none"]
        dtypes = ["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"]
        try:
            import nodes as comfy_nodes
            clip_types = list(comfy_nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0])
        except Exception:
            clip_types = ["wan", "stable_diffusion"]
        return {
            "required": {
                "动作模型": (models, {
                    "default": _pick(models, ("q4_k_s", "wan2.2-animate-14b-q4")),
                    "tooltip": "模型。",
                }),
                "动作精度": (dtypes, {
                    "default": "default",
                    "tooltip": "权重精度。",
                }),
                "替换模型": (models, {
                    "default": _pick(models, ("fp8_e4m3fn_scaled_kj", "wan2_2-animate-14b_fp8")),
                    "tooltip": "模型。",
                }),
                "替换精度": (dtypes, {
                    "default": "default",
                    "tooltip": "权重精度。",
                }),
                "CLIP": (clips, {
                    "default": _pick(clips, ("umt5", "wan")),
                    "tooltip": "文本编码器。",
                }),
                "CLIP类型": (clip_types, {
                    "default": "wan" if "wan" in clip_types else clip_types[0],
                    "tooltip": "编码器类型。",
                }),
                "VAE": (vaes, {
                    "default": _pick(vaes, ("wan_2.1_vae", "wan")),
                    "tooltip": "视频 VAE。",
                }),
                "视觉": (visions, {
                    "default": _pick(visions, ("clip_vision_h", "clip_vision")),
                    "tooltip": "视觉编码器。",
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "MODEL", "CLIP", "VAE", "CLIP_VISION")
    RETURN_NAMES = ("动作模型", "替换模型", "CLIP", "VAE", "视觉")
    FUNCTION = "load"
    CATEGORY = "Lazy/动作"
    DESCRIPTION = "Lazy 动作加载"

    def load(self, **kwargs):
        import nodes as comfy_nodes

        g = kwargs.get
        raw = (
            str(g("动作模型") or ""),
            str(g("动作精度") or "default"),
            str(g("替换模型") or ""),
            str(g("替换精度") or "default"),
            str(g("CLIP") or ""),
            str(g("CLIP类型") or "wan"),
            str(g("VAE") or ""),
            str(g("视觉") or ""),
        )
        motion_name, motion_dtype, replace_name, replace_dtype, clip_name, clip_type, vae_name, vision_name = align_loader_args(
            *raw,
            _model_list(),
            _names("text_encoders"),
            _names("vae"),
            _names("clip_vision"),
        )
        if (motion_name, motion_dtype, replace_name, replace_dtype, clip_name, clip_type, vae_name, vision_name) != raw:
            log.info("[Lazy动作] 已按文件类型对齐模型参数")

        if not motion_name or motion_name == "none":
            raise ValueError("请选择动作模型。")
        if not replace_name or replace_name == "none":
            raise ValueError("请选择替换模型。")

        motion = _load_unet(motion_name, motion_dtype)
        replaced = _load_unet(replace_name, replace_dtype)
        clip = comfy_nodes.CLIPLoader().load_clip(clip_name, clip_type)[0]
        vae = comfy_nodes.VAELoader().load_vae(vae_name)[0]
        vision = comfy_nodes.CLIPVisionLoader().load_clip(vision_name)[0]
        log.info(
            "[Lazy动作] 动作 %s / 替换 %s",
            os.path.basename(motion_name), os.path.basename(replace_name),
        )
        return (motion, replaced, clip, vae, vision)


def _load_unet(unet_name: str, dtype: str):
    import nodes as comfy_nodes

    if str(unet_name).lower().endswith(".gguf"):
        cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("UnetLoaderGGUF")
        if cls is None:
            raise RuntimeError("缺少 GGUF 加载节点。")
        return cls().load_unet(unet_name)[0]
    return comfy_nodes.UNETLoader().load_unet(unet_name, dtype)[0]
