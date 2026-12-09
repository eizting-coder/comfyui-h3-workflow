"""
Lazy 空间二采：挂到 H3 逐段生成。
不接时逐段逻辑不变。接上后：一采后 3D latent 放大再短二采。
"""
from __future__ import annotations

import gc
import logging
import os
from contextlib import contextmanager

import torch

log = logging.getLogger(__name__)

LAZY_H3_SPATIAL_CFG = "LAZY_H3_SPATIAL_CFG"
_UPSCALE_FOLDER = "latent_upscale_models"
_DEFAULT_MODEL = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"


def _upscale_names():
    try:
        import folder_paths

        if _UPSCALE_FOLDER not in folder_paths.folder_names_and_paths:
            folder_paths.add_model_folder_path(
                _UPSCALE_FOLDER,
                os.path.join(folder_paths.models_dir, _UPSCALE_FOLDER),
            )
        names = list(folder_paths.get_filename_list(_UPSCALE_FOLDER) or [])
    except Exception:
        names = []
    picked = [
        n
        for n in names
        if "minimax_h3" in n.lower() and "3d" in n.lower() and n.lower().endswith((".safetensors", ".pth", ".pt"))
    ]
    if not picked:
        picked = [_DEFAULT_MODEL]
    return picked


def _as_bool(val, default=False):
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on", "是")
    if val is None:
        return default
    return bool(val)


def build_spatial_cfg(raw) -> dict:
    """控件 → 配置包。非法值收回推荐值。"""
    raw = raw or {}
    models = _upscale_names()
    model = str(raw.get("放大模型") or models[0])
    if model not in models:
        model = models[0]
    try:
        scale = float(raw.get("放大倍数", 2.0))
    except Exception:
        scale = 2.0
    scale = min(2.5, max(1.0, scale))
    try:
        steps = int(raw.get("二采步数", 4))
    except Exception:
        steps = 4
    steps = min(20, max(1, steps))
    try:
        denoise = float(raw.get("重绘幅度", 0.40))
    except Exception:
        denoise = 0.40
    # 1.0 会从全噪声重画，放大结果被清掉
    denoise = min(0.95, max(0.05, denoise))
    return {
        "__type__": LAZY_H3_SPATIAL_CFG,
        "启用": _as_bool(raw.get("启用", True), True),
        "放大倍数": scale,
        "二采步数": steps,
        "重绘幅度": denoise,
        "放大模型": model,
        "自动": _as_bool(raw.get("自动", True), True),
        # 官方 sol-attn 已停用，避免盖掉 Spark-H3 注意力
        "稀疏注意力": False,
    }


def normalize_spatial_cfg(raw):
    if raw is None:
        return None
    if not isinstance(raw, dict):
        log.warning("[Lazy空间] 配置无效，已忽略")
        return None
    if raw.get("__type__") not in (None, LAZY_H3_SPATIAL_CFG):
        log.warning("[Lazy空间] 配置类型不符，已忽略")
        return None
    cfg = build_spatial_cfg(raw)
    if not cfg.get("启用", True):
        return None
    return cfg


def first_pass_size(width: int, height: int, scale: float):
    """一采像素尺寸。放大倍数≤1 时与成片相同。"""
    width = max(32, int(width))
    height = max(32, int(height))
    scale = float(scale or 1.0)
    if scale <= 1.001:
        return width, height

    def snap(px):
        return max(32, int(round(float(px) / scale / 32.0) * 32))

    return snap(width), snap(height)


def apply_sparse_attention(model, cfg: dict):
    """官方 sol-attn 已停用，避免盖掉 Spark-H3 已挂上的注意力补丁。"""
    return model


def _unwrap(out):
    if out is None:
        return None
    if hasattr(out, "result"):
        try:
            out = out.result
        except Exception:
            pass
    if isinstance(out, (tuple, list)):
        return out[0] if out else None
    return out


def _nested_parts(samples):
    if samples is None:
        return []
    if type(samples).__name__ == "NestedTensor" or (
        getattr(samples, "is_nested", False) and hasattr(samples, "unbind")
    ):
        try:
            return list(samples.unbind())
        except Exception:
            try:
                return list(samples.tensors)
            except Exception:
                return []
    if isinstance(samples, torch.Tensor):
        return [samples]
    return []


def _video_hw(samples):
    parts = _nested_parts(samples)
    if not parts:
        raise RuntimeError("空间二采：latent 里没有视频")
    video = parts[0]
    if not isinstance(video, torch.Tensor) or video.ndim < 4:
        raise RuntimeError(f"空间二采：视频 latent 形状异常 {getattr(video, 'shape', None)}")
    return int(video.shape[-2]), int(video.shape[-1]), video


def ensure_upscaler_file(cfg: dict):
    import folder_paths

    name = str(cfg.get("放大模型") or _DEFAULT_MODEL)
    if _UPSCALE_FOLDER not in folder_paths.folder_names_and_paths:
        folder_paths.add_model_folder_path(
            _UPSCALE_FOLDER,
            os.path.join(folder_paths.models_dir, _UPSCALE_FOLDER),
        )
    path = folder_paths.get_full_path(_UPSCALE_FOLDER, name)
    if not path or not os.path.isfile(path):
        raise RuntimeError(
            f"缺少 H3 3D latent 放大模型：{name}。"
            f"请放到 models/{_UPSCALE_FOLDER}/"
        )
    return name


def _unload_loaded_models():
    """只卸 current_loaded_models 里的权重。条件张量和已放大 latent 不动。"""
    try:
        import comfy.model_management as mm
    except Exception:
        return
    unloaded = 0
    for loaded in list(getattr(mm, "current_loaded_models", []) or []):
        try:
            if loaded.model_unload():
                try:
                    mm.current_loaded_models.remove(loaded)
                except ValueError:
                    pass
                unloaded += 1
        except Exception as e:
            log.warning("[Lazy空间] 卸载模型失败: %s", e)
    gc.collect()
    try:
        mm.soft_empty_cache()
    except Exception:
        pass
    log.info("[Lazy空间] 已卸载权重 %d", unloaded)


def _upscale_av(latent: dict, model_name: str, scale: float) -> dict:
    import nodes

    cls = (getattr(nodes, "NODE_CLASS_MAPPINGS", {}) or {}).get("latent_minimaxH3_scale")
    if cls is None:
        raise RuntimeError("未找到 latent_minimaxH3_scale。请确认已安装 ComfyUI-Apt_Preset。")
    out = _unwrap(cls().execute(latent, model_name, float(scale)))
    if not isinstance(out, dict) or "samples" not in out:
        raise RuntimeError(f"latent 放大返回异常: {type(out)}")
    return out


def _fit_audio(audio: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if audio.shape == reference.shape:
        return audio.to(device=reference.device, dtype=reference.dtype)
    if audio.ndim != reference.ndim:
        raise RuntimeError(
            f"空间二采：音频 latent 维度对不上 {tuple(audio.shape)} / {tuple(reference.shape)}"
        )
    dims = [i for i in range(reference.ndim) if reference.shape[i] != audio.shape[i]]
    if len(dims) != 1 or dims[0] < 2:
        raise RuntimeError(
            f"空间二采：音频 latent 无法对齐 {tuple(audio.shape)} → {tuple(reference.shape)}"
        )
    dim = dims[0]
    cur = int(audio.shape[dim])
    need = int(reference.shape[dim])
    if cur > need:
        audio = audio.narrow(dim, 0, need)
    elif cur < need:
        pad = [0, 0] * audio.ndim
        # F.pad 从最后一维往前写
        pad_at = (audio.ndim - 1 - dim) * 2
        pad[pad_at + 1] = need - cur
        audio = torch.nn.functional.pad(audio, pad)
    return audio.to(device=reference.device, dtype=reference.dtype).contiguous()


def _extract_video_mask(noise_mask):
    """续接硬拷的掩码可能是单路 [B,1,T,H,W]，也可能是音画 Nested。"""
    if noise_mask is None:
        return None
    parts = _nested_parts(noise_mask)
    if parts and isinstance(parts[0], torch.Tensor) and parts[0].ndim == 5:
        return parts[0]
    if isinstance(noise_mask, torch.Tensor) and noise_mask.ndim == 5:
        return noise_mask
    return None


def _resize_video_mask(mask: torch.Tensor, video: torch.Tensor):
    """只改空间尺寸，时间步保持不变。0/1 掩码用 nearest，避免把硬锁插成小数。"""
    if mask is None or not isinstance(mask, torch.Tensor) or mask.ndim != 5:
        return None
    if video.ndim != 5:
        return None
    b, _c, t, h, w = (int(video.shape[0]), int(video.shape[1]), int(video.shape[2]),
                       int(video.shape[-2]), int(video.shape[-1]))
    mb, mc, mt, mh, mw = (int(mask.shape[0]), int(mask.shape[1]), int(mask.shape[2]),
                          int(mask.shape[-2]), int(mask.shape[-1]))
    out = mask.float()
    if (mh, mw) != (h, w):
        flat = out.reshape(mb * mt, mc, mh, mw)
        flat = torch.nn.functional.interpolate(flat, size=(h, w), mode="nearest")
        out = flat.reshape(mb, mc, mt, h, w)
    if mt != t:
        if mt > t:
            out = out[:, :, :t]
        else:
            pad = torch.ones(
                (mb, out.shape[1], t - mt, h, w),
                dtype=out.dtype,
                device=out.device,
            )
            out = torch.cat([out, pad], dim=2)
    if out.shape[1] != 1:
        out = out[:, :1]
    if int(out.shape[0]) != b:
        if int(out.shape[0]) == 1 and b > 1:
            out = out.expand(b, -1, -1, -1, -1).contiguous()
        else:
            return None
    return out.to(device=video.device, dtype=torch.float32).contiguous()


def _locked_prefix_len(mask: torch.Tensor, thresh: float = 0.05) -> int:
    if mask is None or not isinstance(mask, torch.Tensor) or mask.ndim != 5:
        return 0
    t = int(mask.shape[2])
    scores = mask.reshape(mask.shape[0], mask.shape[1], t, -1).mean(dim=(0, 1, 3))
    n = 0
    for i in range(t):
        if float(scores[i]) <= thresh:
            n += 1
        else:
            break
    return n


def _restore_locked_prefix(refined: dict, src_video: torch.Tensor, prefix_len: int) -> dict:
    """二采即使没遵守掩码，也把重叠区视频 token 钉回放大后、尚未重绘的硬拷。"""
    if prefix_len <= 0 or not isinstance(refined, dict) or "samples" not in refined:
        return refined
    parts = _nested_parts(refined["samples"])
    if not parts or not isinstance(parts[0], torch.Tensor):
        return refined
    rv = parts[0]
    if rv.shape != src_video.shape:
        log.warning(
            "[Lazy空间] 二采后钉回重叠失败：形状 %s ≠ %s",
            tuple(rv.shape),
            tuple(src_video.shape),
        )
        return refined
    n = min(int(prefix_len), int(rv.shape[2]))
    if n <= 0:
        return refined
    out_v = rv.clone()
    out_v[:, :, :n] = src_video[:, :, :n]
    import comfy.nested_tensor as nt
    out = dict(refined)
    if len(parts) >= 2:
        out["samples"] = nt.NestedTensor((out_v.contiguous(), parts[1]))
    else:
        out["samples"] = out_v.contiguous()
    return out


def _pack_locked(video: torch.Tensor, audio: torch.Tensor, base: dict, video_mask=None) -> dict:
    import comfy.nested_tensor as nt

    out = dict(base)
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = nt.NestedTensor((video, audio))
    if video_mask is None:
        vmask = torch.ones_like(video)
    else:
        vmask = video_mask
    out["noise_mask"] = nt.NestedTensor((
        vmask,
        torch.zeros_like(audio),
    ))
    return out


def _lock_src_video(lock_src):
    """上一段二采 stash（video 键）或 Nested latent。"""
    if lock_src is None:
        return None
    if isinstance(lock_src, dict):
        video = lock_src.get("video")
        if isinstance(video, torch.Tensor) and video.ndim == 5:
            return video
        if "samples" in lock_src:
            parts = _nested_parts(lock_src.get("samples"))
            if parts and isinstance(parts[0], torch.Tensor) and parts[0].ndim == 5:
                return parts[0]
    return None


def _apply_prev_spatial_prefix(video: torch.Tensor, lock_src, lock_n: int) -> tuple:
    """把重叠前缀换成上一段已经二采过的成片尾部，而不是刚放大的一采硬拷。"""
    src = _lock_src_video(lock_src)
    n = int(lock_n or 0)
    if src is None or n <= 0 or not isinstance(video, torch.Tensor) or video.ndim != 5:
        return video, 0
    n = min(n, int(src.shape[2]), int(video.shape[2]))
    if n <= 0:
        return video, 0
    if tuple(src.shape[:2]) != tuple(video.shape[:2]) or tuple(src.shape[-2:]) != tuple(video.shape[-2:]):
        log.warning(
            "[Lazy空间] 上一段二采尾部形状 %s 与本段放大后 %s 不一致，重叠仍用放大一采",
            tuple(src.shape),
            tuple(video.shape),
        )
        return video, 0
    out = video.clone()
    out[:, :, :n] = src[:, :, -n:].to(device=video.device, dtype=video.dtype)
    return out.contiguous(), n


def prepare_spatial_lock_src(latent, drop_frames: int = 0, content_frames: int = 0):
    """二采结束后，裁出下一段锁定要用的成片尺寸视频尾（CPU）。"""
    if not isinstance(latent, dict) or "samples" not in latent:
        return None
    parts = _nested_parts(latent.get("samples"))
    if not parts or not isinstance(parts[0], torch.Tensor) or parts[0].ndim != 5:
        return None
    video = parts[0].detach().cpu().contiguous().clone()
    audio = None
    if len(parts) > 1 and isinstance(parts[1], torch.Tensor):
        audio = parts[1].detach().cpu().contiguous().clone()
    drop_frames = max(0, int(drop_frames or 0))
    content_frames = max(0, int(content_frames or 0))

    def _spans(n_tokens: int):
        spans = []
        cursor = 0
        for k in range(max(0, int(n_tokens))):
            step = 1 if (k % 5) == 0 else 4
            spans.append((cursor, cursor + step))
            cursor += step
        return spans, cursor

    def _drop_head(v, a, frames):
        if frames <= 0:
            return v, a
        spans, total = _spans(int(v.shape[2]))
        drop_tokens = 0
        covered = 0
        for start, end in spans:
            if end <= frames:
                drop_tokens += 1
                covered = end
            else:
                break
        if drop_tokens <= 0 or drop_tokens >= int(v.shape[2]):
            return v, a
        v = v[:, :, drop_tokens:].contiguous()
        if isinstance(a, torch.Tensor) and a.ndim >= 1 and covered > 0:
            atok = int(round(float(covered) * 40.0 / 24.0))
            if 0 < atok < int(a.shape[-1]):
                a = a[..., atok:].contiguous()
        return v, a

    def _keep_content(v, a, frames):
        if frames <= 0:
            return v, a
        spans, total = _spans(int(v.shape[2]))
        tail_drop = int(total) - int(frames)
        if tail_drop <= 0 or not spans:
            return v, a
        kept_end = int(total) - int(tail_drop)
        keep_tokens = 0
        covered = 0
        for start, end in spans:
            if start >= kept_end:
                break
            keep_tokens += 1
            covered = end
        if keep_tokens < 1 or keep_tokens >= int(v.shape[2]):
            return v, a
        v = v[:, :, :keep_tokens].contiguous()
        if isinstance(a, torch.Tensor) and int(a.shape[-1]) > 0 and covered > 0:
            atok = int(round(float(covered) * 40.0 / 24.0))
            atok = max(1, min(int(a.shape[-1]), atok))
            if atok < int(a.shape[-1]):
                a = a[..., :atok].contiguous()
        return v, a

    # 续接像素会留下 1 帧重叠，token 仍按完整 22 帧（7 步）裁掉头，再把尾裁回成片时长
    video, audio = _drop_head(video, audio, drop_frames)
    video, audio = _keep_content(video, audio, content_frames)
    out = {"video": video}
    if isinstance(audio, torch.Tensor):
        out["audio"] = audio
    return out


def _force_packed_prefix(packed, latent_shapes, lock_video, lock_n):
    if packed is None or not latent_shapes or lock_video is None or int(lock_n or 0) <= 0:
        return packed
    try:
        import comfy.utils as utils
        parts = list(utils.unpack_latents(packed, latent_shapes))
        if not parts or not isinstance(parts[0], torch.Tensor) or parts[0].ndim != 5:
            return packed
        v = parts[0]
        n = min(int(lock_n), int(v.shape[2]), int(lock_video.shape[2]))
        if n <= 0:
            return packed
        if tuple(v.shape[-2:]) != tuple(lock_video.shape[-2:]) or int(v.shape[1]) != int(lock_video.shape[1]):
            return packed
        v = v.clone()
        v[:, :, :n] = lock_video[:, :, :n].to(device=v.device, dtype=v.dtype)
        parts[0] = v
        out, _ = utils.pack_latents(parts)
        return out
    except Exception:
        return packed


@contextmanager
def _prefix_lock_every_step(lock_video, lock_n):
    """加速 guider 路径即使掩码没对齐，也在每步把重叠 token 钉回。"""
    if lock_video is None or int(lock_n or 0) <= 0:
        yield
        return
    try:
        import comfy.samplers as samplers
    except Exception:
        yield
        return
    orig = samplers.KSamplerX0Inpaint.__call__
    lock_n = int(lock_n)
    lock = lock_video.detach().contiguous()
    hooked = {"n": 0}

    def _shapes(self):
        inner = getattr(self, "inner_model", None)
        for obj in (inner, getattr(inner, "inner_model", None), getattr(inner, "model", None)):
            if obj is None:
                continue
            shapes = getattr(obj, "latent_shapes", None)
            if shapes:
                return shapes
        return None

    def _call(self, x, sigma, denoise_mask, model_options={}, seed=None):
        shapes = _shapes(self)
        if shapes is not None:
            x = _force_packed_prefix(x, shapes, lock, lock_n)
        out = orig(self, x, sigma, denoise_mask, model_options, seed)
        if shapes is not None:
            out = _force_packed_prefix(out, shapes, lock, lock_n)
            hooked["n"] += 1
        return out

    samplers.KSamplerX0Inpaint.__call__ = _call
    try:
        yield hooked
    finally:
        samplers.KSamplerX0Inpaint.__call__ = orig
        if hooked["n"]:
            log.info("[Lazy空间] 二采采样已逐步钉住重叠前缀 token=%d 次=%d", lock_n, hooked["n"])


def second_pass_spatial(pass1_latent, cfg: dict, model, build_cond, run_sample, lock_src=None):
    """
    放大视频 latent，按放大后的尺寸重做条件，短二采。
    音频沿用一采并锁住。不在这里做运动续接。
    build_cond(w, h) -> (positive, latent)
    run_sample(model, positive, latent, steps, denoise) -> latent
    """
    if not isinstance(pass1_latent, dict) or "samples" not in pass1_latent:
        raise RuntimeError("空间二采：一采 latent 无效")
    # 续接硬拷的 noise_mask 是一采尺寸，且常常不是音画两路 Nested。
    # latent_minimaxH3_scale → LTXVSeparateAVLatent 会做 noise_mask.unbind()[1]，
    # 单路掩码会直接报 tuple index out of range。先摘下掩码再放大，放大后把
    # 视频硬锁（mask=0 的前缀）nearest 到成片尺寸，二采时钉住重叠，结束后再钉回。
    pass1_latent = dict(pass1_latent)
    orig_mask = pass1_latent.pop("noise_mask", None)
    if orig_mask is not None:
        log.info("[Lazy空间] 二采前已摘下一采/续接 noise_mask，放大后再按成片尺寸加回硬锁")
    name = ensure_upscaler_file(cfg)
    scale = float(cfg.get("放大倍数", 2.0))
    up = _upscale_av(pass1_latent, name, scale)
    _, _, video = _video_hw(up["samples"])
    pixel_h = int(video.shape[-2]) * 16
    pixel_w = int(video.shape[-1]) * 16
    _unload_loaded_models()
    positive, fresh = build_cond(pixel_w, pixel_h)
    if not isinstance(fresh, dict) or "samples" not in fresh:
        raise RuntimeError("空间二采：高分条件没有 latent")
    _, _, fresh_video = _video_hw(fresh["samples"])
    if tuple(fresh_video.shape[-2:]) != tuple(video.shape[-2:]):
        raise RuntimeError(
            f"空间二采：放大后空间 {tuple(video.shape)} 与条件 {tuple(fresh_video.shape)} 不一致"
        )
    up_parts = _nested_parts(up["samples"])
    fresh_parts = _nested_parts(fresh["samples"])
    if len(up_parts) < 2 or len(fresh_parts) < 2:
        raise RuntimeError("空间二采：音画 latent 不完整，已停止以免声崩")
    audio = _fit_audio(up_parts[1], fresh_parts[1])
    audio = audio.to(device=video.device, dtype=video.dtype)
    video = video.contiguous()
    audio = audio.contiguous()
    video_mask = _resize_video_mask(_extract_video_mask(orig_mask), video)
    lock_n = _locked_prefix_len(video_mask) if video_mask is not None else 0
    video, copied = _apply_prev_spatial_prefix(video, lock_src, lock_n)
    if copied > 0:
        log.info("[Lazy空间] 重叠已换成上一段二采尾部 token=%d", copied)
    merged = _pack_locked(video, audio, fresh, video_mask=video_mask)
    steps = int(cfg.get("二采步数", 4))
    denoise = float(cfg.get("重绘幅度", 0.40))
    log.info(
        "[Lazy空间] 二采 %sx%s 步数=%d 重绘=%.2f 模型=%s 重叠硬锁token=%d",
        pixel_w,
        pixel_h,
        steps,
        denoise,
        os.path.basename(name),
        lock_n,
    )
    _unload_loaded_models()
    with _prefix_lock_every_step(video if lock_n > 0 else None, lock_n):
        refined = run_sample(model, positive, merged, steps, denoise)
    if lock_n > 0:
        refined = _restore_locked_prefix(refined, video, lock_n)
        log.info("[Lazy空间] 二采后已钉回重叠前缀 %d 个视频 token", lock_n)
    try:
        import comfy.model_management

        comfy.model_management.soft_empty_cache()
    except Exception:
        pass
    return refined


class LazyH3Spatial:
    """配置包。接到 Lazy H3 逐段生成的「空间」。"""

    @classmethod
    def INPUT_TYPES(cls):
        models = _upscale_names()
        return {
            "required": {
                "启用": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "是否启用。",
                }),
                "放大倍数": ("FLOAT", {
                    "default": 2.0, "min": 1.0, "max": 2.5, "step": 0.1,
                    "tooltip": "放大倍数。",
                }),
                "二采步数": ("INT", {
                    "default": 4, "min": 1, "max": 20, "step": 1,
                    "tooltip": "采样步数。",
                }),
                "重绘幅度": ("FLOAT", {
                    "default": 0.40, "min": 0.05, "max": 0.95, "step": 0.05,
                    "tooltip": "重绘幅度。",
                }),
                "放大模型": (models, {
                    "default": models[0],
                    "tooltip": "放大模型。",
                }),
                "自动": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "是否自动。",
                }),
            },
        }

    RETURN_TYPES = (LAZY_H3_SPATIAL_CFG,)
    RETURN_NAMES = ("配置包",)
    FUNCTION = "run"
    CATEGORY = "Lazy/H3"
    DESCRIPTION = "Lazy 空间二采"

    def run(self, **kwargs):
        return (build_spatial_cfg(kwargs),)


NODE_CLASS_MAPPINGS = {
    "LazyH3Spatial": LazyH3Spatial,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LazyH3Spatial": "Lazy 空间二采",
}
