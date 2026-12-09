"""
Lazy H3 逐段生成：按 H3_GUIDE_DATA 分模式调用原生 MiniMaxH3ImageToVideo（fl2va）。
参考生 ref 需 ref2va 模型，本节点在 mode=ref 时尝试 MiniMaxH3ReferenceToVideo。
"""
from __future__ import annotations

import gc
import json
import logging
import math
import os
import re
import sys
import shutil
import subprocess
import tempfile
import time
import wave

import torch
import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.sd
import comfy.utils
import latent_preview

from .lazy_h3_common import (
    H3_FPS_DEFAULT,
    H3_MAX_SECONDS,
    H3_MODE_REF,
    H3_MODE_STORYBOARD,
    call_node_function,
    cat_audio,
    empty_audio,
    h3_frames_to_seconds,
    h3_max_frames,
    h3_plan_lengths,
    h3_snap_length,
    h3_snap_nearest,
    h3_split_exact,
    h3_snap_report,
    infer_segment_mode,
    last_frame,
    last_n_frames,
    normalize_workspace_mode,
    resolve_h3_node,
    tensor_has_image,
)
from .lazy_upscale_rife import LAZY_UPSCALE_CFG, apply_upscale_rife_cfg
from .lazy_face_refine import LAZY_FACE_REFINE_CFG, apply_face_refine_cfg
from .lazy_h3_spatial import (
    LAZY_H3_SPATIAL_CFG,
    ensure_upscaler_file,
    first_pass_size,
    normalize_spatial_cfg,
    prepare_spatial_lock_src,
    second_pass_spatial,
)
from .wan_director import _resize_image, _normalize_resize_method

import folder_paths

log = logging.getLogger(__name__)

_H3_GLOBAL_NO_SUB = "No text anywhere in the frame. No Chinese characters. No subtitles."
_H3_SHOT_NO_SUB = "No subtitles, no captions, no on-screen text."
_SHOT_MARK_RE = re.compile(r"\[Shot[^\]]*\]", re.I)


def _guide_no_subtitles(guide) -> bool:
    if not isinstance(guide, dict):
        return False
    raw = guide.get("timeline_data")
    data = raw if isinstance(raw, dict) else None
    if data is None and isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
        except Exception:
            data = None
    if isinstance(data, dict) and data.get("h3NoSubtitles"):
        return True
    return bool(guide.get("h3NoSubtitles"))


def _with_no_subtitles(text: str) -> str:
    """勾选后：每个镜头标记后还没有无字幕句，就补一句。"""
    src = text or ""
    marks = list(_SHOT_MARK_RE.finditer(src))
    if not marks:
        return src
    phrase = _H3_SHOT_NO_SUB
    low = phrase.lower()
    out = []
    pos = 0
    for i, m in enumerate(marks):
        out.append(src[pos:m.end()])
        end = marks[i + 1].start() if i + 1 < len(marks) else len(src)
        body = src[m.end():end]
        if low not in body.lower():
            if body[:1] in ("", " ", "\n", "\t"):
                out.append(" " + phrase)
            else:
                out.append(" " + phrase + " ")
        out.append(body)
        pos = end
    return "".join(out)


def _lift_global_no_subtitle(text: str):
    """取出全局去字幕句。不勾选时不要调用。"""
    src = text or ""
    idx = src.find(_H3_GLOBAL_NO_SUB)
    if idx < 0:
        return src, ""
    rest = src[:idx] + src[idx + len(_H3_GLOBAL_NO_SUB):]
    if idx > 0 and idx < len(rest) and rest[idx - 1] == "\n" and rest[idx] == "\n":
        rest = rest[:idx] + rest[idx + 1:]
    return rest.strip(), _H3_GLOBAL_NO_SUB


def _lora_combo_list():
    try:
        names = list(folder_paths.get_filename_list("loras") or [])
    except Exception:
        names = []
    pref = [
        x
        for x in names
        if any(k in x.lower() for k in ("turbo", "4step", "lightx2v", "lightx", "h3"))
    ]
    rest = [x for x in names if x not in pref]
    return ["none"] + pref + rest


def _apply_model_lora(model, lora_name: str, strength: float, tag: str = ""):
    """仅模型 LoRA（对齐 LoraLoaderModelOnly）。"""
    if model is None:
        return None
    if not lora_name or str(lora_name) in ("none", "None", ""):
        return model
    strength = float(strength)
    if abs(strength) < 1e-8:
        return model
    path = folder_paths.get_full_path("loras", str(lora_name))
    if not path:
        raise FileNotFoundError(f"找不到加速 LoRA: {lora_name}")
    lora = comfy.utils.load_torch_file(path, safe_load=True)
    model_lora, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0.0)
    side = f"({tag}) " if tag else ""
    log.info("[LazyH3] 已挂加速 LoRA %s: %s @ %.3f", side, lora_name, strength)
    return model_lora


def _normalize_accel_inputs(accel, lora, strength, tag="加速"):
    """清洗一套加速开关、LoRA 和强度。tag 只写进日志。"""
    on = bool(accel)
    if lora is None:
        lora = "none"
    lora = str(lora).strip() or "none"
    try:
        strength = float(strength) if strength is not None else 0.75
    except Exception:
        strength = 0.75
    if lora not in ("none", "None", ""):
        try:
            float(lora)
            log.warning(
                "[LazyH3] %sLoRA 值异常「%s」（像是偏移数值），已忽略并改 none。请重选 LoRA。",
                tag,
                lora,
            )
            lora = "none"
        except Exception:
            pass
    if abs(strength) > 99.0:
        log.warning(
            "[LazyH3] %sLoRA强度=%.3f 异常（有效约 -99～99），已改 0.75。",
            tag,
            strength,
        )
        strength = 0.75
    if on and str(lora) in ("none", "None", ""):
        candidates = [x for x in _lora_combo_list() if x not in ("none", "None", "")]
        auto = next(
            (
                x
                for x in candidates
                if any(k in x.lower() for k in ("turbo", "4step", "lightx2v", "lightx"))
            ),
            None,
        )
        if auto:
            lora = auto
            log.info("[LazyH3] %sLoRA=none，自动选用: %s", tag, lora)
        else:
            log.warning(
                "[LazyH3] %s已开但未找到 turbo/lightx2v LoRA。"
                "请放到 models/loras 并在「%sLoRA」选择。",
                tag,
                tag,
            )
    return on, lora, strength


def _lora_kind(name: str) -> str:
    """turbo LoRA 家族：lightx2v / larry / generic。"""
    n = (name or "").lower().replace("\\", "/")
    if any(k in n for k in ("lightx2v", "lightx", "lx2v")):
        return "lightx2v"
    if any(k in n for k in ("larry", "ckpt500", "ckpt850", "step600", "v4_step", "turbo_4step")):
        return "larry"
    if any(k in n for k in ("turbo", "4step")):
        return "generic"
    return "unknown"


def _accel_pick_sampler(preferred: str, kind: str) -> str:
    """加速采样器：lightx2v 社区更认 er_sde；其它用 res_multistep。"""
    names = list(comfy.samplers.KSampler.SAMPLERS)
    # 已选高级采样器则尊重（非默认类）
    advanced = {"er_sde", "dpmpp_2m", "dpmpp_sde", "dpmpp_2m_sde", "uni_pc", "heun"}
    if preferred in names and preferred in advanced:
        return preferred
    if kind == "lightx2v" and "er_sde" in names:
        return "er_sde"
    if "res_multistep" in names:
        return "res_multistep"
    if preferred in names:
        return preferred
    return names[0] if names else "euler"


def _encode_clip_text(clip, text: str):
    """CLIP 文本 → conditioning。"""
    if clip is None:
        return None
    text = (text or "").strip()
    if not text:
        return None
    try:
        tokens = clip.tokenize(text)
        return clip.encode_from_tokens_scheduled(tokens)
    except Exception:
        try:
            return clip.encode(text)
        except Exception as e:
            log.warning("[LazyH3] CLIP 编码失败: %s", e)
            return None


def _apply_sigma_shift(model, shift_video: float = 12.0, shift_audio: float = 3.0):
    """官方 MiniMaxH3SigmaShift。"""
    if model is None:
        return model
    node = resolve_h3_node("MiniMaxH3SigmaShift")
    if node is None:
        log.warning("[LazyH3] 无 MiniMaxH3SigmaShift，跳过调度偏移")
        return model
    try:
        out = call_node_function(
            node, model=model, shift_video=float(shift_video), shift_audio=float(shift_audio)
        )
        args = _as_output_list(out)
        if args:
            return args[0]
    except Exception as e:
        log.warning("[LazyH3] SigmaShift 失败: %s", e)
    return model


def _is_comfy_nested(x) -> bool:
    """comfy.nested_tensor.NestedTensor（音画打包 latent）。"""
    if x is None or isinstance(x, torch.Tensor):
        return False
    return type(x).__name__ == "NestedTensor" or (
        getattr(x, "is_nested", False) and hasattr(x, "tensors")
    )


def _nested_parts(x):
    """NestedTensor → [tensor, ...]；普通 Tensor → [tensor]。"""
    if x is None:
        return []
    if _is_comfy_nested(x):
        try:
            return list(x.tensors)
        except Exception:
            try:
                return list(x.unbind())
            except Exception:
                return []
    if isinstance(x, torch.Tensor):
        return [x]
    if getattr(x, "is_nested", False):
        try:
            return list(x.unbind())
        except Exception:
            pass
    return []


def _pick_video_latent(samples):
    """从 NestedTensor / Tensor 中取视频 latent（优先 5D）。"""
    parts = _nested_parts(samples)
    if not parts:
        raise TypeError(f"无法从 samples 取出视频 latent: {type(samples)}")
    for p in parts:
        if isinstance(p, torch.Tensor) and p.ndim == 5:
            return p
    for p in parts:
        if isinstance(p, torch.Tensor) and p.ndim >= 4:
            return p
    p0 = parts[0]
    if not isinstance(p0, torch.Tensor):
        raise TypeError(f"视频 latent 非 Tensor: {type(p0)}")
    return p0


def _pick_audio_latent(samples):
    """从 NestedTensor 取音频分量（通常为第 2 个）；无则 None。"""
    parts = _nested_parts(samples)
    if len(parts) >= 2 and isinstance(parts[1], torch.Tensor):
        return parts[1]
    return None


def _find_end_image(segs: list, j: int, link: str, current_has_start: bool):
    """
    查找本段尾帧图 → (image_or_None, segment_index_or_-1)。
    - 图段：不跨文字，仅下一段直接是图
    - 文字段：沿 ⇄ 链找下一张图
    """
    if link != "flf":
        return None, -1
    n = len(segs)
    if j + 1 >= n:
        return None, -1

    if current_has_start:
        nxt = segs[j + 1]
        if tensor_has_image(nxt.get("image")):
            return nxt["image"], j + 1
        return None, -1

    k = j + 1
    while k < n:
        if tensor_has_image(segs[k].get("image")):
            return segs[k]["image"], k
        k_link = segs[k].get("link", "flf")
        if k_link not in ("flf", "cut"):
            k_link = "flf"
        if k_link == "cut":
            break
        k += 1
    return None, -1


def _as_latent_dict(latent):
    """统一成 dict，保留 NestedTensor（采样需要）；解码时再拆分量。"""
    if latent is None:
        raise ValueError("latent 为空")
    if isinstance(latent, dict):
        if "samples" not in latent:
            raise ValueError("latent 缺少 samples")
        return dict(latent)
    if _is_comfy_nested(latent) or isinstance(latent, torch.Tensor):
        return {"samples": latent}
    try:
        args = _as_output_list(latent)
        if args and isinstance(args[0], dict):
            return _as_latent_dict(args[0])
        if args:
            return {"samples": args[0]}
    except Exception:
        pass
    raise TypeError(f"无法识别的 latent 类型: {type(latent)}")


def _unwrap_node_out(out):
    """解开 Comfy v3 NodeOutput / tuple，拿到真实对象。"""
    if out is None:
        return None
    # io.NodeOutput / 类似包装
    for attr in ("args", "result", "outputs", "data"):
        if hasattr(out, attr):
            try:
                val = getattr(out, attr)
                if val is None:
                    continue
                if isinstance(val, dict):
                    # 取第一个值
                    for v in val.values():
                        return _unwrap_node_out(v)
                if isinstance(val, (tuple, list)) and len(val) > 0:
                    return _unwrap_node_out(val[0])
                if val is not out:
                    return _unwrap_node_out(val)
            except Exception:
                pass
    if isinstance(out, (tuple, list)):
        return _unwrap_node_out(out[0]) if out else None
    return out


def _pin_sampling_model(model, positive):
    """
    动态显存模型遇到带钩子的条件时，官方每次都会克隆一份完整模型。
    克隆用完补丁对象被回收，权重还挂在显存里，free_memory 会把它当成泄漏跳过。
    整次生成只留一份，后面才能卸。
    """
    if model is None:
        return model
    kept = getattr(model, "_lazy_sampling_delegate", None)
    if kept is not None:
        return kept
    try:
        import comfy.sampler_helpers as sh

        dynamic = bool(getattr(model, "is_dynamic", lambda: False)())
        if dynamic and sh.cond_has_hooks(positive):
            kept = model.get_non_dynamic_delegate()
            model._lazy_sampling_delegate = kept
            log.info("[LazyH3] 采样模型只保留一份，段间可以卸载")
            return kept
    except Exception as e:
        log.warning("[LazyH3] 采样模型委托跳过: %s", e)
    return model


def _remember_sampling_model(model, guider):
    """set_conds 若又换了一份克隆，抓住它，避免下一段再克隆。"""
    patched = getattr(guider, "model_patcher", None)
    if patched is None or patched is model:
        return
    try:
        setattr(model, "_lazy_sampling_delegate", patched)
        parent = getattr(patched, "parent", None)
        if parent is not None and parent is not model:
            setattr(parent, "_lazy_sampling_delegate", patched)
    except Exception:
        pass


def _reap_dead_models():
    """补丁对象已经没了、权重还在的模型，搬回内存。活着的模型不动。"""
    try:
        import comfy.model_management as mm
    except Exception:
        return 0
    gc.collect()
    live = set()
    for loaded in list(getattr(mm, "current_loaded_models", []) or []):
        try:
            if loaded.model is not None:
                live.add(id(loaded.model.model))
        except Exception:
            pass
    moved = 0
    off = None
    try:
        off = mm.unet_offload_device()
    except Exception:
        off = torch.device("cpu")
    for loaded in list(getattr(mm, "current_loaded_models", []) or []):
        try:
            if not loaded.is_dead():
                continue
            real = loaded.real_model() if loaded.real_model is not None else None
            if real is None or id(real) in live:
                continue
            real.to(off)
            moved += 1
        except Exception:
            pass
    gc.collect()
    try:
        mm.cleanup_models()
    except Exception:
        pass
    try:
        mm.soft_empty_cache()
    except Exception:
        pass
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return moved


def _offload_sampling_models(*models):
    """这段采样结束就把扩散模型卸下。VAE 解码时不再和整份模型叠在显存里。"""
    try:
        import comfy.model_management as mm
    except Exception:
        return
    targets = []
    seen = set()
    for model in models:
        if model is None or id(model) in seen:
            continue
        seen.add(id(model))
        targets.append(model)
        extra = getattr(model, "_lazy_sampling_delegate", None)
        if extra is not None and id(extra) not in seen:
            seen.add(id(extra))
            targets.append(extra)
    target_ids = {id(t) for t in targets}
    unloaded = 0
    for loaded in list(getattr(mm, "current_loaded_models", []) or []):
        try:
            if loaded.model is None or id(loaded.model) not in target_ids:
                continue
            if loaded.model_unload():
                try:
                    mm.current_loaded_models.remove(loaded)
                except ValueError:
                    pass
                unloaded += 1
        except Exception as e:
            log.warning("[LazyH3] 卸载采样模型失败: %s", e)
    moved = _reap_dead_models()
    if unloaded or moved:
        log.info("[LazyH3] 已卸载采样模型 %d，滞留权重 %d", unloaded, moved)


def _make_basic_guider(model, positive):
    """
    与官方 comfy_extras.nodes_custom_sampler.Guider_Basic 完全一致：
    只 set_conds(positive)，不覆盖 predict_noise（否则会破坏 H3 Nested 音画 pack）。
    """
    import importlib

    model = _pin_sampling_model(model, positive)
    for mod_name in (
        "comfy_extras.nodes_custom_sampler",
        "comfy_api.latest._util.nodes_custom_sampler",
    ):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, "Guider_Basic", None)
            if cls is not None:
                guider = cls(model)
                guider.set_conds(positive)
                _remember_sampling_model(model, guider)
                return guider
        except Exception:
            continue

    # 官方 Guider_Basic 源码等价（禁止改 predict_noise）
    class Guider_Basic(comfy.samplers.CFGGuider):
        def set_conds(self, positive_cond):
            self.inner_set_conds({"positive": positive_cond})

    guider = Guider_Basic(model)
    guider.set_conds(positive)
    _remember_sampling_model(model, guider)
    return guider


def _has_native_av_schedule(model) -> bool:
    """True：已挂 ModelSamplingAV（音画双 schedule）。缺则 4 步 turbo 易声崩。"""
    if model is None:
        return False
    try:
        ms = model.get_model_object("model_sampling")
    except Exception:
        ms = None
    if ms is not None:
        if getattr(ms, "audio_shift", None) is not None:
            return True
        try:
            import comfy.model_sampling as msp

            av = getattr(msp, "ModelSamplingAV", None)
            if av is not None and isinstance(ms, av):
                return True
        except Exception:
            pass
    try:
        to = (getattr(model, "model_options", None) or {}).get("transformer_options") or {}
        if "minimax_h3_sigma_shift_video" in to or "minimax_h3_sigma_shift_audio" in to:
            return True
    except Exception:
        pass
    return False


# 固定 10 步调度。只挂在 H3 采样器/调度器选项上，不写入全局列表。
_COBIJADA_SIGMAS = (
    1.0, 0.9882, 0.973, 0.9524, 0.9231, 0.878, 0.8, 0.6316, 0.4737, 0.1579, 0.0,
)


def _h3_sampler_names():
    names = list(comfy.samplers.KSampler.SAMPLERS)
    if "Cobijada" not in names:
        names.append("Cobijada")
    return names


# Beta57：官方 beta 调度，参数固定 alpha=0.5、beta=0.7。只挂在 H3 调度器上。
_BETA57_NAME = "Beta57"


def _h3_scheduler_names():
    names = list(comfy.samplers.KSampler.SCHEDULERS)
    if "Cobijada" not in names:
        names.append("Cobijada")
    if not any(_is_beta57(n) for n in names):
        names.append(_BETA57_NAME)
    return names


def _is_cobijada(name) -> bool:
    return str(name or "").strip() == "Cobijada"


def _is_beta57(name) -> bool:
    return str(name or "").strip().lower() == "beta57"


def _normalize_h3_scheduler(scheduler: str) -> str:
    scheduler = str(scheduler or "").strip() or "simple"
    if _is_beta57(scheduler):
        return _BETA57_NAME
    if _is_cobijada(scheduler) or scheduler in comfy.samplers.KSampler.SCHEDULERS:
        return scheduler
    return "simple"


def _cobijada_sigmas(steps: int, denoise: float = 1.0) -> torch.Tensor:
    """整段用给定数值。重绘幅度小于 1 时只取尾部，长度跟步数走。"""
    values = torch.tensor(_COBIJADA_SIGMAS, dtype=torch.float32)
    try:
        denoise = float(denoise)
    except Exception:
        denoise = 1.0
    if denoise <= 0.0:
        return values.new_empty((0,))
    if denoise >= 0.9999:
        return values
    try:
        steps = max(1, int(steps))
    except Exception:
        steps = max(1, int(values.numel()) - 1)
    n = min(int(values.numel()), steps + 1)
    return values[-n:].contiguous()


def _calc_sigmas(model_for_schedule, scheduler: str, steps: int, denoise: float = 1.0):
    """1:1 等价官方 BasicScheduler.get_sigmas（加速与去噪用同源模型）。"""
    steps = max(1, int(steps))
    denoise = float(denoise)
    try:
        total_steps = steps
        if denoise < 1.0:
            if denoise <= 0.0:
                return torch.FloatTensor([])
            total_steps = int(steps / denoise)
        ms = model_for_schedule.get_model_object("model_sampling")
        if _is_beta57(scheduler):
            sigmas = comfy.samplers.beta_scheduler(ms, total_steps, alpha=0.5, beta=0.7).cpu()
        else:
            sigmas = comfy.samplers.calculate_sigmas(ms, scheduler, total_steps).cpu()
        return sigmas[-(steps + 1) :]
    except Exception as e:
        raise RuntimeError(f"无法计算 sigmas: {e}") from e


def _as_custom_sigmas(sigmas):
    """自定义 SIGMAS 口：接到就用，不接返回 None。"""
    if sigmas is None:
        return None
    try:
        if torch.is_tensor(sigmas):
            t = sigmas.detach().float().reshape(-1).cpu()
        else:
            t = torch.FloatTensor(list(sigmas)).reshape(-1)
    except Exception:
        return None
    if t.numel() < 2:
        return None
    return t


def _assert_nested_av(samples, stage: str):
    """采样后必须仍是音画 Nested（≥2 分量），否则声音必坏。"""
    nested = _is_comfy_nested(samples) or getattr(samples, "is_nested", False)
    parts = _nested_parts(samples)
    if nested and len(parts) >= 2:
        shapes = [tuple(p.shape) if isinstance(p, torch.Tensor) else type(p) for p in parts]
        log.info("[LazyH3] %s NestedAV ok parts=%s shapes=%s", stage, len(parts), shapes)
        return
    if nested and len(parts) < 2:
        raise RuntimeError(
            f"{stage}: Nested 仅 {len(parts)} 分量，音画包损坏，停止以免声崩。"
        )
    # 非 Nested：H3 条件节点应始终产出 Nested；若被拆平则音频丢失
    log.warning(
        "[LazyH3] %s samples 非 Nested type=%s shape=%s — 可能无音频",
        stage,
        type(samples).__name__,
        getattr(samples, "shape", None),
    )


def _run_sampler_guider(
    model,
    positive,
    latent,
    seed: int,
    steps: int,
    sampler_name: str,
    scheduler: str,
    model_for_sigmas=None,
    denoise: float = 1.0,
    sigmas=None,
):
    """
    1:1 对齐官方 SamplerCustomAdvanced + BasicGuider：

      fix_empty_latent_channels(guider.model_patcher, samples, downscale_*)
      noise = prepare_noise(...)   # Nested 分别造噪
      guider.sample(noise, latent_image, sampler, sigmas, ...)

    model_for_sigmas: 与去噪同源（官方 turbo：LoRA+SigmaShift 后同一模型）；None 则用 model。
    关键：须已挂 ModelSamplingAV，且 turbo 音频偏移=6（不是标准 3）。
    """
    use_cobijada = _is_cobijada(sampler_name) or _is_cobijada(scheduler)
    if sampler_name not in comfy.samplers.KSampler.SAMPLERS:
        sampler_name = "res_multistep" if "res_multistep" in comfy.samplers.KSampler.SAMPLERS else "euler"
    scheduler = _normalize_h3_scheduler(scheduler)

    latent = _as_latent_dict(latent)
    latent = dict(latent)
    latent_image = latent["samples"]
    _assert_nested_av(latent_image, "采样前")

    guider = _make_basic_guider(model, positive)
    if not hasattr(guider, "sample") or type(guider).__name__ == "NodeOutput":
        raise RuntimeError(f"引导器无效: {type(guider)}")

    patcher = getattr(guider, "model_patcher", None) or model
    # 缺 ModelSamplingAV → 声崩高发（官方靠 MiniMaxH3SigmaShift / ModelSamplingMiniMaxH3）
    if not _has_native_av_schedule(patcher):
        log.warning(
            "[LazyH3] 去噪模型未检测到 ModelSamplingAV/audio_shift。"
            "请保持「启用调度偏移」=开（视频12/音频3），否则加速 4 步极易声音崩坏。"
        )
    sigma_src = model_for_sigmas if model_for_sigmas is not None else model
    if not _has_native_av_schedule(sigma_src):
        log.warning(
            "[LazyH3] 调度 base 未检测到 ModelSamplingAV — sigmas 可能与官方 H3 不一致。"
        )

    try:
        latent_image = comfy.sample.fix_empty_latent_channels(
            patcher,
            latent_image,
            latent.get("downscale_ratio_spacial", None),
            latent.get("downscale_ratio_temporal", None),
        )
        latent["samples"] = latent_image
    except TypeError:
        try:
            if isinstance(latent_image, torch.Tensor) and not getattr(latent_image, "is_nested", False):
                latent_image = comfy.sample.fix_empty_latent_channels(patcher, latent_image)
                latent["samples"] = latent_image
        except Exception as e:
            log.warning("[LazyH3] fix_empty_latent_channels 跳过: %s", e)
    except Exception as e:
        if not (_is_comfy_nested(latent_image) or getattr(latent_image, "is_nested", False)):
            log.warning("[LazyH3] fix_empty_latent_channels: %s", e)

    custom = _as_custom_sigmas(sigmas)
    used_preset = False
    if custom is None and use_cobijada:
        custom = _cobijada_sigmas(int(steps), float(denoise))
        used_preset = True
    if custom is not None:
        sigmas = custom
        if used_preset:
            log.info("[LazyH3] Cobijada 调度 点数=%d", int(sigmas.numel()))
        else:
            log.info("[LazyH3] 使用自定义调度 点数=%d", int(sigmas.numel()))
    else:
        sigmas = _calc_sigmas(sigma_src, scheduler, int(steps), denoise=float(denoise))
    if sigmas is None or (torch.is_tensor(sigmas) and sigmas.numel() < 2):
        raise RuntimeError(f"sigmas 异常: {type(sigmas)} {getattr(sigmas, 'shape', None)}")

    try:
        sampler = comfy.samplers.sampler_object(sampler_name)
    except Exception as e:
        raise RuntimeError(f"sampler_object({sampler_name}) 失败: {e}") from e

    # 与 Noise_RandomNoise.generate_noise(latent) 一致
    batch_inds = latent.get("batch_index", None)
    try:
        noise = comfy.sample.prepare_noise(latent_image, int(seed), batch_inds)
    except Exception as e:
        raise RuntimeError(
            f"prepare_noise 失败 type={type(latent_image)} nested="
            f"{_is_comfy_nested(latent_image) or getattr(latent_image, 'is_nested', False)}: {e}"
        ) from e

    noise_mask = latent.get("noise_mask", None)
    try:
        n_cb = max(1, int(sigmas.shape[-1]) - 1)
    except Exception:
        n_cb = max(1, int(steps))
    callback = latent_preview.prepare_callback(patcher, n_cb)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

    try:
        samples = guider.sample(
            noise,
            latent_image,
            sampler,
            sigmas,
            denoise_mask=noise_mask,
            callback=callback,
            disable_pbar=disable_pbar,
            seed=int(seed),
        )
    except Exception as e:
        raise RuntimeError(f"guider.sample 失败（H3 音画 Nested）: {e}") from e

    if samples is None:
        raise RuntimeError("guider.sample 返回 None")

    try:
        # 与官方 sample_custom 一致：中间设备 + 中间 dtype（Nested 亦支持 .to）
        samples = samples.to(
            device=comfy.model_management.intermediate_device(),
            dtype=comfy.model_management.intermediate_dtype(),
        )
    except TypeError:
        try:
            samples = samples.to(comfy.model_management.intermediate_device())
        except Exception:
            pass
    except Exception:
        pass

    _assert_nested_av(samples, "采样后")

    out = dict(latent)
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples

    nested = _is_comfy_nested(samples) or getattr(samples, "is_nested", False)
    log.info(
        "[LazyH3] 加速采样成功 steps=%s sampler=%s sched=%s seed=%s nested=%s av=%s guider=%s",
        steps,
        sampler_name,
        scheduler,
        seed,
        nested,
        _has_native_av_schedule(patcher),
        type(guider).__name__,
    )
    return out


def _run_sampler(
    model,
    positive,
    latent,
    seed: int,
    steps: int,
    sampler_name: str,
    scheduler: str,
    cfg: float = 1.0,
    negative=None,
    accel: bool = False,
    model_for_sigmas=None,
    denoise: float = 1.0,
    sigmas=None,
):
    """H3 采样：标准 sample，或加速模式（官方 SCA 内核）。denoise<1 只用于空间二采。"""
    try:
        denoise = float(denoise)
    except Exception:
        denoise = 1.0
    if denoise <= 0.0 or denoise > 1.0:
        denoise = 1.0
    if accel:
        return _run_sampler_guider(
            model,
            positive,
            latent,
            seed,
            steps,
            sampler_name,
            scheduler,
            model_for_sigmas=model_for_sigmas,
            denoise=denoise,
            sigmas=sigmas,
        )

    model = _pin_sampling_model(model, positive)
    use_cobijada = _is_cobijada(sampler_name) or _is_cobijada(scheduler)
    if sampler_name not in comfy.samplers.KSampler.SAMPLERS:
        sampler_name = "res_multistep" if "res_multistep" in comfy.samplers.KSampler.SAMPLERS else "euler"
    scheduler = _normalize_h3_scheduler(scheduler)
    latent = _as_latent_dict(latent)
    latent_image = latent["samples"]
    noise = comfy.sample.prepare_noise(latent_image, seed, None)
    noise_mask = latent.get("noise_mask", None)
    use_sigmas = _as_custom_sigmas(sigmas)
    if use_sigmas is None and use_cobijada:
        use_sigmas = _cobijada_sigmas(int(steps), float(denoise))
        log.info("[LazyH3] Cobijada 调度 点数=%d", int(use_sigmas.numel()))
    elif use_sigmas is None and _is_beta57(scheduler):
        use_sigmas = _calc_sigmas(model, scheduler, int(steps), denoise=float(denoise))
        log.info("[LazyH3] Beta57 调度 点数=%d", int(use_sigmas.numel()))
    cb_steps = int(steps)
    if use_sigmas is not None and int(use_sigmas.numel()) >= 2:
        cb_steps = max(1, int(use_sigmas.numel()) - 1)
    callback = latent_preview.prepare_callback(model, cb_steps)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    neg = negative if negative is not None else positive
    try:
        if isinstance(latent_image, torch.Tensor) and not getattr(latent_image, "is_nested", False):
            latent_image = comfy.sample.fix_empty_latent_channels(model, latent_image)
    except Exception as e:
        log.warning("[LazyH3] fix_empty_latent_channels 跳过: %s", e)
    samples = comfy.sample.sample(
        model,
        noise,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        neg,
        latent_image,
        denoise=denoise,
        disable_noise=False,
        start_step=None,
        last_step=None,
        force_full_denoise=True,
        noise_mask=noise_mask,
        callback=callback,
        disable_pbar=disable_pbar,
        seed=seed,
        sigmas=use_sigmas,
    )
    out = dict(latent)
    out["samples"] = samples
    return out


def _frames_from_vae_out(frames) -> torch.Tensor:
    if _is_comfy_nested(frames):
        # 取第一个可成像分量
        frames = _pick_video_latent(frames)
    if not isinstance(frames, torch.Tensor):
        raise TypeError(f"VAE 解码结果非 Tensor: {type(frames)}")
    frames = frames.detach().float()
    # H3 像素常为 [-1,1]
    if float(frames.min()) < -0.01:
        frames = (frames + 1.0) * 0.5
    if frames.ndim == 5:
        if frames.shape[1] in (1, 3, 4) and frames.shape[-1] not in (1, 3, 4):
            frames = frames.permute(0, 2, 3, 4, 1).contiguous()
        b, t, h, w, c = frames.shape[0], frames.shape[1], frames.shape[2], frames.shape[3], frames.shape[4]
        frames = frames.reshape(b * t, h, w, c)
    elif frames.ndim == 4 and frames.shape[1] in (1, 3, 4) and frames.shape[-1] not in (1, 3, 4):
        frames = frames.permute(0, 2, 3, 1).contiguous()
    if frames.shape[-1] > 3:
        frames = frames[..., :3]
    return frames.cpu().clamp(0, 1).contiguous()


def _decode_video(vae, latent) -> torch.Tensor:
    latent = _as_latent_dict(latent)
    samples = latent["samples"]
    video_z = _pick_video_latent(samples)

    frames = None
    # 用「仅视频」的 latent dict 调 VAEDecode
    vid_latent = dict(latent)
    vid_latent["samples"] = video_z

    node = resolve_h3_node("VAEDecode")
    if node is not None:
        try:
            out = call_node_function(node, samples=vid_latent, vae=vae)
            args = _as_output_list(out)
            if args:
                frames = args[0]
        except Exception as e:
            log.warning("[LazyH3] VAEDecode 节点失败，回退 vae.decode: %s", e)

    if frames is None:
        frames = vae.decode(video_z)

    return _frames_from_vae_out(frames)


def _audio_vae_sr(audio_vae, default: int = 32000) -> int:
    """H3 音频 VAE 采样率（官方 32000）。"""
    if audio_vae is None:
        return default
    return int(
        getattr(audio_vae, "audio_sample_rate_output", None)
        or getattr(audio_vae, "audio_sample_rate", None)
        or default
    )


def _normalize_waveform(w: torch.Tensor) -> torch.Tensor:
    """统一成 Comfy AUDIO：[B, C, T]，立体声优先。"""
    if not isinstance(w, torch.Tensor):
        raise TypeError(f"waveform 非 Tensor: {type(w)}")
    w = w.detach().float().cpu()
    if w.ndim == 1:
        w = w.view(1, 1, -1)
    elif w.ndim == 2:
        # [C,T] 或 [T,C]
        if w.shape[0] in (1, 2) and w.shape[1] > 8:
            w = w.unsqueeze(0)
        elif w.shape[1] in (1, 2) and w.shape[0] > 8:
            w = w.unsqueeze(0).movedim(-1, 1)
        else:
            w = w.unsqueeze(0)
    elif w.ndim == 3:
        # 官方 VAE 包装输出常为 [B, T, C]，需 movedim → [B, C, T]
        b, a, c = w.shape
        if c in (1, 2) and a > 8 and a > c:
            w = w.movedim(-1, 1)
        elif a in (1, 2):
            pass  # 已是 [B, C, T]
        elif c > 2 and a > 2:
            # 启发式：时间维通常更长
            if a > c:
                w = w.movedim(-1, 1)
    else:
        raise TypeError(f"waveform 维度异常: {tuple(w.shape)}")

    if w.shape[0] > 1:
        w = w[:1]
    if w.shape[1] == 1:
        w = w.repeat(1, 2, 1)
    elif w.shape[1] > 2:
        w = w[:, :2, :]
    return w.contiguous()


def _repair_turbo_waveform(w: torch.Tensor) -> torch.Tensor:
    """
    加速/turbo 音频后处理（不改变语义，只减轻常见崩坏表现）：
    - 去直流
    - 左右声道 RMS 轻平衡（turbo 常见左右跳动）
    - 软峰值限制，避免数字削波毛刺
    """
    if not isinstance(w, torch.Tensor) or w.numel() == 0:
        return w
    w = w.float()
    w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    # 去直流
    try:
        w = w - w.mean(dim=-1, keepdim=True)
    except Exception:
        pass
    # 立体声平衡
    try:
        if w.ndim == 3 and w.shape[1] == 2:
            l = w[:, 0:1, :]
            r = w[:, 1:2, :]
            rl = float(l.pow(2).mean().sqrt().clamp(min=1e-8))
            rr = float(r.pow(2).mean().sqrt().clamp(min=1e-8))
            # 仅当严重失衡时拉平（避免抹掉正常声像）
            ratio = max(rl, rr) / max(min(rl, rr), 1e-8)
            if ratio > 1.8:
                target = (rl + rr) * 0.5
                w = torch.cat([l * (target / rl), r * (target / rr)], dim=1)
    except Exception:
        pass
    # 软限幅
    try:
        peak = float(w.abs().max())
        if peak > 0.98:
            w = w * (0.95 / peak)
        # tanh 软膝，压高频毛刺感
        w = torch.tanh(w * 1.05) / math.tanh(1.05)
    except Exception:
        pass
    return w.contiguous()


def _finalize_audio_dict(audio: dict, audio_vae=None, apply_gain: bool = False, turbo_repair: bool = False) -> dict:
    """校验并规范 AUDIO 字典；近静音打日志。"""
    if not isinstance(audio, dict) or "waveform" not in audio:
        raise TypeError(f"无效 AUDIO: {type(audio)}")
    w = _normalize_waveform(audio["waveform"])
    sr = int(audio.get("sample_rate") or _audio_vae_sr(audio_vae) or 32000)
    # 与官方 VAEDecodeAudio 一致的音量归一（官方节点已做时勿重复）
    if apply_gain:
        try:
            std = torch.std(w, dim=[1, 2], keepdim=True) * 5.0
            std = torch.clamp(std, min=1.0)
            w = w / std
        except Exception:
            pass
    if turbo_repair:
        w = _repair_turbo_waveform(w)
    peak = float(w.abs().max()) if w.numel() else 0.0
    if peak < 1e-5:
        log.warning("[LazyH3] 音频近静音 peak=%.2e sr=%d shape=%s", peak, sr, tuple(w.shape))
    else:
        log.info("[LazyH3] 音频解码 ok peak=%.4f sr=%d samples=%d", peak, sr, int(w.shape[-1]))
    return {"waveform": w, "sample_rate": sr}


def _decode_audio(audio_vae, latent, turbo_repair: bool = False) -> dict:
    """对齐官方 VAEDecodeAudio：Nested 取末段音频 latent → decode → movedim → 归一。"""
    sr_fb = _audio_vae_sr(audio_vae, 32000)
    if audio_vae is None:
        log.warning("[LazyH3] 未接音频VAE，输出静音")
        return empty_audio(1.0, sr_fb)

    latent = _as_latent_dict(latent)
    samples = latent["samples"]

    # 1) 优先官方节点（内部 unbind()[-1] + movedim + 归一 + 正确采样率）
    node = resolve_h3_node("VAEDecodeAudio")
    if node is not None:
        try:
            out = call_node_function(node, samples=latent, vae=audio_vae)
            args = _as_output_list(out)
            out0 = args[0] if args else out
            if isinstance(out0, dict) and "waveform" in out0:
                return _finalize_audio_dict(out0, audio_vae, turbo_repair=turbo_repair)
        except Exception as e:
            log.warning("[LazyH3] VAEDecodeAudio 失败，回退手动解码: %s", e)

    # 2) 手动：与 comfy_extras.nodes_audio.vae_decode_audio 一致
    audio_z = _pick_audio_latent(samples)
    if audio_z is None:
        # Nested 官方取 unbind()[-1]
        parts = _nested_parts(samples)
        if parts and isinstance(parts[-1], torch.Tensor) and parts[-1].ndim != 5:
            audio_z = parts[-1]
    if audio_z is None:
        log.warning("[LazyH3] Nested 中无音频分量，输出静音")
        return empty_audio(1.0, sr_fb)

    try:
        if not hasattr(audio_vae, "decode"):
            raise RuntimeError("音频 VAE 无 decode")
        # VAE 包装层输出 [B, T, C]，必须 movedim(-1,1) → [B, C, T]
        decoded = audio_vae.decode(audio_z)
        if isinstance(decoded, dict) and "waveform" in decoded:
            return _finalize_audio_dict(
                decoded, audio_vae, apply_gain=True, turbo_repair=turbo_repair
            )
        if not isinstance(decoded, torch.Tensor):
            raise TypeError(f"音频 decode 返回异常: {type(decoded)}")
        # 与官方一致：先按通道在最后处理
        audio = decoded.movedim(-1, 1) if decoded.ndim == 3 else decoded
        return _finalize_audio_dict(
            {"waveform": audio, "sample_rate": sr_fb},
            audio_vae,
            apply_gain=True,
            turbo_repair=turbo_repair,
        )
    except Exception as e:
        log.warning("[LazyH3] 音频 decode 失败: %s", e)
        return empty_audio(1.0, sr_fb)


def _as_output_list(out):
    """把 Comfy NodeOutput / tuple / list 统一成 list，便于取 positive、latent。"""
    if out is None:
        raise RuntimeError("节点返回 None")
    if isinstance(out, (tuple, list)):
        return list(out)
    for attr in ("args", "result", "outputs", "data", "value"):
        if hasattr(out, attr):
            val = getattr(out, attr)
            if val is None:
                continue
            try:
                return list(val)
            except Exception:
                if not isinstance(val, (str, bytes)) and hasattr(val, "__iter__"):
                    try:
                        return [x for x in val]
                    except Exception:
                        pass
    try:
        return [out[0], out[1]]
    except Exception:
        pass
    try:
        return list(out)
    except Exception as e:
        raise RuntimeError(f"无法解析节点返回: {type(out)} {e}") from e


# 分段衔接：成片时长仍是最近的 17k+5。
# 后面还有段时，生成至少再多 5 帧，成片把这段尾裁掉。
# 下一段从成片结尾往前 5 帧开始，片头这 5 帧裁掉。
_SEAM_TAIL = 5
_SEAM_HEAD = 5
# 人物替换重叠落在 17m+5 格：5 / 22 / 39 / 56。默认 22。
# 不要改上面的段续 _SEAM_HEAD/_SEAM_TAIL。
_REPLACE_LOCK_FRAME = 22
_REPLACE_OVERLAP_GRID = (5, 22, 39, 56)
_REPLACE_DRIFT_TAPER = 4
_REPLACE_AUDIO_RELEASE = 8


# 运动续接可用的上下文长度（须整除 latent 步，与 H3 Motion Context 一致）
_MC_CONTEXT_CHOICES = ("22", "5", "39", "56")
# 17k+5 的最后一步是 4 帧压成 1 个 latent。段尾没有后续帧，这 4 帧会挤。
_MC_TAIL_STEP = 4


def _apply_h3_motion_context(
    positive,
    video_vae,
    latent,
    context_latent,
    context_length: int,
    audio_context_length: int = 0,
    context_frames=None,
):
    """
    条件后、采样前：用上一段采样 latent 钉住运动。
    节点自己切尾部（尾部必须从周期 0 开始，不能事先切短）。
    不把成片尾帧再编码一遍。
    返回 (conditioning, trim_frames)。依赖 ComfyUI-H3-Motion-Context。
    """
    node = resolve_h3_node("MiniMaxH3MotionContext")
    if node is None:
        raise RuntimeError(
            "未找到 H3 Motion Context（MiniMaxH3MotionContext）。"
            "请安装 custom_nodes/ComfyUI-H3-Motion-Context 后重试。"
        )
    cl = str(int(context_length))
    if cl not in _MC_CONTEXT_CHOICES:
        cl = "22"
    a_len = int(audio_context_length) if int(audio_context_length or 0) > 0 else 0
    kwargs = dict(
        conditioning=positive,
        vae=video_vae,
        latent=latent,
        context_length=cl,
        audio_context_length=a_len,
    )
    # 有采样 latent 就用它。像素再编码会把段尾挤过的帧带进下一段。
    if context_latent is not None:
        kwargs["context_latent"] = context_latent
    elif context_frames is not None:
        kwargs["context_frames"] = context_frames
    out = call_node_function(node, **kwargs)
    args = _as_output_list(out)
    if len(args) < 2:
        raise RuntimeError(f"Motion Context 返回项不足: {type(out)} len={len(args)}")
    cond_out, trim = args[0], int(args[1] or 0)
    return cond_out, max(0, trim)



_RELAY_CORE = None
_RELAY_CORE_TRIED = False


def _load_relay_core():
    """加载同级 custom_nodes/ComfyUI-H3-Latent-Relay 的 relay_core。"""
    global _RELAY_CORE, _RELAY_CORE_TRIED
    if _RELAY_CORE is not None:
        return _RELAY_CORE
    if _RELAY_CORE_TRIED:
        return None
    _RELAY_CORE_TRIED = True
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        relay_dir = os.path.join(os.path.dirname(here), "ComfyUI-H3-Latent-Relay")
        init_py = os.path.join(relay_dir, "relay_core", "__init__.py")
        if not os.path.isfile(init_py):
            log.warning("[LazyH3] 未找到 ComfyUI-H3-Latent-Relay：%s", relay_dir)
            return None
        if relay_dir not in sys.path:
            sys.path.insert(0, relay_dir)
        import relay_core as core  # noqa: WPS433
        if not hasattr(core, "build_continue_latent") or not hasattr(core, "save_av_latent"):
            log.warning("[LazyH3] relay_core 缺少 build_continue_latent / save_av_latent")
            return None
        _RELAY_CORE = core
        log.info("[LazyH3] 已加载 H3 Latent Relay：%s", relay_dir)
        return core
    except Exception as e:
        log.warning("[LazyH3] 加载 ComfyUI-H3-Latent-Relay 失败: %s", e)
        return None


def _merge_relay_noise_mask(bridged, prior):
    """CopyBridge 会覆盖 noise_mask。若本段已做 Audio Lock（音频 mask=0），把音频锁保留。"""
    if not isinstance(bridged, dict) or not isinstance(prior, dict):
        return bridged
    prior_mask = prior.get("noise_mask")
    new_mask = bridged.get("noise_mask")
    if prior_mask is None or new_mask is None:
        return bridged
    prior_parts = _nested_parts(prior_mask)
    if len(prior_parts) < 2 or not isinstance(prior_parts[1], torch.Tensor):
        return bridged
    video_mask = new_mask
    if _is_comfy_nested(new_mask) or getattr(new_mask, "is_nested", False):
        nparts = _nested_parts(new_mask)
        if nparts:
            video_mask = nparts[0]
    if not isinstance(video_mask, torch.Tensor):
        return bridged
    audio_mask = prior_parts[1]
    try:
        import comfy.nested_tensor as nt
        out = dict(bridged)
        out["noise_mask"] = nt.NestedTensor((
            video_mask,
            audio_mask.to(device=video_mask.device, dtype=video_mask.dtype),
        ))
        return out
    except Exception as e:
        log.warning("[LazyH3] 合并 Relay/AudioLock 掩码失败，沿用 CopyBridge 掩码: %s", e)
        return bridged


def _apply_relay_copy_bridge(latent, prev_latent, frames: int):
    """
    用 Relay CopyBridge：把上一段 raw AV latent 的合法尾段硬拷进本段，
    钉住区 mask=0（hard）且 pin_audio。返回 (latent, trim_frames)。
    """
    core = _load_relay_core()
    if core is None:
        raise RuntimeError(
            "未找到 ComfyUI-H3-Latent-Relay。请安装 custom_nodes/ComfyUI-H3-Latent-Relay 后重试。"
        )
    if prev_latent is None:
        raise RuntimeError("上一段采样 latent 为空，无法硬拷续接")
    frames = int(frames)
    prior = latent
    out, covered, report = core.build_continue_latent(
        latent,
        prev_latent,
        frames,
        mask_mode="hard",
        pin_audio=True,
    )
    out = _merge_relay_noise_mask(out, prior)
    msg = (report or "").strip() or ("CopyBridge hard/pin_audio trim=%s" % covered)
    log.info("[LazyH3] %s", msg)
    return out, int(covered or 0)


def _trim_motion_head(frames, audio, trim_frames: int, fps: float):
    """
    去掉运动续接钉住的片头（画+音同步）。
    对齐 MiniMaxH3MotionContextTrim：match_tail 截音频尾部多余。
    """
    n = max(0, int(trim_frames or 0))
    if n <= 0 or frames is None:
        return frames, audio
    total = int(frames.shape[0])
    if n >= total:
        raise ValueError(f"运动续接裁切 {n} 帧 ≥ 出片 {total} 帧")
    out_frames = frames[n:].contiguous()

    out_audio = audio
    if isinstance(audio, dict) and "waveform" in audio:
        try:
            waveform = audio["waveform"]
            sr = int(audio.get("sample_rate") or 32000)
            cut = int(round((n / float(fps)) * sr))
            length = int(waveform.shape[-1])
            if cut > 0 and cut < length:
                waveform = waveform[..., cut:]
            # 尾部对齐 frames/fps，避免段间音频漂移累积
            frames_left = total - n
            want = int(round(frames_left / float(fps) * sr))
            have = int(waveform.shape[-1])
            if have > want > 0:
                waveform = waveform[..., :want]
            out_audio = {"waveform": waveform.contiguous(), "sample_rate": sr}
        except Exception as e:
            log.warning("[LazyH3] 运动续接音频裁切跳过: %s", e)
    return out_frames, out_audio


def _trim_motion_tail(frames, audio, trim_frames: int, fps: float):
    """去掉成片尾部若干帧，画面和声音一起裁。"""
    n = max(0, int(trim_frames or 0))
    if n <= 0 or frames is None:
        return frames, audio
    total = int(frames.shape[0])
    if n >= total:
        raise ValueError(f"尾部裁切 {n} 帧 ≥ 出片 {total} 帧")
    out_frames = frames[: total - n].contiguous()
    out_audio = audio
    if isinstance(audio, dict) and audio.get("waveform") is not None:
        try:
            waveform = audio["waveform"]
            if not isinstance(waveform, torch.Tensor):
                waveform = torch.as_tensor(waveform)
            sr = int(audio.get("sample_rate") or 32000)
            cut = int(round((n / float(fps)) * sr))
            length = int(waveform.shape[-1])
            if 0 < cut < length:
                waveform = waveform[..., : length - cut]
            frames_left = total - n
            want = int(round(frames_left / float(fps) * sr))
            have = int(waveform.shape[-1])
            if have > want > 0:
                waveform = waveform[..., :want]
            out_audio = {"waveform": waveform.contiguous(), "sample_rate": sr}
        except Exception as e:
            log.warning("[LazyH3] 尾部音频裁切跳过: %s", e)
    return out_frames, out_audio


def _audio_tail(audio, n_frames: int, fps: float):
    """复制音频尾部 n 帧，原音频不动。"""
    if not isinstance(audio, dict) or audio.get("waveform") is None or int(n_frames or 0) <= 0:
        return None
    wf = audio["waveform"]
    if not isinstance(wf, torch.Tensor):
        return None
    if wf.ndim == 2:
        wf = wf.unsqueeze(0)
    sr = int(audio.get("sample_rate") or 32000)
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    cut = int(round(float(n_frames) / fps * sr))
    total = int(wf.shape[-1])
    if cut <= 0 or total <= 0:
        return None
    cut = min(cut, total)
    return {
        "waveform": wf[..., total - cut:].contiguous().float().clone(),
        "sample_rate": sr,
    }


def _cat_audio_pair(head, body):
    """按时间把两段音频接起来。"""
    if head is None:
        return body
    if body is None:
        return head
    hw = head.get("waveform") if isinstance(head, dict) else None
    bw = body.get("waveform") if isinstance(body, dict) else None
    if not isinstance(hw, torch.Tensor) or not isinstance(bw, torch.Tensor):
        return body
    if hw.ndim == 2:
        hw = hw.unsqueeze(0)
    if bw.ndim == 2:
        bw = bw.unsqueeze(0)
    sr = int(body.get("sample_rate") or head.get("sample_rate") or 32000)
    if int(hw.shape[1]) != int(bw.shape[1]):
        if int(hw.shape[1]) == 1 and int(bw.shape[1]) == 2:
            hw = hw.repeat(1, 2, 1)
        elif int(hw.shape[1]) == 2 and int(bw.shape[1]) == 1:
            bw = bw.repeat(1, 2, 1)
        else:
            m = min(int(hw.shape[1]), int(bw.shape[1]))
            hw = hw[:, :m, :]
            bw = bw[:, :m, :]
    return {
        "waveform": torch.cat([hw.float(), bw.float()], dim=-1).contiguous(),
        "sample_rate": sr,
    }


def _stash_av_latent(latent):
    """采样 latent 存到 CPU。下一段运续直接切尾部。"""
    try:
        parts = _latent_stream_parts(latent)
    except Exception:
        return None
    if not parts or not isinstance(parts[0], torch.Tensor):
        return None
    stashed = {"video": parts[0].detach().cpu().contiguous().clone()}
    if len(parts) > 1 and isinstance(parts[1], torch.Tensor):
        stashed["audio"] = parts[1].detach().cpu().contiguous().clone()
    return stashed


def _restore_av_latent(stashed, device):
    """把存下的采样 latent 放回采样设备，交给运动续接。"""
    if not isinstance(stashed, dict) or not isinstance(stashed.get("video"), torch.Tensor):
        return None
    import comfy.nested_tensor as nt

    video = stashed["video"].to(device=device)
    audio = stashed.get("audio")
    if isinstance(audio, torch.Tensor):
        samples = nt.NestedTensor((video, audio.to(device=device)))
    else:
        samples = video
    return {"samples": samples}


def _align_overlap_down(n: int) -> int:
    """重叠帧对齐到 1、17k 或 5+17k。17 保持 17（完整周期）；48 → 39。"""
    n = int(n)
    if n <= 0:
        return 0
    if n < 5:
        return 1
    # 17 本身是完整 5-token 周期，应对齐为 5 个视频 token，不能再收到 5 帧。
    while n > 1 and (n % 17) not in (0, 5):
        n -= 1
    return max(1, n)


def _align_replace_overlap(n: int) -> int:
    """人物替换重叠只允许 5/22/39/56。17 吸到 22，不吸回 5。不要用于段续。"""
    n = int(n or 0)
    if n <= 0:
        return 0
    if n in _REPLACE_OVERLAP_GRID:
        return n
    for cand in _REPLACE_OVERLAP_GRID:
        if cand >= n:
            return cand
    return int(_REPLACE_OVERLAP_GRID[-1])


def _replace_video_tokens(frame_count: int) -> int:
    """像素帧 → H3 视频 token 数。按 1,4,4,4,4 周期计，与 _replace_token_spans 一致。
    5 帧 → 2；17 帧 → 5；22 帧 → 7。旧公式 ((n-5)//17)*5+2 会把 17 错算成 2。"""
    n = max(0, int(frame_count))
    if n <= 0:
        return 0
    acc = 0
    k = 0
    while acc < n:
        acc += 1 if (k % 5) == 0 else 4
        k += 1
        if k > 100000:
            break
    return k


def _seam_fit(content: int, fps: float, head: int, tail_min: int) -> tuple[int, int]:
    """返回 (片头裁掉, 生成帧)。成片仍是 content。生成长度向上对齐到 17k+5。"""
    content = max(5, int(content))
    cap = int(h3_max_frames(fps))
    head = max(0, int(head))
    tail_min = max(0, int(tail_min))
    if head >= content or content >= cap or (head <= 0 and tail_min <= 0):
        return 0, content
    want = int(content) + int(head) + int(tail_min)
    gen = int(h3_snap_length(min(want, cap), fps, False))
    if gen > cap:
        gen = cap
    if gen <= content:
        return 0, content
    if head > gen - content:
        head = gen - content
    return int(head), int(gen)


def _director_extra_gen(content_len: int, extra: int, fps: float) -> int:
    """续接时前段至少再多生成 extra 帧，并向上对齐到 17k+5。

    做不到（超出最长时长，或对齐后盖不住这几帧）就返回原成片长度。
    """
    content_len = max(0, int(content_len))
    extra = max(0, int(extra))
    if content_len <= 0 or extra <= 0:
        return content_len
    cap = int(h3_max_frames(fps))
    want = content_len + extra
    if want > cap:
        return content_len
    longer = int(h3_snap_length(want, fps, False))
    if longer > cap or longer < want:
        return content_len
    return int(longer)


def _h3_join_name(link) -> str:
    """切镜 cut / 首帧 head / 尾帧 tail / 续接5 mc5 / 续接22 mc22。"""
    s = str(link or "").strip()
    if s in ("cut", "head", "tail", "mc5", "mc22"):
        return s
    if s == "flf":
        return "tail"
    return "cut"


def _segment_joins_next(segs, index: int, link: str) -> bool:
    """下一段还会接上来（硬切、主轨视频跳过都不接）。"""
    if str(link or "") == "cut":
        return False
    if int(index) + 1 >= len(segs or []):
        return False
    nxt = segs[int(index) + 1]
    if not isinstance(nxt, dict) or nxt.get("skip_first"):
        return False
    return True


def _later_replace_segment(segs, index: int) -> bool:
    for s in (segs or [])[int(index) + 1:]:
        if isinstance(s, dict) and not s.get("skip_first"):
            return True
    return False


def _slice_indexed_frames(frames, i0: int, i1: int):
    t = _as_video_frames(frames)
    if t is None:
        return None
    n = int(t.shape[0])
    a = max(0, min(n, int(i0)))
    b = max(a, min(n, int(i1)))
    if b <= a:
        return None
    return t[a:b].contiguous()


def _slice_indexed_audio(audio, i0: int, i1: int, fps: float):
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return None
    if int(i1) <= int(i0):
        return None
    wf = audio["waveform"]
    sr = int(audio.get("sample_rate") or 32000)
    if sr <= 0:
        return None
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    total = int(wf.shape[-1])
    a = int(round(max(0, int(i0)) / fps * sr))
    b = int(round(max(0, int(i1)) / fps * sr))
    a = max(0, min(total, a))
    b = max(a, min(total, b))
    if b <= a:
        return None
    return {"waveform": wf[..., a:b].contiguous(), "sample_rate": sr}


def _read_replace_chunk_seconds(timeline_data) -> float:
    """人物替换每段大约几秒。没填就按 5 秒。"""
    try:
        from .lazy_h3_director import _parse_timeline

        tdata = _parse_timeline(timeline_data or "")
        multi = tdata.get("h3MultiRef") if isinstance(tdata, dict) else None
        if isinstance(multi, dict) and multi.get("replaceChunkSec") is not None:
            v = float(multi.get("replaceChunkSec"))
            if v > 0:
                return max(0.5, min(15.0, v))
    except Exception:
        pass
    return 5.0


def _coerce_replace_auto_cut_mode(v) -> str:
    """off / shot / shot_motion。旧布尔 true 视为硬切+运动粗筛。"""
    if v is None:
        return "off"
    if isinstance(v, bool):
        return "shot_motion" if v else "off"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if int(v) <= 0:
            return "off"
        return "shot_motion"
    s = str(v).strip().lower()
    if s in ("", "0", "false", "no", "off", "none", "关"):
        return "off"
    if s in ("shot", "hard", "scene", "hardcut", "hard_cut", "镜头硬切", "硬切"):
        return "shot"
    if s in (
        "1",
        "true",
        "yes",
        "on",
        "shot_motion",
        "shot+motion",
        "shot-motion",
        "motion",
        "both",
        "full",
        "all",
        "硬切+运动粗筛",
        "硬切+粗筛",
    ):
        return "shot_motion"
    return "off"


def _read_replace_auto_cut_mode(timeline_data) -> str:
    """人物替换自动切段：off / shot / shot_motion。默认关。"""
    try:
        from .lazy_h3_director import _parse_timeline

        tdata = _parse_timeline(timeline_data or "")
        multi = tdata.get("h3MultiRef") if isinstance(tdata, dict) else None
        if isinstance(multi, dict):
            v = multi.get("replaceAutoCut")
            if v is None:
                v = multi.get("autoCut")
            return _coerce_replace_auto_cut_mode(v)
    except Exception:
        pass
    return "off"


def _read_replace_auto_cut(timeline_data) -> bool:
    """兼容旧布尔开关。没填或关着时走原来的固定 17k+5。"""
    return _read_replace_auto_cut_mode(timeline_data) != "off"


def _replace_chunk_frames(seconds: float, fps: float) -> int:
    """大约几秒 → 最近的 17k+5。给头尾各留出人物替换重叠（默认 22 帧）。"""
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    cap = int(h3_max_frames(fps))
    limit = max(5, cap - (_REPLACE_LOCK_FRAME * 2))
    target = int(round(max(0.5, float(seconds or 5)) * fps))
    snapped = int(h3_snap_nearest(min(max(5, target), limit), fps, False))
    while snapped > limit and snapped > 22:
        snapped -= 17
    return max(5, int(snapped))


def _replace_content_plan(total_frames: int, chunk: int) -> list:
    """按段长切开。最后一段用剩下的帧，不四舍五入。各段相加等于源片总帧数。"""
    total = max(1, int(total_frames))
    chunk = max(1, int(chunk))
    if chunk >= total:
        return [total]
    out = []
    left = total
    while left > chunk:
        out.append(int(chunk))
        left -= int(chunk)
    if left > 0:
        # 剩下不到 5 帧不能单独成段，并进上一段。单独 1 帧拼合会失败。
        if out and left < 5:
            out[-1] += int(left)
        else:
            out.append(int(left))
    return out


_AUTO_CUT_STEPS = 2
_AUTO_CUT_PLAT_RAD = 3
_AUTO_CUT_DIST_LAMBDA = 0.85
_AUTO_CUT_SHORT_SIDE = 160


def _replace_cut_to_u8(frames):
    """把源片收成 uint8 NHWC，供切点打分。失败返回 None。"""
    if frames is None:
        return None
    try:
        import numpy as np
    except Exception:
        return None
    arr = None
    try:
        if hasattr(frames, "detach"):
            t = frames.detach()
            if hasattr(t, "cpu"):
                t = t.cpu()
            if hasattr(t, "float"):
                t = t.float()
            arr = t.numpy() if hasattr(t, "numpy") else None
        if arr is None:
            arr = np.asarray(frames)
    except Exception:
        return None
    if arr is None:
        return None
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or int(arr.shape[0]) <= 0:
        return None
    if arr.shape[-1] > 3:
        arr = arr[..., :3]
    elif arr.shape[-1] < 3:
        arr = np.repeat(arr[..., :1], 3, axis=-1)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32, copy=False)
        peak = float(np.nanmax(arr)) if arr.size else 0.0
        if peak <= 1.5:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _replace_cut_downscale(arr, short_side: int = _AUTO_CUT_SHORT_SIDE):
    if arr is None:
        return None
    try:
        import numpy as np
    except Exception:
        return arr
    h, w = int(arr.shape[1]), int(arr.shape[2])
    short = min(h, w)
    if short <= int(short_side) or int(short_side) <= 0:
        return arr
    scale = float(short_side) / float(short)
    nh = max(8, int(round(h * scale)))
    nw = max(8, int(round(w * scale)))
    try:
        import cv2

        out = [
            cv2.resize(arr[i], (nw, nh), interpolation=cv2.INTER_AREA)
            for i in range(int(arr.shape[0]))
        ]
        return np.stack(out, axis=0)
    except Exception:
        ys = np.linspace(0, h - 1, nh).round().astype(np.int32)
        xs = np.linspace(0, w - 1, nw).round().astype(np.int32)
        return arr[:, ys][:, :, xs]


def _replace_cut_load_path(path: str):
    if not path or not os.path.isfile(str(path)):
        return None
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    cap = None
    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None
        frames = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            if im is None:
                continue
            if im.ndim == 2:
                im = np.repeat(im[..., None], 3, axis=-1)
            elif int(im.shape[-1]) >= 3:
                im = im[:, :, ::-1]
            frames.append(im)
        if not frames:
            return None
        return _replace_cut_to_u8(np.stack(frames, axis=0))
    except Exception as e:
        log.info("[LazyH3] 人物替换自动切段：读源片失败，回退固定格：%s", e)
        return None
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def _replace_cut_prepare(src_frames=None, src_path=None):
    arr = _replace_cut_to_u8(src_frames)
    if arr is None:
        arr = _replace_cut_load_path(src_path or "")
    if arr is None:
        return None
    return _replace_cut_downscale(arr)


def _replace_cut_band_mae(a, b, y0: int, y1: int) -> float:
    import numpy as np

    aa = a[y0:y1]
    bb = b[y0:y1]
    if aa.size == 0 or bb.size == 0:
        return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
    return float(np.abs(aa.astype(np.float32) - bb.astype(np.float32)).mean())


def _replace_cut_precompute(arr):
    import numpy as np

    n, h = int(arr.shape[0]), int(arr.shape[1])
    face = (0, max(1, int(round(h * 0.40))))
    mid = (max(0, int(round(h * 0.30))), max(1, int(round(h * 0.75))))
    chg = np.zeros(n, dtype=np.float32)
    face_chg = np.zeros(n, dtype=np.float32)
    mid_chg = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        a, b = arr[i - 1], arr[i]
        chg[i] = float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
        face_chg[i] = _replace_cut_band_mae(a, b, *face)
        mid_chg[i] = _replace_cut_band_mae(a, b, *mid)
    return chg, face_chg, mid_chg


def _replace_cut_plateau(arr, i: int, rad: int = _AUTO_CUT_PLAT_RAD):
    import numpy as np

    n = int(arr.shape[0])
    a = max(1, int(i) - int(rad))
    b = min(n, int(i) + int(rad) + 1)
    sl = arr[a:b]
    if sl.size == 0:
        return 0.0, 0.0
    return float(np.mean(sl)), float(np.max(sl))


def _replace_cut_stability(chg, face_chg, mid_chg, cut: int):
    n = int(chg.shape[0])
    if cut <= 0 or cut >= n:
        return 1e9, {"mae": 0.0, "face": 0.0, "mid": 0.0, "plat": 0.0, "pmax": 0.0}
    mae = float(chg[cut])
    face = float(face_chg[cut])
    mid = float(mid_chg[cut])
    plat, pmax = _replace_cut_plateau(chg, cut)
    stab = (0.28 * mae) + (0.18 * plat) + (0.14 * pmax) + (0.22 * face) + (0.18 * mid)
    return float(stab), {
        "mae": mae,
        "face": face,
        "mid": mid,
        "plat": plat,
        "pmax": pmax,
    }


def _replace_auto_content_plan(
    total_frames: int,
    chunk: int,
    fps: float,
    src_frames=None,
    src_path=None,
) -> list:
    """
    镜头内运动风险粗筛：在分段秒数贴近后的 17k+5 目标附近，只在 ±1/±2 格内按帧差/区域 MAE 挑运动更低的切点。
    这不是表情风险检测，不能识别露齿大笑。源片读不到或太短时，回退到原来的固定格。
    """
    total = max(1, int(total_frames))
    chunk = max(1, int(chunk))
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    if chunk >= total:
        return [total]
    arr = _replace_cut_prepare(src_frames, src_path)
    if arr is None or int(arr.shape[0]) < 8:
        log.info("[LazyH3] 人物替换自动切段：源片读不到或太短，回退固定 17k+5")
        return _replace_content_plan(total, chunk)
    nsrc = int(arr.shape[0])
    nscore = min(total, nsrc)
    if nscore < 8:
        log.info("[LazyH3] 人物替换自动切段：可打分帧不足，回退固定 17k+5")
        return _replace_content_plan(total, chunk)
    chg, face_chg, mid_chg = _replace_cut_precompute(arr)
    cap = int(h3_max_frames(fps))
    limit = max(5, cap - (_REPLACE_LOCK_FRAME * 2))
    out = []
    cursor = 0
    notes = []
    while True:
        left = total - cursor
        if left < chunk + 5:
            if left > 0:
                if out and left < 5:
                    out[-1] += int(left)
                    if notes:
                        notes[-1] = notes[-1] + f"，末尾并入{int(left)}帧"
                else:
                    out.append(int(left))
                    notes.append(
                        f"段#{len(out)} 末段{int(left)}帧({int(left) / fps:.2f}s)"
                    )
            break
        cands = []
        for step in range(-_AUTO_CUT_STEPS, _AUTO_CUT_STEPS + 1):
            length = int(chunk) + int(step) * 17
            end = int(cursor) + int(length)
            if length < 5 or length > limit:
                continue
            if end <= cursor or end >= total:
                continue
            if total - end < 5:
                continue
            if end >= nscore:
                continue
            stab, detail = _replace_cut_stability(chg, face_chg, mid_chg, end)
            dist_pen = float(_AUTO_CUT_DIST_LAMBDA) * (abs(int(step)) ** 2)
            score = float(stab) + dist_pen
            cands.append(
                {
                    "length": int(length),
                    "end": int(end),
                    "step": int(step),
                    "stab": float(stab),
                    "pen": dist_pen,
                    "score": score,
                    **detail,
                }
            )
        if not cands:
            length = int(chunk) if (cursor + chunk <= total - 5) else int(left)
            out.append(int(length))
            cursor += int(length)
            notes.append(
                f"段#{len(out)} {int(length)}帧({int(length) / fps:.2f}s) 无候选，回退目标格"
            )
            continue
        cands.sort(key=lambda c: (c["score"], abs(c["step"]), c["length"]))
        best = cands[0]
        length = int(best["length"])
        out.append(length)
        cursor += length
        moved = length != int(chunk)
        cand_txt = " ".join(
            "格%d:分=%.3f(稳=%.3f/距罚=%.3f/mae=%.2f/脸=%.2f/中=%.2f)"
            % (
                int(c["length"]),
                float(c["score"]),
                float(c["stab"]),
                float(c["pen"]),
                float(c["mae"]),
                float(c["face"]),
                float(c["mid"]),
            )
            for c in cands
        )
        if moved:
            why = "从%d移到%d，稳=%.3f 距罚=%.3f 分=%.3f" % (
                int(chunk),
                length,
                float(best["stab"]),
                float(best["pen"]),
                float(best["score"]),
            )
        else:
            why = "未移动，稳=%.3f 分=%.3f" % (float(best["stab"]), float(best["score"]))
        notes.append(
            f"段#{len(out)} {length}帧({length / fps:.2f}s) {why}；候选 {cand_txt}"
        )
    log.info(
        "[LazyH3] 人物替换自动切段：目标%d帧(%.2fs)，源片%d帧可打分%d，成片=%s，合计%d帧",
        int(chunk),
        int(chunk) / fps,
        int(total),
        int(nscore),
        out,
        int(sum(out)) if out else 0,
    )
    for line in notes:
        log.info("[LazyH3] 自动切段 %s", line)
    return out


_SHOT_CONTENT_THRESHOLD = 30.0
_SHOT_MIN_SCENE_SEC = 0.5
_SHOT_ADAPTIVE_THRESHOLD = 3.0
_SHOT_ADAPTIVE_MIN_CONTENT = 15.0
_SHOT_CONFIRM_WINDOW = 2
_SHOT_HARD_SCORE = 40.0


def _replace_normalize_shots(total: int, cuts) -> list:
    """切点（新镜头第一帧）→ [start, end) 镜头列表，覆盖 0..total。"""
    total = max(1, int(total))
    bounds = [0]
    for c in cuts or []:
        try:
            fn = int(c)
        except Exception:
            continue
        if 1 <= fn < total:
            bounds.append(fn)
    bounds.append(total)
    uniq = sorted(set(bounds))
    out = []
    for a, b in zip(uniq, uniq[1:]):
        if int(b) > int(a):
            out.append((int(a), int(b)))
    return out or [(0, total)]


def _replace_scene_cut_frames(arr, fps, detector):
    """CPU 上用 PySceneDetect 扫 RGB 帧。返回 (切点帧号, 每帧分数)。"""
    from scenedetect.common import FrameTimecode

    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    n = int(arr.shape[0])
    cuts = []
    scores = [0.0] * n
    for i in range(n):
        tc = FrameTimecode(int(i), fps=fps)
        frame = arr[i]
        bgr = frame[:, :, ::-1] if getattr(frame, "ndim", 0) == 3 and int(frame.shape[-1]) >= 3 else frame
        found = detector.process_frame(tc, bgr)
        sc = getattr(detector, "_frame_score", None)
        if sc is not None:
            try:
                scores[i] = float(sc)
            except Exception:
                scores[i] = 0.0
        for c in found or []:
            try:
                fn = int(getattr(c, "frame_num", -1))
            except Exception:
                fn = -1
            if 0 < fn < n:
                cuts.append(fn)
    try:
        found = detector.post_process(FrameTimecode(int(n), fps=fps))
    except Exception:
        found = []
    for c in found or []:
        try:
            fn = int(getattr(c, "frame_num", -1))
        except Exception:
            fn = -1
        if 0 < fn < n:
            cuts.append(fn)
    return sorted(set(cuts)), scores


def _replace_detect_shots(total_frames: int, fps: float, src_frames=None, src_path=None, arr=None) -> list:
    """
    第一层：CPU 镜头硬切（PySceneDetect ContentDetector，必要时 Adaptive 确认）。
    不加载 TransNet / RAFT / VL，不占 GPU。失败则整段当单镜头。
    """
    import time

    total = max(1, int(total_frames))
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    t0 = time.perf_counter()
    try:
        if arr is None:
            arr = _replace_cut_prepare(src_frames, src_path)
        if arr is None or int(arr.shape[0]) < 8:
            log.info("[LazyH3] 人物替换镜头硬切：源片读不到或太短，整段当单镜头")
            return [(0, total)]
        from scenedetect.detectors import ContentDetector

        min_len = max(15, int(round(float(fps) * float(_SHOT_MIN_SCENE_SEC))))
        det = ContentDetector(
            threshold=float(_SHOT_CONTENT_THRESHOLD),
            min_scene_len=int(min_len),
        )
        cuts, scores = _replace_scene_cut_frames(arr, fps, det)
        if cuts:
            try:
                from scenedetect.detectors import AdaptiveDetector

                adet = AdaptiveDetector(
                    adaptive_threshold=float(_SHOT_ADAPTIVE_THRESHOLD),
                    min_scene_len=int(min_len),
                    min_content_val=float(_SHOT_ADAPTIVE_MIN_CONTENT),
                )
                acuts, _ascores = _replace_scene_cut_frames(arr, fps, adet)
                kept = []
                for c in cuts:
                    confirmed = any(abs(int(c) - int(a)) <= int(_SHOT_CONFIRM_WINDOW) for a in acuts)
                    hard = int(c) < len(scores) and float(scores[c]) >= float(_SHOT_HARD_SCORE)
                    if confirmed or hard:
                        kept.append(int(c))
                    else:
                        log.info(
                            "[LazyH3] 人物替换镜头硬切：丢弃未确认切点 %d（分=%.2f）",
                            int(c),
                            float(scores[c]) if int(c) < len(scores) else -1.0,
                        )
                cuts = kept
            except Exception as e:
                log.info("[LazyH3] 人物替换镜头硬切：Adaptive 确认失败，仅用 ContentDetector：%s", e)
        nsrc = int(arr.shape[0])
        span = min(total, nsrc)
        shots = _replace_normalize_shots(total, [c for c in cuts if 0 < int(c) < span])
        elapsed = time.perf_counter() - t0
        log.info(
            "[LazyH3] 人物替换镜头硬切：ContentDetector 阈值=%.1f，%d个镜头 %s，CPU %.3fs，未加载GPU模型",
            float(_SHOT_CONTENT_THRESHOLD),
            len(shots),
            [(int(a), int(b), round((int(b) - int(a)) / fps, 2)) for a, b in shots],
            elapsed,
        )
        return shots
    except Exception as e:
        elapsed = time.perf_counter() - t0
        log.info(
            "[LazyH3] 人物替换镜头硬切失败（CPU %.3fs），整段当单镜头：%s",
            elapsed,
            e,
        )
        return [(0, total)]


def _replace_layered_content_plan(
    total_frames: int,
    chunk: int,
    fps: float,
    mode: str,
    src_frames=None,
    src_path=None,
) -> tuple:
    """
    两层切段：先 CPU 镜头硬切，镜头之间断开接力；镜头内按固定格，或再做运动粗筛。
    失败时回退固定 17k+5。返回 (各段成片帧数, 镜头边界帧，不含 0 和片尾)。
    """
    total = max(1, int(total_frames))
    chunk = max(1, int(chunk))
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    mode = _coerce_replace_auto_cut_mode(mode)
    if mode == "off":
        return _replace_content_plan(total, chunk), []
    arr = None
    try:
        arr = _replace_cut_prepare(src_frames, src_path)
    except Exception as e:
        log.info("[LazyH3] 人物替换自动切段：源片预处理失败：%s", e)
        arr = None
    shots = _replace_detect_shots(
        total, fps, src_frames=src_frames, src_path=src_path, arr=arr
    )
    if not shots:
        shots = [(0, total)]
    use_motion = mode == "shot_motion"
    if use_motion and (arr is None or int(arr.shape[0]) < 8):
        log.info("[LazyH3] 人物替换运动粗筛：源片读不到或太短，镜头内回退固定 17k+5")
        use_motion = False
    out = []
    breaks = []
    cursor = 0
    for s, e in shots:
        span = int(e) - int(s)
        if span <= 0:
            continue
        if cursor > 0:
            breaks.append(int(cursor))
        if use_motion:
            try:
                sub = _replace_auto_content_plan(
                    span,
                    chunk,
                    fps,
                    src_frames=arr[int(s):int(e)],
                    src_path=None,
                )
            except Exception as e:
                log.info("[LazyH3] 人物替换运动粗筛失败，本镜头回退固定格：%s", e)
                sub = _replace_content_plan(span, chunk)
        else:
            sub = _replace_content_plan(span, chunk)
        if not sub:
            sub = [int(span)]
        out.extend(int(x) for x in sub)
        cursor += int(span)
    if int(sum(out) if out else 0) != int(total):
        log.info(
            "[LazyH3] 人物替换自动切段：成片合计%d与源片%d不一致，回退固定 17k+5",
            int(sum(out) if out else 0),
            int(total),
        )
        return _replace_content_plan(total, chunk), []
    return out, breaks


def _replace_gen_span(content: int, fps: float, head: int, tail: int) -> tuple[int, int]:
    """成片仍是 content。生成长度向上落到 17k+5，多出来的头尾采样后裁掉。"""
    content = max(1, int(content))
    head = max(0, int(head))
    tail = max(0, int(tail))
    cap = int(h3_max_frames(fps))
    want = int(content) + int(head) + int(tail)
    gen = int(h3_snap_length(max(5, want), fps, False))
    if gen > cap:
        gen = cap
    if gen < content + head and tail > 0:
        want = int(content) + int(head)
        gen = int(h3_snap_length(max(5, want), fps, False))
        if gen > cap:
            gen = cap
    if gen < content:
        gen = int(h3_snap_length(max(5, content), fps, False))
        head = 0
    if head > 0 and gen < content + head:
        head = max(0, gen - content)
    return int(head), int(gen)


def _set_replace_exact(seg, n: int, fps: float, start: int) -> None:
    n = max(1, int(n))
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    seg["content_len"] = n
    seg["length_raw"] = n
    seg["length"] = n
    seg["seconds_raw"] = n / fps
    seg["seconds_snap"] = n / fps
    seg["timeline_start"] = int(start)
    seg["timeline_end"] = int(start) + n
    seg["replace_exact"] = True


def _replace_text_covers(timeline_data, total_frames: int):
    """人物替换主轨文本不看时长。从起点盖到下一条文本，尽头是源片结尾。"""
    try:
        from .lazy_h3_director import _timeline_main_segments

        raw = _timeline_main_segments(timeline_data)
    except Exception:
        return None
    texts = []
    for s in raw or []:
        if str(s.get("type") or "").lower() != "text":
            continue
        try:
            st = max(0, int(s.get("start") or 0))
        except Exception:
            st = 0
        texts.append({"start": st, "prompt": str(s.get("prompt") or "")})
    if not texts:
        return None
    texts.sort(key=lambda x: x["start"])
    dedup = []
    for t in texts:
        if dedup and dedup[-1]["start"] == t["start"]:
            dedup[-1] = t
        else:
            dedup.append(t)
    total = max(1, int(total_frames))
    covers = []
    for i, t in enumerate(dedup):
        end = dedup[i + 1]["start"] if i + 1 < len(dedup) else total
        if int(end) <= int(t["start"]):
            continue
        covers.append((int(t["start"]), int(end), t["prompt"]))
    return covers or None


def _prompt_for_replace_chunk(covers, cursor: int, n: int):
    """源片这一段整段用重叠最多的那条文本。没盖住就空提示词。"""
    if not covers:
        return None
    c0 = int(cursor)
    c1 = c0 + max(1, int(n))
    best = ""
    best_ov = 0
    for a, b, prompt in covers:
        ov = min(c1, int(b)) - max(c0, int(a))
        if ov > best_ov:
            best_ov = ov
            best = prompt
    if best_ov <= 0:
        return ""
    return best



def _replace_continuation_block(overlap_frames: int, fps: float) -> str:
    """小黑 / 官方 [Continuation] 英文块。重叠不是 22 时只改帧数和秒数。"""
    ov = _align_replace_overlap(int(overlap_frames) or _REPLACE_LOCK_FRAME)
    if ov < 1:
        ov = int(_REPLACE_LOCK_FRAME)
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    sec = ov / fps
    return (
        f"[Continuation] The opening {ov} frames (about {sec:.2f} seconds) are a "
        "carried latent continuation from the preceding segment: this segment begins "
        "exactly at the frame where the previous segment ended. <Subject 1> resumes "
        "the pose and motion from that exact frame without restarting the action, "
        "cutting to a new shot, or changing camera framing, lighting, wardrobe, "
        "identity or position; preserve character positions, environment, motion, "
        "camera path, lighting, color and sound before introducing new action."
    )


def _replace_video1_action_line() -> str:
    return (
        "[Shot 1] <Subject 1> performs the same actions as in <Video 1>, "
        "from the same camera angle and framing."
    )


def _timestamp_seconds(match) -> float | None:
    try:
        if match.group("mm") is not None:
            ms = match.group("ms") or "0"
            frac = int(ms) / (10 ** len(ms))
            return int(match.group("mm")) * 60 + int(match.group("ss")) + frac
        if match.group("sec") is not None:
            return float(match.group("sec"))
    except Exception:
        return None
    return None


_TS_SENT_RE = re.compile(
    r"(?P<sent>(?:At\s+(?P<mm>\d{1,2}):(?P<ss>\d{2})(?:[.:](?P<ms>\d{1,3}))?"
    r"|at\s+(?P<sec>\d+(?:\.\d+)?)\s*s)\b[^.。]*[.。])",
    flags=re.I,
)


def _rewrite_replace_segment_prompt(
    prompt: str,
    *,
    index: int,
    overlap: int,
    fps: float,
    content_start: int,
    content_end: int,
):
    """
    第 2 段起：加上 [Continuation]，[Shot 1] 改跟本段 <Video 1>，
    去掉整段开场动作（包括 At first he raises both arms…）。
    第 1 段原文不动。
    """
    text = (prompt or "").strip()
    if int(index) <= 0:
        return text, False
    # 已写过时先去掉旧块，避免重跑叠两份
    text = re.sub(
        r"\[Continuation\][\s\S]*?(?=\n\s*\[|\n\s*\n|$)",
        "",
        text,
        count=1,
        flags=re.I,
    ).strip()
    # 开场复述：从 At first / 一开始 一直到本段结尾（或下一个 [章节]）
    text = re.sub(
        r"(?:At first|At the beginning|Initially,|First,\s+|一开始|起初|先是)\b[\s\S]*?(?=\n\s*\[[A-Za-z]|# |\Z)",
        "",
        text,
        count=1,
        flags=re.I,
    ).strip()
    text = re.sub(r"[^.。]*\braises both arms\b[^.。]*[.。]?", "", text, flags=re.I)
    text = re.sub(r"[^.。]*举起双臂[^.。]*[。.]?", "", text)
    t0 = max(0, int(content_start or 0)) / max(1.0, float(fps or H3_FPS_DEFAULT))
    t1 = max(t0, int(content_end or content_start or 0)) / max(1.0, float(fps or H3_FPS_DEFAULT))

    def _drop_ts(m):
        sec = _timestamp_seconds(m)
        if sec is None:
            return m.group(0)
        if sec + 1e-6 < t0 or sec - 1e-6 > t1:
            return ""
        return m.group(0)

    text = _TS_SENT_RE.sub(_drop_ts, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip().rstrip(";,，、")
    action = _replace_video1_action_line()
    if "performs the same actions as in <Video 1>" not in (text or ""):
        text = (text + "\n" + action).strip() if text else action
    out = (_replace_continuation_block(overlap, fps) + "\n\n" + text).strip()
    return out, True


def _snap_ref_video_frames_down(frames):
    """官方 ref_videos 向下截到 17k+5。"""
    img = _as_video_frames(frames)
    if img is None:
        return None
    if int(img.shape[-1]) > 3:
        img = img[..., :3]
    img = img.contiguous().float()
    if img.numel() and float(img.max()) > 1.5:
        img = img / 255.0
    n = int(img.shape[0])
    if n < 5:
        return None
    fit = n
    while fit % 17 != 5 and fit > 5:
        fit -= 1
    if fit != n:
        img = img[:fit].contiguous()
    return img


def _take_replace_video1(seg, fps):
    """只取本段源片窗口，不要整条源片，也不要把角色卡当 Video 1。"""
    if not isinstance(seg, dict):
        return None, None
    img = _snap_ref_video_frames_down(seg.get("motion_frames"))
    if img is None:
        return None, None
    aud = seg.get("motion_audio")
    if isinstance(aud, dict) and aud.get("waveform") is not None:
        try:
            aud = _trim_audio_to_frames(aud, int(img.shape[0]), fps)
        except Exception:
            pass
    else:
        aud = None
    return img, aud


def _videos_with_source_as_video1(source, existing=None):
    """本段源片固定为 ref_video_0 / <Video 1>，导演台里已有的参考视频往后顺延。"""
    out = {"ref_video_0": source}
    if isinstance(existing, dict):
        def _kord(k):
            try:
                return int(str(k).rsplit("_", 1)[-1])
            except Exception:
                return 0
        i = 1
        for _, v in sorted(existing.items(), key=lambda kv: _kord(kv[0])):
            if v is None or not tensor_has_image(v):
                continue
            if v is source:
                continue
            out[f"ref_video_{i}"] = v
            i += 1
    elif existing is not None and tensor_has_image(existing) and existing is not source:
        out["ref_video_1"] = existing
    return out


def _lowpass_nhwc(image, step: int):
    """对 NHWC 或 HWC 做面积缩小再双线性放大，得到低频层。只给色调补偿用。"""
    import torch.nn.functional as F
    x = image
    squeeze = False
    if x.ndim == 3:
        x = x.unsqueeze(0)
        squeeze = True
    if x.ndim != 4:
        return image
    t = x.movedim(-1, 1).float()
    _n, _c, h, w = t.shape
    step = max(1, int(step))
    hs = max(1, (int(h) + step - 1) // step)
    ws = max(1, (int(w) + step - 1) // step)
    if hs == int(h) and ws == int(w):
        out = x
    else:
        small = F.interpolate(t, size=(hs, ws), mode="area")
        out = F.interpolate(small, size=(int(h), int(w)), mode="bilinear", align_corners=False)
        out = out.movedim(1, -1)
    if squeeze:
        out = out[0]
    return out.contiguous()


def _apply_replace_tone_compensate(prev_frames, new_frames, window: int = 8, overlap: int | None = None):
    """
    把本段成片的曝光/颜色对齐到上一段尾巴，只改颜色，不锁动作、不平移画面。

    对齐小黑 V2 / MiniMaxH3ToneCompensate 的 frame_shift：必须在裁掉重叠之前调用。
    上一段尾巴与本段片头重叠是同一段内容的再生成，按逐帧 RGB 均值差做加法漂移，
    重叠区对上，显示区沿用重叠最后一帧的漂移，接缝两侧均值才能对上。
    若全局漂移之后还有局部反向色差，再对显示区做一层较弱的低频残差短过渡。
    window 保留签名。overlap 为本段重叠帧数；裁完后再调时传 1。
    """
    prev = _as_video_frames(prev_frames)
    new = _as_video_frames(new_frames)
    if prev is None or new is None or int(prev.shape[0]) < 1 or int(new.shape[0]) < 1:
        return new_frames, False, None
    _ = window
    ov = int(overlap) if overlap is not None else 1
    n = max(0, min(int(ov), int(prev.shape[0]), int(new.shape[0])))
    a = prev.detach().float().contiguous()
    out = new.detach().float().contiguous().clone()
    if a.shape[-1] > 3:
        a = a[..., :3]
    scale_back = False
    if float(a.max()) > 1.5:
        a = a / 255.0
    if float(out.max()) > 1.5:
        out = out / 255.0
        scale_back = True
    if a.shape[1:3] != out.shape[1:3]:
        import comfy
        a = comfy.utils.common_upscale(
            a.movedim(-1, 1).float(), int(out.shape[2]), int(out.shape[1]), "bilinear", "disabled",
        ).movedim(1, -1).contiguous()
    c = min(3, int(out.shape[-1]), int(a.shape[-1]))
    drift_last = None
    if n >= 1:
        fit_src = a[-n:, ..., :c]
        fit_tgt = out[:n, ..., :c]
        drift = fit_tgt.mean(dim=(1, 2), keepdim=True) - fit_src.mean(dim=(1, 2), keepdim=True)
        out[:n, ..., :c] = (out[:n, ..., :c] - drift).clamp(0.0, 1.0)
        drift_last = drift[-1]
        if int(out.shape[0]) > n:
            out[n:, ..., :c] = (out[n:, ..., :c] - drift_last).clamp(0.0, 1.0)
        try:
            d = [float(x) for x in drift_last.detach().cpu().reshape(-1).tolist()[:3]]
            log.info(
                "[LazyH3] 色调补偿 frame_shift 重叠=%d 末帧漂移=%s",
                n, d,
            )
        except Exception:
            pass
    # 显示区：全局均值对上之后，若还有局部反向色差，用低频残差短过渡补一层。
    displayed_start = n if int(out.shape[0]) > n else 0
    if int(out.shape[0]) > displayed_start:
        ref = a[-1, ..., :c]
        src = out[max(0, n - 1), ..., :c]
        coarse_step, fine_step, ramp, clamp_v = 64, 8, 8, 0.10
        res_c = _lowpass_nhwc(ref, coarse_step) - _lowpass_nhwc(src, coarse_step)
        res_f = _lowpass_nhwc(ref, fine_step) - _lowpass_nhwc(src, fine_step) - res_c
        res_c = res_c.clamp(-clamp_v, clamp_v)
        res_f = res_f.clamp(-clamp_v, clamp_v)
        rest = int(out.shape[0]) - displayed_start
        fade = (
            1.0 - torch.arange(rest, device=out.device, dtype=out.dtype) / float(max(1, ramp))
        ).clamp(0.0, 1.0).view(rest, 1, 1, 1)
        add = res_c.to(device=out.device, dtype=out.dtype).unsqueeze(0) + res_f.to(
            device=out.device, dtype=out.dtype
        ).unsqueeze(0) * fade
        out[displayed_start:, ..., :c] = (out[displayed_start:, ..., :c] + add).clamp(0.0, 1.0)
        try:
            peak = float(max(float(res_c.abs().max()), float(res_f.abs().max())))
            log.info(
                "[LazyH3] 色调补偿低频残差 粗步=%d 细步=%d 过渡=%d帧 残差峰=%.4f（仅显示区）",
                coarse_step, fine_step, ramp, peak,
            )
        except Exception:
            pass
    mean_in = a[-1, ..., :c].reshape(-1, c).mean(dim=0)
    idx = max(0, n - 1) if n >= 1 else 0
    mean_out = out[idx, ..., :c].reshape(-1, c).mean(dim=0)
    gain = mean_out / mean_in.clamp(min=1e-4)
    if scale_back:
        out = (out * 255.0).clamp(0.0, 255.0)
    return out.contiguous(), True, [float(x) for x in gain.detach().cpu().reshape(-1).tolist()[:3]]


def _rebuild_replace_segments(segs, total_frames: int, seconds: float, fps: float, timeline_data=None, src_frames=None, src_path=None, auto_cut=None) -> list:
    """按源片总帧数和分段秒数重排人物替换。源片多长切多少段。文本不限时长。镜头内段间衔接为首帧；镜头硬切处断开接力。"""
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    chunk = _replace_chunk_frames(seconds, fps)
    if auto_cut is None:
        mode = _read_replace_auto_cut_mode(timeline_data)
    else:
        mode = _coerce_replace_auto_cut_mode(auto_cut)
    shot_breaks = []
    try:
        if mode == "off":
            plan = _replace_content_plan(total_frames, chunk)
        else:
            plan, shot_breaks = _replace_layered_content_plan(
                total_frames, chunk, fps, mode,
                src_frames=src_frames, src_path=src_path,
            )
    except Exception as e:
        log.info("[LazyH3] 人物替换自动切段失败，回退固定 17k+5：%s", e)
        plan = _replace_content_plan(total_frames, chunk)
        shot_breaks = []
    covers = _replace_text_covers(timeline_data, int(sum(plan)) if plan else int(total_frames))
    templates = [
        s for s in (segs or [])
        if isinstance(s, dict) and not s.get("skip_first")
    ]
    if not templates:
        templates = [s for s in (segs or []) if isinstance(s, dict)]
    if not templates:
        templates = [{}]
    break_set = set(int(x) for x in (shot_breaks or []) if int(x) > 0)
    out = []
    cursor = 0
    total = max(1, int(sum(plan)))
    for i, n in enumerate(plan):
        mid = (cursor + (n / 2.0)) / float(total)
        idx = min(len(templates) - 1, max(0, int(mid * len(templates))))
        piece = dict(templates[idx])
        for key in (
            "motion_frames", "motion_audio", "source_video", "source_audio", "source_meta",
        ):
            piece.pop(key, None)
        piece["skip_first"] = False
        piece["mode"] = "ref"
        # 首帧：下一段锁上一段新脸。flf 在合并导演台里是尾帧，下一段会变成硬切。
        # 镜头硬切边界：本段标 cut，下一段 from_cut，断开 latent / replace_pin / prev stash。
        piece["link"] = "head"
        piece["replace_shot_start"] = bool(int(cursor) in break_set)
        piece["index"] = i
        picked = _prompt_for_replace_chunk(covers, cursor, n)
        if picked is not None:
            piece["prompt"] = picked
        if i == 0 and piece.get("image") is None:
            for src_t in templates:
                if isinstance(src_t, dict) and src_t.get("image") is not None:
                    piece["image"] = src_t.get("image")
                    break
        if i > 0:
            piece["image"] = None
        if piece.get("image") is None:
            piece["type"] = "text"
        elif str(piece.get("type") or "").lower() == "video":
            piece["type"] = "image"
        _set_replace_exact(piece, n, fps, cursor)
        end = int(cursor) + int(n)
        piece["replace_shot_end"] = bool(end in break_set)
        if piece.get("replace_shot_end"):
            piece["link"] = "cut"
        out.append(piece)
        cursor = end
    mode_txt = {
        "off": "固定17k+5",
        "shot": "镜头硬切+固定格",
        "shot_motion": "镜头硬切+运动粗筛",
    }.get(mode, str(mode))
    log.info(
        "[LazyH3] 人物替换自动分段：约%.2f秒 → 每段%d帧，成片=%s，合计%d帧，文本=%s，切点=%s，镜头边界=%s",
        float(seconds or 5),
        int(chunk),
        plan,
        int(sum(plan)),
        "按起点覆盖" if covers else "无主轨文本",
        mode_txt,
        list(shot_breaks) if shot_breaks else "无",
    )
    return out


def _split_replace_source(segs, frames, audio, fps: float, src_n: int | None = None) -> int:
    """
    人物替换切源，和运动续接无关。
    成片帧数相加等于源片。头尾多生成重叠帧（默认 22，17m+5 格），采样后裁掉，不计入成片。
    下一段片头这重叠窗口用来钉上一段成片结尾像素。
    """
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    src = _as_video_frames(frames)
    if src is not None:
        src_n = int(src.shape[0])
    elif src_n is None:
        src_n = _audio_span_frames(audio, fps)
    src_n = max(0, int(src_n or 0))
    aud = audio if isinstance(audio, dict) and audio.get("waveform") is not None else None
    cursor = 0
    first = True
    for i, s in enumerate(segs or []):
        if not isinstance(s, dict):
            continue
        s.pop("motion_frames", None)
        s.pop("motion_audio", None)
        s["motion_replace"] = True
        s["motion_is_rest"] = False
        s["motion_tail"] = 0
        s["motion_overlap"] = 0
        if s.get("skip_first"):
            s["motion_start"] = int(cursor)
            s["motion_len"] = 0
            s["motion_gen"] = int(s.get("content_len") or 0)
            continue
        if s.get("replace_exact"):
            content = max(1, int(s.get("content_len") or 1))
        else:
            content = h3_snap_nearest(_segment_cut_frames(s), fps, False)
        if int(cursor) >= int(src_n) > 0 and not s.get("replace_exact"):
            s["motion_start"] = int(cursor)
            s["motion_len"] = 0
            s["motion_gen"] = int(content)
            first = False
            continue
        head_req = 0 if first else _REPLACE_LOCK_FRAME
        if s.get("replace_shot_start"):
            head_req = 0
        tail_req = _REPLACE_LOCK_FRAME if _later_replace_segment(segs, i) else 0
        if s.get("replace_shot_end"):
            tail_req = 0
        overlap, gen = _replace_gen_span(content, fps, head_req, tail_req)
        start = max(0, int(cursor) - int(overlap))
        overlap = int(cursor) - int(start)
        s["motion_i0"] = int(start)
        s["motion_i1"] = int(start + int(gen))
        if src is None:
            s["motion_start"] = int(start)
            s["motion_len"] = int(gen)
            s["motion_overlap"] = int(overlap)
            s["motion_gen"] = int(gen)
            s["motion_is_rest"] = bool(int(src_n) - int(cursor) <= int(content))
            s["motion_frames"] = None
            head_a = _slice_indexed_audio(aud, start, start + int(gen), fps) if aud is not None else None
            if head_a is not None:
                s["motion_audio"] = _fit_audio_len(head_a, int(gen), fps)
            cursor = int(cursor) + int(content)
            first = False
            continue
        head_f = _slice_indexed_frames(src, start, start + int(gen))
        head_a = _slice_indexed_audio(aud, start, start + int(gen), fps)
        if (head_f is None or int(head_f.shape[0]) <= 0) and s.get("replace_exact"):
            if src is not None and int(src.shape[0]) > 0:
                head_f = src[-1:].contiguous()
        if head_f is None or int(head_f.shape[0]) <= 0:
            s["motion_start"] = int(start)
            s["motion_len"] = 0
            s["motion_overlap"] = 0
            s["motion_gen"] = int(gen if s.get("replace_exact") else content)
            first = False
            continue
        if int(head_f.shape[0]) < int(gen):
            head_f = _pad_video_hold(head_f, int(gen))
        if head_a is not None:
            head_a = _fit_audio_len(head_a, int(gen), fps)
        elif aud is not None:
            head_a = _slice_indexed_audio(aud, start, start + int(head_f.shape[0]), fps)
            if head_a is not None:
                head_a = _fit_audio_len(head_a, int(gen), fps)
        s["motion_start"] = int(start)
        s["motion_len"] = int(head_f.shape[0])
        s["motion_overlap"] = int(overlap)
        s["motion_gen"] = int(gen)
        s["motion_is_rest"] = bool(int(src_n) - int(cursor) <= int(content))
        s["motion_frames"] = head_f
        if head_a is not None:
            s["motion_audio"] = head_a
        cursor = int(cursor) + int(content)
        first = False
    return int(cursor)


def _audio_head(audio, n_frames: int, fps: float):
    """复制音频开头 n 帧，原音频不动。"""
    if not isinstance(audio, dict) or audio.get("waveform") is None or int(n_frames or 0) <= 0:
        return None
    wf = audio["waveform"]
    if not isinstance(wf, torch.Tensor):
        return None
    if wf.ndim == 2:
        wf = wf.unsqueeze(0)
    sr = int(audio.get("sample_rate") or 32000)
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    cut = int(round(float(n_frames) / fps * sr))
    total = int(wf.shape[-1])
    if cut <= 0 or total <= 0:
        return None
    cut = min(cut, total)
    return {
        "waveform": wf[..., :cut].contiguous().float().clone(),
        "sample_rate": sr,
    }


def _swap_audio_tail(base, new_tail, n_frames: int, fps: float):
    """用新的开头声音换掉上一段末尾同样长的一段，总长度不变。"""
    if not isinstance(base, dict) or base.get("waveform") is None:
        return base
    if not isinstance(new_tail, dict) or new_tail.get("waveform") is None:
        return base
    wf = base["waveform"]
    if not isinstance(wf, torch.Tensor):
        return base
    if wf.ndim == 2:
        wf = wf.unsqueeze(0)
    sr = int(base.get("sample_rate") or 32000)
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    cut = int(round(float(n_frames) / fps * sr))
    total = int(wf.shape[-1])
    if cut <= 0 or total <= cut:
        return base
    head = {"waveform": wf[..., : total - cut].contiguous(), "sample_rate": sr}
    merged = _cat_audio_pair(head, new_tail)
    return _fit_audio_len(merged, max(1, int(round(total / sr * fps))), fps)


def _remux_video_audio(path: str, audio) -> bool:
    """只换已保存视频里的声音，画面不动。"""
    if not path or not os.path.isfile(path):
        return False
    ffmpeg = _find_ffmpeg()
    if not ffmpeg or not isinstance(audio, dict):
        return False
    wav = None
    tmp = None
    try:
        fd, wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        if not _write_temp_wav(audio, wav):
            return False
        # 临时 mp4 写到输出同目录，避免跨盘 os.replace（C:\Temp → E:）触发 WinError 17。
        # 本函数只用于人物替换回写上一段声音。
        out_dir = os.path.dirname(os.path.abspath(path))
        fd2, tmp = tempfile.mkstemp(suffix=".mp4", dir=out_dir if out_dir else None)
        os.close(fd2)
        proc = subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-i", path, "-i", wav,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-af", "apad",
                "-shortest", tmp,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=180,
        )
        if proc.returncode != 0 or not os.path.isfile(tmp) or os.path.getsize(tmp) < 64:
            return False
        try:
            os.replace(tmp, path)
        except OSError:
            shutil.copy2(tmp, path)
            try:
                os.remove(tmp)
            except OSError:
                pass
        tmp = None
        return True
    except Exception as e:
        log.warning("[LazyH3] 替换上一段声音失败: %s", e)
        return False
    finally:
        for p in (wav, tmp):
            if p and os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass


def _encode_replace_pixel_tail(vae, frames, height: int, width: int):
    """把上一段成片像素尾重编码成 H3 视频 latent。只给人物替换用。"""
    import comfy

    img = frames
    if getattr(img, "ndim", 0) == 3:
        img = img.unsqueeze(0)
    if getattr(img, "ndim", 0) != 4 or int(img.shape[0]) < 1:
        raise RuntimeError("人物替换缺少上一段成片像素")
    if int(img.shape[-1]) > 3:
        img = img[..., :3]
    img = img.contiguous().float()
    if img.numel() and float(img.max()) > 1.5:
        img = img / 255.0
    stretched = comfy.utils.common_upscale(
        img.movedim(-1, 1).float(), int(width), int(height), "lanczos", "disabled",
    ).movedim(1, -1).contiguous()
    enc = vae.encode(stretched)
    if not isinstance(enc, torch.Tensor) or enc.ndim != 5 or int(enc.shape[2]) < 1:
        raise RuntimeError(f"人物替换像素重编码形状异常: {getattr(enc, 'shape', None)}")
    return enc


def _apply_replace_carry(
    target_latent,
    prev_frames,
    guide_frames: int,
    vae,
    source_stashed=None,
    include_audio: bool = True,
):
    """
    人物替换：把上一段采样 latent 尾部（重叠帧，默认 22）直拷进本段开头。
    重叠窗口遮罩保持 0：不去噪、不往成片显示区放开，由官方 inpaint 每步重新注入。
    不再把已裁成片像素做 VAE 重编码。缺少 latent 尾时直接报错，不改走像素重编码或单独生成。
    prev_frames / vae 保留参数只为兼容调用处，视频拷贝不使用它们。
    """
    import comfy.nested_tensor as nt

    if not isinstance(target_latent, dict):
        raise RuntimeError("人物替换续接缺少 latent")
    if not isinstance(source_stashed, dict) or not isinstance(source_stashed.get("video"), torch.Tensor):
        raise RuntimeError("人物替换缺少上一段采样 latent 尾，无法直拷")
    target_parts = _latent_stream_parts(target_latent)
    if len(target_parts) < 2:
        raise RuntimeError("人物替换续接需要音画 latent")
    video = target_parts[0]
    audio = target_parts[1]
    if not isinstance(video, torch.Tensor) or video.ndim != 5:
        raise RuntimeError("人物替换续接视频 latent 无效")

    frames = _align_replace_overlap(int(guide_frames))
    src_video = source_stashed.get("video")
    if src_video.ndim != 5 or int(src_video.shape[2]) < 1:
        raise RuntimeError("人物替换上一段采样 latent 无效，无法直拷")
    vtok = _replace_video_tokens(frames)
    if frames < 1 or vtok < 1:
        raise RuntimeError(f"人物替换重叠帧数无效: {frames}")
    if vtok >= int(video.shape[2]):
        raise RuntimeError(f"重叠 {frames} 帧（{vtok} 步）放不进本段 latent")
    if int(src_video.shape[2]) < vtok:
        raise RuntimeError(
            f"上一段 latent 只有 {int(src_video.shape[2])} 步，不够重叠 {frames} 帧（{vtok} 步）"
        )
    if int(src_video.shape[1]) != int(video.shape[1]) or tuple(src_video.shape[-2:]) != tuple(video.shape[-2:]):
        raise RuntimeError(
            f"人物替换 latent 尾尺寸不一致 {tuple(src_video.shape)} → {tuple(video.shape)}"
        )

    video = video.clone()
    tail = src_video[:, :, -vtok:].detach().to(device=video.device, dtype=video.dtype)
    video[:, :, :vtok] = tail.expand(video.shape[0], -1, -1, -1, -1)
    vmask = torch.ones(
        (1, 1, int(video.shape[2]), 1, 1),
        dtype=torch.float32,
        device=video.device,
    )
    vmask[:, :, :vtok] = 0

    audio = audio.clone()
    amask = torch.ones(
        (1, 1, 1, int(audio.shape[-1])),
        dtype=torch.float32,
        device=audio.device,
    )
    src_audio = source_stashed.get("audio")
    if include_audio and isinstance(src_audio, torch.Tensor) and src_audio.ndim == audio.ndim:
        atok = min(int(round(frames * 40 / 24)), int(src_audio.shape[-1]), int(audio.shape[-1]))
        if atok > 0:
            atail = src_audio[:1, ..., -atok:].to(device=audio.device, dtype=audio.dtype)
            expand_to = (int(audio.shape[0]),) + tuple(-1 for _ in range(atail.ndim - 1))
            audio[..., :atok] = atail.expand(*expand_to)
            ramp = torch.zeros(atok, dtype=amask.dtype, device=amask.device)
            release = min(_REPLACE_AUDIO_RELEASE, atok)
            idx = torch.arange(1, release + 1, dtype=amask.dtype, device=amask.device)
            ramp[-release:] = 0.5 - 0.5 * torch.cos(torch.pi * idx / float(release))
            amask[..., :atok] = ramp.reshape(1, 1, 1, -1)
    out = dict(target_latent)
    out["samples"] = nt.NestedTensor((video, audio))
    out["noise_mask"] = nt.NestedTensor((vmask, amask))
    return out, vtok, frames, None


def _replace_token_spans(n_tokens: int):
    """每个视频 latent 步覆盖的像素帧 [起, 止)。第 0、5、10… 步是 1 帧，其余 4 帧。"""
    spans = []
    cursor = 0
    for k in range(max(0, int(n_tokens))):
        step = 1 if (k % 5) == 0 else 4
        spans.append((cursor, cursor + step))
        cursor += step
    return spans, cursor


def _trim_replace_stash(stashed, overlap: int, content: int):
    """
    生成长度向上对齐后，多出来的在成片尾部丢掉。
    交给下一段的 latent 也要丢掉这一截，接缝才是成片的结尾。
    """
    if not isinstance(stashed, dict):
        return stashed
    video = stashed.get("video")
    if not isinstance(video, torch.Tensor) or video.ndim != 5:
        return stashed
    spans, total = _replace_token_spans(int(video.shape[2]))
    tail_drop = int(total) - int(overlap or 0) - int(content or 0)
    if tail_drop <= 0 or not spans:
        return stashed
    kept_end = int(total) - int(tail_drop)
    keep_tokens = 0
    covered = 0
    for start, end in spans:
        if start >= kept_end:
            break
        keep_tokens += 1
        covered = end
    if keep_tokens < 1 or keep_tokens >= int(video.shape[2]):
        return stashed
    out = dict(stashed)
    out["video"] = video[:, :, :keep_tokens].contiguous()
    audio = stashed.get("audio")
    if isinstance(audio, torch.Tensor) and int(audio.shape[-1]) > 0 and covered > 0:
        atok = int(round(float(covered) * 40.0 / 24.0))
        atok = max(1, min(int(audio.shape[-1]), atok))
        if atok < int(audio.shape[-1]):
            out["audio"] = audio[..., :atok].contiguous()
    return out


class _ReplaceDriftState:
    """采样过程中按当前 sigma 改写重叠区遮罩。接缝一侧少重绘，外侧多放。"""

    def __init__(self, video_shape, audio_shape, sigmas, prefix_steps: int):
        self.video_shape = tuple(int(v) for v in video_shape)
        self.audio_shape = tuple(int(v) for v in audio_shape)
        self.sigmas = self._schedule(sigmas)
        self.prefix_steps = int(prefix_steps)

    @staticmethod
    def _schedule(sigmas):
        if torch.is_tensor(sigmas):
            values = sigmas.detach().float().reshape(-1).cpu().tolist()
        else:
            values = list(sigmas or [])
        nums = []
        for v in values:
            try:
                n = float(v)
            except Exception:
                continue
            if math.isfinite(n) and n >= 0.0:
                nums.append(n)
        return tuple(sorted(set(nums), reverse=True))

    def _ratio(self, current: float) -> float:
        if not math.isfinite(current) or current <= 0.0:
            return 0.0
        tol = max(1e-7, abs(current) * 1e-6)
        nxt = 0.0
        for cand in self.sigmas:
            if cand < current - tol:
                nxt = cand
                break
        return max(0.0, min(1.0, nxt / current))

    def _weights(self, ratio: float):
        count = int(self.prefix_steps)
        taper = min(_REPLACE_DRIFT_TAPER, count)
        weights = [1.0] * (count - taper)
        weights.extend(float(taper - i - 1) / float(taper) for i in range(taper))
        scale = float(max(0.0, min(1.0, ratio)))
        return [w * scale for w in weights]

    def on_mask(self, sigma, denoise_mask, extra_options=None):
        if not self.sigmas and isinstance(extra_options, dict):
            self.sigmas = self._schedule(extra_options.get("sigmas"))
        if not torch.is_tensor(denoise_mask) or denoise_mask.ndim != 3:
            return denoise_mask
        shape = self.video_shape
        if len(shape) != 5 or int(denoise_mask.shape[0]) != shape[0]:
            return denoise_mask
        video_n = int(math.prod(shape[1:]))
        if int(denoise_mask.shape[-1]) < video_n or self.prefix_steps < 1:
            return denoise_mask
        current = float(torch.as_tensor(sigma).detach().float().reshape(-1)[0])
        output = denoise_mask.clone()
        video = output[..., :video_n].reshape(shape)
        weights = torch.tensor(
            self._weights(self._ratio(current)),
            device=video.device,
            dtype=video.dtype,
        )
        video[:, :, : self.prefix_steps] = weights.view(1, 1, -1, 1, 1)
        self.video_mask = torch.ceil(video[:, :1].float() * 256.0) / 256.0
        audio = output[..., video_n:]
        if int(audio.numel()) == int(math.prod(self.audio_shape)):
            self.audio_mask = audio.reshape(self.audio_shape)[:, :1].clone()
        else:
            self.audio_mask = None
        return output

    def on_apply(self, executor, *args, **kwargs):
        if getattr(self, "video_mask", None) is not None:
            kwargs["denoise_mask"] = self.video_mask
        if getattr(self, "audio_mask", None) is not None:
            kwargs["audio_denoise_mask"] = self.audio_mask
        return executor(*args, **kwargs)


def _install_replace_drift(model, latent, sigmas, prefix_steps: int):
    """克隆模型，只在这一段采样里改重叠遮罩。"""
    parts = _latent_stream_parts(latent)
    if len(parts) < 2 or not isinstance(parts[0], torch.Tensor) or parts[0].ndim != 5:
        raise RuntimeError("人物替换遮罩需要音画 latent")
    prefix_steps = int(prefix_steps)
    if prefix_steps < 1 or prefix_steps >= int(parts[0].shape[2]):
        raise RuntimeError("人物替换重叠步数超出本段")
    if model is None or not callable(getattr(model, "clone", None)):
        raise RuntimeError("模型不能克隆，无法单独改人物替换遮罩")
    patched = model.clone()
    if not callable(getattr(patched, "set_model_denoise_mask_function", None)):
        raise RuntimeError("当前 ComfyUI 没有动态降噪遮罩")
    state = _ReplaceDriftState(
        tuple(parts[0].shape),
        tuple(parts[1].shape),
        sigmas,
        prefix_steps,
    )
    patched.set_model_denoise_mask_function(state.on_mask)
    if callable(getattr(patched, "add_wrapper_with_key", None)):
        from comfy.patcher_extension import WrappersMP
        patched.add_wrapper_with_key(
            WrappersMP.APPLY_MODEL,
            "lazy_h3_replace_drift",
            state.on_apply,
        )
    return patched


def _next_keeps_motion(
    segs, index, link, have_latent, motion_continue, mc_len, workspace_ref,
    fps=None, timeline_data=None,
) -> bool:
    """下一段会不会拿本段采样 latent 做运续。和正式判断用同一套条件。"""
    if not have_latent or not motion_continue or int(mc_len or 0) <= 0:
        return False
    if index + 1 >= len(segs or []):
        return False
    if link == "cut":
        return False
    nxt = segs[index + 1]
    if not isinstance(nxt, dict):
        return False
    if workspace_ref and (
        nxt.get("skip_first")
        or str(nxt.get("type") or "").lower() == "video"
        or (
            isinstance(nxt.get("source_meta"), dict)
            and (
                nxt["source_meta"].get("imageFile")
                or nxt["source_meta"].get("videoFile")
                or nxt["source_meta"].get("fileName")
            )
        )
    ):
        # 主轨视频能读出来才会跳过一采。读不出来时下一段仍会运续。
        if _source_video_ok(nxt.get("source_video")) or _reload_main_source_video(
            nxt, fps or H3_FPS_DEFAULT, timeline_data, index + 1,
        ):
            return False
    if "motion_len" in nxt and _seg_motion_len(nxt, 0) > 0:
        return False
    return True


def _av_pixel_frames(latent) -> int:
    """视频 latent 对应的像素帧数。第 0 步 1 帧，其后每步 4 帧。"""
    parts = _nested_parts(latent.get("samples") if isinstance(latent, dict) else None)
    if not parts or not isinstance(parts[0], torch.Tensor) or parts[0].ndim != 5:
        return 0
    n = 0
    for k in range(int(parts[0].shape[2])):
        n += 1 if (k % 5) == 0 else 4
    return n


def _snapshot_keyframes(positive):
    """运续替换条件前，留下官方已经按画布编码好的关键帧。"""
    found = []
    if not isinstance(positive, (list, tuple)):
        return found
    for item in positive:
        if not (isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict)):
            continue
        for kf in item[1].get("minimax_keyframes") or []:
            if isinstance(kf, dict) and kf.get("latent") is not None:
                found.append(dict(kf))
        if found:
            break
    return found


def _tail_keyframes(saved, head_end: int, frame_count: int):
    """
    只把落在运续片头之后的锚点放回去（通常是下一段那张尾帧）。
    用原来的 latent，不再重编码。重编码尺寸和音画包对不上时，加速采样会炸。
    片头里的首帧不补：运续已经钉过，再钉一颗中间帧会让打包槽位和 token 错位。
    """
    keep = []
    seen = set()
    head_end = max(0, int(head_end or 0))
    frame_count = int(frame_count or 0)
    for kf in saved or []:
        if not isinstance(kf, dict) or kf.get("latent") is None:
            continue
        pos = int(kf.get("resolved_frame_index") or 0)
        if pos < head_end:
            continue
        if pos in seen:
            continue
        seen.add(pos)
        item = {
            "resolved_frame_index": pos,
            "motion_context_index": pos,
            "latent": kf["latent"],
        }
        if kf.get("audio_latent") is not None:
            item["audio_latent"] = kf["audio_latent"]
        # 中间帧：旧版布局只认首尾。真实下标放 motion_context_index。
        if frame_count > 1 and 0 < pos < frame_count - 1:
            item["resolved_frame_index"] = 0
        keep.append(item)
    return keep


def _append_keyframes(positive, keyframes):
    if not keyframes or not isinstance(positive, (list, tuple)):
        return positive
    out = []
    wrote = False
    for item in positive:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
            d = dict(item[1])
            kfs = list(d.get("minimax_keyframes") or [])
            kfs.extend(keyframes)
            d["minimax_keyframes"] = kfs
            out.append([item[0], d])
            wrote = True
        else:
            out.append(item)
    return out if wrote else positive


def _restore_tail_keyframes(positive, saved, head_end: int, latent=None):
    """运续清掉首尾锚点后，把片头之后的原关键帧按原 latent 接回去。"""
    keep = _tail_keyframes(saved, head_end, _av_pixel_frames(latent))
    if not keep:
        return positive
    return _append_keyframes(positive, keep)


def _h3_latent_index_for_frame(pixel_index: int) -> int:
    """像素帧 → 视频 latent 时间下标。第 0 个 token 是 1 帧，其后每 token 4 帧。"""
    pixel_index = max(0, int(pixel_index))
    acc = 0
    k = 0
    while True:
        span = 1 if (k % 5) == 0 else 4
        if pixel_index < acc + span:
            return k
        acc += span
        k += 1


def _pin_h3_ref_first(positive, latent, image, vae, frame_index: int = 0):
    """
    参考生没有首帧口。把一张图钉进视频 latent，并把这一格的降噪遮罩清掉。
    不写入关键帧列表：参考和关键帧叠在一起时，音画打包槽位会对不齐。
    """
    if image is None or vae is None or not isinstance(latent, dict):
        return positive, latent, False
    if not isinstance(image, torch.Tensor):
        return positive, latent, False
    img = image
    if img.ndim == 3:
        img = img.unsqueeze(0)
    if img.ndim != 4 or int(img.shape[0]) < 1:
        return positive, latent, False
    img = img[:1, ..., :3].contiguous()

    samples = latent.get("samples")
    parts = _nested_parts(samples)
    if not parts or not isinstance(parts[0], torch.Tensor) or parts[0].ndim != 5:
        log.warning("[LazyH3] 多参首帧：没有视频 latent，跳过")
        return positive, latent, False
    video = parts[0]
    if int(video.shape[2]) < 1:
        return positive, latent, False
    k = _h3_latent_index_for_frame(frame_index)
    if k >= int(video.shape[2]):
        log.warning(
            "[LazyH3] 多参首帧：像素帧 %d 对应 latent[%d]，超出长度 %d，跳过",
            int(frame_index), k, int(video.shape[2]),
        )
        return positive, latent, False

    ph = int(video.shape[3]) * 16
    pw = int(video.shape[4]) * 16
    try:
        stretched = comfy.utils.common_upscale(
            img.movedim(-1, 1).float(), pw, ph, "lanczos", "disabled",
        ).movedim(1, -1).contiguous()
        enc = vae.encode(stretched)
    except Exception as e:
        log.warning("[LazyH3] 多参首帧编码失败: %s", e)
        return positive, latent, False
    if not isinstance(enc, torch.Tensor) or enc.ndim != 5 or int(enc.shape[2]) < 1:
        log.warning("[LazyH3] 多参首帧编码形状异常: %s", getattr(enc, "shape", None))
        return positive, latent, False
    enc = enc[:, :, :1].detach()
    if int(enc.shape[1]) != int(video.shape[1]) or tuple(enc.shape[-2:]) != tuple(video.shape[-2:]):
        log.warning(
            "[LazyH3] 多参首帧尺寸对不上 编码=%s 视频=%s",
            tuple(enc.shape), tuple(video.shape),
        )
        return positive, latent, False

    video = video.clone()
    video[:, :, k:k + 1] = enc.to(device=video.device, dtype=video.dtype)
    new_parts = [video, *parts[1:]]

    import comfy.nested_tensor as nt

    out = dict(latent)
    if len(new_parts) >= 2:
        out["samples"] = nt.NestedTensor(tuple(new_parts))
    else:
        out["samples"] = video

    old_masks = _nested_parts(latent.get("noise_mask"))
    if (
        old_masks
        and isinstance(old_masks[0], torch.Tensor)
        and tuple(old_masks[0].shape) == tuple(video.shape)
    ):
        vmask = old_masks[0].clone().to(device=video.device, dtype=video.dtype)
    else:
        vmask = torch.ones(video.shape, device=video.device, dtype=video.dtype)
    vmask[:, :, k:k + 1] = 0
    if len(new_parts) >= 2:
        audio = new_parts[1]
        if (
            len(old_masks) >= 2
            and isinstance(old_masks[1], torch.Tensor)
            and tuple(old_masks[1].shape) == tuple(audio.shape)
        ):
            amask = old_masks[1].to(device=audio.device, dtype=audio.dtype)
        else:
            amask = torch.ones(audio.shape, device=audio.device, dtype=audio.dtype)
        out["noise_mask"] = nt.NestedTensor((vmask, amask))
    else:
        out["noise_mask"] = vmask

    return positive, out, True


def _paste_tail_as_head(frames: torch.Tensor, tail: torch.Tensor, n: int) -> torch.Tensor:
    """本段片头换成上一段末尾画面，衔接处前后一致。"""
    if not isinstance(frames, torch.Tensor) or frames.ndim != 4 or int(frames.shape[0]) < 1:
        return frames
    if not isinstance(tail, torch.Tensor):
        return frames
    src = tail.detach()
    if src.ndim == 3:
        src = src.unsqueeze(0)
    if src.ndim == 5:
        src = src.reshape(-1, src.shape[-3], src.shape[-2], src.shape[-1])
    if src.ndim != 4 or int(src.shape[0]) < 1:
        return frames
    n = max(1, min(int(n or 1), int(frames.shape[0]), int(src.shape[0])))
    src = src[-n:, ..., :3].float()
    if float(src.numel()) and float(src.max()) > 1.5:
        src = src / 255.0
    th, tw = int(frames.shape[1]), int(frames.shape[2])
    if int(src.shape[1]) != th or int(src.shape[2]) != tw:
        src = torch.nn.functional.interpolate(
            src.movedim(-1, 1), size=(th, tw), mode="bilinear", align_corners=False,
        ).movedim(1, -1)
    out = frames.clone()
    out[:n] = src.to(device=out.device, dtype=out.dtype).clamp(0, 1)
    return out


def _debug_save_dir(folder):
    """说明/调试文件放到片段目录下的「调试」子文件夹，不和视频混在一起。"""
    if not folder:
        return None
    path = os.path.join(str(folder), "调试")
    os.makedirs(path, exist_ok=True)
    return path


def _joinlock_note(folder, text: str) -> None:
    """把接缝锁定结果写到调试目录，不依赖控制台日志。"""
    try:
        folder = _debug_save_dir(folder)
        if not folder:
            return
        with open(os.path.join(folder, "joinlock_debug.txt"), "a", encoding="utf-8") as f:
            f.write(str(text).rstrip() + "\n")
    except Exception:
        pass


def _joinlock_first_png(folder, seg_idx: int, frames: torch.Tensor) -> None:
    try:
        if not folder or not isinstance(frames, torch.Tensor) or frames.ndim != 4 or int(frames.shape[0]) < 1:
            return
        arr = frames[0, ..., :3].detach().float().cpu().contiguous()
        if float(arr.max()) <= 1.5:
            arr = arr.clamp(0, 1) * 255.0
        else:
            arr = arr.clamp(0, 255)
        folder = _debug_save_dir(folder)
        if not folder:
            return
        path = os.path.join(folder, f"{int(seg_idx)}_接缝第一帧.png")
        import numpy as np
        from PIL import Image
        Image.fromarray(arr.numpy().astype("uint8"), mode="RGB").save(path)
    except Exception:
        pass


def _joinlock_dmad(a: torch.Tensor, b: torch.Tensor):
    try:
        if a is None or b is None:
            return None
        x = a.detach().float().cpu()[..., :3]
        y = b.detach().float().cpu()[..., :3]
        if x.ndim == 4:
            x = x[0]
        if y.ndim == 4:
            y = y[0]
        if x.shape != y.shape:
            return None
        if float(x.max()) > 1.5:
            x = x / 255.0
        if float(y.max()) > 1.5:
            y = y / 255.0
        return float((x - y).abs().mean() * 255.0)
    except Exception:
        return None


def _paste_lock_frame(frames: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """成片第一帧换成上一段尾帧，接缝人物和颜色对齐。"""
    if not isinstance(frames, torch.Tensor) or frames.ndim != 4 or int(frames.shape[0]) < 1:
        return frames
    if not isinstance(image, torch.Tensor):
        return frames
    img = image.detach()
    if img.ndim == 3:
        img = img.unsqueeze(0)
    if img.ndim != 4 or int(img.shape[0]) < 1:
        return frames
    img = img[:1, ..., :3].float()
    if float(img.max()) > 1.5:
        img = img / 255.0
    th, tw = int(frames.shape[1]), int(frames.shape[2])
    if int(img.shape[1]) != th or int(img.shape[2]) != tw:
        img = torch.nn.functional.interpolate(
            img.movedim(-1, 1), size=(th, tw), mode="bilinear", align_corners=False,
        ).movedim(1, -1)
    out = frames.clone()
    out[0] = img[0].to(device=out.device, dtype=out.dtype).clamp(0, 1)
    return out


def _fit_audio_len(audio: dict, n_frames: int, fps: float) -> dict:
    """把 AUDIO 精确裁/垫到 n_frames 对应采样数。"""
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return audio
    wf = audio["waveform"]
    if not isinstance(wf, torch.Tensor):
        wf = torch.as_tensor(wf)
    if wf.ndim == 2:
        wf = wf.unsqueeze(0)
    sr = int(audio.get("sample_rate") or 32000)
    # 向上取整，避免音频比画面短出半个采样，ffmpeg -shortest 把最后一帧切掉。
    need = max(1, int(math.ceil(float(n_frames) / max(float(fps), 1e-6) * sr - 1e-9)))
    cur = int(wf.shape[-1])
    if cur < need:
        wf = torch.nn.functional.pad(wf, (0, need - cur))
    elif cur > need:
        wf = wf[..., :need]
    return {"waveform": wf.contiguous().float(), "sample_rate": sr}


def _force_video_len(frames: torch.Tensor, n_frames: int) -> torch.Tensor:
    """视频精确到 n_frames（多裁少垫末帧）。"""
    n = max(1, int(n_frames))
    if frames is None or not isinstance(frames, torch.Tensor):
        return frames
    have = int(frames.shape[0])
    if have == n:
        return frames.contiguous()
    if have > n:
        return frames[:n].contiguous()
    pad = frames[-1:].repeat(n - have, 1, 1, 1)
    return torch.cat([frames, pad], dim=0).contiguous()


def _h3_audio_lock(av_latent: dict, source_audio: dict, audio_vae) -> dict:
    """
    Audio Lock：把源音频编码进 AV latent，音频 denoise_mask=0，只生成画面。
    对齐 VRGDG_MiniMaxH3AudioDrive / 官方 Audio Lock 思路。
    """
    if not isinstance(av_latent, dict) or "samples" not in av_latent:
        raise ValueError("Audio Lock 需要 AV LATENT")
    if not isinstance(source_audio, dict) or source_audio.get("waveform") is None:
        raise ValueError("Audio Lock 需要源 AUDIO")
    samples = av_latent["samples"]
    if not getattr(samples, "is_nested", False):
        raise ValueError("Audio Lock 需要 Nested AV latent")
    parts = list(samples.unbind())
    if len(parts) < 2:
        raise ValueError("Audio Lock 找不到音频半边 latent")
    video_latent, template_audio = parts[0], parts[1]

    wf = source_audio["waveform"]
    if not isinstance(wf, torch.Tensor):
        wf = torch.as_tensor(wf)
    if wf.ndim == 2:
        wf = wf.unsqueeze(0)
    sr = int(source_audio.get("sample_rate") or 32000)
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000) or 32000)
    if sr != vae_sr:
        try:
            import torchaudio
            wf = torchaudio.functional.resample(wf, sr, vae_sr)
            sr = vae_sr
        except Exception as e:
            log.warning("[LazyH3] Audio Lock 重采样失败: %s", e)

    encoded = audio_vae.encode(wf[:1].movedim(1, -1))
    # 对齐 template 时间维
    if isinstance(encoded, torch.Tensor) and isinstance(template_audio, torch.Tensor):
        if encoded.ndim == 4 and template_audio.ndim == 4:
            tb = int(template_audio.shape[0])
            if encoded.shape[0] == 1 and tb > 1:
                encoded = encoded.repeat(tb, 1, 1, 1)
            tt = int(template_audio.shape[-1])
            ct = int(encoded.shape[-1])
            if ct > tt:
                encoded = encoded[..., :tt]
            elif ct < tt:
                encoded = torch.nn.functional.pad(encoded, (0, tt - ct))
            encoded = encoded.to(device=template_audio.device, dtype=template_audio.dtype)

    import comfy.nested_tensor as nt

    out = dict(av_latent)
    out["samples"] = nt.NestedTensor((video_latent, encoded))
    out["noise_mask"] = nt.NestedTensor((
        torch.ones_like(video_latent),
        torch.zeros_like(encoded),
    ))
    return out


def _slice_drive_by_pieces(pieces, tl0: int, tl1: int, fps: float):
    """
    按驱动块映射时间线窗 → 文件真实区间后切片拼接。
    文件秒 = (trimStart + (时间线帧 - 块start)) / fps
    """
    from .lazy_h3_director import (
        _decode_audio_file,
        _resolve_input_media_path,
        _slice_audio,
    )

    fps = max(1.0, float(fps or 24))
    tl0 = int(tl0)
    tl1 = int(tl1)
    if tl1 <= tl0:
        return None

    file_cache = {}
    chunks = []
    for p in pieces or []:
        if not isinstance(p, dict):
            continue
        try:
            p_start = max(0, int(round(float(p.get("start") or 0))))
            p_len = max(1, int(round(float(p.get("length") or 0))))
            trim_start = max(0, int(round(float(p.get("trimStart") or 0))))
        except Exception:
            continue
        p_end = p_start + p_len
        # 与主轨窗相交
        a = max(tl0, p_start)
        b = min(tl1, p_end)
        if b <= a:
            continue
        fn = p.get("fileName") or p.get("audioFile") or p.get("name") or ""
        if not fn:
            continue
        if fn not in file_cache:
            path = _resolve_input_media_path(fn, "input")
            if not path:
                log.warning("[LazyH3] 驱动切片路径无效: %s", fn)
                continue
            decoded = _decode_audio_file(path)
            if decoded is None:
                continue
            file_cache[fn] = decoded
        src = file_cache[fn]
        # 时间线 a..b → 文件 (trimStart + a - p_start) ..
        f0 = (trim_start + (a - p_start)) / fps
        f1 = (trim_start + (b - p_start)) / fps
        part = _slice_audio(src, f0, f1)
        if part is None:
            continue
        chunks.append(part)
        log.info(
            "[LazyH3] 驱动映射 时间线%d–%d帧 → 文件%.2f–%.2fs (trimStart=%d 块start=%d)",
            a, b, f0, f1, trim_start, p_start,
        )

    if not chunks:
        return None
    if len(chunks) == 1:
        return chunks[0]

    # 拼接多块
    w0 = chunks[0]["waveform"]
    if not isinstance(w0, torch.Tensor):
        w0 = torch.as_tensor(w0)
    if w0.ndim == 2:
        w0 = w0.unsqueeze(0)
    sr = int(chunks[0].get("sample_rate") or 32000)
    ch = int(w0.shape[1])
    parts = [w0.float()]
    for c in chunks[1:]:
        w = c["waveform"]
        if not isinstance(w, torch.Tensor):
            w = torch.as_tensor(w)
        if w.ndim == 2:
            w = w.unsqueeze(0)
        if w.shape[1] != ch:
            if w.shape[1] == 1 and ch == 2:
                w = w.repeat(1, 2, 1)
            else:
                w = w[:, :ch, :]
        parts.append(w.float())
    return {
        "waveform": torch.cat(parts, dim=-1).contiguous(),
        "sample_rate": sr,
    }


def _prepare_segment_drive_audio(drive_original, seg, fps: float, pieces=None):
    """
    按主轨时间窗切片驱动音 → 仅对本段分离人声。
    优先用 pieces+trimStart 映射文件真实区间；否则按已对齐的 drive_original 切片。
    返回 (ref_audios_dict_or_None, original_slice_for_mux, content_len_frames)
    """
    from .lazy_h3_director import _slice_audio, _separate_vocals

    fps = max(1.0, float(fps or 24))
    content_len = int(seg.get("content_len") or seg.get("length_raw") or seg.get("length") or 0)
    content_len = max(5, content_len)
    designed_len = content_len
    tl0 = int(seg.get("timeline_start") or 0)
    tl1 = int(seg.get("timeline_end") or (tl0 + content_len))
    if tl1 < tl0 + content_len:
        tl1 = tl0 + content_len
    start_sec = tl0 / fps
    end_sec = tl1 / fps

    original_slice = None
    # ① 有裁切块：按 trimStart 直接取文件对应段（分镜/多参通用）
    if isinstance(pieces, list) and pieces:
        try:
            original_slice = _slice_drive_by_pieces(pieces, tl0, tl1, fps)
        except Exception as e:
            log.warning("[LazyH3] pieces 驱动映射失败，回退对齐轨: %s", e)
            original_slice = None

    # ② 回退：已时间线对齐的 drive_original
    if original_slice is None:
        if not isinstance(drive_original, dict) or drive_original.get("waveform") is None:
            return None, None, None
        original_slice = _slice_audio(drive_original, start_sec, end_sec)

    if original_slice is None:
        log.warning("[LazyH3] 段驱动音切片为空 start=%.2f end=%.2f", start_sec, end_sec)
        return None, None, designed_len
    # 成片按分镜 content_len（秒×fps），音频定长跟上，不按采样数把成片裁短
    vocals = _separate_vocals(original_slice)
    vocals = _fit_audio_len(vocals, designed_len, fps)
    original_slice = _fit_audio_len(original_slice, designed_len, fps)
    log.info(
        "[LazyH3] 段音频切片 时间线%.2f→%.2fs ≈%d帧 pieces=%s（仅本段分离）",
        start_sec, end_sec, designed_len,
        "有" if (isinstance(pieces, list) and pieces) else "无",
    )
    return {"ref_audio_0": vocals}, original_slice, designed_len


def _build_lock_audio_with_head(
    drive_original,
    content_vocals: dict,
    head_frames: int,
    fps: float,
    timeline_start: int,
) -> dict:
    """
    续接专用：Lock 音与画面同结构 = [片头音 | 本段音]。
    片头优先取驱动原音在 timeline_start 之前的真实片段，不够则静音补齐。
    head_frames<=0 时原样返回本段音（不开续接逻辑不变）。
    """
    if head_frames <= 0 or content_vocals is None:
        return content_vocals
    from .lazy_h3_director import _slice_audio

    fps = max(1.0, float(fps or 24))
    head_frames = max(0, int(head_frames))

    vw = content_vocals["waveform"]
    if not isinstance(vw, torch.Tensor):
        vw = torch.as_tensor(vw)
    if vw.ndim == 2:
        vw = vw.unsqueeze(0)
    sr = int(content_vocals.get("sample_rate") or 32000)
    ch = int(vw.shape[1]) if vw.ndim >= 2 else 2

    head = None
    if isinstance(drive_original, dict) and drive_original.get("waveform") is not None:
        end0 = float(timeline_start) / fps
        start0 = max(0.0, end0 - head_frames / fps)
        if end0 > start0 + 1e-6:
            head = _slice_audio(drive_original, start0, end0)
    if head is None:
        need = max(1, int(round(head_frames / fps * sr)))
        head = {
            "waveform": torch.zeros(1, ch, need, dtype=torch.float32),
            "sample_rate": sr,
        }
    head = _fit_audio_len(head, head_frames, fps)
    hw = head["waveform"]
    if not isinstance(hw, torch.Tensor):
        hw = torch.as_tensor(hw)
    if hw.ndim == 2:
        hw = hw.unsqueeze(0)
    if hw.shape[1] != vw.shape[1]:
        if hw.shape[1] == 1 and vw.shape[1] == 2:
            hw = hw.repeat(1, 2, 1)
        elif hw.shape[1] == 2 and vw.shape[1] == 1:
            vw = vw.repeat(1, 2, 1)
        else:
            m = min(int(hw.shape[1]), int(vw.shape[1]))
            hw = hw[:, :m, :]
            vw = vw[:, :m, :]
    locked = {
        "waveform": torch.cat([hw.float(), vw.float()], dim=-1).contiguous(),
        "sample_rate": sr,
    }
    log.info(
        "[LazyH3] 续接 Lock 音: 片头%d帧+本段（对齐画面[续接|内容]）",
        head_frames,
    )
    return locked


def _safe_save_name(name: str) -> str:
    """清洗为 output 子文件夹名。"""
    s = (name or "lazy_h3").strip()
    s = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", s)
    s = s.strip(" .") or "lazy_h3"
    return s[:120]


def _ensure_segment_save_dir(save_name: str) -> str:
    """output/{保存名称}/，不存在则创建。"""
    base = folder_paths.get_output_directory()
    folder = os.path.join(base, _safe_save_name(save_name))
    os.makedirs(folder, exist_ok=True)
    return folder


def _latent_stream_parts(latent):
    """取出 H3 AV latent 的 video/audio 张量列表。"""
    latent = _as_latent_dict(latent)
    samples = latent.get("samples")
    if samples is None:
        return []
    if hasattr(samples, "unbind"):
        try:
            return list(samples.unbind())
        except Exception:
            pass
    parts = _nested_parts(samples)
    if parts:
        return list(parts)
    if isinstance(samples, (list, tuple)):
        return list(samples)
    if isinstance(samples, torch.Tensor):
        return [samples]
    return []


def _audio_has_sound(audio) -> bool:
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return False
    wf = audio.get("waveform")
    if not isinstance(wf, torch.Tensor) or wf.numel() <= 0:
        return False
    try:
        return float(wf.abs().max()) >= 1e-5
    except Exception:
        return False


def _clone_audio(audio):
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return audio
    wf = audio.get("waveform")
    if not isinstance(wf, torch.Tensor):
        return audio
    return {
        "waveform": wf.detach().cpu().contiguous().float().clone(),
        "sample_rate": int(audio.get("sample_rate") or 32000),
    }


def _source_video_ok(src) -> bool:
    if not isinstance(src, torch.Tensor) or src.numel() <= 0:
        return False
    if src.ndim < 4:
        return False
    return int(src.shape[0]) >= 2


def _reload_main_source_video(seg, fps, timeline_data=None, index=0) -> bool:
    """
    导演台缓存可能被就地清空 source_video。
    有有效张量则直接用；否则按 source_meta / 时间线重新读文件。
    """
    if not isinstance(seg, dict):
        return False
    src = seg.get("source_video")
    if _source_video_ok(src):
        return True

    raw = seg.get("source_meta") if isinstance(seg.get("source_meta"), dict) else None
    if not isinstance(raw, dict) or not (
        raw.get("imageFile") or raw.get("videoFile") or raw.get("fileName")
    ):
        raw = None
        try:
            from .lazy_h3_director import _timeline_main_segments, _is_main_track_video_seg

            raw_segs = _timeline_main_segments(timeline_data or "")
            cand = raw_segs[index] if 0 <= int(index) < len(raw_segs) else None
            if not _is_main_track_video_seg(cand):
                cand = None
                try:
                    st = int(seg.get("timeline_start") or 0)
                    ln = int(seg.get("content_len") or seg.get("length") or 0)
                except Exception:
                    st, ln = 0, 0
                best_ov = 0
                for s in raw_segs:
                    if not _is_main_track_video_seg(s):
                        continue
                    a = int(s.get("start") or 0)
                    b = a + int(s.get("length") or 0)
                    ov = min(st + max(ln, 1), b) - max(st, a)
                    if ov > best_ov:
                        best_ov = ov
                        cand = s
                if isinstance(cand, dict) and not seg.get("source_offset"):
                    seg["source_offset"] = max(0, st - int(cand.get("start") or 0))
            if _is_main_track_video_seg(cand):
                raw = cand
        except Exception as e:
            log.warning("[LazyH3] 段#%d 时间线主轨视频定位失败: %s", index + 1, e)
            raw = None
    if not isinstance(raw, dict):
        return False
    raw = dict(raw)
    if not (raw.get("imageFile") or raw.get("videoFile")):
        raw["imageFile"] = raw.get("fileName") or ""
    try:
        off = max(0, int(seg.get("source_offset") or 0))
    except Exception:
        off = 0
    try:
        need = int(seg.get("content_len") or 0)
    except Exception:
        need = 0
    try:
        base_trim = float(raw.get("trimStart") or 0)
    except Exception:
        base_trim = 0.0
    # 只解码这一段，不把整条长视频读进内存。
    if need >= 2:
        raw["trimStart"] = base_trim + off
        raw["length"] = need
        off = 0
    try:
        from .wan_director import _load_video_tensor
        from .lazy_h3_director import _load_video_audio

        source_video = _load_video_tensor(raw, float(fps), required=False)
    except Exception as e:
        log.warning("[LazyH3] 段#%d 主轨视频重载失败: %s", index + 1, e)
        return False
    if not _source_video_ok(source_video):
        return False
    source_video = source_video.contiguous().clone()
    seg["source_video"] = source_video
    seg["skip_first"] = True
    seg["mode"] = "skip"
    seg["type"] = "video"
    try:
        aud_raw = dict(raw)
        seg["source_audio"] = _load_video_audio(aud_raw, float(fps), int(source_video.shape[0]))
    except Exception as e:
        log.warning("[LazyH3] 段#%d 主轨视频原声重载失败: %s", index + 1, e)
    log.info(
        "[LazyH3] 段#%d 已从文件重载主轨视频：%d帧（缓存张量已失效）",
        index + 1,
        int(source_video.shape[0]),
    )
    return True


def _frames_from_main_source_video(seg, fps, seg_drive_slice):
    """
    多参主轨视频：跳过一采，用原片当输入。
    声音优先用主轨视频原声，超分/二采/补帧后仍混进成片。
    返回 (frames, audio, content_len) 或 None。
    """
    src = seg.get("source_video") if isinstance(seg, dict) else None
    if not isinstance(src, torch.Tensor) or src.numel() <= 0:
        return None
    if src.ndim == 3:
        src = src.unsqueeze(0)
    if int(src.shape[0]) < 2:
        return None
    # clone：避免后处理就地改帧污染导演台缓存。原片不补到 17k+5。
    frames = src.detach().cpu().contiguous().float().clone()
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    n = int(frames.shape[0])
    audio = None
    src_audio = seg.get("source_audio") if isinstance(seg, dict) else None
    if _audio_has_sound(src_audio):
        try:
            audio = _clone_audio(_fit_audio_len(src_audio, n, fps))
        except Exception:
            audio = _clone_audio(src_audio)
    if audio is None and _audio_has_sound(seg_drive_slice):
        try:
            audio = _clone_audio(_fit_audio_len(seg_drive_slice, n, fps))
        except Exception:
            audio = _clone_audio(seg_drive_slice)
    if audio is None:
        audio = empty_audio(float(n) / fps, 32000)
    return frames, audio, n


def _seg_name_raw(seg_idx: int) -> str:
    """原生成视频：1.mp4"""
    return f"{int(seg_idx)}.mp4"


def _seg_name_upscale(seg_idx: int) -> str:
    """超分视频：1_超分.mp4"""
    return f"{int(seg_idx)}_超分.mp4"


def _seg_name_face(seg_idx: int) -> str:
    """二采修脸视频：1_脸修.mp4"""
    return f"{int(seg_idx)}_脸修.mp4"


def _seg_name_rife(seg_idx: int) -> str:
    """补帧视频：1_补帧.mp4"""
    return f"{int(seg_idx)}_补帧.mp4"


def _seg_name_post(seg_idx: int) -> str:
    """旧版合并文件名，拼合时兼容。"""
    return f"{int(seg_idx)}_超分补帧.mp4"


def _seg_file_ok(path: str | None) -> bool:
    return bool(path) and os.path.isfile(path) and os.path.getsize(path) > 64


def _best_seg_video(save_dir: str, seg_idx: int) -> str | None:
    """成片优先：补帧 > 脸修 > 超分 > 旧超分补帧 > 原片。"""
    for fn in (_seg_name_rife, _seg_name_face, _seg_name_upscale, _seg_name_post, _seg_name_raw):
        p = os.path.join(save_dir, fn(seg_idx))
        if _seg_file_ok(p):
            return p
    return None


def _seg_name_latent(seg_idx: int) -> str:
    return f"{int(seg_idx)}.safetensors"


def _release_mem(*objs):
    """尽量释放张量/缓存。"""
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    try:
        comfy.model_management.soft_empty_cache()
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


_CACHE_KEEP = 2
_SEG_HEAVY_KEYS = ("source_video", "source_audio", "motion_frames", "motion_audio")


def _clone_heavy(value):
    """拷出独立张量，避免切片还挂着整段存储。"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, dict) and isinstance(value.get("waveform"), torch.Tensor):
        return {
            "waveform": value["waveform"].detach().cpu().contiguous().clone(),
            "sample_rate": int(value.get("sample_rate") or 32000),
        }
    return value


def _meta_has_file(meta) -> bool:
    return isinstance(meta, dict) and bool(
        meta.get("imageFile") or meta.get("videoFile") or meta.get("fileName")
    )


def _defer_segment_pixels(seg) -> None:
    """这一段先不留画面，轮到它再按文件读。"""
    if not isinstance(seg, dict):
        return
    seg["source_video"] = None
    seg["source_audio"] = None
    img = seg.get("image")
    if isinstance(img, torch.Tensor) and getattr(img, "ndim", 0) >= 4 and int(img.shape[0]) >= 2:
        seg["image"] = img[:1].detach().cpu().contiguous().clone()


def _retain_segment_window(segs, keep: int = _CACHE_KEEP) -> None:
    """只留最近 keep 段的画面和声音，更早的段卸掉。"""
    keep = max(1, int(keep))
    for i, seg in enumerate(segs or []):
        if not isinstance(seg, dict):
            continue
        if i < keep:
            for key in _SEG_HEAVY_KEYS:
                if seg.get(key) is not None:
                    seg[key] = _clone_heavy(seg.get(key))
            continue
        for key in _SEG_HEAVY_KEYS:
            seg[key] = None
        img = seg.get("image")
        if isinstance(img, torch.Tensor) and getattr(img, "ndim", 0) >= 4 and int(img.shape[0]) >= 2:
            seg["image"] = img[:1].detach().cpu().contiguous().clone()
    _release_mem()
    log.info("[LazyH3] 段缓存只留近%d段", keep)


def _release_segment_slot(segs, index: int, pinned=()) -> None:
    """卸掉已经用完的那一段。衔接用的上一段不在这里。"""
    if index < 0 or index >= len(segs or []):
        return
    seg = segs[index]
    if not isinstance(seg, dict):
        return
    held = tuple(p for p in pinned if p is not None)
    freed = False
    for key in _SEG_HEAVY_KEYS:
        old = seg.get(key)
        if old is None or any(old is p for p in held):
            continue
        seg[key] = None
        freed = True
    img = seg.get("image")
    if isinstance(img, torch.Tensor) and getattr(img, "ndim", 0) >= 4 and int(img.shape[0]) >= 2:
        if not any(img is p for p in held):
            seg["image"] = img[:1].detach().cpu().contiguous().clone()
            freed = True
    if freed:
        _release_mem()
        log.info("[LazyH3] 已卸载段#%d 缓存", index + 1)


def _release_saved_clip(clips, audios, files, index: int, pinned, drop_audio: bool) -> None:
    """成片已落盘就从内存卸掉。跑第3段卸第1段。不删磁盘文件。"""
    if index < 0 or index >= len(clips or []):
        return
    aligned = len(files or []) == len(clips)
    saved = bool(aligned and index < len(files) and files[index])
    old = clips[index]
    held = tuple(p for p in (pinned or ()) if p is not None)
    freed = False
    if saved and isinstance(old, torch.Tensor) and not any(old is p for p in held):
        clips[index] = None
        freed = True
    if drop_audio and index < len(audios or []) and audios[index] is not None:
        audios[index] = None
        freed = True
    if freed:
        _release_mem()
        log.info("[LazyH3] 已卸载段#%d 成片缓存", index + 1)


def _tensor_clip(value) -> bool:
    return isinstance(value, torch.Tensor) and getattr(value, "ndim", 0) == 4 and int(value.shape[0]) >= 1


def _ensure_segment_cache(seg, index, fps, timeline, motion_path, motion_fps, motion_audio, motion_src) -> None:
    """当前段缺画面时按文件补上。只读这一段。"""
    if not isinstance(seg, dict):
        return
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    if (seg.get("skip_first") or isinstance(seg.get("source_meta"), dict)) and not _source_video_ok(seg.get("source_video")):
        _reload_main_source_video(seg, fps, timeline, index)
    try:
        i0 = int(seg.get("motion_i0")) if seg.get("motion_i0") is not None else None
        i1 = int(seg.get("motion_i1")) if seg.get("motion_i1") is not None else None
    except Exception:
        i0, i1 = None, None
    if i0 is None or i1 is None or i1 <= i0 or _tensor_clip(seg.get("motion_frames")):
        return
    frames = None
    if motion_src is not None:
        frames = _slice_indexed_frames(motion_src, i0, i1)
        if isinstance(frames, torch.Tensor):
            frames = frames.detach().cpu().contiguous().clone()
    elif motion_path:
        try:
            from .lazy_h3_director import _load_motion_frame_range
            frames = _load_motion_frame_range(motion_path, motion_fps or fps, i0, i1)
        except Exception as e:
            log.warning("[LazyH3] 段#%d 人物替换画面读取失败: %s", index + 1, e)
            frames = None
    if not isinstance(frames, torch.Tensor) or int(frames.shape[0]) < 1:
        return
    try:
        want = int(seg.get("motion_len") or frames.shape[0])
    except Exception:
        want = int(frames.shape[0])
    if want > int(frames.shape[0]):
        frames = _pad_video_hold(frames, want)
    seg["motion_frames"] = frames
    if seg.get("motion_audio") is None and isinstance(motion_audio, dict):
        aud = _slice_indexed_audio(motion_audio, i0, i1, fps)
        if aud is not None:
            try:
                seg["motion_audio"] = _fit_audio_len(aud, int(frames.shape[0]), fps)
            except Exception:
                seg["motion_audio"] = aud
    log.info("[LazyH3] 段#%d 已读入本段画面 %d帧", index + 1, int(frames.shape[0]))


def _save_segment_latent(folder: str, seg_idx: int, latent) -> str | None:
    """
    保存 sampler 输出的 raw AV latent。
    优先写成 H3 Latent Relay 格式（streams.video / streams.audio + relay_kit_meta），
    便于硬拷续接；写失败时再回退旧的 h3_motion_context_av_v1。
    文件：1.safetensors
    """
    path = os.path.join(folder, _seg_name_latent(seg_idx))
    core = _load_relay_core()
    if core is not None:
        try:
            core.save_av_latent(
                latent,
                path,
                note="lazy_h3_seg_%d" % int(seg_idx),
                lineage={
                    "run_id": os.path.basename(folder.rstrip(os.sep)) or "lazy_h3",
                    "stage_index": int(seg_idx) - 1,
                    "parent_stage": (int(seg_idx) - 2) if int(seg_idx) > 1 else "",
                    "pack": "lazy_h3_relay_seg",
                },
            )
            log.info("[LazyH3] 已存 Relay latent: %s", path)
            return path
        except Exception as e:
            log.warning("[LazyH3] Relay 格式落盘失败，回退旧格式: %s", e)
    try:
        from safetensors.torch import save_file as st_save
    except ImportError:
        log.warning("[LazyH3] 无 safetensors，跳过 latent 保存")
        return None
    parts = _latent_stream_parts(latent)
    if not parts:
        log.warning("[LazyH3] 段#%d latent 无流，跳过", seg_idx)
        return None
    video = parts[0]
    if not isinstance(video, torch.Tensor):
        log.warning("[LazyH3] 段#%d video latent 非 Tensor，跳过", seg_idx)
        return None
    video = video.detach().cpu().contiguous()
    data = {"video": video}
    if len(parts) >= 2 and isinstance(parts[1], torch.Tensor):
        data["audio"] = parts[1].detach().cpu().contiguous()
    else:
        log.warning("[LazyH3] 段#%d latent 无音频流，仅存视频 latent", seg_idx)
    st_save(data, path, metadata={"format": "h3_motion_context_av_v1"})
    log.info("[LazyH3] 已存 latent（旧格式）: %s", path)
    return path


def _find_ffmpeg() -> str | None:
    """定位 ffmpeg：imageio-ffmpeg 或系统 PATH。"""
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        p = get_ffmpeg_exe()
        if p and os.path.isfile(p):
            return p
    except Exception:
        pass
    for name in ("ffmpeg", "ffmpeg.exe"):
        p = shutil.which(name)
        if p:
            return p
    return None


def _write_temp_wav(audio: dict, path: str) -> bool:
    """把 AUDIO dict 写成临时 wav，供 ffmpeg 混流。"""
    if not isinstance(audio, dict) or "waveform" not in audio:
        return False
    try:
        w = audio["waveform"]
        if not isinstance(w, torch.Tensor):
            return False
        w = w.detach().float().cpu()
        if w.ndim == 3:
            w = w[0]
        elif w.ndim == 1:
            w = w.unsqueeze(0)
        sr = int(audio.get("sample_rate") or 32000)
        w = w.clamp(-1.0, 1.0)
        ch = int(w.shape[0])
        pcm = (w * 32767.0).round().to(torch.int16)
        if ch == 1:
            raw = pcm.reshape(-1).contiguous().numpy().tobytes()
        else:
            raw = pcm.transpose(0, 1).contiguous().reshape(-1).numpy().tobytes()
        with wave.open(path, "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(raw)
        return True
    except Exception as e:
        log.warning("[LazyH3] 临时 wav 失败: %s", e)
        return False


def _save_segment_video(
    folder: str,
    seg_idx: int,
    frames: torch.Tensor,
    audio: dict | None,
    fps: float,
    filename: str | None = None,
) -> str | None:
    """
    最终段 → 完整 mp4（画面+音频）。
    默认文件名：1.mp4；可传 filename=1_超分.mp4 / 1_脸修.mp4 / 1_补帧.mp4
    """
    if frames is None or not isinstance(frames, torch.Tensor) or frames.numel() == 0:
        return None
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        log.warning(
            "[LazyH3] 未找到 ffmpeg，无法保存完整视频。"
            "请 pip install imageio-ffmpeg 或安装系统 ffmpeg。"
        )
        return None
    try:
        import numpy as np
    except ImportError:
        log.warning("[LazyH3] 无 numpy，跳过视频保存")
        return None

    t = frames.detach().float().cpu().contiguous()
    if t.ndim != 4:
        log.warning("[LazyH3] 段#%d 画面维度异常 %s", seg_idx, tuple(t.shape))
        return None
    n, h, w, c = int(t.shape[0]), int(t.shape[1]), int(t.shape[2]), int(t.shape[3])
    if c > 3:
        t = t[..., :3]
        c = 3
    elif c < 3:
        t = t.repeat(1, 1, 1, 3)[..., :3]
        c = 3
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        t = torch.nn.functional.pad(t.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h)).permute(0, 2, 3, 1)
        h, w = int(t.shape[1]), int(t.shape[2])
    arr = (t.clamp(0, 1).numpy() * 255.0).astype("uint8")
    del t
    fps = max(1.0, float(fps or 24.0))
    fname = (filename or "").strip() or _seg_name_raw(seg_idx)
    path = os.path.join(folder, fname)

    tmp_wav = None
    try:
        has_audio = False
        if isinstance(audio, dict) and "waveform" in audio:
            fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            has_audio = _write_temp_wav(audio, tmp_wav)
            if not has_audio and tmp_wav:
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass
                tmp_wav = None

        cmd = [
            ffmpeg, "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}",
            "-r", f"{fps:g}",
            "-i", "pipe:0",
        ]
        if has_audio and tmp_wav:
            cmd += ["-i", tmp_wav]
        cmd += [
            "-map", "0:v:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
            "-frames:v", str(n),
        ]
        if has_audio and tmp_wav:
            # -shortest：容器时长跟画面，避免 AAC 填充把时长撑长、拼片时被补帧。
            # apad 先把声音垫得不短于画面，否则声音少半个采样就会把最后一帧切掉。
            cmd += [
                "-map", "1:a:0",
                "-c:a", "aac", "-b:a", "192k",
                "-af", "apad",
                "-shortest",
            ]
        cmd.append(path)

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            # 分块写入管道，降低峰值
            chunk = 32
            assert proc.stdin is not None
            for i0 in range(0, n, chunk):
                proc.stdin.write(arr[i0 : i0 + chunk].tobytes())
            proc.stdin.close()
            err = proc.stderr.read() if proc.stderr else b""
            proc.wait(timeout=max(120, n * 2))
        except subprocess.TimeoutExpired:
            proc.kill()
            log.warning("[LazyH3] 段#%d ffmpeg 超时", seg_idx)
            return None
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            raise
        if proc.returncode != 0:
            msg = (err or b"").decode("utf-8", errors="replace")[:500]
            log.warning("[LazyH3] 段#%d ffmpeg 失败: %s", seg_idx, msg)
            return None
        if not os.path.isfile(path) or os.path.getsize(path) < 64:
            log.warning("[LazyH3] 段#%d mp4 未生成或过小", seg_idx)
            return None
        log.info(
            "[LazyH3] 已存视频: %s (%d帧 %dx%d @%.3ffps%s)",
            path, n, w, h, fps, " +音" if has_audio else "",
        )
        return path
    except Exception as e:
        log.warning("[LazyH3] 段#%d 视频保存失败: %s", seg_idx, e)
        return None
    finally:
        try:
            del arr
        except Exception:
            pass
        if tmp_wav:
            try:
                os.remove(tmp_wav)
            except Exception:
                pass


def _take_replace_source_audio(timeline_data):
    """人物替换成片：源片文件整段解码一次，不按分段去切。"""
    from .lazy_h3_director import _decode_audio_file, _parse_timeline, _resolve_input_media_path

    tdata = _parse_timeline(timeline_data or "")
    multi = tdata.get("h3MultiRef") if isinstance(tdata, dict) else None
    item = multi.get("motionGuide") if isinstance(multi, dict) else None
    if not isinstance(item, dict):
        return None
    fn = item.get("fileName") or item.get("videoFile") or item.get("name") or ""
    if not fn:
        return None
    path = _resolve_input_media_path(fn, "input")
    if not path:
        log.warning("[LazyH3] 人物替换源片找不到，无法取整段原声: %s", fn)
        return None
    decoded = _decode_audio_file(path)
    if not _audio_has_sound(decoded):
        log.warning("[LazyH3] 人物替换源片没有原声: %s", os.path.basename(str(path)))
        return None
    log.info("[LazyH3] 人物替换成片使用源片整段原声 %s", os.path.basename(str(path)))
    return _clone_audio(decoded)


def _take_main_source_audio_full(segs, timeline_data, fps: float):
    """同一主轨视频：从第一段 trimStart 到最后一段结尾，解码一次再切一次。"""
    from .lazy_h3_director import (
        _decode_audio_file,
        _is_main_track_video_seg,
        _resolve_input_media_path,
        _slice_audio,
        _timeline_main_segments,
    )

    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    clips = []
    try:
        for s in _timeline_main_segments(timeline_data or ""):
            if _is_main_track_video_seg(s):
                clips.append(s)
    except Exception as e:
        log.warning("[LazyH3] 主轨原视频定位失败: %s", e)
        clips = []
    if not clips:
        for s in segs or []:
            meta = s.get("source_meta") if isinstance(s, dict) else None
            if not isinstance(meta, dict):
                continue
            if meta.get("imageFile") or meta.get("videoFile") or meta.get("fileName"):
                clips.append(meta)
    if not clips:
        return None

    def _file_of(s):
        return str(s.get("imageFile") or s.get("videoFile") or s.get("fileName") or "")

    files = {_file_of(s) for s in clips}
    files.discard("")
    if len(files) != 1:
        if len(files) > 1:
            log.info("[LazyH3] 主轨原视频不是同一文件，不抽整段原声")
        return None
    spans = []
    for s in clips:
        try:
            trim = max(0, int(round(float(s.get("trimStart") or 0))))
            length = max(0, int(round(float(s.get("length") or 0))))
        except Exception:
            continue
        if length <= 0:
            continue
        spans.append((trim, trim + length))
    if not spans:
        return None
    start_f = spans[0][0]
    end_f = spans[-1][1]
    if end_f <= start_f:
        return None
    path = _resolve_input_media_path(_file_of(clips[0]), "input")
    if not path:
        log.warning("[LazyH3] 主轨原视频路径无效: %s", _file_of(clips[0]))
        return None
    decoded = _decode_audio_file(path)
    if decoded is None:
        return None
    sliced = _slice_audio(decoded, start_f / fps, end_f / fps)
    if not _audio_has_sound(sliced):
        return None
    log.info(
        "[LazyH3] 主轨原视频整段原声 %.2f–%.2fs（解码一次） %s",
        start_f / fps,
        end_f / fps,
        os.path.basename(str(path)),
    )
    return _clone_audio(sliced)


def _resolve_final_audio(drive, audios, n_frames: int, fps: float, source_full=None):
    """
    成片声音：各段原音优先拼接。没有各段原音时才用原视频整段，最后才用驱动整轨。
    长度不够或超出时只在结尾补静音或裁掉，中间不重采样。
    返回 (audio_or_None, 来源说明)
    """
    n = max(1, int(n_frames or 1))
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    cat = None
    try:
        if audios and any(_audio_has_sound(a) for a in audios):
            cat = cat_audio(list(audios))
    except Exception as e:
        log.warning("[LazyH3] 段音频拼接失败: %s", e)
        cat = None
    if _audio_has_sound(cat):
        try:
            return _fit_audio_len(cat, n, fps), "各段原音"
        except Exception as e:
            log.warning("[LazyH3] 段音频定长失败: %s", e)
    if _audio_has_sound(source_full):
        try:
            return _fit_audio_len(_clone_audio(source_full), n, fps), "原视频整段"
        except Exception as e:
            log.warning("[LazyH3] 原视频整段定长失败: %s", e)
    if _audio_has_sound(drive):
        try:
            return _fit_audio_len(_clone_audio(drive), n, fps), "驱动原音"
        except Exception as e:
            log.warning("[LazyH3] 驱动原音定长失败: %s", e)
    return None, ""


def _load_mp4_frames(path: str) -> torch.Tensor | None:
    """读回各段小视频，交给保存视频节点编码。不另写成本地成片。"""
    if not path or not os.path.isfile(path):
        return None
    try:
        import av
        import numpy as np
    except Exception as e:
        log.warning("[LazyH3] 读片段需要 av/numpy: %s", e)
        return None
    frames = []
    try:
        with av.open(path) as container:
            stream = next((s for s in container.streams if s.type == "video"), None)
            if stream is None:
                return None
            for frame in container.decode(stream):
                frames.append(frame.to_ndarray(format="rgb24"))
    except Exception as e:
        log.warning("[LazyH3] 读取片段失败 %s: %s", os.path.basename(path), e)
        return None
    if not frames:
        return None
    arr = np.stack(frames, axis=0)
    return torch.from_numpy(arr).float().div_(255.0)


def _save_segment_bundle(
    folder: str,
    seg_idx: int,
    latent,
    frames,
    audio,
    fps: float = 24.0,
    meta_line: str = "",
    filename: str | None = None,
) -> list:
    """保存一段：mp4 + latent + 简讯。"""
    paths = []
    p = _save_segment_video(folder, seg_idx, frames, audio, fps, filename=filename)
    if p:
        paths.append(p)
    p = _save_segment_latent(folder, seg_idx, latent)
    if p:
        paths.append(p)
    if meta_line:
        try:
            txt = os.path.join(_debug_save_dir(folder), f"{int(seg_idx)}.txt")
            with open(txt, "w", encoding="utf-8") as f:
                f.write(meta_line.rstrip() + "\n")
            paths.append(txt)
        except Exception:
            pass
    return paths


def _seg_motion_len(seg, content_len=0):
    """本段实际跟动作的源帧数。0 = 本段不再跟动作。"""
    if not isinstance(seg, dict) or "motion_len" not in seg:
        try:
            return max(0, int(content_len or 0))
        except Exception:
            return 0
    try:
        return max(0, int(seg.get("motion_len") if seg.get("motion_len") is not None else 0))
    except Exception:
        return 0


def _pad_video_hold(frames, n: int):
    """补到 n 帧：重复末帧。不从中间删帧。"""
    t = _as_video_frames(frames)
    if t is None:
        return None
    n = max(0, int(n))
    have = int(t.shape[0])
    if n <= 0 or have <= 0:
        return None
    if have == n:
        return t.contiguous()
    if have > n:
        return t[:n].contiguous()
    pad = t[-1:].repeat(n - have, 1, 1, 1)
    return torch.cat([t, pad], dim=0).contiguous()


def _set_seg_duration(seg, n: int, fps: float) -> None:
    """成片时长改成已经对齐的帧数，时间线终点跟着走。"""
    if not isinstance(seg, dict):
        return
    n = max(5, int(n))
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    seg["content_len"] = n
    seg["length_raw"] = n
    seg["length"] = n
    seg["seconds_raw"] = n / fps
    seg["seconds_snap"] = n / fps
    try:
        tl0 = int(seg.get("timeline_start") or 0)
    except Exception:
        tl0 = 0
    seg["timeline_end"] = tl0 + n


def _segment_cut_frames(seg) -> int:
    """本段要切的时长（帧）。"""
    try:
        ln = int(seg.get("content_len") or seg.get("length_raw") or 0)
    except Exception:
        ln = 0
    return max(5, ln)


def _as_video_frames(frames):
    if frames is None or not hasattr(frames, "shape"):
        return None
    t = frames
    if getattr(t, "ndim", 0) == 3:
        t = t.unsqueeze(0)
    if getattr(t, "ndim", 0) != 4 or int(t.shape[0]) <= 0:
        return None
    return t


def _cut_pair_frames(frames, n_take: int):
    """从当前剩余画面的开头切下 n_take 帧，返回 (前段, 剩下)。"""
    t = _as_video_frames(frames)
    if t is None:
        return None, None
    n = int(t.shape[0])
    k = max(0, min(n, int(n_take)))
    head = t[:k] if k > 0 else None
    rest = t[k:] if k < n else None
    return head, rest


def _cut_pair_audio(audio, n_frames: int, fps: float):
    """从当前剩余声音的开头切下与 n_frames 等长的一段，返回 (前段, 剩下)。"""
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return None, None
    wf = audio["waveform"]
    sr = int(audio.get("sample_rate") or 32000)
    total = int(wf.shape[-1]) if sr > 0 else 0
    if total <= 0 or n_frames <= 0:
        return None, ({"waveform": wf, "sample_rate": sr} if total > 0 else None)
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    cut = int(round(float(n_frames) / fps * sr))
    cut = max(0, min(total, cut))
    head = {"waveform": wf[..., :cut], "sample_rate": sr} if cut > 0 else None
    rest_n = total - cut
    rest = {"waveform": wf[..., cut:], "sample_rate": sr} if rest_n > 0 else None
    return head, rest


def _audio_span_frames(audio, fps: float) -> int:
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return 0
    sr = int(audio.get("sample_rate") or 32000)
    total = int(audio["waveform"].shape[-1])
    if sr <= 0 or total <= 0:
        return 0
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    return max(0, int(round(total / float(sr) * fps)))


def _main_segments_for_adopt(timeline_data) -> list:
    """主轨段。现场时间线没有视频时，改读多参分库。"""
    from .lazy_h3_director import _is_main_track_video_seg, _parse_timeline, _timeline_main_segments

    live = _timeline_main_segments(timeline_data or "")
    bank = []
    try:
        tdata = _parse_timeline(timeline_data or "")
        tracks = tdata.get("h3Tracks") if isinstance(tdata, dict) else None
        raw = None
        if isinstance(tracks, dict):
            slot = tracks.get("多参") or tracks.get(H3_MODE_REF)
            if isinstance(slot, dict):
                raw = slot.get("segments")
        if isinstance(raw, list):
            bank = [s for s in raw if isinstance(s, dict) and s.get("type") != "ghost"]
            bank.sort(key=lambda s: int(s.get("start") or 0))
    except Exception:
        bank = []
    live_has = any(_is_main_track_video_seg(s) for s in live)
    bank_has = any(_is_main_track_video_seg(s) for s in bank)
    if bank_has and not live_has:
        return bank
    return live


def _adopt_main_track_videos(segs, timeline_data, fps) -> None:
    """
    多参主轨上的视频：标成跳过生成，原片直接进后处理。
    只在段数能对上时按时间线认视频。人物替换、参考视频不进这里。
    """
    from .lazy_h3_director import _is_main_track_video_seg

    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    seq = [s for s in (segs or []) if isinstance(s, dict)]
    try:
        raw_all = _main_segments_for_adopt(timeline_data or "")
    except Exception as e:
        log.warning("[LazyH3] 主轨时间线读取失败: %s", e)
        raw_all = []
    aligned = len(raw_all) == len(seq) and len(raw_all) > 0

    for i, seg in enumerate(seq):
        if seg.get("motion_replace") or seg.get("replace_exact"):
            continue
        if i >= _CACHE_KEEP and _meta_has_file(seg.get("source_meta")) and (
            _source_video_ok(seg.get("source_video")) or _source_video_ok(seg.get("image"))
        ):
            _defer_segment_pixels(seg)
            seg["skip_first"] = True
            seg["mode"] = "skip"
            seg["type"] = "video"
            continue
        if _source_video_ok(seg.get("source_video")):
            seg["skip_first"] = True
            seg["mode"] = "skip"
            seg["type"] = "video"
            continue
        if _source_video_ok(seg.get("image")):
            seg["source_video"] = seg["image"].detach().cpu().contiguous().float()
            seg["image"] = seg["source_video"][0:1].contiguous()
            seg["skip_first"] = True
            seg["mode"] = "skip"
            seg["type"] = "video"
            log.info(
                "[LazyH3] 主轨视频 %d 帧，跳过生成，直接修脸/超分/补帧",
                int(seg["source_video"].shape[0]),
            )
            continue

        raw = None
        if aligned and _is_main_track_video_seg(raw_all[i]):
            raw = raw_all[i]
        meta = seg.get("source_meta") if isinstance(seg.get("source_meta"), dict) else None
        if raw is None and (
            seg.get("skip_first")
            or str(seg.get("type") or "").lower() == "video"
            or (
                isinstance(meta, dict)
                and (meta.get("imageFile") or meta.get("videoFile") or meta.get("fileName"))
            )
        ):
            raw = meta if isinstance(meta, dict) else None
        if not isinstance(raw, dict):
            continue

        try:
            off_now = int(seg.get("source_offset") or 0)
        except Exception:
            off_now = 0
        use_full = bool(
            aligned
            and _is_main_track_video_seg(raw_all[i])
            and off_now <= 0
        )
        old_len = seg.get("content_len")
        if use_full:
            # 整段对上时间线：按文件全长，不用已经对齐过的时长
            seg["content_len"] = 0
            seg["source_offset"] = 0
        seg["source_meta"] = {
            "imageFile": raw.get("imageFile") or "",
            "videoFile": raw.get("videoFile") or "",
            "fileName": raw.get("fileName") or "",
            "trimStart": raw.get("trimStart") or 0,
            "length": raw.get("length") or 0,
            "type": "video",
        }
        seg["skip_first"] = True
        seg["type"] = "video"
        seg["mode"] = "skip"
        if i >= _CACHE_KEEP:
            if use_full:
                seg["content_len"] = old_len
            seg["source_video"] = None
            seg["source_audio"] = None
            continue
        ok = _reload_main_source_video(seg, fps, timeline_data, i)
        src = seg.get("source_video")
        if ok and _source_video_ok(src):
            n = int(src.shape[0])
            if use_full:
                seg["content_len"] = n
                seg["length"] = n
                seg["length_raw"] = n
            log.info("[LazyH3] 主轨视频 %d 帧，跳过生成，直接修脸/超分/补帧", n)
        elif use_full:
            seg["content_len"] = old_len


def _expand_segments_to_grid(segs, fps: float) -> list:
    """
    每段跳到最靠近的 17k+5，最长 15 秒级别。
    更长的段拆成首尾相接的几段，不把多出来的帧丢掉。
    """
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    out = []
    for s in segs or []:
        if not isinstance(s, dict):
            continue
        if s.get("skip_first") and _source_video_ok(s.get("source_video")):
            src = s.get("source_video")
            n_src = int(src.shape[0])
            aud = s.get("source_audio")
            try:
                base = int(s.get("timeline_start") or 0)
            except Exception:
                base = 0
            try:
                off0 = int(s.get("source_offset") or 0)
            except Exception:
                off0 = 0
            lengths = h3_split_exact(n_src, fps)
            acc = 0
            for pi, plen in enumerate(lengths):
                piece = dict(s)
                plen = int(plen)
                piece["source_offset"] = off0 + acc
                piece["timeline_start"] = base + acc
                if len(out) < _CACHE_KEEP:
                    piece["source_video"] = src[acc:acc + plen].contiguous().clone()
                    if aud is not None:
                        head_a, aud = _cut_pair_audio(aud, plen, fps)
                        piece["source_audio"] = _clone_heavy(head_a) if head_a is not None else None
                else:
                    piece["source_video"] = None
                    piece["source_audio"] = None
                    if aud is not None:
                        _head_a, aud = _cut_pair_audio(aud, plen, fps)
                _set_seg_duration(piece, plen, fps)
                piece["link"] = s.get("link", "flf") if pi == len(lengths) - 1 else "flf"
                piece["skip_first"] = True
                piece["mode"] = "skip"
                piece["type"] = "video"
                if pi > 0:
                    piece["image"] = None
                else:
                    img0 = piece.get("image")
                    if isinstance(img0, torch.Tensor) and getattr(img0, "ndim", 0) >= 4 and int(img0.shape[0]) >= 1:
                        piece["image"] = img0[:1].detach().cpu().contiguous().clone()
                out.append(piece)
                acc += plen
            s["source_video"] = None
            s["source_audio"] = None
            del src
            continue
        if s.get("skip_first"):
            # 原片还没读出来：先保持原时长，不要对齐到 17k+5
            piece = dict(s)
            piece["skip_first"] = True
            piece["mode"] = "skip"
            piece["type"] = "video"
            out.append(piece)
            continue
        try:
            raw = int(s.get("content_len") or s.get("length_raw") or s.get("length") or 0)
        except Exception:
            raw = 0
        raw = max(5, raw)
        plan = h3_plan_lengths(raw, fps)
        try:
            base = int(s.get("timeline_start") or 0)
        except Exception:
            base = 0
        rest_v = s.get("source_video") if s.get("skip_first") else None
        rest_a = s.get("source_audio") if s.get("skip_first") else None
        acc = 0
        for pi, plen in enumerate(plan):
            piece = dict(s)
            plen = int(plen)
            piece["timeline_start"] = base + acc
            _set_seg_duration(piece, plen, fps)
            piece["link"] = s.get("link", "flf") if pi == len(plan) - 1 else "flf"
            if pi > 0:
                piece["image"] = None
                if not piece.get("skip_first") and str(piece.get("mode") or "") not in ("ref", "skip"):
                    piece["mode"] = "continue"
            if piece.get("skip_first") and rest_v is not None:
                head, rest_v = _cut_pair_frames(rest_v, plen)
                used = int(head.shape[0]) if head is not None else 0
                head_a, rest_a = _cut_pair_audio(rest_a, used if used > 0 else plen, fps)
                if head is not None and used < plen:
                    head = _pad_video_hold(head, plen)
                piece["source_video"] = head
                piece["source_audio"] = head_a
            out.append(piece)
            acc += plen
        if plan != [raw]:
            log.info("[LazyH3] 时长 %d 帧 → %s（最靠近的 17k+5，段间相接）", raw, plan)
    cursor = None
    for s in out:
        try:
            st = int(s.get("timeline_start") or 0)
            ln = int(s.get("content_len") or 0)
        except Exception:
            continue
        if cursor is not None and st < cursor:
            st = cursor
            s["timeline_start"] = st
        s["timeline_end"] = st + ln
        cursor = st + ln
    return out


def _shift_timeline_after(segs, index: int, delta: int) -> None:
    if not delta:
        return
    for s in (segs or [])[index + 1:]:
        if not isinstance(s, dict):
            continue
        try:
            start = int(s.get("timeline_start") or 0) + int(delta)
        except Exception:
            start = int(delta)
        try:
            cl = int(s.get("content_len") or s.get("length_raw") or 0)
        except Exception:
            cl = 0
        s["timeline_start"] = max(0, start)
        s["timeline_end"] = max(0, start) + max(0, cl)


def _split_motion_source(segs, frames, audio, fps: float, src_n: int | None = None) -> int:
    """
    按各段时长从源片开头依次接上。
    每段长度已经是 17k+5。下一段从本段用完的下一帧开始，中间不丢帧。
    源片不够时补末帧，不把上一段再裁短。
    """
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    rest_f = _as_video_frames(frames)
    if rest_f is not None:
        total_n = int(rest_f.shape[0])
    elif src_n is not None:
        total_n = max(0, int(src_n))
    else:
        total_n = 0
    rest_a = audio if isinstance(audio, dict) and audio.get("waveform") is not None else None
    usable = [
        i for i, s in enumerate(segs or [])
        if isinstance(s, dict) and not s.get("skip_first")
    ]
    cursor = 0
    for i, s in enumerate(segs or []):
        if not isinstance(s, dict):
            continue
        s.pop("motion_frames", None)
        s.pop("motion_audio", None)
        s["motion_is_rest"] = False
        s["motion_tail"] = 0
        if i not in usable:
            s["motion_start"] = int(cursor)
            s["motion_len"] = 0
            continue
        want = h3_snap_nearest(_segment_cut_frames(s), fps, False)
        try:
            old_len = int(s.get("content_len") or s.get("length_raw") or want)
        except Exception:
            old_len = want
        if rest_f is not None:
            avail = int(rest_f.shape[0])
        elif total_n > 0:
            avail = max(0, int(total_n) - int(cursor))
        else:
            avail = _audio_span_frames(rest_a, fps)
        if avail <= 0:
            s["motion_start"] = int(cursor)
            s["motion_len"] = 0
            _set_seg_duration(s, want, fps)
            _shift_timeline_after(segs, i, int(want) - int(old_len))
            continue
        consumed = min(int(want), int(avail))
        s["motion_i0"] = int(cursor)
        s["motion_i1"] = int(cursor) + int(consumed)
        if rest_f is None and total_n > 0:
            _set_seg_duration(s, want, fps)
            _shift_timeline_after(segs, i, int(want) - int(old_len))
            s["motion_start"] = int(cursor)
            s["motion_len"] = int(want)
            s["motion_is_rest"] = bool(int(avail) <= int(want))
            s["motion_frames"] = None
            if rest_a is not None:
                head_a, rest_a = _cut_pair_audio(rest_a, consumed, fps)
                if head_a is not None:
                    s["motion_audio"] = head_a
            cursor += int(consumed)
            continue
        if rest_f is not None:
            head_f, rest_f = _cut_pair_frames(rest_f, consumed)
            head_a, rest_a = _cut_pair_audio(rest_a, consumed, fps)
        else:
            head_f = None
            head_a, rest_a = _cut_pair_audio(rest_a, consumed, fps)
        if head_f is not None and int(head_f.shape[0]) < int(want):
            head_f = _pad_video_hold(head_f, int(want))
        _set_seg_duration(s, want, fps)
        _shift_timeline_after(segs, i, int(want) - int(old_len))
        s["motion_start"] = int(cursor)
        s["motion_len"] = int(want)
        s["motion_is_rest"] = bool(avail <= want)
        if head_f is not None:
            s["motion_frames"] = head_f
        if head_a is not None:
            s["motion_audio"] = head_a
        cursor += int(consumed)
    return cursor


def _motion_frame_span(seg, content_len, n_src):
    """本段在源模仿视频上的帧区间 [i0, i1)。只切 motion_len，不把提示词多出来的时长算进去。"""
    need = _seg_motion_len(seg, content_len)
    if need <= 0:
        return 0, 0, 0
    if (seg or {}).get("motion_start") is not None:
        try:
            start = int(seg.get("motion_start") if seg.get("motion_start") is not None else 0)
        except Exception:
            start = 0
    else:
        try:
            start = int((seg or {}).get("timeline_start") or 0)
        except Exception:
            start = 0
    start = max(0, start)
    n_src = max(0, int(n_src))
    i0 = max(0, min(n_src, start))
    i1 = max(i0, min(n_src, start + need))
    return i0, i1, need


def _take_guide_frames(image, seg, content_len, gen_len, fps=None, src_fps=None):
    """用已经从剩余源片切下来的那一段。没有预切时再按时间窗从整段取。"""
    if isinstance(seg, dict) and "motion_frames" in seg:
        return _as_video_frames(seg.get("motion_frames"))
    if image is None or not hasattr(image, "shape"):
        return None
    t = image
    if getattr(t, "ndim", 0) == 3:
        t = t.unsqueeze(0)
    if getattr(t, "ndim", 0) != 4 or int(t.shape[0]) <= 0:
        return None
    n = int(t.shape[0])
    i0, i1, need = _motion_frame_span(seg, content_len, n)
    if need <= 0 or i1 <= i0:
        return None
    if i0 == 0 and i1 >= n:
        return t
    return t[i0:i1]


def _take_guide_audio(audio, seg, content_len, gen_len, fps, src_fps=None):
    """与画面同一段。优先用从剩余源片切下来的声音。"""
    if isinstance(seg, dict) and "motion_audio" in seg:
        aud = seg.get("motion_audio")
        if not isinstance(aud, dict) or aud.get("waveform") is None:
            return None
        return aud
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return None
    need = _seg_motion_len(seg, content_len)
    if need <= 0:
        return None
    wf = audio["waveform"]
    sr = int(audio.get("sample_rate") or 32000)
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    total = int(wf.shape[-1])
    if total <= 0 or sr <= 0:
        return None
    if (seg or {}).get("motion_start") is not None:
        try:
            start = int(seg.get("motion_start") if seg.get("motion_start") is not None else 0)
        except Exception:
            start = 0
    else:
        try:
            start = int((seg or {}).get("timeline_start") or 0)
        except Exception:
            start = 0
    start = max(0, start)
    a0 = int(round(start / fps * sr))
    a1 = int(round((start + need) / fps * sr))
    a0 = max(0, min(total, a0))
    a1 = max(a0, min(total, a1))
    if a1 <= a0:
        return None
    return {"waveform": wf[..., a0:a1].contiguous(), "sample_rate": sr}


def _trim_audio_to_frames(audio, n_frames, fps):
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return None
    wf = audio["waveform"]
    sr = int(audio.get("sample_rate") or 32000)
    fps = max(1.0, float(fps or H3_FPS_DEFAULT))
    want = max(1, int(round(max(1, int(n_frames)) / fps * sr)))
    if int(wf.shape[-1]) > want:
        wf = wf[..., :want].contiguous()
    return {"waveform": wf, "sample_rate": sr}


def _fit_guide_pixels(image, width, height):
    t = image
    if getattr(t, "ndim", 0) == 3:
        t = t.unsqueeze(0)
    if int(t.shape[-1]) > 3:
        t = t[..., :3]
    if int(t.shape[-1]) == 1:
        t = t.repeat(1, 1, 1, 3)
    t = t.float()
    if t.numel() and float(t.max()) > 1.5:
        t = t / 255.0
    h, w = int(height), int(width)
    if int(t.shape[1]) == h and int(t.shape[2]) == w:
        return t.contiguous()
    x = t.permute(0, 3, 1, 2)
    x = torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    return x.permute(0, 2, 3, 1).contiguous()


def _h3_add_guide(positive, latent, frame_idx, vae, audio_vae, image, audio):
    """原生 MiniMaxH3AddGuide。只改条件，latent 网格不动。"""
    if image is None and audio is None:
        return positive
    node = resolve_h3_node("MiniMaxH3AddGuide")
    if node is None:
        raise RuntimeError("未找到 MiniMaxH3AddGuide。请升级 ComfyUI 后再接动作引导。")
    kwargs = {
        "positive": positive,
        "latent": latent,
        "frame_idx": int(frame_idx),
        "vae": vae,
        "audio_vae": audio_vae,
        "image": image,
        "audio": audio,
    }
    kwargs = {
        k: v
        for k, v in kwargs.items()
        if v is not None or k in ("positive", "latent", "frame_idx")
    }
    out = call_node_function(node, **kwargs)
    args = _as_output_list(out)
    if not args or args[0] is None:
        raise RuntimeError("MiniMaxH3AddGuide 没有返回条件")
    head = args[0]
    # 返回值若被拆成多条条件项，整表才是一份条件
    if (
        len(args) > 1
        and isinstance(head, (tuple, list))
        and len(head) == 2
        and hasattr(head[0], "shape")
    ):
        return args
    return head


def _apply_motion_guide(
    positive,
    latent,
    frame_idx,
    vae,
    audio_vae,
    image_full,
    audio_full,
    seg,
    content_len,
    gen_len,
    fps,
    width,
    height,
):
    img = _take_guide_frames(image_full, seg, content_len, gen_len, fps=fps)
    aud = _take_guide_audio(audio_full, seg, content_len, gen_len, fps)
    if img is None and aud is None:
        return positive
    # 只占用跟动作的那一段；提示词多出来的时长不写引导，留给提示词自己生成
    take = _seg_motion_len(seg, content_len)
    room = max(1, int(gen_len) - max(0, int(frame_idx)))
    n_img = int(img.shape[0]) if img is not None else 0
    if img is not None:
        cap = room
        if take > 0:
            cap = min(room, take)
        if n_img > cap:
            img = img[:cap]
        img = _fit_guide_pixels(img, int(width), int(height))
        n_img = int(img.shape[0])
        if 1 < n_img < 5:
            log.warning("[LazyH3] 动作引导只有 %d 帧，不足 5 帧时只会钉住第一帧。", n_img)
    if aud is not None:
        aud_frames = take if take > 0 else room
        aud = _trim_audio_to_frames(aud, min(room, aud_frames), fps)
    positive = _h3_add_guide(
        positive, latent, frame_idx, vae, audio_vae, img, aud,
    )
    try:
        ms = int(seg.get("motion_start") if isinstance(seg, dict) and seg.get("motion_start") is not None else 0)
    except Exception:
        ms = 0
    ml = take
    try:
        tail = int((seg or {}).get("motion_tail") or 0)
    except Exception:
        tail = 0
    pfps = max(1.0, float(fps or H3_FPS_DEFAULT))
    log.info(
        "[LazyH3] 动作引导已写入 源%.2fs-%.2fs 画面帧=%d 声音=%s%s",
        ms / pfps,
        (ms + ml) / pfps,
        n_img,
        "有" if aud is not None else "无",
        f"，后{tail / pfps:.2f}s按提示词" if tail > 0 else "",
    )
    return positive


def _apply_replace_guide(positive, latent, vae, audio_vae, seg, fps):
    """人物替换：原片走 MiniMaxH3AddGuide。角色仍用参考图，不进参考视频。"""
    img = None
    aud = None
    if isinstance(seg, dict):
        img = _as_video_frames(seg.get("motion_frames"))
        aud = seg.get("motion_audio")
        if not (isinstance(aud, dict) and aud.get("waveform") is not None):
            aud = None
    if img is not None:
        if int(img.shape[-1]) > 3:
            img = img[..., :3]
        img = img.contiguous().float()
        if img.numel() and float(img.max()) > 1.5:
            img = img / 255.0
    if isinstance(aud, dict) and isinstance(aud.get("waveform"), torch.Tensor):
        wf = aud["waveform"]
        if wf.ndim == 2:
            aud = {"waveform": wf.unsqueeze(0).contiguous(), "sample_rate": aud.get("sample_rate")}
        elif wf.ndim != 3:
            aud = None
    else:
        aud = None
    if aud is not None and audio_vae is None:
        log.warning("[LazyH3] 人物替换没有音频 VAE，只写入画面引导")
        aud = None
    if img is not None and vae is None:
        raise RuntimeError("人物替换写入画面需要视频 VAE")
    if img is None and aud is None:
        return positive
    room = _av_pixel_frames(latent)
    n_img = int(img.shape[0]) if img is not None else 0
    if img is not None and room > 0 and n_img > room:
        img = img[:room].contiguous()
        n_img = int(img.shape[0])
    if img is not None and n_img >= 5:
        fit = n_img
        while fit % 17 != 5 and fit > 5:
            fit -= 1
        if fit != n_img:
            img = img[:fit].contiguous()
            n_img = fit
    if aud is not None and n_img > 0:
        aud = _trim_audio_to_frames(aud, n_img, fps)
    positive = _h3_add_guide(positive, latent, 0, vae, audio_vae, img, aud)
    log.info(
        "[LazyH3] 人物替换已走 AddGuide 画面帧=%d 声音=%s",
        n_img,
        "有" if aud is not None else "无",
    )
    return positive


def _h3_image_to_video_cond(clip, vae, first, last, prompt, width, height, length):
    """调用原生 MiniMaxH3ImageToVideo → (positive, latent)。"""
    node = resolve_h3_node("MiniMaxH3ImageToVideo")
    if node is None:
        raise RuntimeError(
            "未找到原生节点 MiniMaxH3ImageToVideo。请升级 ComfyUI≥0.30 并安装 MiniMax H3 支持。"
        )
    kwargs = {
        "clip": clip,
        "vae": vae,
        "prompt": prompt or "",
        "width": int(width),
        "height": int(height),
        "length": int(length),
        "first_frame": first,
        "last_frame": last,
    }
    out = call_node_function(node, **kwargs)
    args = _as_output_list(out)
    if len(args) < 2:
        raise RuntimeError(f"MiniMaxH3ImageToVideo 返回项不足: {type(out)} len={len(args)}")
    return args[0], _as_latent_dict(args[1])


def _count_multi_refs(obj) -> int:
    if obj is None:
        return 0
    if isinstance(obj, dict):
        return sum(1 for v in obj.values() if v is not None)
    if isinstance(obj, torch.Tensor) and tensor_has_image(obj):
        return int(obj.shape[0]) if obj.ndim == 4 else 1
    return 0


def _merge_h3_ref_audios(slot_audios, drive_vocals):
    """参考音频在前，驱动人声只补空槽，最多 3 条。"""
    out = {}

    def _push(src):
        if not isinstance(src, dict):
            return
        for v in src.values():
            if len(out) >= 3:
                return
            if not isinstance(v, dict) or v.get("waveform") is None:
                continue
            out[f"ref_audio_{len(out)}"] = v

    _push(slot_audios)
    _push(drive_vocals)
    return out or None


_PIC_TAG_RE = re.compile(r"<\s*Picture\s*(\d+)\s*>", re.I)


def _picture_numbers(text: str) -> list:
    """提示词里出现的 <Picture N>，按出现顺序去重，从 1 起。"""
    seen = []
    for m in _PIC_TAG_RE.finditer(text or ""):
        n = int(m.group(1))
        if n >= 1 and n not in seen:
            seen.append(n)
    return seen


def _canon_picture_tags(text: str) -> str:
    return _PIC_TAG_RE.sub(lambda m: f"<Picture {int(m.group(1))}>", text or "")


def _scene_picture_set(scene_pictures) -> set:
    out = set()
    for n in scene_pictures or []:
        try:
            i = int(n)
        except Exception:
            continue
        if i >= 1:
            out.add(i)
    return out


def _scene_lock_lines(n: int) -> list:
    return [
        f"<Picture {n}> is the location only. "
        "Replace the shot environment, space, lighting and key props with this picture. "
        "Do not treat it as a person.",
    ]


def _face_lock_lines(n: int) -> list:
    return [
        f"<Picture {n}> is locked to image {n} only. "
        "Keep the exact same identity, face, hairstyle, skin, age, body and clothing style as that picture. "
        "Do not swap it with any other image and do not invent a different person.",
    ]


_SPEAKER_RE = re.compile(r"\(S(\d+)\)", re.I)
_SPEAK_CUE_RE = re.compile(r"\(S\d+\)|\b(?:says|speaks|speaking)\b|<d>|说话|开口", re.I)


def _h3_norm_index_map(raw) -> dict:
    out = {}
    for k, v in (raw or {}).items():
        key = str(k or "").strip().casefold()
        if not key:
            continue
        try:
            n = int(v)
        except (TypeError, ValueError):
            continue
        if n >= 1 and key not in out:
            out[key] = n
    return out


def _h3_director_audio_of(timeline_data) -> dict:
    """导演台参考音频轨：文件名去掉后缀 = @<名字>。编号跟送进模型的音频顺序一致。"""
    try:
        from .lazy_h3_director import _parse_timeline, _resolve_input_media_path
    except Exception:
        return {}
    tdata = _parse_timeline(timeline_data or "")
    multi = tdata.get("h3MultiRef") or {}
    if not isinstance(multi, dict):
        return {}
    raw_list = []
    seen = set()
    for key in ("refAudios", "audios"):
        chunk = multi.get(key)
        if not isinstance(chunk, list):
            continue
        for item in chunk:
            if not isinstance(item, dict):
                continue
            fn = item.get("fileName") or item.get("audioFile") or item.get("name") or ""
            if not fn or fn in seen:
                continue
            seen.add(fn)
            raw_list.append(item)
    out = {}
    slot = 0
    for item in raw_list[:3]:
        fn = item.get("fileName") or item.get("audioFile") or item.get("name") or ""
        if not fn:
            continue
        if item.get("role") == "drive" or (isinstance(item.get("pieces"), list) and item.get("pieces")):
            continue
        path = _resolve_input_media_path(fn, "input")
        if not path:
            continue
        slot += 1
        stem = os.path.splitext(os.path.basename(str(fn).replace("\\", "/")))[0].strip()
        key = stem.casefold()
        if key and key not in out:
            out[key] = slot
    return out


def _h3_closest_person(chunk: str, name_to_pic: dict, scenes: set, *, first: bool = False):
    """chunk 里离指定端最近的人物图。场景图不算人。"""
    best_at = None
    best = None
    for m in _PIC_TAG_RE.finditer(chunk or ""):
        n = int(m.group(1))
        if n < 1 or n in scenes:
            continue
        at = m.start()
        if best_at is None or (at < best_at if first else at >= best_at):
            best_at = at
            best = n
    low = (chunk or "").casefold()
    spans = []
    for name, pic in name_to_pic.items():
        if not name or pic in scenes:
            continue
        start = 0
        while True:
            at = low.find(name, start)
            if at < 0:
                break
            spans.append((at, at + len(name), pic, len(name)))
            start = at + 1
    for at, end, pic, ln in spans:
        if any(at >= o and end <= e and ln < ol for o, e, _p, ol in spans):
            continue
        if best_at is None or (at < best_at if first else at >= best_at):
            best_at = at
            best = pic
    return best


def _h3_speak_rank(text: str, pic: int, name: str, name_to_pic: dict, scenes: set):
    """谁先开口谁靠前。没开口的按在提示词里出现的先后。"""
    best = None
    for m in _SPEAK_CUE_RE.finditer(text or ""):
        chunk = (text or "")[max(0, m.start() - 800):m.start()]
        if _h3_closest_person(chunk, name_to_pic, scenes) == pic and (best is None or m.start() < best):
            best = m.start()
    if best is not None:
        return (0, best, pic)
    app = None
    tag_at = (text or "").find(f"<Picture {pic}>")
    if tag_at >= 0:
        app = tag_at
    if name:
        name_at = (text or "").casefold().find(str(name).casefold())
        if name_at >= 0 and (app is None or name_at < app):
            app = name_at
    if app is not None:
        return (1, app, pic)
    return (2, pic, pic)


def _h3_speaker_of_pictures(text: str, pics: list, name_to_pic: dict, scenes: set) -> dict:
    """提示词里已经写了 (S1) 就沿用。没写的，本段谁先开口谁是 1。"""
    text = text or ""
    want = set(pics)
    pic_to_s = {}
    used_s = set()
    prev_end = 0
    for m in _SPEAKER_RE.finditer(text):
        sk = int(m.group(1))
        chunk = text[prev_end:m.start()]
        if len(chunk) > 800:
            chunk = chunk[-800:]
        prev_end = m.end()
        if sk < 1 or sk in used_s:
            continue
        pic = _h3_closest_person(chunk, name_to_pic, scenes)
        if not pic:
            pic = _h3_closest_person(text[m.end():m.end() + 80], name_to_pic, scenes, first=True)
        if pic in want and pic not in pic_to_s:
            pic_to_s[pic] = sk
            used_s.add(sk)
    name_of = {}
    for name, pic in name_to_pic.items():
        name_of.setdefault(pic, name)
    rest = [p for p in pics if p not in pic_to_s]
    rest.sort(key=lambda p: _h3_speak_rank(text, p, name_of.get(p, ""), name_to_pic, scenes))
    nxt = 1
    for pic in rest:
        while nxt in used_s:
            nxt += 1
        pic_to_s[pic] = nxt
        used_s.add(nxt)
        nxt += 1
    return pic_to_s


def _h3_tagged_speakers(text: str, pics: list, name_to_pic: dict, scenes: set) -> dict:
    """只认提示词里已经写着的 (S编号)，不另编。"""
    text = text or ""
    want = set(pics)
    pic_to_s = {}
    used_s = set()
    prev_end = 0
    for m in _SPEAKER_RE.finditer(text):
        sk = int(m.group(1))
        chunk = text[prev_end:m.start()]
        if len(chunk) > 800:
            chunk = chunk[-800:]
        prev_end = m.end()
        if sk < 1 or sk in used_s:
            continue
        pic = _h3_closest_person(chunk, name_to_pic, scenes)
        if not pic:
            pic = _h3_closest_person(text[m.end():m.end() + 80], name_to_pic, scenes, first=True)
        if pic in want and pic not in pic_to_s:
            pic_to_s[pic] = sk
            used_s.add(sk)
    return pic_to_s


def _h3_remap_speakers_to_pictures(prompt: str, picture_of, audio_of, scene_pictures) -> str:
    """同名的人和音频用同一编号。(S1) 对应第 1 条音频，不再按谁先开口对调。"""
    pictures = _h3_norm_index_map(picture_of)
    audios = _h3_norm_index_map(audio_of)
    scenes = _scene_picture_set(scene_pictures)
    pairs = []
    for name, aidx in audios.items():
        pidx = pictures.get(name)
        if not pidx or pidx in scenes or aidx < 1:
            continue
        pairs.append((pidx, aidx))
    if not pairs:
        return prompt or ""
    found = _h3_tagged_speakers(prompt, [pidx for pidx, _a in pairs], pictures, scenes)
    old_to_new = {}
    for pidx, aidx in pairs:
        old = found.get(pidx)
        if not old or old == aidx:
            continue
        prev = old_to_new.get(old)
        if prev is not None and prev != aidx:
            return prompt or ""
        old_to_new[old] = aidx
    if not old_to_new or len(set(old_to_new.values())) != len(old_to_new):
        return prompt or ""

    def _repl(m):
        n = int(m.group(1))
        return f"\x00SPK{old_to_new.get(n, n)}\x00"

    text = _SPEAKER_RE.sub(_repl, prompt or "")
    return re.sub(r"\x00SPK(\d+)\x00", lambda m: f"(S{m.group(1)})", text)


def _audio_gap_slots(audio_of) -> set:
    """空音频槽。名字以空字符开头，不参与绑脸。"""
    out = set()
    for name, idx in _h3_norm_index_map(audio_of).items():
        if str(name).startswith("\x00"):
            out.add(int(idx))
    return out


def _align_ref_audio_order(ref_audios, picture_of, audio_of, scene_pictures, prop_pictures=None):
    """按人物图序号排音频。人物1在槽1。人物2没有就空着，人物3仍在槽3。场景和道具不占人物槽。"""
    if not isinstance(ref_audios, dict) or not ref_audios:
        return ref_audios, audio_of
    pictures = _h3_norm_index_map(picture_of)
    audios = _h3_norm_index_map(audio_of)
    if not pictures or not audios:
        return ref_audios, audio_of
    scenes = _scene_picture_set(scene_pictures)
    props = _scene_picture_set(prop_pictures)
    gaps = _audio_gap_slots(audios)
    named = {name: idx for name, idx in audios.items() if not str(name).startswith("\x00")}

    def _slot(key):
        try:
            return int(str(key).rsplit("_", 1)[-1]) + 1
        except Exception:
            return 0

    by_slot = {}
    for key, val in ref_audios.items():
        n = _slot(key)
        if n >= 1 and isinstance(val, dict) and val.get("waveform") is not None:
            by_slot[n] = val
    if not by_slot:
        return ref_audios, audio_of
    person_ids = [
        pidx for name, pidx in pictures.items()
        if not str(name).startswith("\x00") and pidx not in scenes and pidx not in props
    ]
    person_max = max(person_ids) if person_ids else 0
    pairs = []
    for name, aidx in named.items():
        pidx = pictures.get(name)
        if not pidx or pidx in scenes or pidx in props or aidx not in by_slot:
            continue
        pairs.append((pidx, name, aidx))
    pairs.sort(key=lambda item: (item[0], item[1]))
    new_aud = {}
    new_of = {}
    used = set()
    for pidx, name, aidx in pairs:
        if not (1 <= pidx <= 3) or aidx in used:
            continue
        if f"ref_audio_{pidx - 1}" in new_aud:
            continue
        new_aud[f"ref_audio_{pidx - 1}"] = by_slot[aidx]
        new_of[name] = pidx
        used.add(aidx)
    # 对不上人物的音频排在人物槽后面，不补进空槽
    next_i = min(3, max(0, person_max))
    name_of_slot = {}
    for name, aidx in named.items():
        name_of_slot.setdefault(aidx, name)
    for slot in sorted(by_slot):
        if slot in used or slot in gaps or next_i >= 3:
            continue
        new_aud[f"ref_audio_{next_i}"] = by_slot[slot]
        nm = name_of_slot.get(slot)
        if nm and nm not in new_of:
            new_of[nm] = next_i + 1
        used.add(slot)
        next_i += 1
    if new_aud:
        have = []
        for key in list(new_aud):
            try:
                have.append(int(str(key).rsplit("_", 1)[-1]))
            except Exception:
                continue
        if have:
            for i in range(max(have)):
                if i in have:
                    continue
                new_aud[f"ref_audio_{i}"] = empty_audio(2.0)
                new_of.setdefault(f"\x00gap:{i + 1}", i + 1)
                have.append(i)
    if not new_aud:
        return ref_audios, audio_of
    ordered = {}
    for i in range(3):
        key = f"ref_audio_{i}"
        if key in new_aud:
            ordered[key] = new_aud[key]
    return (ordered or None), (new_of or audio_of)


def _h3_audio_bind_lines(prompt: str, n_img: int, n_aud: int, picture_of, audio_of, scene_pictures) -> list:
    """同一人名有图又有音频才绑到脸上。对不上的只留音频标签。"""
    if n_aud <= 0:
        return []
    pictures = _h3_norm_index_map(picture_of)
    gaps = _audio_gap_slots(audio_of)
    audios = {
        name: idx for name, idx in _h3_norm_index_map(audio_of).items()
        if not str(name).startswith("\x00")
    }
    scenes = _scene_picture_set(scene_pictures)
    pairs = []
    seen_a = set()
    seen_p = set()
    for name, aidx in sorted(audios.items(), key=lambda kv: (kv[1], kv[0])):
        pidx = pictures.get(name)
        if not pidx or pidx in scenes:
            continue
        if aidx > n_aud or pidx > max(0, int(n_img)):
            continue
        if aidx in seen_a or pidx in seen_p:
            continue
        seen_a.add(aidx)
        seen_p.add(pidx)
        pairs.append((aidx, pidx, name))
    mentioned = set()
    for m in re.finditer(r"<\s*Audio\s*(\d+)\s*>", prompt or "", flags=re.I):
        mentioned.add(int(m.group(1)))
    # 提示词里还没有任何音频标签时，前面会统一补一遍，这里不再单写标签。
    tag_all = "<Audio" not in (prompt or "") and "<audio" not in (prompt or "")
    lines = []
    bound = set()
    notes = []
    for aidx, pidx, _name in pairs:
        lines.append(
            f"<Audio {aidx}> is the voice-timbre reference for <Picture {pidx}> (S{aidx}). "
            "It provides vocal tone and pacing only; do not copy its original words."
        )
        bound.add(aidx)
        notes.append(f"音频{aidx}→图{pidx}(S{aidx})")
    loose = []
    for j in range(1, n_aud + 1):
        if j in gaps or j in bound or j in mentioned or tag_all:
            continue
        lines.append(f"<Audio {j}>")
        loose.append(f"音频{j}")
    if notes or loose:
        tail = f"；未对应 {'、'.join(loose)}" if loose else ""
        log.info("[LazyH3] 参考音频绑定: %s%s", "，".join(notes) if notes else "无按人绑定", tail)
    return lines


def _ensure_h3_ref_prompt_tags(
    prompt: str, n_img: int, n_vid: int, n_aud: int, scene_pictures=None,
    picture_of=None, audio_of=None, no_subtitles=False,
) -> str:
    """
    官方要求提示词用 <Picture i>/<Video k>/<Audio j> 引用参考。

    关键：
    - 提示词写了 <Picture N>：只锁定图 N，不再把其余图编成角色
    - 没写编号时维持原逻辑：1 张图绑唯一主角；多张图默认每张一个角色
    - 「场景」文件夹里的图只做地点，不写角色脸
    - 同一人名有图又有音频：音频槽跟人物图序号一致。人物2没有音频就空着，不把人物3的音频前移。(S编号) 跟这条音频相同
    """
    p = (prompt or "").strip()
    lead = ""
    m = re.match(r"^([A-Za-z_][\w-]*:)\s*", p)
    if m:
        lead = m.group(1)
        p = p[m.end():].strip()
    p = _canon_picture_tags(p)
    mentioned = _picture_numbers(p)
    scenes = {n for n in _scene_picture_set(scene_pictures) if n <= max(0, int(n_img))}
    p = _h3_remap_speakers_to_pictures(p, picture_of, audio_of, scenes)
    has_pic = bool(mentioned) or ("<Picture" in p or "<picture" in p)
    has_vid = "<Video" in p or "<video" in p
    has_aud = "<Audio" in p or "<audio" in p

    tag_bits = []
    if n_img > 0 and not has_pic:
        tag_bits.append(" ".join(f"<Picture {i + 1}>" for i in range(n_img)))
    if n_vid > 0 and not has_vid:
        tag_bits.append(" ".join(f"<Video {i + 1}>" for i in range(n_vid)))
    if n_aud > 0 and not has_aud:
        gaps = _audio_gap_slots(audio_of)
        nums = [i for i in range(1, int(n_aud) + 1) if i not in gaps]
        if nums:
            tag_bits.append(" ".join(f"<Audio {i}>" for i in nums))

    identity_lines = []
    locked_scenes = set()
    # 点名了 <Picture N>：图几就锁图几，不补其他图的角色定义
    if mentioned and n_img > 0:
        valid = [n for n in mentioned if n <= n_img]
        missing = [n for n in mentioned if n > n_img]
        if missing:
            log.warning(
                "[LazyH3] 提示词里的 %s 超出当前参考图数量 %d，这些编号不锁定。",
                "、".join(f"<Picture {n}>" for n in missing),
                n_img,
            )
        face_nums = []
        scene_nums = []
        for n in valid:
            if n in scenes:
                identity_lines.extend(_scene_lock_lines(n))
                locked_scenes.add(n)
                scene_nums.append(n)
            else:
                identity_lines.extend(_face_lock_lines(n))
                face_nums.append(n)
        if face_nums or scene_nums:
            bits = []
            if face_nums:
                bits.append("人物" + "、".join(f"图{n}" for n in face_nums))
            if scene_nums:
                bits.append("场景" + "、".join(f"图{n}" for n in scene_nums))
            log.info("[LazyH3] 提示词锁定参考图: %s", " ".join(bits))
    elif n_img == 1:
        if 1 in scenes:
            identity_lines.extend(_scene_lock_lines(1))
            locked_scenes.add(1)
        else:
            identity_lines.append(
                "The only main character MUST keep the exact same identity, face, hairstyle, "
                "skin, age and clothing style as <Picture 1>. Do NOT invent a different person."
            )
    elif n_img > 1:
        # 多图 = 多角色（默认）。场景图不写进角色。同一人多角度请在提示词里写「同一人」
        defs_en = []
        char_letters = []
        for i in range(n_img):
            n = i + 1
            if n in scenes:
                continue
            tag = f"<Picture {n}>"
            letter = chr(ord("A") + len(char_letters)) if len(char_letters) < 26 else str(n)
            char_letters.append(letter)
            defs_en.append(
                f"Character {letter} = the exact person in {tag} "
                f"(face, hair, skin, age, body, clothing style of that picture only)."
            )
        if defs_en:
            identity_lines.append("Subject definitions (do not merge faces across pictures):")
            identity_lines.extend(defs_en)
            identity_lines.append(
                "All listed characters should appear in the shot when the scene needs them. "
                "Never blend two pictures into one face. Never replace any character with a random stranger."
            )
            if not re.search(r"Picture\s*\d+", p, flags=re.I):
                identity_lines.append(
                    "If no blocking is specified, show the listed characters in order."
                )
        for n in range(1, n_img + 1):
            if n in scenes:
                identity_lines.extend(_scene_lock_lines(n))
                locked_scenes.add(n)
    for n in sorted(scenes):
        if n not in locked_scenes and 1 <= n <= n_img:
            identity_lines.extend(_scene_lock_lines(n))
            locked_scenes.add(n)

    if n_vid > 0:
        vids = " ".join(f"<Video {i + 1}>" for i in range(n_vid))
        if "motion" not in p.lower() and "动作" not in p:
            identity_lines.append(
                f"Use {vids} as motion / camera / action reference only; character identity still follows the pictures."
            )
    identity_lines.extend(
        _h3_audio_bind_lines(p, n_img, n_aud, picture_of, audio_of, scenes)
    )

    parts = []
    if lead:
        parts.append(lead)
    if tag_bits:
        parts.append(" ".join(tag_bits))
    lifted = ""
    if no_subtitles:
        p, lifted = _lift_global_no_subtitle(p)
        if lifted:
            parts.append(lifted)
    parts.extend(identity_lines)
    if p:
        parts.append(p)
    elif not identity_lines and not lifted:
        parts.append("Cinematic video, high quality, natural motion.")
    return "\n".join([x for x in parts if x]).strip()


def _h3_ref_to_video_cond(
    clip, vae, prompt, width, height, length,
    ref_images=None, ref_video=None, audio_vae=None,
    ref_image_size="max",
    ref_videos=None,
    ref_audios=None,
    ref_video_audios=None,
    scene_pictures=None,
    picture_of=None,
    audio_of=None,
    prop_pictures=None,
    no_subtitles=False,
):
    """
    官方 MiniMaxH3ReferenceToVideo：
    ref_images / ref_videos / ref_audios 均为 dict（ref_image_0… / ref_video_0… / ref_audio_0…）
    ref_image_size 默认 max：更强身份保真（官方文档推荐）。
    """
    node = resolve_h3_node("MiniMaxH3ReferenceToVideo")
    if node is None:
        log.warning("[LazyH3] 无 MiniMaxH3ReferenceToVideo，回退 ImageToVideo")
        first = None
        if isinstance(ref_images, dict):
            for v in ref_images.values():
                if tensor_has_image(v):
                    first = v[0:1] if getattr(v, "ndim", 0) == 4 else v
                    break
        elif ref_images is not None and tensor_has_image(ref_images):
            first = ref_images[0:1] if getattr(ref_images, "ndim", 0) == 4 else ref_images
        elif ref_video is not None and tensor_has_image(ref_video):
            first = ref_video[0:1]
        return _h3_image_to_video_cond(clip, vae, first, None, prompt, width, height, length)

    if audio_vae is None:
        raise RuntimeError(
            "多参参考生需要连接「音频VAE」。请把 MiniMax H3 Audio VAE 接到逐段生成的音频VAE 输入。"
        )

    # 图 → 有序 dict（保留原分辨率，不在此预压生成尺寸）
    ref_map = {}
    if ref_images is not None:
        if isinstance(ref_images, dict):
            # 按数字后缀排序，保证 Picture 顺序稳定
            def _kord(k):
                try:
                    return int(str(k).rsplit("_", 1)[-1])
                except Exception:
                    return 0
            for i, (k, v) in enumerate(sorted(ref_images.items(), key=lambda kv: _kord(kv[0]))):
                if v is not None and tensor_has_image(v):
                    one = v if getattr(v, "ndim", 0) == 4 else v.unsqueeze(0)
                    ref_map[f"ref_image_{i}"] = one[0:1].contiguous()
        elif isinstance(ref_images, torch.Tensor) and tensor_has_image(ref_images):
            t = ref_images
            if t.ndim == 3:
                t = t.unsqueeze(0)
            n = min(9, int(t.shape[0]))
            for i in range(n):
                ref_map[f"ref_image_{i}"] = t[i : i + 1].contiguous()
        elif isinstance(ref_images, (list, tuple)):
            for i, v in enumerate(ref_images[:9]):
                if v is not None and tensor_has_image(v):
                    one = v if getattr(v, "ndim", 0) == 4 else v.unsqueeze(0)
                    ref_map[f"ref_image_{i}"] = one[0:1].contiguous()

    # 视频
    vid_map = {}
    if isinstance(ref_videos, dict):
        def _kord(k):
            try:
                return int(str(k).rsplit("_", 1)[-1])
            except Exception:
                return 0
        for i, (k, v) in enumerate(sorted(ref_videos.items(), key=lambda kv: _kord(kv[0]))):
            if v is not None and tensor_has_image(v):
                vid_map[f"ref_video_{i}"] = v
    elif ref_video is not None and tensor_has_image(ref_video):
        vid_map["ref_video_0"] = ref_video

    # 音频按人物序号。缺的人留空槽，不把后面的音频往前挤。
    ref_audios, audio_of = _align_ref_audio_order(
        ref_audios, picture_of, audio_of, scene_pictures, prop_pictures,
    )
    if not isinstance(audio_of, dict):
        audio_of = {}
    aud_map = {}
    if isinstance(ref_audios, dict):
        slots = {}
        for k, v in ref_audios.items():
            if v is None or not isinstance(v, dict) or v.get("waveform") is None:
                continue
            try:
                n = int(str(k).rsplit("_", 1)[-1])
            except Exception:
                continue
            if 0 <= n <= 2:
                slots[n] = v
        if slots:
            hi = max(slots)
            for i in range(hi + 1):
                if i in slots:
                    continue
                slots[i] = empty_audio(2.0)
                audio_of.setdefault(f"\x00gap:{i + 1}", i + 1)
            for i in range(hi + 1):
                aud_map[f"ref_audio_{i}"] = slots[i]

    n_img, n_vid, n_aud = len(ref_map), len(vid_map), len(aud_map)
    if n_img + n_vid + n_aud <= 0:
        # 官方 ReferenceToVideo 允许空参考（等于文生走 ref2va）。
        # 旧多参工作台仍在调用处单独要求有参考。
        log.info("[LazyH3] 参考生条件为空，按文生走多参（ref2va）")

    # 自动补官方标签 + 身份绑定。场景图只做地点。
    final_prompt = _ensure_h3_ref_prompt_tags(
        prompt, n_img, n_vid, n_aud, scene_pictures, picture_of, audio_of,
        no_subtitles=no_subtitles,
    )
    size_mode = (ref_image_size or "max").strip().lower()
    if size_mode not in ("max", "match"):
        size_mode = "max"
    log.info(
        "[LazyH3] 参考生条件: 图=%d 视频=%d 音频=%d size=%s shapes=%s | prompt前120=%s",
        n_img,
        n_vid,
        n_aud,
        size_mode,
        [tuple(v.shape) for v in ref_map.values()],
        (final_prompt or "")[:120].replace("\n", " / "),
    )

    if n_img < 1 and n_vid + n_aud > 0:
        log.warning("[LazyH3] 当前无参考图，仅有视频/音频参考，人物外貌会弱很多。")
    if n_img >= 2 and not _picture_numbers(prompt or ""):
        scene_n = len(_scene_picture_set(scene_pictures))
        if scene_n:
            log.info(
                "[LazyH3] 多图参考=%d：人物按「每图一个角色」，场景图=%d 只做地点。",
                n_img, scene_n,
            )
        else:
            log.info(
                "[LazyH3] 多图参考=%d：默认按「每图一个角色」绑定；若同一人多角度请在提示词写「同一人/same person」。",
                n_img,
            )

    kwargs = {
        "clip": clip,
        "vae": vae,
        "audio_vae": audio_vae,
        "prompt": final_prompt,
        "width": int(width),
        "height": int(height),
        "length": int(length),
        "ref_image_size": size_mode,
        "ref_images": ref_map if ref_map else None,
        "ref_videos": vid_map if vid_map else None,
        "ref_video_audios": ref_video_audios if isinstance(ref_video_audios, dict) and ref_video_audios else None,
        "ref_audios": aud_map if aud_map else None,
    }
    # 再保险：部分签名只吃展开键
    for k, v in list(ref_map.items()):
        kwargs.setdefault(k, v)
    for k, v in list(vid_map.items()):
        kwargs.setdefault(k, v)
    for k, v in list(aud_map.items()):
        kwargs.setdefault(k, v)
    if isinstance(ref_video_audios, dict):
        for k, v in ref_video_audios.items():
            if v is not None:
                kwargs.setdefault(str(k), v)

    out = call_node_function(node, **kwargs)
    args = _as_output_list(out)
    if len(args) < 2:
        raise RuntimeError(f"MiniMaxH3ReferenceToVideo 返回项不足: {type(out)} len={len(args)}")
    return args[0], _as_latent_dict(args[1])


class LazyH3SequentialGenerate:
    """
    按 H3 分镜逐段生成。分镜模型(fl2va)+多参模型(ref2va)。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "文本编码": ("CLIP", {
                    "tooltip": "H3 文本编码。CLIPLoader 选 type=minimax。",
                }),
                "视频VAE": ("VAE", {"tooltip": "H3 视频 VAE。"}),
                "种子": ("INT", {
                    "default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "随机种子。",
                }),
                "步数": ("INT", {
                    "default": 20, "min": 1, "max": 100, "step": 1,
                    "tooltip": "采样步数。",
                }),
            },
            "optional": {
                "分镜模型": ("MODEL", {
                    "tooltip": "H3 分镜模型（fl2va）。与「模型」二选一。",
                }),
                "模型": ("MODEL", {
                    "tooltip": "兼容旧连线：等同分镜模型。",
                }),
                "多参模型": ("MODEL", {
                    "tooltip": "H3 多参/参考生模型（ref2va）。多参工作台使用。",
                }),
                "参考生模型": ("MODEL", {
                    "tooltip": "兼容旧名：等同多参模型。",
                }),
                "H3分镜数据": ("H3_GUIDE_DATA", {
                    "tooltip": "接 Lazy MinimaxH3 导演台。",
                }),
                "关键帧数据": ("GUIDE_DATA", {
                    "tooltip": "直连关键帧数据时自动转 H3 分镜。",
                }),
                "音频VAE": ("VAE", {"tooltip": "H3 音频 VAE。"}),
                # —— 以下 optional 顺序固定，名称与默认值一一对应 ——
                # 采样：res_multistep / simple / CFG1
                "调度数值": ("SIGMAS", {
                    "tooltip": "自定义采样调度。",
                }),
                "采样器": (_h3_sampler_names(), {
                    "default": "res_multistep" if "res_multistep" in comfy.samplers.KSampler.SAMPLERS else "euler",
                    "tooltip": "分镜采样器。",
                }),
                "调度器": (_h3_scheduler_names(), {
                    "default": "simple",
                    "tooltip": "分镜调度器。",
                }),
                "CFG": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1,
                    "tooltip": "CFG。H3 常用 1。",
                }),
                "每段递增种子": ("BOOLEAN", {
                    "default": True, "tooltip": "每段种子 +1。",
                }),
                # 裁切（单位：帧）
                "前裁帧": ("INT", {
                    "default": 0, "min": 0, "max": 64, "step": 1,
                    "tooltip": "保留旧接口。成片不按这个裁，上下段直接衔接。",
                }),
                "尾裁帧": ("INT", {
                    "default": 0, "min": 0, "max": 64, "step": 1,
                    "tooltip": "保留旧接口。成片不按这个裁短。",
                }),
                # 段间运动续接（H3 Motion Context latent 钉住）
                "运动续接": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "下一段接上一段结尾（Relay 硬拷 raw AV latent，钉住区不重绘）。硬切会断开。导演台时间轴上的「续接5/续接22」同样走这条。",
                }),
                "续接长度": ("INT", {
                    "default": 22, "min": 5, "max": 56, "step": 1,
                    "tooltip": "下一段钉住上一段的帧数（Relay 硬拷 raw latent 尾段，档位 5/22/39/56）。硬切会断开。",
                }),
                # 每段自动落盘：output/{保存名称}/
                "自动保存": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "每段落盘并释内存。开超分/脸修/补帧时分别另存。",
                }),
                "保存名称": ("STRING", {
                    "default": "lazy_h3",
                    "tooltip": "output 下文件夹名。同名重跑会覆盖同序号段。",
                }),
                # SigmaShift：标准默认 开 / 视频12 / 音频3
                "启用调度偏移": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "挂 ModelSamplingAV（音画双 schedule）。建议开。",
                }),
                "视频偏移": ("FLOAT", {
                    "default": 12.0, "min": 0.01, "max": 100.0, "step": 0.01,
                    "tooltip": "视频 flow shift。默认 12。",
                }),
                "音频偏移": ("FLOAT", {
                    "default": 3.0, "min": 0.01, "max": 100.0, "step": 0.01,
                    "tooltip": "音频 flow shift。默认 3。",
                }),
                "参考图精度": (["max", "match"], {
                    "default": "max",
                    "tooltip": "max=人物更像；match=更快。",
                }),
                # 加速：默认关；开时前端把步数→8（不锁死）；音频偏移不自动改
                "加速模式": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "分镜加速。开：挂分镜加速 LoRA。会把步数设为推荐值，仍可手改。",
                }),
                "加速LoRA": (_lora_combo_list(), {
                    "default": "none",
                    "tooltip": "分镜加速 LoRA。none=自动匹配。",
                }),
                "加速LoRA强度": ("FLOAT", {
                    "default": 0.75,
                    "min": -99.0,
                    "max": 99.0,
                    "step": 0.01,
                    "tooltip": "分镜加速 LoRA 强度。",
                }),
                # 后处理接入：接 Lazy 超分+补帧 的配置包，逐段生成后处理
                "后处理": (LAZY_UPSCALE_CFG, {
                    "tooltip": "可选。接 Lazy 超分+补帧 的配置包，每段生成后自动超分/补帧。",
                }),
                "脸修": (LAZY_FACE_REFINE_CFG, {
                    "tooltip": "可选。接 Lazy 二采修脸 配置包。顺序：生成→超分→脸修→补帧。",
                }),
                "空间": (LAZY_H3_SPATIAL_CFG, {
                    "tooltip": "可选。接 Lazy 空间二采。",
                }),
                # 追加在末尾，避免旧工作流控件错位
                "触发词": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "加在提示词前面。",
                }),
                "动作引导": ("IMAGE", {
                    "tooltip": "动作来源画面。按各段从片头切开。有动作的段原样出片，不多生成、不裁。",
                }),
                "动作音": ("AUDIO", {
                    "tooltip": "动作来源声音。与画面一起切。",
                }),
                # 多参（ref）单独一套。追加在末尾，避免旧工作流控件错位。
                "多参采样器": (_h3_sampler_names(), {
                    "default": "res_multistep" if "res_multistep" in comfy.samplers.KSampler.SAMPLERS else "euler",
                    "tooltip": "多参采样器。",
                }),
                "多参调度器": (_h3_scheduler_names(), {
                    "default": "simple",
                    "tooltip": "多参调度器。",
                }),
                "多参加速": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "多参加速。开：挂多参加速 LoRA。",
                }),
                "多参加速LoRA": (_lora_combo_list(), {
                    "default": "none",
                    "tooltip": "多参加速 LoRA。none=自动匹配。",
                }),
                "多参加速强度": ("FLOAT", {
                    "default": 0.75,
                    "min": -99.0,
                    "max": 99.0,
                    "step": 0.01,
                    "tooltip": "多参加速 LoRA 强度。",
                }),
                "多参步数": ("INT", {
                    "default": 8, "min": 1, "max": 100, "step": 1,
                    "tooltip": "多参路径的步数。旧工作流没有此控件时，跟「步数」走。",
                }),
            },
        }

    RETURN_TYPES = ("H3_VIDEO_CLIPS", "STRING")
    RETURN_NAMES = ("H3视频片段包", "运行信息")
    FUNCTION = "run"
    CATEGORY = "Lazy/H3"
    DESCRIPTION = "Lazy H3 逐段生成 · 分镜/多参 · 音画"

    def run(
        self,
        文本编码=None,
        视频VAE=None,
        种子=0,
        步数=20,
        分镜模型=None,
        模型=None,
        多参模型=None,
        参考生模型=None,
        H3分镜数据=None,
        关键帧数据=None,
        音频VAE=None,
        调度数值=None,
        采样器="res_multistep",
        调度器="simple",
        CFG=1.0,
        每段递增种子=True,
        前裁帧=0,
        尾裁帧=0,
        运动续接=True,
        续接长度=22,
        自动保存=True,
        保存名称="lazy_h3",
        启用调度偏移=True,
        视频偏移=12.0,
        音频偏移=3.0,
        参考图精度="max",
        加速模式=False,
        加速LoRA="none",
        加速LoRA强度=0.75,
        后处理=None,
        脸修=None,
        空间=None,
        触发词="",
        动作引导=None,
        动作音=None,
        多参采样器=None,
        多参调度器=None,
        多参加速=None,
        多参加速LoRA=None,
        多参加速强度=None,
        多参步数=None,
        **kwargs,
    ):
        # 显式参数写入 kwargs，缺键/热重载也不会 KeyError
        _explicit = {
            "文本编码": 文本编码,
            "视频VAE": 视频VAE,
            "种子": 种子,
            "步数": 步数,
            "分镜模型": 分镜模型,
            "模型": 模型,
            "多参模型": 多参模型,
            "参考生模型": 参考生模型,
            "H3分镜数据": H3分镜数据,
            "关键帧数据": 关键帧数据,
            "音频VAE": 音频VAE,
            "调度数值": 调度数值,
            "采样器": 采样器,
            "调度器": 调度器,
            "CFG": CFG,
            "每段递增种子": 每段递增种子,
            "前裁帧": 前裁帧,
            "尾裁帧": 尾裁帧,
            "运动续接": 运动续接,
            "续接长度": 续接长度,
            "自动保存": 自动保存,
            "保存名称": 保存名称,
            "启用调度偏移": 启用调度偏移,
            "视频偏移": 视频偏移,
            "音频偏移": 音频偏移,
            "参考图精度": 参考图精度,
            "加速模式": 加速模式,
            "加速LoRA": 加速LoRA,
            "加速LoRA强度": 加速LoRA强度,
            "后处理": 后处理,
            "脸修": 脸修,
            "空间": 空间,
            "触发词": 触发词,
            "动作引导": 动作引导,
            "动作音": 动作音,
            "多参采样器": 多参采样器,
            "多参调度器": 多参调度器,
            "多参加速": 多参加速,
            "多参加速LoRA": 多参加速LoRA,
            "多参加速强度": 多参加速强度,
            "多参步数": 多参步数,
        }
        for _k, _v in _explicit.items():
            if _k not in kwargs or kwargs.get(_k) is None:
                kwargs[_k] = _v

        def g(*names, default=None):
            for name in names:
                if name in kwargs:
                    val = kwargs[name]
                    if val is not None:
                        return val
            return default

        log.info("[LazyH3] 逐段开始 前裁=%s 尾裁=%s 运续=%s/%s",
                 g("前裁帧", default=0), g("尾裁帧", default=0),
                 g("运动续接", default=True), g("续接长度", default=22))

        model = g("分镜模型", "模型", "model")
        clip = g("文本编码", "clip")
        video_vae = g("视频VAE", "vae", "video_vae")
        audio_vae = g("音频VAE", "audio_vae")
        model_ref = g("多参模型", "参考生模型", "参考模型", "model_ref") or model
        guide = g("H3分镜数据", "h3_guide", default=None)
        wan_guide = g("关键帧数据", "guide_data", default=None)
        try:
            seed = int(g("种子", "seed", default=0) or 0)
        except Exception:
            seed = 0
        try:
            steps = int(g("步数", "steps", default=20) or 20)
        except Exception:
            steps = 20
        # 旧图没传多参步数，或值为 0 时，跟「步数」走
        _ref_steps_raw = g("多参步数", "ref_steps", default=None)
        try:
            ref_steps = int(_ref_steps_raw) if _ref_steps_raw not in (None, "") else 0
        except Exception:
            ref_steps = 0
        if ref_steps < 1:
            ref_steps = steps
        sampler_name = g("采样器", "sampler_name", default="res_multistep")
        scheduler = g("调度器", "scheduler", default="simple")
        sampler_ref = g("多参采样器", "ref_sampler", default=None) or sampler_name
        scheduler_ref = g("多参调度器", "ref_scheduler", default=None) or scheduler
        custom_sigmas = _as_custom_sigmas(g("调度数值", "sigmas", default=None))
        try:
            cfg = float(g("CFG", "cfg", default=1.0) if g("CFG", "cfg", default=None) is not None else 1.0)
        except Exception:
            cfg = 1.0
        seed_per = bool(g("每段递增种子", "seed_per_segment", default=True))
        # 正负提示词一律用导演台
        g_override = ""
        n_override = ""
        accel, accel_lora, accel_lora_s = _normalize_accel_inputs(
            g("加速模式", "accel_mode", "use_accel", default=False),
            g("加速LoRA", "accel_lora", default="none"),
            g("加速LoRA强度", "accel_lora_strength", default=None),
            "加速",
        )
        # 旧图没传多参这组时，跟分镜用同一套
        _ref_accel_raw = g("多参加速", "ref_accel", default=None)
        if _ref_accel_raw is None:
            _ref_accel_raw = accel
        _ref_lora_raw = g("多参加速LoRA", "ref_accel_lora", default=None)
        if _ref_lora_raw is None:
            _ref_lora_raw = accel_lora
        _ref_ls_raw = g("多参加速强度", "ref_accel_lora_strength", default=None)
        if _ref_ls_raw is None:
            _ref_ls_raw = accel_lora_s
        accel_ref, accel_lora_ref, accel_lora_ref_s = _normalize_accel_inputs(
            _ref_accel_raw, _ref_lora_raw, _ref_ls_raw, "多参加速",
        )

        lora_kind = _lora_kind(str(accel_lora)) if accel else "unknown"
        if accel:
            if steps < 4:
                log.warning("[LazyH3] 加速步数=%s 过低，音质可能差（建议 6～12）。", steps)
            log.info(
                "[LazyH3] 分镜加速：steps=%s sampler=%s sched=%s lora=%s@%.2f kind=%s",
                steps, sampler_name, scheduler, accel_lora, accel_lora_s, lora_kind,
            )
        if accel_ref:
            if ref_steps < 4:
                log.warning("[LazyH3] 多参加速步数=%s 过低，音质可能差（建议 6～12）。", ref_steps)
            log.info(
                "[LazyH3] 多参加速：steps=%s sampler=%s sched=%s lora=%s@%.2f kind=%s",
                ref_steps, sampler_ref, scheduler_ref, accel_lora_ref, accel_lora_ref_s,
                _lora_kind(str(accel_lora_ref)),
            )

        if model is None:
            raise ValueError("请连接分镜模型。")

        # 直连 GUIDE 时自动适配（宽高帧率用 GUIDE 自身）
        if (not guide or not guide.get("segments")) and isinstance(wan_guide, dict):
            from .lazy_h3_director import wan_guide_to_h3
            try:
                head_crop = int(g("前裁帧", "overlap_frames", "prefix_crop_frames", default=0) or 0)
            except Exception:
                head_crop = 0
            guide = wan_guide_to_h3(
                wan_guide,
                width=0,
                height=0,
                fps=0,
                overlap=max(0, head_crop),
                global_prompt=(wan_guide.get("global_prompt") or "") if isinstance(wan_guide, dict) else "",
                negative_prompt=(wan_guide.get("negative_prompt") or "") if isinstance(wan_guide, dict) else "",
            )
            log.info("[LazyH3] 已从关键帧数据自动转换分镜")

        if not guide or not guide.get("segments"):
            raise ValueError("分镜为空：请连接 Lazy MinimaxH3 导演台或关键帧数据。")

        # 分辨率/帧率一律导演台
        width = int(guide.get("width", 1344))
        height = int(guide.get("height", 768))
        fps = float(guide.get("frame_rate", H3_FPS_DEFAULT) or H3_FPS_DEFAULT)

        # 驱动音：优先用时间线最新裁切块重新对齐（避免导演台缓存仍是整文件开头）
        guide = dict(guide)
        drive_pieces = guide.get("drive_audio_pieces")
        tl_raw = guide.get("timeline_data") or ""
        try:
            from .lazy_h3_director import load_h3_drive_audio, _build_timeline_drive_audio

            if tl_raw:
                _v, aligned, pieces2 = load_h3_drive_audio(tl_raw, fps=fps)
                if aligned is not None:
                    guide["drive_audio_original"] = aligned
                if pieces2:
                    drive_pieces = pieces2
                    guide["drive_audio_pieces"] = pieces2
            elif isinstance(drive_pieces, list) and drive_pieces:
                aligned = _build_timeline_drive_audio(drive_pieces, fps=fps)
                if aligned is not None:
                    guide["drive_audio_original"] = aligned
            if isinstance(drive_pieces, list) and drive_pieces:
                log.info(
                    "[LazyH3] 驱动裁切块 %d 个: %s",
                    len(drive_pieces),
                    [
                        f"start={p.get('start')} len={p.get('length')} trim={p.get('trimStart')}"
                        for p in drive_pieces[:4]
                    ],
                )
        except Exception as e:
            log.warning("[LazyH3] 驱动音重新对齐跳过: %s", e)
            drive_pieces = guide.get("drive_audio_pieces")
        try:
            # 前裁帧 = 续写片头去重（旧名 重叠帧数）
            head_crop = int(g("前裁帧", "overlap_frames", "prefix_crop_frames", default=0) or 0)
        except Exception:
            head_crop = 0
        head_crop = max(0, min(64, head_crop))
        try:
            # 尾裁帧（单位：帧；旧秒数接口不再用）
            tail_crop = int(g("尾裁帧", "trim_end_frames", "suffix_trim_frames", default=0) or 0)
        except Exception:
            tail_crop = 0
        tail_crop = max(0, min(64, tail_crop))

        # 运动续接（H3 Motion Context）
        motion_continue = bool(g("运动续接", "motion_continue", "motion_context", default=True))
        mc_len_raw = g("续接长度", "context_length", "motion_context_length", default=22)
        try:
            mc_context_len = int(str(mc_len_raw).strip() or "22")
        except Exception:
            mc_context_len = 22
        # Motion Context 仅允许固定档；其它就近纠正
        _allowed_mc = [int(x) for x in _MC_CONTEXT_CHOICES]
        if mc_context_len not in _allowed_mc:
            prev = mc_context_len
            mc_context_len = min(_allowed_mc, key=lambda x: abs(x - prev))
            log.warning("[LazyH3] 续接长度=%s 无效 → %d", mc_len_raw, mc_context_len)
        # 段续改走 H3 Latent Relay 硬拷；不再依赖 Motion Context。
        relay_seg_ok = _load_relay_core() is not None
        if not relay_seg_ok:
            log.warning(
                "[LazyH3] 未安装 ComfyUI-H3-Latent-Relay，运动续接/导演台段续本轮按关闭处理。"
            )
            motion_continue = False
        elif motion_continue:
            log.info(
                "[LazyH3] 运动续接：开，长度=%d 帧（Relay 硬拷 / pin_audio，硬切断开）",
                mc_context_len,
            )

        # 落盘：有后处理时强制开（长视频释内存）；否则跟「自动保存」
        auto_save = bool(g("自动保存", "auto_save", "save_segments", default=True))
        save_name = g("保存名称", "save_name", "save_folder", default="lazy_h3")
        save_name = _safe_save_name(str(save_name if save_name is not None else "lazy_h3"))
        save_dir = None
        post_cfg_early = g("后处理", "post_process", "upscale_rife_cfg", default=None)
        disk_mode = bool(auto_save or (isinstance(post_cfg_early, dict) and post_cfg_early))
        if disk_mode:
            try:
                save_dir = _ensure_segment_save_dir(save_name)
                auto_save = True
                log.info("[LazyH3] 落盘模式：开 → %s（原片=N.mp4，开超分/脸修/补帧则分别另存）", save_dir)
            except Exception as e:
                log.warning("[LazyH3] 创建保存目录失败，落盘关闭: %s", e)
                auto_save = False
                disk_mode = False
                save_dir = None

        # 调度偏移 / 音视频 shift（按名称读；脏值纠错）
        apply_shift = bool(g("启用调度偏移", "apply_sigma_shift", default=True))
        try:
            shift_v = float(g("视频偏移", "shift_video", default=12.0))
        except Exception:
            shift_v = 12.0
        try:
            shift_a = float(g("音频偏移", "shift_audio", default=3.0))
        except Exception:
            shift_a = 3.0
        # 0 / 负数 ≈ 控件错位，恢复标准默认
        if shift_v < 0.5:
            log.warning("[LazyH3] 视频偏移=%.3f 无效 → 12", shift_v)
            shift_v = 12.0
        if shift_a < 0.5:
            log.warning("[LazyH3] 音频偏移=%.3f 无效 → 3", shift_a)
            shift_a = 3.0
        if (accel or accel_ref) and not apply_shift:
            log.warning("[LazyH3] 加速建议开启「启用调度偏移」，已强制打开。")
            apply_shift = True

        g_prompt = (guide.get("global_prompt") or "").strip()
        n_prompt = (guide.get("negative_prompt") or "").strip()
        raw_trigger = g("触发词", "trigger", default="") or ""
        lora_trigger = raw_trigger.strip() if isinstance(raw_trigger, str) else ""
        if lora_trigger and not g_prompt.startswith(lora_trigger):
            g_prompt = f"{lora_trigger}\n{g_prompt}".strip() if g_prompt else lora_trigger
        guide_img_full = g("动作引导", "guide_image", default=None)
        guide_aud_full = g("动作音", "guide_audio", default=None)
        if guide_img_full is not None and not tensor_has_image(guide_img_full):
            guide_img_full = None
        motion_path = str(guide.get("motion_guide_path") or "")
        try:
            motion_nframes = int(guide.get("motion_guide_nframes") or 0)
        except Exception:
            motion_nframes = 0
        resize_method = _normalize_resize_method(guide.get("resize_method") or "maintain aspect ratio")
        # 浅拷贝每段 dict，禁止就地改导演台缓存（第二次生成会丢主轨视频）
        segs_in = [dict(s) if isinstance(s, dict) else s for s in (guide.get("segments") or [])]
        ws = normalize_workspace_mode(guide.get("workspace_mode"))
        unified = bool(guide.get("h3_unified"))
        workspace_ref = (ws == H3_MODE_REF) and not unified
        # 合并导演台：人物替换照常读，但不要把每一段都强制成参考生
        motion_ws = (ws == H3_MODE_REF) or unified
        replace_preview = False
        if motion_ws:
            if tensor_has_image(guide_img_full) or tensor_has_image(guide.get("motion_guide_video")):
                replace_preview = True
            elif motion_path or motion_nframes > 0:
                replace_preview = True
            else:
                try:
                    from .lazy_h3_director import load_h3_motion_guide
                    _mg = load_h3_motion_guide(
                        guide.get("timeline_data") or "",
                        fps=float(guide.get("frame_rate") or fps or H3_FPS_DEFAULT),
                        decode_video=False,
                    )
                    if _mg:
                        motion_path = str(_mg.get("path") or "")
                        try:
                            motion_nframes = max(motion_nframes, int(_mg.get("n_frames") or 0))
                        except Exception:
                            pass
                        if not _audio_has_sound(guide_aud_full) and _audio_has_sound(_mg.get("audio")):
                            guide_aud_full = _mg.get("audio")
                        replace_preview = bool(motion_path or motion_nframes > 0)
                except Exception:
                    replace_preview = False
        # 人物替换仍生成。只有多参主轨视频才跳过一采。
        if motion_ws and not replace_preview:
            _adopt_main_track_videos(
                segs_in, guide.get("timeline_data") or "", float(fps or H3_FPS_DEFAULT)
            )
        segs = _expand_segments_to_grid(segs_in, float(fps or H3_FPS_DEFAULT))
        guide["segments"] = segs
        if not workspace_ref and isinstance(guide, dict):
            guide = dict(guide)
            guide["multi_ref_images"] = None
            guide["multi_ref_count"] = 0
            guide["multi_ref_videos"] = None
            guide["motion_guide_video"] = None
            guide["motion_guide_audio"] = None
            guide["multi_ref_audios"] = None
            guide["engine"] = "h3"
            guide["workspace_mode"] = H3_MODE_STORYBOARD
        elif workspace_ref:
            # 导演台缓存可能还是旧 JSON；逐段再读一次时间线参考音频
            try:
                from .lazy_h3_director import load_h3_multi_ref_audios
                loaded_aud = load_h3_multi_ref_audios(guide.get("timeline_data") or "")
                if loaded_aud:
                    guide["multi_ref_audios"] = loaded_aud
            except Exception as e:
                log.warning("[LazyH3] 逐段重读参考音频跳过: %s", e)

        if motion_ws and isinstance(guide, dict):
            if guide_img_full is None and tensor_has_image(guide.get("motion_guide_video")):
                guide_img_full = guide.get("motion_guide_video")
                log.info("[LazyH3] 人物替换：使用导演台视频")
            if not _audio_has_sound(guide_aud_full):
                mga = guide.get("motion_guide_audio")
                if _audio_has_sound(mga):
                    guide_aud_full = mga
            if not motion_path:
                motion_path = str(guide.get("motion_guide_path") or "")
            if motion_nframes <= 0:
                try:
                    motion_nframes = int(guide.get("motion_guide_nframes") or 0)
                except Exception:
                    motion_nframes = 0
            if guide_img_full is None and not motion_path:
                try:
                    from .lazy_h3_director import load_h3_motion_guide
                    mg = load_h3_motion_guide(
                        guide.get("timeline_data") or "",
                        fps=float(guide.get("frame_rate") or H3_FPS_DEFAULT),
                        decode_video=False,
                    )
                    if mg:
                        motion_path = str(mg.get("path") or "")
                        try:
                            motion_nframes = max(motion_nframes, int(mg.get("n_frames") or 0))
                        except Exception:
                            pass
                        if not _audio_has_sound(guide_aud_full) and _audio_has_sound(mg.get("audio")):
                            guide_aud_full = mg.get("audio")
                        if motion_path:
                            log.info("[LazyH3] 人物替换：按段读取导演台视频")
                except Exception as e:
                    log.warning("[LazyH3] 人物替换加载跳过: %s", e)
            if motion_path and guide_img_full is not None:
                guide_img_full = None
                guide["motion_guide_video"] = None
        source_audio_full = None
        replace_job = False
        has_guide_pixels = guide_img_full is not None
        has_guide_file = bool(motion_path) or int(motion_nframes) > 0
        if has_guide_pixels or _audio_has_sound(guide_aud_full) or has_guide_file:
            nfr = int(motion_nframes or 0)
            if guide_img_full is not None and hasattr(guide_img_full, "shape"):
                nfr = int(guide_img_full.shape[0]) if guide_img_full.ndim == 4 else 1
            if nfr <= 1 and _audio_has_sound(guide_aud_full):
                try:
                    _sr = int(guide_aud_full.get("sample_rate") or 0)
                    _tot = int(guide_aud_full["waveform"].shape[-1])
                    if _sr > 0 and _tot > 0:
                        nfr = max(nfr, int(round(_tot / float(_sr) * float(fps or H3_FPS_DEFAULT))))
                except Exception:
                    pass
            pfps = max(1.0, float(fps or H3_FPS_DEFAULT))
            if motion_path and nfr <= 1:
                try:
                    from .lazy_h3_director import _video_file_duration
                    dur = float(_video_file_duration(motion_path) or 0)
                    if dur > 0:
                        nfr = max(nfr, int(round(dur * pfps)))
                except Exception:
                    pass
            source_audio_full = _clone_audio(guide_aud_full) if _audio_has_sound(guide_aud_full) else None
            replace_job = bool(motion_ws and (has_guide_pixels or has_guide_file))
            if replace_job and guide_img_full is not None:
                from .lazy_h3_director import limit_source_short_side
                guide_img_full = limit_source_short_side(guide_img_full)
            if replace_job:
                if (
                    guide_img_full is not None
                    and getattr(guide_img_full, "ndim", 0) == 4
                    and int(guide_img_full.shape[0]) > 0
                ):
                    nfr = int(guide_img_full.shape[0])
                chunk_sec = _read_replace_chunk_seconds(guide.get("timeline_data") or "")
                segs = _rebuild_replace_segments(
                    segs_in, max(1, int(nfr)), chunk_sec, pfps,
                    guide.get("timeline_data") or "",
                    src_frames=guide_img_full,
                    src_path=motion_path,
                )
                guide["segments"] = segs
                if (
                    guide_img_full is not None
                    and getattr(guide_img_full, "ndim", 0) == 4
                    and int(guide_img_full.shape[0]) > 0
                ):
                    total_m = _split_replace_source(segs, guide_img_full, guide_aud_full, pfps)
                else:
                    total_m = _split_replace_source(
                        segs, None, guide_aud_full, pfps, src_n=max(1, int(nfr)),
                    )
                file_audio = _take_replace_source_audio(guide.get("timeline_data") or "")
                if _audio_has_sound(file_audio):
                    source_audio_full = file_audio
                elif _audio_has_sound(guide_aud_full):
                    source_audio_full = _clone_audio(guide_aud_full)
            else:
                if (
                    guide_img_full is not None
                    and getattr(guide_img_full, "ndim", 0) == 4
                    and int(guide_img_full.shape[0]) > 0
                ):
                    total_m = _split_motion_source(segs, guide_img_full, guide_aud_full, pfps)
                else:
                    total_m = _split_motion_source(
                        segs, None, guide_aud_full, pfps,
                        src_n=int(nfr) if int(nfr) > 0 else None,
                    )
            try:
                guide["total_seconds_raw"] = sum(
                    max(0, int(s.get("content_len") or 0))
                    for s in segs if isinstance(s, dict)
                ) / pfps
            except Exception:
                pass
            log.info(
                "[LazyH3] 人物替换切开：%d段 源画面=%.2fs 覆盖到=%.2fs 声音=%s 方式=%s",
                len(segs),
                nfr / pfps,
                total_m / pfps,
                "整段" if _audio_has_sound(source_audio_full) else "无",
                "参考视频" if replace_job else "顺序引导",
            )
            for _i, _s in enumerate(segs):
                if not isinstance(_s, dict):
                    continue
                _a = int(_s.get("motion_start") if _s.get("motion_start") is not None else 0)
                _take = int(_s.get("motion_len") if _s.get("motion_len") is not None else 0)
                _tail = int(_s.get("motion_tail") or 0)
                _ov = int(_s.get("motion_overlap") or 0)
                _b = _a + _take
                extra = f"，后{_tail / pfps:.2f}s按提示词" if _tail > 0 else ""
                if _ov > 0:
                    extra = f"，重叠{_ov / pfps:.2f}s" + extra
                if _s.get("motion_is_rest") and _take > 0:
                    extra = "，剩下的整段" + extra
                if _take <= 0:
                    log.info("[LazyH3] 段#%d 源片已用完，本段按提示词生成", _i + 1)
                else:
                    log.info(
                        "[LazyH3] 段#%d 切源 %.2fs-%.2fs%s",
                        _i + 1, _a / pfps, _b / pfps, extra,
                    )
        else:
            guide_aud_full = None
            source_audio_full = None
        if not _audio_has_sound(source_audio_full):
            source_audio_full = _take_main_source_audio_full(
                segs,
                guide.get("timeline_data") or "",
                float(fps or H3_FPS_DEFAULT),
            )

        ref_image_size = g("参考图精度", "ref_image_size", default="max") or "max"
        ref_image_size = str(ref_image_size).lower().strip()
        if ref_image_size not in ("max", "match"):
            log.warning("[LazyH3] 参考图精度「%s」无效 → max", ref_image_size)
            ref_image_size = "max"

        # 官方 turbo：UNet → LoRA → SigmaShift → Guider/Scheduler 同源
        # 分镜、多参各挂自己的加速 LoRA。两边设置相同且底座相同才共用一份。
        model_fl = model
        model_rf = model_ref if model_ref is not None else model
        same_base = model_rf is model
        try:
            same_lora = (
                same_base
                and bool(accel) == bool(accel_ref)
                and str(accel_lora) == str(accel_lora_ref)
                and float(accel_lora_s) == float(accel_lora_ref_s)
            )
            if same_lora:
                if accel and str(accel_lora) not in ("none", "None", ""):
                    model_fl = _apply_model_lora(model, str(accel_lora), accel_lora_s, "分镜/多参")
                model_rf = model_fl
            else:
                if accel and str(accel_lora) not in ("none", "None", ""):
                    model_fl = _apply_model_lora(model, str(accel_lora), accel_lora_s, "分镜")
                base_rf = model if same_base else model_rf
                if accel_ref and str(accel_lora_ref) not in ("none", "None", ""):
                    model_rf = _apply_model_lora(
                        base_rf, str(accel_lora_ref), accel_lora_ref_s, "多参",
                    )
                else:
                    model_rf = base_rf
        except Exception as e:
            raise RuntimeError(f"加速 LoRA 加载失败: {e}") from e

        if apply_shift:
            shared_chain = model_rf is model_fl
            model_fl = _apply_sigma_shift(model_fl, shift_v, shift_a)
            if shared_chain:
                model_rf = model_fl
            else:
                model_rf = _apply_sigma_shift(model_rf, shift_v, shift_a)
        else:
            log.warning(
                "[LazyH3] 未启用调度偏移：无 ModelSamplingAV 时音画易不同步/声崩。"
            )

        # 加速：sigmas 与去噪同一模型（官方 BasicScheduler/BasicGuider 同源）
        model_fl_base = model_fl
        model_rf_base = model_rf

        if accel:
            if not _has_native_av_schedule(model_fl):
                raise RuntimeError(
                    "加速模式需要 MiniMaxH3SigmaShift（ModelSamplingAV）。"
                    "请升级 ComfyUI≥0.30，并保持调度偏移开启。"
                )
            log.info(
                "[LazyH3] 加速链就绪：LoRA→SigmaShift(v=%.2f,a=%.2f) av=%s",
                shift_v, shift_a, _has_native_av_schedule(model_fl),
            )
        if accel_ref and (not accel or model_rf is not model_fl):
            if not _has_native_av_schedule(model_rf):
                raise RuntimeError(
                    "多参加速需要 MiniMaxH3SigmaShift（ModelSamplingAV）。"
                    "请升级 ComfyUI≥0.30，并保持调度偏移开启。"
                )
            log.info(
                "[LazyH3] 多参加速链就绪：LoRA→SigmaShift(v=%.2f,a=%.2f) av=%s",
                shift_v, shift_a, _has_native_av_schedule(model_rf),
            )

        # 多参必须用 ref2va；若误用 fl2va 占位，人物身份几乎锁不住
        if workspace_ref and model_rf is model_fl:
            log.warning(
                "[LazyH3] 多参模式当前多参模型与分镜模型相同！请加载 minimax_h3_ref2va_* 并接到「多参模型」。"
            )

        # 空间二采：不接则一采尺寸、模型和采样都与原来一致
        spatial_cfg = normalize_spatial_cfg(g("空间", "spatial", "spatial_cfg", default=None))
        sample_w, sample_h = int(width), int(height)
        if spatial_cfg:
            sample_w, sample_h = first_pass_size(width, height, spatial_cfg.get("放大倍数", 2.0))
            ensure_upscaler_file(spatial_cfg)
            log.info(
                "[LazyH3] 已接空间二采：一采 %sx%s 成片 %sx%s 二采=%s步 重绘=%.2f",
                sample_w, sample_h, int(width), int(height),
                spatial_cfg.get("二采步数", 4),
                float(spatial_cfg.get("重绘幅度", 0.4)),
            )

        # 负向条件（CFG）
        negative_cond = _encode_clip_text(clip, n_prompt) if n_prompt else None

        clips_img = []
        clips_aud = []
        clip_files = []       # 成片用：补帧 > 脸修 > 超分 > 原片
        clip_files_raw = []   # 原片：N.mp4
        modes_out = []
        info_lines = []
        prev_frames = None
        prev_mc_handoff = None  # 上一段多生成、成片裁掉后交给本段片头的画面
        prev_was_replace = False
        prev_latent = None  # 上一段一采采样 latent（CPU），运续切尾部
        prev_spatial = None  # 上一段二采成片尺寸 latent 尾，供下一段二采锁重叠
        prev_replace_paths = []  # 人物替换：上一段已落盘的视频，用来回写接缝声音
        prev_dropped_bad_tail = False  # 上一段成片已丢掉最后一步
        prev_audio_seam = None  # 丢掉的那几帧对应的尾音
        prev_link = None
        prev_end_idx = -1
        seg_links = []

        # 后处理配置包（Lazy 超分+补帧）
        post_cfg = g("后处理", "post_process", "upscale_rife_cfg", default=None)
        if post_cfg is None:
            post_cfg = post_cfg_early
        if post_cfg is not None and not isinstance(post_cfg, dict):
            log.warning("[LazyH3] 后处理输入无效，已忽略")
            post_cfg = None
        if post_cfg:
            log.info(
                "[LazyH3] 已接后处理：超分=%s 补帧=%s",
                post_cfg.get("启用超分", True),
                post_cfg.get("启用补帧", True),
            )
        # 二采修脸配置包
        face_cfg = g("脸修", "face_refine", "face_refine_cfg", default=None)
        if face_cfg is not None and not isinstance(face_cfg, dict):
            log.warning("[LazyH3] 脸修输入无效，已忽略")
            face_cfg = None
        if face_cfg and bool(face_cfg.get("启用", True)):
            log.info("[LazyH3] 已接二采修脸：步数=%s 重绘=%.2f", face_cfg.get("步数", 8), float(face_cfg.get("重绘幅度", 0.4)))
            # 有脸修也强制落盘
            if not disk_mode:
                try:
                    save_dir = _ensure_segment_save_dir(save_name)
                    disk_mode = True
                    auto_save = True
                    log.info("[LazyH3] 脸修开启，已强制落盘 → %s", save_dir)
                except Exception as e:
                    log.warning("[LazyH3] 脸修强制落盘失败: %s", e)
        post_fps = None  # 后处理后的成片帧率

        motion_src = None if motion_path else guide_img_full
        _reap_dead_models()
        _retain_segment_window(segs, _CACHE_KEEP)
        if motion_path:
            guide_img_full = None
            if isinstance(guide, dict):
                guide["motion_guide_video"] = None
            motion_src = None
            _release_mem()

        no_subtitles = _guide_no_subtitles(guide)
        for j, seg in enumerate(segs):
            if j >= _CACHE_KEEP:
                _release_segment_slot(segs, j - _CACHE_KEEP, pinned=(prev_frames,))
                _release_saved_clip(
                    clips_img,
                    clips_aud,
                    clip_files,
                    j - _CACHE_KEEP,
                    (prev_frames,),
                    drop_audio=bool(
                        _audio_has_sound(source_audio_full)
                        or _audio_has_sound(guide.get("drive_audio_original"))
                    ),
                )
            _ensure_segment_cache(
                seg,
                j,
                float(fps or H3_FPS_DEFAULT),
                guide.get("timeline_data") or "",
                motion_path,
                float(fps or H3_FPS_DEFAULT),
                guide_aud_full,
                motion_src,
            )
            motion_latent = None
            sampled_stash = None
            head_drop = 0
            join_lock_frame = None
            replace_drop = 0
            replace_pin = None
            replace_tone_ref = None
            mc_trim = 0
            mc_no_cut = False
            mc_handoff = None
            front_extra = 0
            use_seam = False
            seam_n = 0
            saved_join = ""
            mc_here = int(mc_context_len or 0)
            base_len = h3_snap_nearest(int(seg.get("length") or 73), fps, False)
            link = seg.get("link", "flf")
            saved_join = _h3_join_name(link) if unified else ""
            pj = ""
            if unified:
                pj = _h3_join_name(prev_link) if prev_link else ""
                from_cut = (not pj) or pj in ("cut", "tail")
                # 只有「尾帧」锁下一段的图。切镜/首帧/续接不锁尾帧。
                link = "flf" if saved_join == "tail" else "cut"
            else:
                if link not in ("flf", "cut"):
                    link = "flf"
                from_cut = prev_link == "cut"
            # 空间二采开着才自动分：第一段和切镜正常二采。
            # 上一段是首帧/尾帧时，本段不二采，按成片分辨率生成。
            # 上一段是续接时，本段仍按一采尺寸生成并硬拷重叠，再二采到成片；
            # 不能改在成片分辨率上一采，否则 Relay 里的上一段一采 latent 会对不上。
            # 人物替换也要直拷上一段一采 latent 尾，必须同样保持一采尺寸再二采；
            # 不能走首帧/尾帧那条「本段不二采、按成片分辨率生成」，否则会 576 对 864 报错。
            seg_w, seg_h = int(sample_w), int(sample_h)
            seg_spatial = bool(spatial_cfg)
            if (
                seg_spatial
                and replace_job
                and j > 0
                and prev_latent is not None
            ):
                log.info(
                    "[LazyH3] 段#%d 人物替换，一采 %sx%s 硬拷后再二采到成片 %sx%s",
                    j + 1,
                    seg_w, seg_h, int(width), int(height),
                )
            elif (
                seg_spatial
                and bool(spatial_cfg.get("自动", True))
                and unified
                and j > 0
                and pj in ("head", "tail")
            ):
                seg_spatial = False
                seg_w, seg_h = int(width), int(height)
                _join_cn = {"head": "首帧", "tail": "尾帧"}.get(pj, pj)
                log.info(
                    "[LazyH3] 段#%d 上一段%s，不二采，按成片 %sx%s 生成",
                    j + 1, _join_cn, seg_w, seg_h,
                )
            elif (
                seg_spatial
                and unified
                and j > 0
                and pj in ("mc5", "mc22")
            ):
                log.info(
                    "[LazyH3] 段#%d 上一段%s，一采 %sx%s 硬拷后再二采到成片 %sx%s",
                    j + 1,
                    {"mc5": "续接5", "mc22": "续接22"}.get(pj, pj),
                    seg_w, seg_h, int(width), int(height),
                )
            prompt_local = (seg.get("prompt") or "").strip()
            if no_subtitles:
                prompt_local = _with_no_subtitles(prompt_local)
            parts = [p for p in (g_prompt, prompt_local) if p]
            prompt = " ".join(parts) or "cinematic video, high quality, natural motion"
            face_prompt = prompt  # 二采只用本段提示，不含续接指令
            img = seg.get("image")
            if (
                workspace_ref
                and not replace_job
                and not seg.get("motion_replace")
                and not _source_video_ok(seg.get("source_video"))
                and _source_video_ok(img)
            ):
                seg["source_video"] = img.detach().cpu().contiguous().float()
                seg["image"] = seg["source_video"][0:1].contiguous()
                img = seg["image"]
                seg["skip_first"] = True
                seg["type"] = "video"
                seg["mode"] = "skip"
                log.info(
                    "[LazyH3] 段#%d 主轨视频 %d 帧，跳过生成，直接修脸/超分/补帧",
                    j + 1,
                    int(seg["source_video"].shape[0]),
                )
            ref_vid = seg.get("ref_video")
            mode_req = (seg.get("mode") or "auto").lower()
            has_start = tensor_has_image(img)
            want_skip = bool(
                (workspace_ref or unified)
                and (
                    seg.get("skip_first")
                    or str(seg.get("type") or "").lower() == "video"
                    or (
                        isinstance(seg.get("source_meta"), dict)
                        and (
                            seg["source_meta"].get("imageFile")
                            or seg["source_meta"].get("videoFile")
                            or seg["source_meta"].get("fileName")
                        )
                    )
                )
            )
            if want_skip:
                _reload_main_source_video(
                    seg, fps, guide.get("timeline_data") or "", j
                )
            skip_first = bool(want_skip and _source_video_ok(seg.get("source_video")))
            if want_skip and not skip_first:
                log.warning("[LazyH3] 段#%d 主轨视频无法恢复，回退一采", j + 1)

            end_img, end_idx = _find_end_image(segs, j, link, has_start)
            has_end = tensor_has_image(end_img)
            has_ref = tensor_has_image(ref_vid) or (mode_req == "ref") or workspace_ref
            continue_ok = prev_frames is not None and not from_cut
            # 硬切后不注入。只拿上一段采样 latent，不再把尾帧像素重新编码。
            if unified:
                pj_mc = _h3_join_name(prev_link) if prev_link else ""
                mc_here = 5 if pj_mc == "mc5" else (22 if pj_mc == "mc22" else 0)
                # 只接受上一段 raw 采样 latent。不再用像素手递（会 VAE 再编码）。
                will_mc = mc_here > 0 and not from_cut and prev_latent is not None
            else:
                mc_here = int(mc_context_len or 0)
                will_mc = (
                    motion_continue
                    and prev_latent is not None
                    and not from_cut
                    and mc_context_len > 0
                )
            if skip_first:
                will_mc = False
            if not relay_seg_ok:
                will_mc = False
            # 人物替换不走运动续接。本段源片稍后作为 <Video 1> 写入 Ref2VA。
            _motion_take = _seg_motion_len(seg, 0) if isinstance(seg, dict) and "motion_len" in seg else 0
            replace_on = bool(isinstance(seg, dict) and seg.get("motion_replace") and _motion_take > 0)
            if replace_job or _motion_take > 0:
                will_mc = False
            # 上一段已落到本段图 → 不要静态 I2V 重砸
            landed_here = has_start and continue_ok and (prev_end_idx == j)

            # 多参工作台：整片按参考生一次逻辑——每段仍生成，但统一走 ref 模型
            if workspace_ref:
                mode = "ref"
            elif mode_req == "auto":
                mode = infer_segment_mode(
                    has_start, has_end, has_ref and tensor_has_image(ref_vid),
                    link, from_cut, continue_ok,
                )
            else:
                mode = mode_req

            if not has_start and mode_req != "ref" and not workspace_ref:
                if continue_ok:
                    mode = "continue"
                elif has_end and link == "flf":
                    mode = "flf"
                else:
                    mode = "t2v"

            if has_start:
                if mode == "continue" and not continue_ok:
                    mode = "ref"
                if mode == "t2v":
                    mode = "flf" if (has_end and link == "flf") else "ref"
                if landed_here and mode in ("i2v", "flf", "auto"):
                    mode = "continue"
            else:
                if mode == "continue" and not continue_ok:
                    mode = "flf" if (has_end and link == "flf") else "t2v"
            # 合并导演台：只有段续（续接5/22，硬拷上一段 latent）走分镜。
            # 文生 / 首帧 / 尾帧 / 图生 / 参考生 走多参。段切后的新一段仍按本规则选模型。
            if (
                unified
                and not skip_first
                and not replace_job
                and not replace_on
                and int(_motion_take or 0) <= 0
            ):
                if pj in ("mc5", "mc22") and continue_ok:
                    mode = "continue"
                elif mode != "skip":
                    mode = "ref"

            if unified and mode == "ref" and not skip_first:
                from .lazy_h3_assets import load_assets_by_names, rewrite_asset_tags
                names = list(seg.get("asset_names") or [])
                if not names:
                    names = []
                    try:
                        from .lazy_h3_assets import extract_asset_names
                        names = extract_asset_names(prompt_local or prompt)
                    except Exception:
                        names = []
                pack = load_assets_by_names(
                    names, width=int(seg_w), height=int(seg_h), fps=float(fps or H3_FPS_DEFAULT)
                )
                got = bool(pack.get("images") or pack.get("videos") or pack.get("audios"))
                if not got:
                    if has_start:
                        log.info("[LazyH3] 段#%d 图生走多参，使用主轨参考图", j + 1)
                    else:
                        log.info("[LazyH3] 段#%d 无参考资产，文生走多参", j + 1)
                        mode = "ref"
                        mode_label = "文生(多参)"
                else:
                    seg["_asset_pack"] = pack
                    seg["_scene_pictures"] = list(pack.get("scene_pictures") or [])
                    seg["_prop_pictures"] = list(pack.get("prop_pictures") or [])
                    prompt = rewrite_asset_tags(
                        prompt, pack.get("picture_of"), pack.get("video_of"), pack.get("audio_of"),
                    )
                    prompt_local = rewrite_asset_tags(
                        prompt_local, pack.get("picture_of"), pack.get("video_of"), pack.get("audio_of"),
                    )
                    face_prompt = prompt

            # 成片时长 = 最靠近的 17k+5。人物替换按源片切开，最后一段不四舍五入。
            content_len = int(seg.get("content_len") or seg.get("length_raw") or base_len)
            if seg.get("replace_exact"):
                content_len = max(1, int(content_len))
            elif skip_first:
                # 主轨原片保持真实帧数，不对齐 17k+5
                content_len = max(2, int(content_len))
            else:
                content_len = h3_snap_nearest(max(5, content_len), fps, False)
            gen_len = int(content_len)
            prefix_crop = 0
            suffix_trim = 0
            first = None
            last = None
            pin_first = None
            pin_last = None
            pin_from = ""
            pin_at = 0
            mode_label = mode
            use_model = model_rf if (mode == "ref" or workspace_ref) else model_fl
            if mode == "ref" and use_model is model_rf and model_fl is not model_rf:
                _offload_sampling_models(model_fl)
            elif use_model is model_fl and model_rf is not None and model_rf is not model_fl:
                _offload_sampling_models(model_rf)
            seg_drive_slice = None  # 本段原音切片（成片拼接用）

            if mode == "ref":
                mode_label = "参考R2V"
                use_model = model_rf
                first = None
                multi_refs = guide.get("multi_ref_images") if workspace_ref else None
                multi_vids = guide.get("multi_ref_videos") if workspace_ref else None
                multi_auds = guide.get("multi_ref_audios") if workspace_ref else None
                n_img = _count_multi_refs(multi_refs)
                n_vid = _count_multi_refs(multi_vids)
                n_aud = _count_multi_refs(multi_auds)
                # ① 多参图轨
                if n_img > 0:
                    first = multi_refs
                    mode_label = f"参考R2V×图{n_img}"
                # ② 主轨引导图
                if n_img <= 0 and workspace_ref:
                    ref_batch = []
                    for s2 in segs:
                        im2 = s2.get("image")
                        if tensor_has_image(im2):
                            t = im2[0:1] if getattr(im2, "ndim", 0) == 4 and im2.shape[0] > 1 else im2
                            ref_batch.append(t)
                    if ref_batch:
                        try:
                            first = torch.cat(
                                [x if x.ndim == 4 else x.unsqueeze(0) for x in ref_batch[:9]],
                                dim=0,
                            )
                            n_img = len(ref_batch)
                            mode_label = f"参考R2V×图{n_img}(主轨)"
                        except Exception:
                            first = None
                # ③ 本段首图
                if n_img <= 0 and has_start:
                    first = img
                    n_img = 1
                    mode_label = "参考R2V(单图)"
                if n_vid > 0:
                    mode_label += f"+视{n_vid}"
                if n_aud > 0:
                    mode_label += f"+音{n_aud}"
                if workspace_ref and n_img + n_vid + n_aud <= 0:
                    log.warning(
                        "[LazyH3] 段#%d 多参无任何参考，接近纯文生。请添加多参图/视频/音频。",
                        j + 1,
                    )
                    mode_label = "参考R2V(无参考≈文生)"
                # 首帧不进参考图。主轨有图用主轨；否则非硬切且有上一段，用上一段尾帧。
                if has_start:
                    pin_first = img
                    pin_from = "主轨"
                elif (not from_cut) and prev_frames is not None:
                    try:
                        pin_first = last_frame(prev_frames)
                        pin_from = "上一段尾帧"
                    except Exception as e:
                        log.warning("[LazyH3] 段#%d 上一段尾帧不可用: %s", j + 1, e)
                        pin_first = None
                if has_end:
                    pin_last = end_img
                if unified and n_img + n_vid + n_aud <= 0 and not has_start:
                    if pj == "head" and pin_first is not None:
                        mode_label = "首帧(多参)"
                    else:
                        mode_label = "文生(多参)"
                if has_end and pin_last is not None:
                    mode_label += "+尾帧钉"
            elif mode == "continue" and continue_ok:
                # 上一段成片最后一帧 = 本段首帧，模型从这张图往下画。
                first = last_frame(prev_frames)
                if will_mc:
                    mode_label = "尾帧续"
                else:
                    mode_label = "续写末帧" + ("(同图轻续)" if landed_here else "")
                if has_end and link == "flf":
                    last = end_img
                    mode_label += "+尾帧⇄"
            elif mode == "flf":
                first = img if has_start else None
                last = end_img
                if has_start and has_end:
                    mode_label = "首尾帧FLF"
                elif has_end and not has_start:
                    mode_label = "尾帧生⇄"
                else:
                    mode_label = "首尾帧FLF"
            elif mode == "i2v":
                first = img
                if has_end and link == "flf":
                    last = end_img
                    mode_label = "图生+尾帧⇄"
                else:
                    mode_label = "图生I2V"
            else:
                mode_label = "文生T2V"
                last = None

            mc_extra = 0

            # 人物替换：本段源片走 Ref2VA <Video 1>。生成比成片多出重叠（默认 22），采样后再把片头裁掉。
            # 不走运动续接。第 2 段起把上一段采样 latent 尾直拷进重叠窗口；AddGuide 只钉上一段尾帧到第 0 帧。
            motion_take = (
                _seg_motion_len(seg, 0)
                if isinstance(seg, dict) and "motion_len" in seg
                else 0
            )
            replace_ov = int(seg.get("motion_overlap") or 0) if replace_on and not skip_first else 0
            if replace_job and not skip_first:
                pin_first = None
                pin_last = None
                pin_from = ""
                will_mc = False
                mc_extra = 0
                suffix_trim = 0
                prefix_crop = 0
                planned = int(seg.get("motion_gen") or 0) if seg.get("replace_exact") else 0
                gen_len = planned if planned > 0 else int(content_len)
            if replace_on and not skip_first:
                gen_len = int(seg.get("motion_gen") or content_len)
                if replace_ov > 0:
                    snapped = _align_replace_overlap(int(replace_ov))
                    room = max(0, int(gen_len) - int(content_len))
                    # 17 只吸到 22；生成长度不够时保持原重叠，避免多裁成片。
                    if snapped == int(replace_ov) or (snapped > int(replace_ov) and snapped <= room):
                        replace_ov = int(snapped)
                if (not from_cut) and prev_was_replace and prev_frames is not None:
                    try:
                        replace_pin = last_frame(prev_frames).detach().cpu().contiguous().clone()
                    except Exception as e:
                        log.warning("[LazyH3] 段#%d 上一段尾帧不可用: %s", j + 1, e)
                        replace_pin = None
                log.info(
                    "[LazyH3] 段#%d 人物替换：引导=%d 生成=%d 成片=%d 重叠=%d 锁尾帧=%s",
                    j + 1, motion_take, gen_len, content_len, replace_ov,
                    "开" if replace_pin is not None else "关",
                )
                if int(j) > 0:
                    t0 = int(seg.get("timeline_start") or 0)
                    t1 = t0 + int(content_len)
                    prompt, _ch1 = _rewrite_replace_segment_prompt(
                        prompt, index=j, overlap=int(replace_ov), fps=fps,
                        content_start=t0, content_end=t1,
                    )
                    prompt_local, _ch2 = _rewrite_replace_segment_prompt(
                        prompt_local, index=j, overlap=int(replace_ov), fps=fps,
                        content_start=t0, content_end=t1,
                    )
                    face_prompt = prompt
                    log.info(
                        "[LazyH3] 段#%d 提示词已按本段改写并加 Continuation（不要把整段开场动作打进第2段）",
                        j + 1,
                    )
            elif motion_take > 0 and not skip_first:
                pin_first = None
                pin_last = None
                pin_from = ""
                will_mc = False
                mc_extra = 0
                suffix_trim = 0
                prefix_crop = 0
                gen_len = int(content_len)
                log.info(
                    "[LazyH3] 段#%d 动作引导：引导=%d 生成=%d",
                    j + 1, motion_take, gen_len,
                )

            # 分镜衔接：成片时长不变。后面还有段就多生成尾部；下一段片头重叠 5 帧。
            # 合并导演台的衔接由段间「切镜/首帧/尾帧/续接」决定，不再额外重叠 5 帧。
            if unified:
                pass
            elif not skip_first and not replace_job and int(motion_take or 0) <= 0:
                prev_join = j > 0 and prev_frames is not None and not from_cut
                next_join = _segment_joins_next(segs, j, link)
                req_head = _SEAM_HEAD if prev_join else 0
                req_tail = _SEAM_TAIL if next_join else 0
                if req_head or req_tail:
                    seam_n, gen_len = _seam_fit(int(content_len), float(fps), req_head, req_tail)
                    if seam_n > 0 or int(gen_len) > int(content_len):
                        use_seam = True
                        mc_extra = int(seam_n)
                        if will_mc and seam_n <= 0:
                            will_mc = False
                        mode_label += "+衔接"
                        log.info(
                            "[LazyH3] 段#%d 衔接：生成=%d 成片=%d 片头裁=%d",
                            j + 1, int(gen_len), int(content_len), int(seam_n),
                        )

            # 导演台续接 N（Relay）：后段多生成 N 帧，硬拷上一段内容尾部，
            # 解码后裁掉片头重叠，成片仍按设置时长。不再让前段多生成像素手递。
            if (
                unified
                and will_mc
                and int(mc_here) > 0
                and not skip_first
                and not replace_on
                and int(motion_take or 0) <= 0
            ):
                use_seam = False
                seam_n = 0
                mc_extra = int(mc_here)
                mc_no_cut = False
                longer = _director_extra_gen(int(content_len), int(mc_here), float(fps))
                if longer > int(content_len):
                    gen_len = int(longer)
                else:
                    gen_len = int(content_len)
                    log.warning(
                        "[LazyH3] 段#%d 续接%d：无法再加长到盖住重叠，仍按%d帧生成，裁头后成片会短于设定",
                        j + 1, int(mc_here), int(gen_len),
                    )
                if prev_frames is not None and mode != "ref":
                    try:
                        first = last_frame(prev_frames)
                        if last is not None:
                            mode_label = "尾帧续+尾帧⇄"
                        else:
                            mode = "continue"
                            mode_label = "尾帧续"
                    except Exception as e:
                        log.warning("[LazyH3] 段#%d 上一段尾帧不可用: %s", j + 1, e)
                log.info(
                    "[LazyH3] 段#%d 续接%d：生成=%d 成片=%d，Relay 硬拷尾段后裁片头",
                    j + 1, int(mc_here), int(gen_len), int(content_len),
                )
            # 非导演台运动续接：同样 Relay 硬拷 + 加长后裁头，成片尽量保持设定时长。
            elif (
                will_mc
                and int(mc_here) > 0
                and not skip_first
                and not replace_on
                and int(motion_take or 0) <= 0
            ):
                use_seam = False
                seam_n = 0
                mc_extra = int(mc_here)
                mc_no_cut = False
                longer = _director_extra_gen(int(content_len), int(mc_here), float(fps))
                if longer > int(content_len):
                    gen_len = int(longer)
                    log.info(
                        "[LazyH3] 段#%d 续接%d：生成=%d 成片=%d，Relay 硬拷尾段后裁片头",
                        j + 1, int(mc_here), int(gen_len), int(content_len),
                    )
                else:
                    gen_len = int(content_len)
                    log.warning(
                        "[LazyH3] 段#%d 续接%d：无法再加长到盖住重叠，仍按%d帧生成，裁头后成片会短于设定",
                        j + 1, int(mc_here), int(gen_len),
                    )

            # 下一段是续接：本段多生成 N 帧。成片再裁回设置时长，这 N 帧交给下一段当片头。
            nxt_seg = segs[j + 1] if j + 1 < len(segs) else None
            nxt_can_take = (
                isinstance(nxt_seg, dict)
                and not nxt_seg.get("skip_first")
                and str(nxt_seg.get("type") or "").lower() != "video"
                and not (
                    nxt_seg.get("motion_replace")
                    and int(_seg_motion_len(nxt_seg, 0) or 0) > 0
                )
            )
            if (
                unified
                and (not relay_seg_ok)
                and saved_join in ("mc5", "mc22")
                and nxt_can_take
                and not skip_first
                and not replace_on
                and int(motion_take or 0) <= 0
            ):
                front_extra = 5 if saved_join == "mc5" else 22
                longer = _director_extra_gen(int(content_len), int(front_extra), float(fps))
                if longer > int(content_len):
                    gen_len = int(longer)
                    log.info(
                        "[LazyH3] 段#%d 下一段续接%d：多生成到 %d 帧（成片 %d），生成后裁掉尾部",
                        j + 1, int(front_extra), int(gen_len), int(content_len),
                    )
                else:
                    front_extra = 0
                    log.warning(
                        "[LazyH3] 段#%d 下一段续接：已到最长时长，无法再多生成，本段不加长",
                        j + 1,
                    )

            # 参考生：禁止把多参图预压到生成分辨率（会毁掉人脸细节）
            # 分镜 i2v/flf：仍按生成尺寸缩放首尾帧
            first_src, last_src = first, last
            if first is not None and mode != "ref" and not isinstance(first, dict):
                try:
                    first = _resize_image(first, seg_w, seg_h, resize_method, 32)
                except Exception as e:
                    log.warning("[LazyH3] 首帧缩放失败: %s", e)
            if last is not None:
                last = _resize_image(last, seg_w, seg_h, resize_method, 32)

            # 驱动音频：一采切片做 Lock。成片混音在拼合时用整轨驱动原音。
            drive_full = guide.get("drive_audio_original")
            seg_auds = None
            if (
                (not skip_first)
                and (
                    (isinstance(drive_full, dict) and drive_full.get("waveform") is not None)
                    or (isinstance(drive_pieces, list) and drive_pieces)
                )
            ):
                try:
                    seg_auds, seg_drive_slice, _ = _prepare_segment_drive_audio(
                        drive_full, seg, fps, pieces=drive_pieces
                    )
                except Exception as e:
                    log.warning("[LazyH3] 段#%d 驱动音切片失败: %s", j + 1, e)
                    seg_auds, seg_drive_slice = None, None

            seg_seed = int(seed) if replace_job else int(seed) + (j if seed_per else 0)
            # ref 用多参那一套，其余模式用分镜那一套
            seg_ref = mode == "ref"
            seg_sampler = sampler_ref if seg_ref else sampler_name
            seg_scheduler = scheduler_ref if seg_ref else scheduler
            seg_accel = bool(accel_ref if seg_ref else accel)
            seg_steps = int(ref_steps if seg_ref else steps)
            skip_pack = None
            if skip_first:
                skip_pack = _frames_from_main_source_video(seg, fps, seg_drive_slice)
                if skip_pack is None:
                    log.warning("[LazyH3] 段#%d 主轨视频无效，回退一采", j + 1)

            if skip_pack is not None:
                frames, audio, content_len = skip_pack
                try:
                    seg["source_video"] = None
                    seg["source_audio"] = None
                except Exception:
                    pass
                mode = "skip"
                mode_label = "主轨视频跳过一采"
                use_model = model_rf
                positive = None
                latent = None
                prefix_crop = 0
                mc_trim = 0
                will_mc = False
                log.info(
                    "[LazyH3] (%d/%d) 模式=%s 帧=%d %sx%s seed=%s 跳过一采，原声=%s，后处理按开关执行",
                    j + 1,
                    len(segs),
                    mode_label,
                    content_len,
                    int(frames.shape[2]),
                    int(frames.shape[1]),
                    seg_seed,
                    "有" if _audio_has_sound(audio) else "无",
                )
            else:
                if will_mc and mc_no_cut and unified:
                    mc_log = f"续接{int(mc_here)}含在时长内"
                    if int(front_extra) > 0:
                        mc_log += f"，尾部多{int(gen_len) - int(content_len)}帧"
                elif will_mc and mc_no_cut:
                    mc_log = f"续接{int(mc_here)}不剪切"
                elif will_mc:
                    mc_log = f"{mc_extra}"
                else:
                    mc_log = "关"
                log.info(
                    "[LazyH3] (%d/%d) 模式=%s 生成=%d 成片=%d 运续=%s 首帧=%s seed=%s 模型=%s 采样=%s/%s 加速=%s 步数=%s",
                    j + 1, len(segs), mode_label, gen_len, content_len,
                    mc_log,
                    (f"钉{pin_from}" if (mode == "ref" and pin_first is not None)
                     else ("上一段尾帧" if (will_mc or (prefix_crop > 0) or mode_label.startswith("续写")) else "无")),
                    seg_seed,
                    "多参" if seg_ref else "分镜",
                    seg_sampler,
                    seg_scheduler,
                    "开" if seg_accel else "关",
                    seg_steps,
                )

            if skip_pack is None:
                try:
                    replace_vid_audios = None
                    if mode == "ref":
                        # 多参多镜：每段只用「全局设定 + 本镜提示」，禁止拼接全部镜头
                        # （旧逻辑把所有段 prompt 拼进每一镜 → 每镜都重演全片，感觉一直重复）
                        if workspace_ref:
                            g_use = (g_prompt or "").strip()
                            # 全局里若已是多镜剧本/过长，拼进每一镜会再次导致“每镜演全片”
                            if len(segs) > 1 and g_use:
                                looks_multi = bool(
                                    re.search(
                                        r"(CUT\s*2|Shot\s*0*2|SH\s*0*2|镜\s*#?\s*2|镜头\s*2|第\s*2\s*镜)",
                                        g_use,
                                        flags=re.I,
                                    )
                                )
                                if looks_multi or len(g_use) > 800:
                                    log.warning(
                                        "[LazyH3] 全局提示词过长或含多镜头，分段时只保留前几行风格/身份，"
                                        "分镜请写在主轨各段，避免每镜重复全片。"
                                    )
                                    lines = [ln.strip() for ln in g_use.splitlines() if ln.strip()]
                                    head = lines[:4]
                                    kept_nums = set(_picture_numbers("\n".join(head)))
                                    extra = []
                                    for ln in lines[4:]:
                                        nums = _picture_numbers(ln)
                                        if nums and any(n not in kept_nums for n in nums):
                                            extra.append(ln)
                                            kept_nums.update(nums)
                                    g_use = "\n".join(head + extra)
                            parts_p = []
                            if g_use:
                                parts_p.append(g_use)
                            if prompt_local:
                                parts_p.append(prompt_local)
                            elif not g_use:
                                parts_p.append(prompt)
                            ref_prompt = "\n".join([p for p in parts_p if p]).strip() or prompt
                            if len(segs) > 1:
                                ref_prompt = (
                                    f"[SHOT {j + 1}/{len(segs)} ONLY — generate only this shot. "
                                    f"Do NOT re-act previous or later shots. Do NOT summarize the whole film.]\n"
                                    f"{ref_prompt}"
                                )
                            log.info(
                                "[LazyH3] 段#%d 多参提示词: 全局用=%d字 本镜=%d字 合计=%d字（未拼其他镜头）",
                                j + 1,
                                len(g_use or ""),
                                len(prompt_local or ""),
                                len(ref_prompt or ""),
                            )
                        else:
                            ref_prompt = prompt
                        ref_imgs = first if first is not None else guide.get("multi_ref_images")
                        multi_vids = guide.get("multi_ref_videos") if workspace_ref else None
                        slot_auds = guide.get("multi_ref_audios") if workspace_ref else None
                        pack = seg.get("_asset_pack") if isinstance(seg, dict) else None
                        if isinstance(pack, dict):
                            if pack.get("images"):
                                ref_imgs = pack["images"]
                                first = pack["images"]
                            if pack.get("videos"):
                                multi_vids = pack["videos"]
                            if pack.get("audios"):
                                slot_auds = pack["audios"]
                        n_slot_aud = _count_multi_refs(slot_auds)
                        # 参考音频整段进模型；驱动人声只补空槽，不再覆盖参考音频
                        multi_auds = _merge_h3_ref_audios(slot_auds, seg_auds)
                        if seg_auds and n_slot_aud <= 0 and "<Audio" not in (ref_prompt or ""):
                            ref_prompt = (
                                f"{ref_prompt}\n"
                                f"<Audio 1> drives lip sync and speaking rhythm for this shot only. "
                                f"Match mouth movement to the audio."
                            ).strip()
                        ref_picture_of = {}
                        ref_audio_of = {}
                        if isinstance(pack, dict):
                            ref_picture_of = dict(pack.get("picture_of") or {})
                            if pack.get("audios"):
                                ref_audio_of = dict(pack.get("audio_of") or {})
                        if not ref_audio_of and not (isinstance(pack, dict) and pack.get("audios")):
                            timeline_data = guide.get("timeline_data") if isinstance(guide, dict) else ""
                            ref_audio_of = _h3_director_audio_of(timeline_data or "")
                        log.info(
                            "[LazyH3] 段#%d 参考音频=%d 驱动人声=%s 送入=%d",
                            j + 1,
                            n_slot_aud,
                            "有" if seg_auds else "无",
                            _count_multi_refs(multi_auds),
                        )
                        if replace_on and not skip_first:
                            src_vid, src_aud = _take_replace_video1(seg, fps)
                            if src_vid is None:
                                raise RuntimeError(
                                    "人物替换缺少本段源片，无法作为 <Video 1> 送入 Ref2VA"
                                )
                            multi_vids = _videos_with_source_as_video1(src_vid, multi_vids)
                            if src_aud is not None:
                                replace_vid_audios = {"ref_video_audio_0": src_aud}
                            # 角色卡仍走参考图，不要把角色卡挂成 Video 1
                            ref_vid = None
                            if int(j) > 0:
                                ref_prompt, _ = _rewrite_replace_segment_prompt(
                                    ref_prompt, index=j, overlap=int(replace_ov), fps=fps,
                                    content_start=int(seg.get("timeline_start") or 0),
                                    content_end=int(seg.get("timeline_start") or 0) + int(content_len),
                                )
                            log.info(
                                "[LazyH3] 段#%d 已走 Ref2VA 本段源片 Video1 / AddGuide 仅钉接缝第0帧 源片=%d帧",
                                j + 1, int(src_vid.shape[0]),
                            )
                        if workspace_ref and (
                            _count_multi_refs(ref_imgs)
                            + _count_multi_refs(multi_vids)
                            + _count_multi_refs(multi_auds)
                            <= 0
                        ):
                            raise RuntimeError(
                                "多参模式需要参考：请在「多参图 / 参考视频 / 参考音频」添加内容后重跑。"
                            )
                        positive, latent = _h3_ref_to_video_cond(
                            clip, video_vae, ref_prompt, seg_w, seg_h, gen_len,
                            ref_images=ref_imgs,
                            ref_video=ref_vid,
                            audio_vae=audio_vae,
                            ref_image_size=ref_image_size,
                            ref_videos=multi_vids,
                            ref_audios=multi_auds,
                            ref_video_audios=replace_vid_audios,
                            scene_pictures=seg.get("_scene_pictures"),
                            picture_of=ref_picture_of,
                            audio_of=ref_audio_of,
                            prop_pictures=seg.get("_prop_pictures"),
                            no_subtitles=no_subtitles,
                        )
                    else:
                        # 分镜：有驱动音时提示词补口型说明
                        i2v_prompt = prompt
                        if seg_drive_slice is not None and "lip" not in (prompt or "").lower():
                            i2v_prompt = (
                                f"{prompt}\n"
                                f"Match mouth movement and speaking rhythm to the driving audio."
                            ).strip()
                        positive, latent = _h3_image_to_video_cond(
                            clip, video_vae, first, last, i2v_prompt, seg_w, seg_h, gen_len,
                        )

                    # Audio Lock：分镜/多参共用。人物替换要让重叠声音能放开，这里不锁。
                    if seg_drive_slice is not None and audio_vae is not None and not replace_on:
                        try:
                            lock_src = seg_drive_slice
                            # 运续加长：Lock 音 = 片头重叠 + 本段
                            head_for_lock = int(mc_extra or 0) + int(prefix_crop or 0)
                            if head_for_lock > 0:
                                lock_src = _build_lock_audio_with_head(
                                    drive_full,
                                    lock_src,
                                    head_for_lock,
                                    fps,
                                    int(seg.get("timeline_start") or 0),
                                )
                            lock_src = _fit_audio_len(lock_src, int(gen_len), fps)
                            latent = _h3_audio_lock(latent, lock_src, audio_vae)
                            log.info(
                                "[LazyH3] 段#%d Audio Lock 已应用%s",
                                j + 1,
                                f"（续接片头{head_for_lock}帧）" if head_for_lock > 0 else "",
                            )
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d Audio Lock 失败，继续无锁: %s", j + 1, e)
                except Exception as e:
                    raise RuntimeError(f"H3 段#{j+1} 条件构建失败（{mode_label}）: {e}") from e

                # 条件后 → Relay 硬拷上一段 raw latent 尾部 → 采样
                mc_trim = 0
                if will_mc:
                    try:
                        cur_parts = _latent_stream_parts(latent)
                        dev = (
                            cur_parts[0].device
                            if cur_parts and isinstance(cur_parts[0], torch.Tensor)
                            else torch.device("cpu")
                        )
                        ctx_lat = _restore_av_latent(prev_latent, dev)
                        if ctx_lat is None:
                            raise RuntimeError("上一段采样 latent 为空")
                        n_ctx = int(mc_here) if unified else (5 if use_seam else int(mc_context_len or mc_here or 0))
                        if n_ctx <= 0:
                            raise RuntimeError("续接帧数无效")
                        latent, mc_trim = _apply_relay_copy_bridge(latent, ctx_lat, n_ctx)
                        log.info(
                            "[LazyH3] 段#%d Relay 硬拷已注入 采样latent尾部%d帧 trim=%d",
                            j + 1, n_ctx, mc_trim,
                        )
                    except Exception as e:
                        log.warning("[LazyH3] 段#%d Relay 段续失败，本段跳过: %s", j + 1, e)
                        mc_trim = 0

                # 人物替换：源片已作为 <Video 1> 进 Ref2VA，不再把整段原片写入 AddGuide。
                use_replace_guide = False
                replace_seam = bool(replace_on and not skip_first)
                use_motion_guide = (not replace_on) and _seg_motion_len(seg, 0) > 0 and (
                    _tensor_clip(seg.get("motion_frames"))
                    or guide_img_full is not None
                    or motion_src is not None
                    or bool(motion_path)
                    or _audio_has_sound(guide_aud_full)
                )
                sample_model = use_model
                # 多参：参考条件之后、采样之前钉首帧。人物替换和动作引导都不钉，避免盖住原片。
                # 续接已经把前段尾部钉在片头，不再把尾帧钉到片头之后。
                if (
                    mode == "ref"
                    and pin_first is not None
                    and not use_motion_guide
                    and not use_replace_guide
                    and not (mc_no_cut and int(mc_trim) > 0)
                ):
                    pin_at = int(mc_trim) if int(mc_trim) > 0 else 0
                    try:
                        positive, latent, pinned = _pin_h3_ref_first(
                            positive, latent, pin_first, video_vae, pin_at,
                        )
                        if pinned:
                            log.info(
                                "[LazyH3] 段#%d 多参首帧已钉 像素帧=%d 来源=%s",
                                j + 1, pin_at, pin_from,
                            )
                        else:
                            log.warning("[LazyH3] 段#%d 多参首帧未写入", j + 1)
                    except Exception as e:
                        log.warning("[LazyH3] 段#%d 多参首帧失败: %s", j + 1, e)
                elif mode == "ref" and pin_first is not None and (use_motion_guide or use_replace_guide):
                    log.info("[LazyH3] 段#%d 已接引导，不钉首帧", j + 1)
                if (
                    mode == "ref"
                    and pin_last is not None
                    and not use_motion_guide
                    and not use_replace_guide
                    and not replace_on
                ):
                    last_at = max(0, _av_pixel_frames(latent) - 1)
                    try:
                        positive, latent, pinned_last = _pin_h3_ref_first(
                            positive, latent, pin_last, video_vae, last_at,
                        )
                        if pinned_last:
                            log.info(
                                "[LazyH3] 段#%d 多参尾帧已钉 像素帧=%d",
                                j + 1, last_at,
                            )
                        else:
                            log.warning("[LazyH3] 段#%d 多参尾帧未写入", j + 1)
                    except Exception as e:
                        log.warning("[LazyH3] 段#%d 多参尾帧失败: %s", j + 1, e)

                # MiniMaxH3AddGuide：人物替换帧位 0。动作引导有运动续接时写在片头之后。
                guide_at = int(mc_trim) if int(mc_trim) > 0 else 0
                if use_replace_guide:
                    try:
                        positive = _apply_replace_guide(
                            positive, latent, video_vae, audio_vae, seg, fps,
                        )
                    except Exception as e:
                        raise RuntimeError(f"H3 段#{j+1} 人物替换引导失败: {e}") from e
                elif use_motion_guide:
                    try:
                        positive = _apply_motion_guide(
                            positive, latent, guide_at,
                            video_vae, audio_vae,
                            guide_img_full, guide_aud_full,
                            seg, content_len, gen_len, fps,
                            seg_w, seg_h,
                        )
                    except Exception as e:
                        raise RuntimeError(f"H3 段#{j+1} 动作引导失败: {e}") from e

                # 人物替换：上一段采样 latent 尾直拷进重叠窗口，遮罩保持 0，官方 inpaint 每步注入。
                # 不再像素重编码。AddGuide 只钉上一段尾帧到重叠区第 0 帧，该帧随片头裁掉。
                if (
                    replace_seam
                    and int(replace_ov) > 0
                    and prev_was_replace
                ):
                    latent_before_carry = latent
                    try:
                        latent, vtok, ov_used, _enc = _apply_replace_carry(
                            latent, prev_frames, int(replace_ov), video_vae,
                            source_stashed=prev_latent,
                        )
                        log.info(
                            "[LazyH3] 段#%d 人物替换已接入上一段 重叠=%d帧 latent尾直拷且未放开 视频token=%d",
                            j + 1, int(ov_used), int(vtok),
                        )
                    except Exception as e:
                        latent = latent_before_carry
                        raise RuntimeError(
                            f"H3 段#{j+1} 人物替换无法直拷上一段 latent 尾，已停止（不会改走像素重编码或单独生成）: {e}"
                        ) from e

                if replace_seam and replace_pin is not None:
                    try:
                        # 钉在重叠区第 0 帧（1 帧 latent token）。该帧会随片头 0–(重叠-1) 一起裁掉。
                        # 不能钉 replace_ov（默认 17）：那是裁完后的成片第一帧，切点动作会被钉死。
                        replace_pin_at = 0
                        _pos, latent, pinned = _pin_h3_ref_first(
                            positive, latent, replace_pin, video_vae, replace_pin_at,
                        )
                        if pinned:
                            positive = _pos
                            log.info(
                                "[LazyH3] 段#%d 人物替换已锁上一段尾帧 像素帧=%d（重叠区内，不进入成片）",
                                j + 1, replace_pin_at,
                            )
                        else:
                            log.warning("[LazyH3] 段#%d 人物替换尾帧没锁上", j + 1)
                    except Exception as e:
                        log.warning("[LazyH3] 段#%d 人物替换锁尾帧失败: %s", j + 1, e)

                try:
                    # 加速：官方同源 — sigmas 与去噪用同一（LoRA+SigmaShift）模型
                    sigma_model = use_model if (seg_accel or sample_model is not use_model) else None
                    latent = _run_sampler(
                        sample_model, positive, latent, seg_seed, seg_steps, seg_sampler, seg_scheduler, cfg,
                        negative=None if seg_accel else negative_cond,
                        accel=seg_accel,
                        model_for_sigmas=sigma_model,
                        sigmas=custom_sigmas,
                    )
                    # 续接下一段只用一采 latent；二采分辨率不同，不能拿去钉运动
                    motion_latent = latent
                    sampled_stash = _stash_av_latent(motion_latent)
                    if replace_on and not skip_first and sampled_stash is not None:
                        sampled_stash = _trim_replace_stash(
                            sampled_stash, int(replace_ov), int(content_len),
                        )
                    elif use_seam and motion_continue and sampled_stash is not None:
                        sampled_stash = _trim_replace_stash(
                            sampled_stash, 0, int(content_len),
                        )
                    if seg_spatial:
                        def _with_guide(pos, lat, w, h):
                            if use_replace_guide:
                                return pos
                            if not use_motion_guide:
                                return pos
                            return _apply_motion_guide(
                                pos, lat, guide_at,
                                video_vae, audio_vae,
                                guide_img_full, guide_aud_full,
                                seg, content_len, gen_len, fps,
                                w, h,
                            )

                        def _build_hi(w, h, _mode=mode, _ref_prompt=ref_prompt if mode == "ref" else None,
                                      _imgs=ref_imgs if mode == "ref" else None,
                                      _vids=multi_vids if mode == "ref" else None,
                                      _auds=multi_auds if mode == "ref" else None,
                                      _vid_auds=replace_vid_audios if mode == "ref" else None,
                                      _i2v=i2v_prompt if mode != "ref" else None,
                                      _pin=pin_first if (mode == "ref" and not use_motion_guide and not use_replace_guide) else None,
                                      _pin_at=pin_at if mode == "ref" else 0,
                                      _rpin=replace_pin if replace_seam else None,
                                      _rpin_at=0 if replace_seam else 0,
                                      _scenes=list(seg.get("_scene_pictures") or []) if mode == "ref" else None,
                                      _picture_of=ref_picture_of if mode == "ref" else None,
                                      _audio_of=ref_audio_of if mode == "ref" else None,
                                      _props=list(seg.get("_prop_pictures") or []) if mode == "ref" else None):
                            if _mode == "ref":
                                pos, lat = _h3_ref_to_video_cond(
                                    clip, video_vae, _ref_prompt, w, h, gen_len,
                                    ref_images=_imgs,
                                    ref_video=ref_vid,
                                    audio_vae=audio_vae,
                                    ref_image_size=ref_image_size,
                                    ref_videos=_vids,
                                    ref_audios=_auds,
                                    ref_video_audios=_vid_auds,
                                    scene_pictures=_scenes,
                                    picture_of=_picture_of,
                                    audio_of=_audio_of,
                                    prop_pictures=_props,
                                    no_subtitles=no_subtitles,
                                )
                                if _rpin is not None:
                                    pos, lat, _ = _pin_h3_ref_first(pos, lat, _rpin, video_vae, _rpin_at)
                                elif _pin is not None:
                                    pos, lat, _ = _pin_h3_ref_first(pos, lat, _pin, video_vae, _pin_at)
                                return _with_guide(pos, lat, w, h), lat
                            hi_first, hi_last = first_src, last_src
                            if hi_first is not None and not isinstance(hi_first, dict):
                                hi_first = _resize_image(hi_first, w, h, resize_method, 32)
                            if hi_last is not None:
                                hi_last = _resize_image(hi_last, w, h, resize_method, 32)
                            pos, lat = _h3_image_to_video_cond(
                                clip, video_vae, hi_first, hi_last, _i2v, w, h, gen_len,
                            )
                            return _with_guide(pos, lat, w, h), lat

                        def _run_hi(m, pos, lat, hi_steps, hi_denoise):
                            return _run_sampler(
                                m, pos, lat, seg_seed, int(hi_steps), seg_sampler, seg_scheduler, cfg,
                                negative=None if seg_accel else negative_cond,
                                accel=seg_accel,
                                model_for_sigmas=(m if seg_accel else None),
                                denoise=hi_denoise,
                            )

                        # 二采建条件前先卸一采模型和条件，避免和 VAE/文本编码器叠在显存里
                        positive = None
                        _offload_sampling_models(use_model, model_fl, model_rf)
                        latent = second_pass_spatial(
                            motion_latent, spatial_cfg, use_model, _build_hi, _run_hi,
                            lock_src=prev_spatial,
                        )
                        # 人物替换裁的是 replace_ov，不是运续 mc_trim；要让下一段二采锁成片区尾，而不是将被裁掉的重叠头。
                        _spatial_drop = int(replace_ov) if (replace_on and not skip_first) else int(mc_trim or 0)
                        prev_spatial = prepare_spatial_lock_src(
                            latent,
                            drop_frames=_spatial_drop,
                            content_frames=int(content_len or 0),
                        )
                    positive = None
                    _offload_sampling_models(use_model, model_fl, model_rf)
                    frames = _decode_video(video_vae, latent)
                    audio = _decode_audio(audio_vae, latent, turbo_repair=bool(seg_accel))
                except Exception as e:
                    log.exception("[LazyH3] 段#%d 采样/解码失败（加速=%s）", j + 1, "开" if seg_accel else "关")
                    raise RuntimeError(
                        f"H3 段#{j+1} 采样/解码失败（加速={'开' if seg_accel else '关'}）: {type(e).__name__}: {e}"
                    ) from e

                # 人物替换：先按重叠做 frame_shift 校色（和小黑一样，裁头之前），再裁重叠、裁尾。
                replace_drop = 0
                if (
                    isinstance(frames, torch.Tensor)
                    and not skip_first
                    and (replace_on or seg.get("replace_exact"))
                ):
                    seam_audio = None
                    if (
                        int(j) > 0
                        and prev_frames is not None
                        and isinstance(frames, torch.Tensor)
                        and int(frames.shape[0]) > 0
                    ):
                        try:
                            tone_ov = int(replace_ov) if int(replace_ov) > 0 else 1
                            frames, tone_ok, tone_gain = _apply_replace_tone_compensate(
                                prev_frames, frames, overlap=tone_ov,
                            )
                            if tone_ok:
                                replace_tone_ref = prev_frames
                                log.info(
                                    "[LazyH3] 段#%d 色调补偿已作用于接缝 gain=%s",
                                    j + 1, tone_gain,
                                )
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d 色调补偿失败，成片颜色不改: %s", j + 1, e)
                    if replace_ov > 0:
                        if seg_drive_slice is None:
                            seam_audio = _audio_head(audio, replace_ov, fps)
                        try:
                            frames, audio = _trim_motion_head(frames, audio, replace_ov, fps)
                            replace_drop = int(replace_ov)
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d 人物替换片头去掉失败: %s", j + 1, e)
                            seam_audio = None
                    if int(frames.shape[0]) > int(content_len):
                        extra = int(frames.shape[0]) - int(content_len)
                        try:
                            frames, audio = _trim_motion_tail(frames, audio, extra, fps)
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d 人物替换尾部裁回失败: %s", j + 1, e)
                            frames = frames[: int(content_len)].contiguous()
                        log.info(
                            "[LazyH3] 段#%d 人物替换裁掉尾部%d帧，成片=%d",
                            j + 1, extra, int(frames.shape[0]),
                        )
                    # 重叠仍整段钉住再整段裁掉，不把锁伸进成片显示区。
                    # 裁完后只把切点本身（成片第一帧）硬拷成上一段尾帧，之后动作仍归源片。
                    if (
                        int(replace_drop) > 0
                        and replace_pin is not None
                        and prev_frames is not None
                        and isinstance(frames, torch.Tensor)
                        and int(frames.shape[0]) > 0
                    ):
                        try:
                            join_lock_frame = last_frame(prev_frames).detach().float().cpu().contiguous().clone()
                            frames = _paste_lock_frame(frames, join_lock_frame)
                            log.info(
                                "[LazyH3] 段#%d 人物替换成片第一帧已硬拷上一段尾帧（只锁切点，重叠已裁）",
                                j + 1,
                            )
                        except Exception as e:
                            join_lock_frame = None
                            log.warning("[LazyH3] 段#%d 人物替换切点硬拷失败: %s", j + 1, e)
                    if seam_audio is not None and clips_aud:
                        swapped = _swap_audio_tail(clips_aud[-1], seam_audio, replace_ov, fps)
                        clips_aud[-1] = swapped
                        fixed = 0
                        for prev_path in prev_replace_paths:
                            if _remux_video_audio(prev_path, swapped):
                                fixed += 1
                        log.info(
                            "[LazyH3] 段#%d 人物替换接缝声音已换上一段末尾，回写视频 %d 个",
                            j + 1, fixed,
                        )

                # 衔接：片头重叠裁掉，多生成的尾裁回成片时长。
                design_len = int(content_len)
                keep_seam = 0
                bad_drop = 0
                tail_cut = 0
                if use_seam and isinstance(frames, torch.Tensor):
                    if seam_n > 0:
                        try:
                            frames, audio = _trim_motion_head(frames, audio, seam_n, fps)
                            head_drop = int(seam_n)
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d 衔接片头去掉失败: %s", j + 1, e)
                            if int(frames.shape[0]) > int(seam_n):
                                frames = frames[int(seam_n):].contiguous()
                                head_drop = int(seam_n)
                    if int(frames.shape[0]) > design_len:
                        extra = int(frames.shape[0]) - design_len
                        tail_cut = extra
                        try:
                            frames, audio = _trim_motion_tail(frames, audio, extra, fps)
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d 衔接尾部裁回失败: %s", j + 1, e)
                            frames = frames[:design_len].contiguous()
                        log.info(
                            "[LazyH3] 段#%d 衔接裁完 片头=%d 尾部=%d 成片=%d",
                            j + 1, int(seam_n), extra, int(frames.shape[0]),
                        )
                elif mc_no_cut:
                    if (
                        unified
                        and int(mc_here) > 0
                        and isinstance(frames, torch.Tensor)
                        and (
                            prev_frames is not None
                            or (
                                isinstance(prev_mc_handoff, torch.Tensor)
                                and int(prev_mc_handoff.shape[0]) > 0
                            )
                        )
                    ):
                        try:
                            n_paste = int(mc_here)
                            if int(frames.shape[0]) <= n_paste:
                                n_paste = max(1, int(frames.shape[0]) - 1)
                            tail_src = (
                                prev_mc_handoff
                                if isinstance(prev_mc_handoff, torch.Tensor)
                                and int(prev_mc_handoff.shape[0]) > 0
                                else prev_frames
                            )
                            frames = _paste_tail_as_head(frames, tail_src, n_paste)
                            log.info(
                                "[LazyH3] 段#%d 续接%d：片头%d帧已换成上一段%s，当前帧=%d",
                                j + 1, int(mc_here), int(n_paste),
                                "多生成的衔接画面" if tail_src is prev_mc_handoff else "尾部",
                                int(frames.shape[0]),
                            )
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d 续接片头对齐失败: %s", j + 1, e)
                    if (
                        isinstance(frames, torch.Tensor)
                        and unified
                        and int(frames.shape[0]) < int(design_len)
                    ):
                        frames = _force_video_len(frames, int(design_len))
                    log.info(
                        "[LazyH3] 段#%d 续接片头保留，当前帧=%s",
                        j + 1,
                        int(frames.shape[0]) if isinstance(frames, torch.Tensor) else 0,
                    )
                else:
                    # 旧运续：只在没走固定衔接时保留。
                    # 统一导演台 + Relay 硬拷时，use_seam 被关掉，原先会把 22 帧重叠整段裁掉，
                    # 成片第一帧就变成新生成的第一帧。事后贴上一段尾帧在 成片_00045 上没有落到落盘
                    # （没有控制台日志文件，无法确认是跳过还是异常被吞）。这里改为只裁 mc_trim-1 帧，
                    # 留下 1 帧硬拷解码画面作为成片第一帧。keep_seam 仍为 0，target 仍是 design_len，
                    # 时长不加长；合并直接相接时只会有约 1 帧（42ms）定格，不会倒放。
                    if will_mc and mc_trim > 0:
                        head_drop = max(0, int(mc_trim) - 1)
                    elif will_mc and mc_trim <= 0 and mc_extra > 0:
                        log.warning(
                            "[LazyH3] 段#%d 运续未注入，成片按生成长度保留",
                            j + 1,
                        )
                    if head_drop > 0:
                        try:
                            frames, audio = _trim_motion_head(frames, audio, head_drop, fps)
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d 运续片头去掉失败，回退切片: %s", j + 1, e)
                            if isinstance(frames, torch.Tensor) and int(frames.shape[0]) > head_drop:
                                frames = frames[head_drop:].contiguous()
                            else:
                                keep_seam = 0
                    if (
                        isinstance(frames, torch.Tensor)
                        and will_mc
                        and mc_trim > 0
                        and int(frames.shape[0]) > 0
                    ):
                        target = design_len + keep_seam
                        got = int(frames.shape[0])
                        if got > target:
                            tail_cut = got - target
                            try:
                                frames, audio = _trim_motion_tail(frames, audio, tail_cut, fps)
                            except Exception as e:
                                log.warning("[LazyH3] 段#%d 尾部裁回设计长度失败: %s", j + 1, e)
                                frames = frames[:target].contiguous()
                            log.info(
                                "[LazyH3] 段#%d 尾部裁掉对齐多出的%d帧，现为%d帧",
                                j + 1, tail_cut, int(frames.shape[0]),
                            )
                        elif got < design_len:
                            frames = _force_video_len(frames, design_len)
                    if (
                        will_mc
                        and int(mc_trim) > 0
                        and isinstance(frames, torch.Tensor)
                        and int(frames.shape[0]) > 0
                        and prev_frames is not None
                    ):
                        try:
                            join_lock_frame = last_frame(prev_frames).detach().float().cpu().contiguous().clone()
                            frames = _paste_lock_frame(frames, join_lock_frame)
                            log.info(
                                "[LazyH3] 段#%d 成片第一帧已换成上一段尾帧（接缝锁定）",
                                j + 1,
                            )
                        except Exception as e:
                            join_lock_frame = None
                            log.warning("[LazyH3] 段#%d 接缝尾帧贴回失败: %s", j + 1, e)
                            _joinlock_note(save_dir, f"seg={j+1} paste_fail head_drop={head_drop} mc_trim={mc_trim} err={e}")
                    if will_mc and isinstance(frames, torch.Tensor) and int(frames.shape[0]) > 0:
                        try:
                            dmad = None
                            if prev_frames is not None and isinstance(prev_frames, torch.Tensor) and int(prev_frames.shape[0]) > 0:
                                dmad = _joinlock_dmad(frames[0], prev_frames[-1])
                            _joinlock_note(
                                save_dir,
                                f"seg={j+1} will_mc={will_mc} head_drop={head_drop} mc_trim={mc_trim} "
                                f"keep_seam={keep_seam} frames={tuple(frames.shape)} "
                                f"prev={'none' if prev_frames is None else tuple(prev_frames.shape)} "
                                f"paste={'yes' if join_lock_frame is not None else 'no'} "
                                f"dMAD_vs_prev_last={dmad if dmad is not None else 'n/a'}",
                            )
                            _joinlock_first_png(save_dir, j + 1, frames)
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d 接缝记录失败: %s", j + 1, e)
                    if unified and saved_join in ("mc5", "mc22"):
                        # 末步不另裁。多生成的尾在后面裁回成片时长。
                        next_mc = False
                    else:
                        next_mc = False if replace_job else _next_keeps_motion(
                            segs, j, link, sampled_stash is not None,
                            motion_continue, mc_context_len, workspace_ref,
                            fps, guide.get("timeline_data") or "",
                        )
                    if (
                        next_mc
                        and tail_cut < _MC_TAIL_STEP
                        and isinstance(frames, torch.Tensor)
                        and int(frames.shape[0]) > _MC_TAIL_STEP
                    ):
                        bad_drop = _MC_TAIL_STEP

                # 下一段续接：成片裁回设置时长。紧挨成片的 N 帧留给下一段当片头，再后面的对齐垫帧丢掉。
                if (
                    unified
                    and int(front_extra) > 0
                    and isinstance(frames, torch.Tensor)
                    and int(frames.shape[0]) > int(design_len)
                ):
                    n_hand = int(front_extra)
                    start = int(design_len)
                    if int(frames.shape[0]) >= start + n_hand:
                        mc_handoff = frames[start:start + n_hand].detach().float().cpu().contiguous().clone()
                    extra = int(frames.shape[0]) - start
                    try:
                        frames, audio = _trim_motion_tail(frames, audio, extra, fps)
                    except Exception as e:
                        log.warning("[LazyH3] 段#%d 续接尾部裁回失败: %s", j + 1, e)
                        frames = frames[:start].contiguous()
                    if not isinstance(mc_handoff, torch.Tensor):
                        log.warning(
                            "[LazyH3] 段#%d 续接%d：尾部不够 %d 帧，下一段改为不续接",
                            j + 1, n_hand, n_hand,
                        )
                    log.info(
                        "[LazyH3] 段#%d 续接%d：已裁掉尾部%d帧，成片=%d，交给下一段%d帧",
                        j + 1,
                        n_hand,
                        extra,
                        int(frames.shape[0]) if isinstance(frames, torch.Tensor) else 0,
                        int(mc_handoff.shape[0]) if isinstance(mc_handoff, torch.Tensor) else 0,
                    )

                if seg_drive_slice is not None:
                    audio = seg_drive_slice
                    if keep_seam > 0 and prev_audio_seam is not None:
                        audio = _cat_audio_pair(prev_audio_seam, audio)
                    fit_n = int(frames.shape[0]) if isinstance(frames, torch.Tensor) else design_len
                    audio = _fit_audio_len(audio, fit_n, fps)
                else:
                    try:
                        fit_n = int(frames.shape[0]) if isinstance(frames, torch.Tensor) else design_len
                        audio = _fit_audio_len(audio, fit_n, fps)
                    except Exception as e:
                        log.warning("[LazyH3] 音频定长跳过: %s", e)

                if bad_drop > 0:
                    prev_audio_seam = _audio_tail(audio, bad_drop, fps)
                    try:
                        frames, audio = _trim_motion_tail(frames, audio, bad_drop, fps)
                        log.info(
                            "[LazyH3] 段#%d 去掉末步%d帧，下一段用中间解码换上",
                            j + 1, bad_drop,
                        )
                    except Exception as e:
                        log.warning("[LazyH3] 段#%d 末步去掉失败: %s", j + 1, e)
                        prev_audio_seam = None
                        bad_drop = 0
                else:
                    prev_audio_seam = None
                prev_dropped_bad_tail = bad_drop > 0
                if isinstance(frames, torch.Tensor) and int(frames.shape[0]) > 0:
                    content_len = int(frames.shape[0])

            aud_peak = 0.0
            aud_n = 0
            try:
                aw = audio.get("waveform")
                if isinstance(aw, torch.Tensor) and aw.numel():
                    aud_peak = float(aw.abs().max())
                    aud_n = int(aw.shape[-1])
            except Exception:
                pass

            # 下一段续接时，用本段多生成后裁掉的画面当它的片头。没有这段画面才留下成片尾帧。
            try:
                if unified and saved_join == "mc5":
                    n_ctx = 5
                elif unified and saved_join == "mc22":
                    n_ctx = 22
                elif motion_continue:
                    n_ctx = max(1, int(mc_context_len or 1))
                else:
                    n_ctx = 1
                prev_frames = frames[-n_ctx:].detach().cpu().contiguous().clone()
            except Exception:
                prev_frames = frames
            if (
                isinstance(mc_handoff, torch.Tensor)
                and int(mc_handoff.shape[0]) == int(front_extra)
                and int(front_extra) > 0
            ):
                prev_mc_handoff = mc_handoff
            else:
                if int(front_extra) > 0:
                    sampled_stash = None
                prev_mc_handoff = None
            prev_was_replace = bool(
                replace_on
                and not skip_first
                and skip_pack is None
                and isinstance(frames, torch.Tensor)
                and int(frames.shape[0]) > 0
            )
            prev_link = saved_join if unified else link
            prev_end_idx = end_idx if has_end else -1
            if skip_pack is not None:
                prev_dropped_bad_tail = False
                prev_audio_seam = None
                sampled_stash = None
                prev_spatial = None
            elif not seg_spatial:
                prev_spatial = None
            prev_latent = sampled_stash

            out_frames = frames
            out_fps = float(fps)
            post_tag = ""
            face_tag = ""
            raw_path = None
            up_path = None
            face_path = None
            rife_path = None
            n_out = int(frames.shape[0]) if isinstance(frames, torch.Tensor) else 0

            # —— 落盘顺序：原片 → 超分 → 脸修 → 补帧（哪个开关开着存哪个）——
            if disk_mode and save_dir:
                try:
                    raw_path = _save_segment_video(
                        save_dir, j + 1, frames, audio, fps,
                        filename=_seg_name_raw(j + 1),
                    )
                    if raw_path:
                        clip_files_raw.append(raw_path)
                    if skip_pack is None:
                        _save_segment_latent(save_dir, j + 1, latent)
                except Exception as e:
                    log.warning("[LazyH3] 段#%d 原片落盘失败: %s", j + 1, e)

            work_frames = frames
            work_fps = float(fps)
            did_upscale = False
            did_rife = False
            do_up = bool(post_cfg) and bool(post_cfg.get("启用超分", post_cfg.get("enable_upscale", True)))
            do_rife = bool(post_cfg) and bool(post_cfg.get("启用补帧", post_cfg.get("enable_rife", True)))
            do_face = bool(face_cfg) and bool(face_cfg.get("启用", True))

            # ① 先超分（大图转 CPU，再修脸才看得见）
            if do_up:
                try:
                    log.info("[LazyH3] 段#%d 超分开始", j + 1)
                    up_frames, up_fps = apply_upscale_rife_cfg(
                        work_frames, work_fps, post_cfg, stage="upscale",
                    )
                    if isinstance(up_frames, torch.Tensor):
                        did_upscale = True
                        old = work_frames
                        work_frames = up_frames
                        work_fps = float(up_fps)
                        if disk_mode and old is frames:
                            frames = work_frames
                        if old is not work_frames:
                            _release_mem(old)
                        log.info(
                            "[LazyH3] 段#%d 超分完成 → %s",
                            j + 1,
                            tuple(work_frames.shape) if hasattr(work_frames, "shape") else type(work_frames),
                        )
                        if disk_mode and save_dir:
                            try:
                                up_path = _save_segment_video(
                                    save_dir, j + 1, work_frames, audio, work_fps,
                                    filename=_seg_name_upscale(j + 1),
                                )
                            except Exception as e:
                                log.warning("[LazyH3] 段#%d 超分落盘失败: %s", j + 1, e)
                except Exception as e:
                    log.warning("[LazyH3] 段#%d 超分失败，用当前片修脸: %s", j + 1, e)

            # ② 二采修脸（贴回超分后的画面；不走运动续接）
            if do_face:
                try:
                    log.info("[LazyH3] 段#%d 二采修脸开始（忽略续接）", j + 1)
                    refs = guide.get("multi_ref_images")
                    want_n = int(work_frames.shape[0]) if isinstance(work_frames, torch.Tensor) else 0
                    refined = apply_face_refine_cfg(
                        work_frames,
                        cfg=face_cfg,
                        model=use_model,
                        clip=clip,
                        video_vae=video_vae,
                        audio_vae=audio_vae,
                        audio=audio if isinstance(audio, dict) else seg_drive_slice,
                        prompt=face_prompt,
                        ref_images=refs,
                        seed=int(seg_seed),
                        fps=fps,
                    )
                    if isinstance(refined, torch.Tensor) and want_n > 0:
                        refined = _force_video_len(refined, want_n)
                    if refined is not work_frames:
                        face_tag = ", 脸修=是"
                        if disk_mode and save_dir and isinstance(refined, torch.Tensor):
                            try:
                                face_path = _save_segment_video(
                                    save_dir, j + 1, refined, audio, work_fps,
                                    filename=_seg_name_face(j + 1),
                                )
                            except Exception as e:
                                log.warning("[LazyH3] 段#%d 脸修落盘失败: %s", j + 1, e)
                        if disk_mode:
                            _release_mem(work_frames)
                            if frames is work_frames:
                                frames = refined
                        work_frames = refined
                    else:
                        face_tag = ", 脸修=跳过"
                    if isinstance(work_frames, torch.Tensor) and work_frames.device.type != "cpu":
                        work_frames = work_frames.detach().cpu().contiguous()
                        _release_mem()
                except Exception as e:
                    log.warning("[LazyH3] 段#%d 二采修脸失败，用当前片: %s", j + 1, e)
                    face_tag = ", 脸修失败"

            # ③ 补帧（修脸之后，避免插值糊脸再修）
            if do_rife:
                try:
                    log.info("[LazyH3] 段#%d 补帧开始", j + 1)
                    out_frames, out_fps = apply_upscale_rife_cfg(
                        work_frames, work_fps, post_cfg, stage="rife",
                    )
                    did_rife = isinstance(out_frames, torch.Tensor)
                    post_fps = float(out_fps)
                    n_out = int(out_frames.shape[0]) if isinstance(out_frames, torch.Tensor) else 0
                    post_tag = f", 后处理={n_out}帧@{out_fps:.3f}fps"
                    log.info(
                        "[LazyH3] 段#%d 补帧完成 → %s @%.3ffps",
                        j + 1,
                        tuple(out_frames.shape) if hasattr(out_frames, "shape") else type(out_frames),
                        out_fps,
                    )
                    if disk_mode and save_dir and did_rife:
                        try:
                            rife_path = _save_segment_video(
                                save_dir, j + 1, out_frames, audio, out_fps,
                                filename=_seg_name_rife(j + 1),
                            )
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d 补帧落盘失败: %s", j + 1, e)
                except Exception as e:
                    log.warning("[LazyH3] 段#%d 补帧失败，用当前片: %s", j + 1, e)
                    out_frames = work_frames
                    out_fps = float(work_fps)
                    n_out = int(work_frames.shape[0]) if isinstance(work_frames, torch.Tensor) else 0
                    post_tag = ", 补帧失败"
            else:
                out_frames = work_frames
                out_fps = float(work_fps)
                n_out = int(work_frames.shape[0]) if isinstance(work_frames, torch.Tensor) else 0
                if did_upscale:
                    post_fps = float(work_fps)
                    post_tag = f", 后处理={n_out}帧@{work_fps:.3f}fps"

            # 超分/脸修/补帧可能改掉片头，接缝再锁一次，并按锁定后的画面重存成片。
            if (
                join_lock_frame is not None
                and isinstance(out_frames, torch.Tensor)
                and int(out_frames.shape[0]) > 0
            ):
                try:
                    out_frames = _paste_lock_frame(out_frames, join_lock_frame)
                    log.info("[LazyH3] 段#%d 后处理后再次锁定接缝第一帧", j + 1)
                    if disk_mode and save_dir and (did_rife or did_upscale or "脸修=是" in (face_tag or "")):
                        try:
                            if did_rife:
                                rife_path = _save_segment_video(
                                    save_dir, j + 1, out_frames, audio, out_fps,
                                    filename=_seg_name_rife(j + 1),
                                )
                            elif "脸修=是" in (face_tag or ""):
                                face_path = _save_segment_video(
                                    save_dir, j + 1, out_frames, audio, out_fps,
                                    filename=_seg_name_face(j + 1),
                                )
                            elif did_upscale:
                                up_path = _save_segment_video(
                                    save_dir, j + 1, out_frames, audio, out_fps,
                                    filename=_seg_name_upscale(j + 1),
                                )
                        except Exception as e:
                            log.warning("[LazyH3] 段#%d 锁定后重存成片失败: %s", j + 1, e)
                except Exception as e:
                    log.warning("[LazyH3] 段#%d 后处理接缝锁定失败: %s", j + 1, e)

            # 下一段按成片（后处理之后）的尾帧锁定，避免和落盘画面不一致。
            if isinstance(out_frames, torch.Tensor) and int(out_frames.shape[0]) > 0:
                try:
                    prev_frames = out_frames.detach().float().cpu().contiguous().clone()
                except Exception:
                    prev_frames = out_frames

            # 后处理若改过亮度，再按上一段成片尾巴校一次色（只改颜色）。
            if (
                replace_on
                and not skip_first
                and replace_tone_ref is not None
                and isinstance(out_frames, torch.Tensor)
                and int(out_frames.shape[0]) > 0
                and (did_upscale or did_rife or "脸修=是" in (face_tag or ""))
            ):
                try:
                    out_frames, tone_ok, tone_gain = _apply_replace_tone_compensate(
                        replace_tone_ref, out_frames, overlap=1,
                    )
                    if tone_ok:
                        log.info(
                            "[LazyH3] 段#%d 色调补偿已作用于接缝（后处理后） gain=%s",
                            j + 1, tone_gain,
                        )
                except Exception as e:
                    log.warning("[LazyH3] 段#%d 后处理出色调补偿失败: %s", j + 1, e)

            # 成片路径优先：补帧 > 脸修 > 超分 > 原片
            final_file = rife_path or face_path or up_path or raw_path
            if final_file:
                clip_files.append(final_file)

            # 内存模式才保留大图；落盘模式不往 clips 堆张量
            if disk_mode and save_dir:
                clips_img.append(None)
            else:
                clips_img.append(out_frames)
            clips_aud.append(audio)
            modes_out.append(mode)
            sec = float(n_out) / max(1e-6, float(out_fps))
            seg_info = (
                f"段{j+1}: {mode_label}, 出{n_out}帧/{sec:.2f}s, seed={seg_seed}, 步数={seg_steps}, "
                f"音峰={aud_peak:.3f}/{aud_n}@{int(audio.get('sample_rate', 0) or 0)}Hz"
                + (f", 运续裁={head_drop}" if head_drop else "")
                + (f", 替换重叠={replace_drop}" if replace_drop else "")
                + face_tag
                + post_tag
            )
            if raw_path:
                seg_info += f", 原片={os.path.basename(raw_path)}"
            if up_path:
                seg_info += f", 超分={os.path.basename(up_path)}"
            if face_path:
                seg_info += f", 脸修={os.path.basename(face_path)}"
            if rife_path:
                seg_info += f", 补帧={os.path.basename(rife_path)}"
            if disk_mode and save_dir:
                try:
                    with open(os.path.join(_debug_save_dir(save_dir), f"{j+1}.txt"), "w", encoding="utf-8") as f:
                        f.write(seg_info.rstrip() + "\n")
                except Exception:
                    pass

            info_lines.append(seg_info)
            seg_links.append(link)
            if replace_on and not skip_first:
                prev_replace_paths = [
                    p for p in (raw_path, up_path, face_path, rife_path) if p
                ]
            else:
                prev_replace_paths = []

            # 及时释放本段大图（续接留采样 latent 和尾帧图）
            if disk_mode:
                if out_frames is not frames:
                    _release_mem(out_frames)
                _release_mem(frames)
                out_frames = None
                frames = None
            del positive
            if prev_latent is not latent:
                try:
                    del latent
                except Exception:
                    pass
            _release_mem()

        # 成片帧率/分辨率
        pack_fps = float(post_fps) if post_fps is not None else float(fps)
        pack_w, pack_h = width, height
        if clips_img and isinstance(clips_img[0], torch.Tensor) and clips_img[0].ndim == 4:
            pack_h = int(clips_img[0].shape[1])
            pack_w = int(clips_img[0].shape[2])

        pack = {
            "clips": clips_img,
            "clip_files": clip_files,
            "clip_files_raw": clip_files_raw,
            "audios": clips_aud,
            "fps": pack_fps,
            "width": pack_w,
            "height": pack_h,
            "modes": modes_out,
            "drive_audio_original": guide.get("drive_audio_original"),
            "source_audio_full": source_audio_full,
            "overlap_frames": head_crop,
            "prefix_crop_frames": head_crop,
            "trim_end_frames": tail_crop,
            "motion_continue": motion_continue,
            "motion_context_length": mc_context_len if motion_continue else 0,
            "join_lock": False,
            "links": seg_links,
            "auto_save": auto_save,
            "disk_mode": bool(disk_mode and save_dir),
            "save_dir": save_dir or "",
            "engine": "h3_ref" if workspace_ref else "h3",
            "workspace_mode": ws,
            "post_process": bool(post_cfg),
        }
        if disk_mode and clip_files:
            total = len(clip_files)
            total_frames_est = 0
        else:
            total = sum(int(c.shape[0]) for c in clips_img if isinstance(c, torch.Tensor))
            total_frames_est = total
        design_s = float(guide.get("total_seconds_raw") or 0)
        info = (
            f"Lazy H3 逐段完成：{len(clip_files) if clip_files else len(clips_img)} 段，工作台={ws}，"
            f"分镜={sampler_name}/{scheduler} 步数={steps} 加速={'开('+str(accel_lora)+'@'+f'{accel_lora_s:.2f}'+')' if accel else '关'}，"
            f"多参={sampler_ref}/{scheduler_ref} 步数={ref_steps} 加速={'开('+str(accel_lora_ref)+'@'+f'{accel_lora_ref_s:.2f}'+')' if accel_ref else '关'}，"
            + (
                f"落盘={save_dir}（原片=N.mp4 / 超分=N_超分.mp4 / 脸修=N_脸修.mp4 / 补帧=N_补帧.mp4）"
                if disk_mode and save_dir
                else f"合计约 {total_frames_est} 帧 / {total_frames_est/max(1e-6, pack_fps):.2f}s"
            )
            + (f"（设计约 {design_s:.2f}s）" if design_s > 0 else "")
            + f" ({pack_w}x{pack_h} @{pack_fps:g}fps)。成片按时长 尾帧当首帧 "
            f"运续={'开'+str(mc_context_len) if motion_continue else '关'} "
            f"后处理={'开' if post_cfg else '关'} "
            f"负向={'有' if n_prompt else '无'} shift={'开' if apply_shift else '关'}"
            f"(v{shift_v:g}/a{shift_a:g})。\n"
            + "\n".join(info_lines)
        )
        # 汇总说明写进保存目录
        if auto_save and save_dir:
            try:
                with open(os.path.join(_debug_save_dir(save_dir), "run_info.txt"), "w", encoding="utf-8") as f:
                    f.write(info.rstrip() + "\n")
            except Exception as e:
                log.warning("[LazyH3] 写 run_info.txt 失败: %s", e)
        log.info("[LazyH3] %s", info.replace("\n", " | "))
        _offload_sampling_models(model_fl, model_rf)
        return (pack, info)


def _wrap_video_tensor(images: torch.Tensor, audio, fps: float):
    """各段接成一条，交给保存视频节点写出文件。"""
    from fractions import Fraction
    from comfy_api.latest import InputImpl, Types
    rate = Fraction(float(fps)).limit_denominator(10000)
    if rate <= 0:
        rate = Fraction(24, 1)
    aud = audio if _audio_has_sound(audio) else None
    return InputImpl.VideoFromComponents(
        Types.VideoComponents(
            images=images.clamp(0, 1).contiguous(),
            audio=aud,
            frame_rate=rate,
        )
    )


class LazyH3MergeClips:
    """将 H3 多段视频接成一条，交给保存视频节点写出。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "H3视频片段包": ("H3_VIDEO_CLIPS",),
            },
            "optional": {
                "重叠淡化帧": ("INT", {
                    "default": 0, "min": 0, "max": 32, "step": 1,
                    "tooltip": "交接处淡化的帧数。0 表示直接首尾相接。",
                }),
            },
        }

    RETURN_TYPES = ("VIDEO", "AUDIO", "INT", "FLOAT")
    RETURN_NAMES = ("合并视频", "合并音频", "总帧数", "帧率")
    FUNCTION = "merge"
    CATEGORY = "Lazy/H3"
    DESCRIPTION = "把各段按顺序接成一条。合并视频接到保存视频节点写出文件。"

    def merge(self, **kwargs):
        pack = kwargs.get("H3视频片段包") or kwargs.get("clips_pack")
        try:
            fade = int(kwargs["重叠淡化帧"] if "重叠淡化帧" in kwargs else kwargs.get("fade_frames", 0) or 0)
        except Exception:
            fade = 0
        if not pack:
            raise ValueError("H3 视频片段包为空")

        clips = list(pack.get("clips") or [])
        audios = list(pack.get("audios") or [])
        fps = float(pack.get("fps", H3_FPS_DEFAULT) or H3_FPS_DEFAULT)
        drive = pack.get("drive_audio_original")
        save_dir = pack.get("save_dir") or ""
        clip_files = list(pack.get("clip_files") or [])

        # 校正文件：补帧 > 脸修 > 超分 > 旧超分补帧 > 原片（绝不混用错名）
        if not clip_files and save_dir and os.path.isdir(save_dir):
            idx = 1
            while True:
                hit = _best_seg_video(save_dir, idx)
                if not hit:
                    break
                clip_files.append(hit)
                idx += 1
                if idx > 999:
                    break

        fixed_files = []
        for p in clip_files:
            if p and os.path.isfile(p) and os.path.getsize(p) > 64:
                ap = os.path.abspath(p)
                if ap not in fixed_files:
                    fixed_files.append(ap)
            elif p:
                log.warning("[LazyH3] 跳过缺失片段文件: %s", p)

        mem_clips = [c for c in clips if isinstance(c, torch.Tensor) and c.ndim == 4]
        if not mem_clips and fixed_files:
            log.info(
                "[LazyH3] 读回 %d 段小视频再交给保存视频节点\n  %s",
                len(fixed_files),
                "\n  ".join(os.path.basename(x) for x in fixed_files),
            )
            for fp in fixed_files:
                t = _load_mp4_frames(fp)
                if t is None or t.ndim != 4 or t.shape[0] < 1:
                    raise RuntimeError(f"无法读取片段: {fp}")
                mem_clips.append(t)
        if not mem_clips:
            raise ValueError("H3 视频片段包为空（无画面也无落盘片段）")

        ref_h = ref_w = None
        fixed = []
        for c in mem_clips:
            t = c
            if ref_h is None:
                ref_h, ref_w = int(t.shape[1]), int(t.shape[2])
            if t.shape[1] != ref_h or t.shape[2] != ref_w:
                t = torch.nn.functional.interpolate(
                    t.movedim(-1, 1), size=(ref_h, ref_w), mode="bilinear", align_corners=False
                ).movedim(1, -1)
            fixed.append(t.float().cpu())

        if fade <= 0 or len(fixed) == 1:
            mem_video = torch.cat(fixed, dim=0)
        else:
            out = [fixed[0]]
            for i in range(1, len(fixed)):
                a = out[-1]
                b = fixed[i]
                n = min(fade, a.shape[0] // 2, b.shape[0] // 2)
                if n <= 0:
                    out.append(b)
                    continue
                head = a[:-n]
                tail_a = a[-n:]
                head_b = b[:n]
                rest_b = b[n:]
                w = torch.linspace(0, 1, n, device=tail_a.device, dtype=tail_a.dtype).view(n, 1, 1, 1)
                blend = tail_a * (1 - w) + head_b * w
                out[-1] = head
                out.append(blend)
                out.append(rest_b)
            mem_video = torch.cat(out, dim=0)
        del fixed
        _release_mem()
        n_frames = int(mem_video.shape[0])

        n_seg = max(len(fixed_files), len(mem_clips), 1)
        while len(audios) < n_seg:
            audios.append(empty_audio(h3_frames_to_seconds(max(1, n_frames // max(1, n_seg)), fps)))
        try:
            audio, src_tag = _resolve_final_audio(
                drive, audios, n_frames, fps,
                source_full=pack.get("source_audio_full"),
            )
            if not _audio_has_sound(audio):
                audio = _fit_audio_len(cat_audio(audios), n_frames, fps)
                src_tag = src_tag or "段音频"
            log.info(
                "[LazyH3] 拼合音频=%s，定长 %d 帧 @%.0ffps",
                src_tag or "无", n_frames, fps,
            )
        except Exception as e:
            log.warning("[LazyH3] 拼合音频失败: %s", e)
            source_full = pack.get("source_audio_full")
            if _audio_has_sound(source_full):
                try:
                    audio = _fit_audio_len(source_full, n_frames, fps)
                    log.info("[LazyH3] 回退原视频整段定长")
                except Exception as e2:
                    log.warning("[LazyH3] 原视频整段也失败: %s", e2)
                    audio = empty_audio(h3_frames_to_seconds(n_frames, fps))
            elif _audio_has_sound(drive):
                try:
                    audio = _fit_audio_len(drive, n_frames, fps)
                    log.info("[LazyH3] 回退整轨驱动音定长")
                except Exception as e2:
                    log.warning("[LazyH3] 驱动原音也失败: %s", e2)
                    audio = empty_audio(h3_frames_to_seconds(n_frames, fps))
            else:
                audio = empty_audio(h3_frames_to_seconds(n_frames, fps))

        video_out = _wrap_video_tensor(mem_video, audio, fps)
        log.info("[LazyH3] 已接成一条视频（%d 帧），请接到保存视频节点", n_frames)
        return (
            video_out,
            audio,
            int(n_frames),
            float(fps),
        )
