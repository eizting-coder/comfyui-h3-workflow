# -*- coding: utf-8 -*-
"""合并工作流：按官方导演台时机挂加速 LoRA（model-only）。

官方 LazyH3SequentialGenerate._apply_model_lora 使用
comfy.sd.load_lora_for_models(model, None, lora, strength, 0.0)，
并在 SigmaShift 之前、采样当次挂上。本节点只做这一步。
开关关闭、文件为 none、或强度为 0 时原样返回模型。
不自动改步数/采样器，不在未选手时自动挑文件。

WBH3LoraPick：采样参数箱内的文件选择器占位，让加速LoRA 以 widget 形式
显示在 #4200 上（与 PrimitiveFloat 对 音频偏移 的作用相同），再把文件名
以 STRING 交给 WBH3AccelLora。
"""
from __future__ import annotations

import logging

import comfy.sd
import comfy.utils
import folder_paths

log = logging.getLogger("WB.AccelLora")


def _lora_names():
    try:
        names = list(folder_paths.get_filename_list("loras") or [])
    except Exception:
        names = []
    return ["none"] + names


def _apply_model_lora(model, lora_name: str, strength: float):
    """仅模型 LoRA（对齐官方 _apply_model_lora / LoraLoaderModelOnly）。"""
    if model is None:
        return None
    if not lora_name or str(lora_name) in ("none", "None", ""):
        return model
    strength = float(strength)
    if abs(strength) < 1e-8:
        return model
    path = folder_paths.get_full_path("loras", str(lora_name))
    if not path:
        raise FileNotFoundError("找不到加速 LoRA: %s" % lora_name)
    lora = comfy.utils.load_torch_file(path, safe_load=True)
    model_lora, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0.0)
    log.info("[WB.AccelLora] 已挂加速 LoRA: %s @ %.3f", lora_name, strength)
    print("[WB.AccelLora] 已挂加速 LoRA: %s @ %.3f" % (lora_name, strength), flush=True)
    return model_lora


class WBH3LoraPick:
    """采样参数箱里的加速 LoRA 文件选择器（只透传文件名）。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "加速LoRA": (_lora_names(), {
                    "default": "none",
                    "tooltip": "加速 LoRA 文件。none = 不挂。",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("加速LoRA",)
    FUNCTION = "pick"
    CATEGORY = "WB / H3 Relay"
    DESCRIPTION = "加速 LoRA 文件名选择器，供采样参数箱提升为 widget。"

    def pick(self, 加速LoRA="none"):
        name = 加速LoRA
        if isinstance(name, (bool, int, float)) or name is None:
            name = "none"
        else:
            name = str(name).strip() or "none"
        return (name,)


class WBH3AccelLora:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {
                    "tooltip": "接注意力/分块之后、MiniMaxH3SigmaShift 之前的模型。",
                }),
                "启用": ("BOOLEAN", {
                    "default": False,
                    "forceInput": True,
                    "tooltip": "接采样参数箱的「加速模式」。关闭时不挂加速 LoRA。",
                }),
                "加速LoRA": ("STRING", {
                    "default": "none",
                    "forceInput": True,
                    "tooltip": "接采样参数箱选出的加速 LoRA 文件名。",
                }),
                "强度": ("FLOAT", {
                    "default": 1.0,
                    "min": -99.0,
                    "max": 99.0,
                    "step": 0.01,
                    "forceInput": True,
                    "tooltip": "接采样参数箱的「加速LORA强度」。",
                }),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "WB / H3 Relay"
    DESCRIPTION = (
        "按官方导演台方式、在 SigmaShift 之前挂一条模型-only 加速 LoRA。"
        "关闭或 none 时原样透传。"
    )

    def apply(self, model, 启用=False, 加速LoRA="none", 强度=1.0):
        if not bool(启用):
            log.info("[WB.AccelLora] 加速模式关闭，不挂加速 LoRA。")
            print("[WB.AccelLora] 加速模式关闭，不挂加速 LoRA。", flush=True)
            return (model,)
        name = 加速LoRA
        if isinstance(name, (bool, int, float)) or name is None:
            name = "none"
        else:
            name = str(name).strip() or "none"
        out = _apply_model_lora(model, name, 强度)
        return (out,)


NODE_CLASS_MAPPINGS = {
    "WBH3AccelLora": WBH3AccelLora,
    "WBH3LoraPick": WBH3LoraPick,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "WBH3AccelLora": "WB · 加速LoRA（导演台时机）",
    "WBH3LoraPick": "WB · 加速LoRA文件名",
}
