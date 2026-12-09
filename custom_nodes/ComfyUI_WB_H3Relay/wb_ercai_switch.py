"""二采开关：关=一采按导演台目标分辨率直接出；开=先压缩再放大精修。"""
from __future__ import annotations

import logging

log = logging.getLogger("WB.Ercai")


def _is_on(val) -> bool:
    if isinstance(val, (list, tuple)) and len(val) == 1:
        val = val[0]
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on", "开"}
    return bool(val)


def _as_int(val, name: str) -> int:
    try:
        return int(val)
    except (TypeError, ValueError) as e:
        raise ValueError("「%s」不是整数：%r" % (name, val)) from e


class WBH3ErcaiSwitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "导演台宽": ("INT", {
                    "forceInput": True,
                    "tooltip": "接导演台的「宽度」。这是最终目标分辨率。",
                }),
                "导演台高": ("INT", {
                    "forceInput": True,
                    "tooltip": "接导演台的「高度」。这是最终目标分辨率。",
                }),
                "压缩宽": ("INT", {
                    "forceInput": True,
                    "tooltip": "接「一采宽 = 导演台宽 ÷1.5 对齐32」。仅二采打开时使用。",
                }),
                "压缩高": ("INT", {
                    "forceInput": True,
                    "tooltip": "接「一采高 = 导演台高 ÷1.5 对齐32」。仅二采打开时使用。",
                }),
                "启用二采": ("BOOLEAN", {
                    "default": False,
                    "label_on": "开（先压缩再二采）",
                    "label_off": "关（一采直接出目标分辨率）",
                    "tooltip": "关掉后，一采按导演台目标分辨率直接出，不跑潜空间放大和二采。打开则保持原来的「先压缩、再放大精修」路径。",
                }),
            }
        }

    RETURN_TYPES = ("INT", "INT", "BOOLEAN", "STRING")
    RETURN_NAMES = ("一采宽", "一采高", "启用二采", "报告")
    FUNCTION = "switch"
    CATEGORY = "WB / H3 Relay"
    DESCRIPTION = (
        "二采开关。关掉时一采按导演台目标分辨率直接出；打开时一采用压缩分辨率，"
        "再走潜空间放大 + 二采精修回到导演台尺寸。"
    )

    def switch(self, 导演台宽, 导演台高, 压缩宽, 压缩高, 启用二采=False):
        tw = _as_int(导演台宽, "导演台宽")
        th = _as_int(导演台高, "导演台高")
        on = _is_on(启用二采)
        if on:
            w = _as_int(压缩宽, "压缩宽")
            h = _as_int(压缩高, "压缩高")
            report = "二采开：一采 %dx%d（导演台 %dx%d ÷1.5 对齐32），放大+二采回到 %dx%d" % (
                w, h, tw, th, tw, th,
            )
        else:
            w, h = tw, th
            report = "二采关：一采直接 %dx%d（导演台目标分辨率，不压缩）" % (w, h)
            if (w % 32) or (h % 32):
                report += "。注意：宽或高不是 32 的倍数，模型可能会报错。"
        log.debug("[WB.Ercai] %s", report)
        return (w, h, on, report)


class WBH3ErcaiPick:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "启用二采": ("BOOLEAN", {
                    "forceInput": True,
                    "tooltip": "接「二采开关」的「启用二采」输出，不要在这里再改一次。",
                }),
                "一采latent": ("LATENT", {
                    "lazy": True,
                    "tooltip": "接一采 Sampler 的 output。二采关掉时走这条，不跑二采。",
                }),
            },
            "optional": {
                "二采latent": ("LATENT", {
                    "lazy": True,
                    "tooltip": "接二采 Sampler 的 output。仅二采打开时才会真正计算。",
                }),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "pick"
    CATEGORY = "WB / H3 Relay"
    DESCRIPTION = (
        "按二采开关选择解码用的 latent。关掉时只取一采（不跑放大和二采）；"
        "打开时取二采精修结果。"
    )

    def check_lazy_status(self, 启用二采, 一采latent=None, 二采latent=None):
        if _is_on(启用二采):
            return ["二采latent"]
        return ["一采latent"]

    def pick(self, 启用二采, 一采latent=None, 二采latent=None):
        if _is_on(启用二采):
            if 二采latent is None:
                raise ValueError(
                    "二采已打开，但没有接到二采 latent"
                    "（请把二采 Sampler 的 output 接到本节点「二采latent」）"
                )
            return (二采latent,)
        if 一采latent is None:
            raise ValueError("二采已关闭，但没有接到一采 latent")
        return (一采latent,)


NODE_CLASS_MAPPINGS = {
    "WBH3ErcaiSwitch": WBH3ErcaiSwitch,
    "WBH3ErcaiPick": WBH3ErcaiPick,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "WBH3ErcaiSwitch": "WB · 二采开关",
    "WBH3ErcaiPick": "WB · 二采输出选择",
}
