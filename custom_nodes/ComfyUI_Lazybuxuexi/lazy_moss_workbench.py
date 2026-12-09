"""
Lazy MOSS 工作台：提示词 + 分辨率 + SLG → MOSS_PACK。
"""
from __future__ import annotations

import math

NEGATIVE_DEFAULT = (
    "nsfw, worst quality, low quality, blurry, bad anatomy, deformed, disfigured, "
    "extra limbs, missing fingers, mutated hands, bad proportions, watermark, "
    "signature, logo, jpeg artifacts, noisy, grainy, ugly, duplicate, morbid"
)

ASPECTS = {
    "1:1 (Square)": (1, 1),
    "2:3 (Portrait Photo)": (2, 3),
    "3:2 (Photo)": (3, 2),
    "3:4 (Portrait Standard)": (3, 4),
    "4:3 (Standard)": (4, 3),
    "9:16 (Portrait Widescreen)": (9, 16),
    "16:9 (Widescreen)": (16, 9),
    "21:9 (Ultrawide)": (21, 9),
}


def _as_float(v, default: float, lo: float, hi: float) -> float:
    try:
        n = float(v)
    except Exception:
        n = default
    return max(lo, min(hi, n))


def _as_int(v, default: int, lo: int, hi: int) -> int:
    try:
        n = int(float(v))
    except Exception:
        n = default
    return max(lo, min(hi, n))


def _calc_size(aspect: str, megapixels: float, multiple: int) -> tuple[int, int]:
    wr, hr = ASPECTS.get(str(aspect) or "", (16, 9))
    mp = _as_float(megapixels, 2.0, 0.1, 16.0)
    mul = _as_int(multiple, 8, 8, 128)
    scale = math.sqrt(mp * 1024 * 1024 / (wr * hr))
    w = max(mul, int(round(wr * scale / mul) * mul))
    h = max(mul, int(round(hr * scale / mul) * mul))
    return w, h


class LazyMossWorkbench:
    """提示词 / 分辨率 / SLG → MOSS_PACK。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "提示词文本": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "正向提示词。",
                }),
                "负向提示": ("STRING", {
                    "default": NEGATIVE_DEFAULT,
                    "multiline": True,
                    "tooltip": "负向提示词。",
                }),
                "提示来源": (["工作台", "外接", "布局"], {
                    "default": "工作台",
                    "tooltip": "选用哪路提示词。",
                }),
                "宽高比": (list(ASPECTS.keys()), {
                    "default": "16:9 (Widescreen)",
                    "tooltip": "画面比例。",
                }),
                "目标像素": ("FLOAT", {
                    "default": 2.0, "min": 0.1, "max": 16.0, "step": 0.1,
                    "tooltip": "目标总像素（百万）。",
                }),
                "倍数": ("INT", {
                    "default": 8, "min": 8, "max": 128, "step": 4,
                    "tooltip": "边长对齐倍数。",
                }),
                "双层": ("STRING", {
                    "default": "",
                    "tooltip": "跳过的双层编号。",
                }),
                "单层": ("STRING", {
                    "default": "22",
                    "tooltip": "跳过的单层编号。",
                }),
                "开始百分比": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001,
                    "tooltip": "引导开始。",
                }),
                "结束百分比": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.001,
                    "tooltip": "引导结束。",
                }),
            },
            "optional": {
                "提示词": ("STRING", {
                    "forceInput": True,
                    "default": "",
                    "multiline": True,
                    "tooltip": "外接提示词。",
                }),
                "布局提示": ("STRING", {
                    "forceInput": True,
                    "default": "",
                    "multiline": True,
                    "tooltip": "布局提示词。",
                }),
            },
        }

    RETURN_TYPES = ("MOSS_PACK", "STRING", "INT", "INT", "STRING")
    RETURN_NAMES = ("MOSS包", "正向提示", "宽度", "高度", "运行信息")
    FUNCTION = "build"
    CATEGORY = "Lazy/MOSS"
    DESCRIPTION = "Lazy MOSS 工作台"

    def build(self, **kwargs):
        g = kwargs.get
        local = str(g("提示词文本", "") or "")
        external = str(g("提示词", "") or "")
        layout = str(g("布局提示", "") or "")
        source = str(g("提示来源", "工作台") or "工作台")
        if source == "外接" and external.strip():
            prompt = external
        elif source == "布局" and layout.strip():
            prompt = layout
        else:
            prompt = local
        w, h = _calc_size(g("宽高比"), g("目标像素"), g("倍数"))
        pack = {
            "prompt": prompt,
            "negative": str(g("负向提示", NEGATIVE_DEFAULT) or NEGATIVE_DEFAULT),
            "width": w,
            "height": h,
            "double_layers": str(g("双层", "") or ""),
            "single_layers": str(g("单层", "22") or "22"),
            "start_percent": _as_float(g("开始百分比"), 0.0, 0.0, 1.0),
            "end_percent": _as_float(g("结束百分比"), 0.5, 0.0, 1.0),
            "source": source,
        }
        info = f"{w}x{h} | {source} | {len(prompt)}字"
        return (pack, prompt, w, h, info)
