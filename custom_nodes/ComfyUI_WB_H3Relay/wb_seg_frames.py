"""按连跑段号从导演台分段时长 / 衔接里取值。

连跑控制（H3RelayChain）按 stage_index 分发当前段的词，报告里带有
「第 N/M 块词（stage_index=K）」。本节点用段号（优先显式「当前段号」，
否则从连跑报告解析）去取对应帧数和拷贝帧数，不再靠对词匹配。
"""
from __future__ import annotations

import logging
import re

log = logging.getLogger("WB.SegFrames")

_STAGE_RE = re.compile(r"stage_index\s*=\s*(\d+)")
_ORDINAL_RE = re.compile(r"第\s*(\d+)\s*/")


def parse_stage_index(report: str):
    """从连跑控制的报告里取段号（0 起始）。解析不到返回 None。"""
    text = str(report or "")
    m = _STAGE_RE.search(text)
    if m:
        return int(m.group(1))
    m = _ORDINAL_RE.search(text)
    if m:
        return max(0, int(m.group(1)) - 1)
    return None


def join_of(links, idx: int) -> str:
    """上一段的 link：导演台芯片画在左段右缘，描述怎么接到本段。"""
    if idx is None or int(idx) <= 0:
        return ""
    if 0 <= int(idx) - 1 < len(links):
        return str(links[int(idx) - 1] or "").strip()
    return ""


def copy_frames_for_stage(links, idx: int) -> int:
    """上一段的 link 描述「怎么接到本段」。第 1 段（idx=0）永远不拷尾。

    官方合并导演台（lazy_h3_sequential，unified）：
    - mc5 / mc22：运动续接，硬拷上一段 latent 尾 5 / 22 帧
    - cut：硬切，不续
    - head（首帧）：不拷 latent 尾；官方用上一段尾帧作本段首帧图（多参钉）
    - tail（尾帧）：下一段 from_cut，不运动续接；「锁尾」是上一段生成时钉下一张图
    本合并工作流走 H3-Relay Copy Bridge，只实现 latent 尾拷贝。首帧/尾帧的
    图钉不在本节点里完成（官方参考条件节点没有独立首帧图槽）。
    """
    prev = join_of(links, idx)
    if prev == "mc22":
        return 22
    if prev == "mc5":
        return 5
    return 0


def join_label(key: str) -> str:
    k = str(key or "").strip()
    return {
        "mc5": "段续(mc5)",
        "mc22": "段续(mc22)",
        "cut": "段切",
        "head": "首帧",
        "tail": "尾帧",
        "": "（无）",
    }.get(k, k or "（无）")


class WBH3SegFrames:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "段帧数串": ("STRING", {
                    "multiline": True,
                    "forceInput": True,
                    "tooltip": "接 WB 导演台桥的「段帧数」输出（逗号分隔，按段顺序）。",
                }),
            },
            "optional": {
                "段衔接串": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "forceInput": True,
                    "tooltip": "接 WB 导演台桥的「段衔接」输出。用上一段的 link 决定本段拷贝帧数（cut→0，mc22→22）。",
                }),
                "连跑报告": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "forceInput": True,
                    "tooltip": "接连跑控制（H3RelayChain）的 report 输出，用来读当前 stage_index。",
                }),
                "当前段号": ("INT", {
                    "default": -1, "min": -1, "max": 100000, "step": 1,
                    "tooltip": "可选。≥0 时优先用这个段号（0=第 1 段）。-1 表示改从连跑报告解析。",
                }),
                "回退帧数": ("INT", {
                    "default": 145, "min": 5, "max": 100000, "step": 1,
                    "tooltip": "段号缺失，或该段没有有效帧数时，才用这个值。",
                }),
            },
        }

    RETURN_TYPES = ("INT", "STRING", "INT")
    RETURN_NAMES = ("帧数", "报告", "拷贝帧数")
    FUNCTION = "pick"
    CATEGORY = "WB / H3 Relay"
    DESCRIPTION = (
        "按连跑段号（stage_index）取导演台该段帧数，并按上一段衔接输出拷贝帧数"
        "（第 1 段或上一段为段切=0，mc22=22）。接 H3 参考条件的 length，以及复合桥的 context_frames。"
    )

    def pick(self, 段帧数串, 段衔接串="", 连跑报告="", 当前段号=-1, 回退帧数=145):
        frames = [b.strip() for b in str(段帧数串 or "").split(",") if b.strip()]
        links = [b.strip() for b in str(段衔接串 or "").split(",") if b.strip()]

        idx = None
        source = ""
        try:
            raw = int(当前段号)
        except (TypeError, ValueError):
            raw = -1
        if raw >= 0:
            idx = raw
            source = "显式段号"
        else:
            idx = parse_stage_index(连跑报告)
            if idx is not None:
                source = "连跑报告"
        parsed = parse_stage_index(连跑报告)
        if idx is not None and parsed is not None and int(idx) != int(parsed):
            log.warning(
                "[WB.SegFrames] 显式段号=%s 与连跑报告 stage_index=%s 不一致，按%s=%s 取值",
                idx, parsed, source, idx,
            )
            print(
                "[WB.SegFrames] 显式段号=%s 与连跑报告 stage_index=%s 不一致，按%s=%s 取值"
                % (idx, parsed, source, idx),
                flush=True,
            )

        if idx is None:
            n = int(回退帧数)
            copy_n = 0
            report = "未提供段号 → 回退 %d帧，拷贝 0（请把连跑控制的 report 接到「连跑报告」）" % n
            log.warning("[WB.SegFrames] %s", report)
            return n, report, copy_n

        copy_n = copy_frames_for_stage(links, idx)
        prev = join_of(links, idx)
        prev_l = join_label(prev)
        if idx < len(frames):
            try:
                n = int(round(float(frames[idx])))
            except (TypeError, ValueError):
                n = 0
            if n > 0:
                if prev == "mc5" or prev == "mc22":
                    extra = ""
                elif prev == "head":
                    extra = "（首帧不拷贝 latent 尾；官方用上一段尾帧作本段首帧图，本图无首帧槽，按独立段直通）"
                elif prev == "tail":
                    extra = "（尾帧：官方下一段不运动续接；锁尾发生在上一段生成时）"
                elif prev == "cut":
                    extra = "（段切硬切）"
                else:
                    extra = ""
                report = "段%d → %d帧（导演台，%s）；上一段衔接=%s → 拷贝%d帧%s" % (
                    idx + 1, n, source, prev_l, copy_n, extra,
                )
                print("[WB.SegFrames] %s" % report, flush=True)
                return n, report, copy_n

        n = int(回退帧数)
        if not frames:
            report = (
                "段帧数串是空的（没有收到桥的分段时长）→ 回退 %d帧，拷贝 %d。"
                "请确认桥的「段帧数」接到了本节点「段帧数串」，不要接到「段衔接串」。"
                % (n, copy_n)
            )
        else:
            report = "段号 %d 超出帧数串（共 %d 段）→ 回退 %d帧，拷贝 %d" % (
                idx, len(frames), n, copy_n,
            )
        log.warning("[WB.SegFrames] %s", report)
        return n, report, copy_n


NODE_CLASS_MAPPINGS = {
    "WBH3SegFrames": WBH3SegFrames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "WBH3SegFrames": "WB · 按段取时长（导演台）",
}
