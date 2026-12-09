"""导演台 → H3 Relay 接力流桥接（WB 合并工作流专用）。

把 LazyH3Director 的「H3分镜数据」拆成接力流能直接吃的输入：
分段词（--- 分隔）/ 段数 / 最多 9 张参考图 / 参考视频与音频 / 人声 / 每段帧数与衔接。
纯数据转换，不占显存、不采样、不碰 lazy 插件源码。
"""
from __future__ import annotations

import logging
import os
import sys

import torch

log = logging.getLogger("WB.RelayBridge")

# ComfyUI 正常会把 custom_nodes 加进 sys.path；这里兜底，确保能找到 lazy 插件
_CUSTOM_NODES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CUSTOM_NODES not in sys.path:
    sys.path.insert(0, _CUSTOM_NODES)

# 官方 MiniMaxH3ReferenceToVideo Autogrow 上限
_MAX_REF_IMAGES = 9
_MAX_REF_VIDEOS = 3
_MAX_REF_AUDIOS = 3


def _lazy_assets():
    """延迟导入 lazy 的资产读取函数。取不到返回 None。"""
    try:
        from ComfyUI_Lazybuxuexi.lazy_h3_assets import (
            extract_asset_names,
            load_assets_by_names,
            rewrite_asset_tags,
        )
        return extract_asset_names, load_assets_by_names, rewrite_asset_tags
    except Exception as e:
        log.warning("[WB.RelayBridge] lazy 资产模块不可用: %s", e)
        return None


def _as_image(ten):
    if not isinstance(ten, torch.Tensor) or ten.numel() == 0:
        return None
    if ten.ndim == 3:
        ten = ten.unsqueeze(0)
    return ten[:1].contiguous()


def _as_video(ten):
    if not isinstance(ten, torch.Tensor) or ten.numel() == 0:
        return None
    if ten.ndim == 3:
        ten = ten.unsqueeze(0)
    return ten.contiguous()


class WBH3RelayBridge:
    """把导演台时间线拆成分段词 / 段数 / 参考图 / 人声，喂给 H3 Relay。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "分镜数据": ("H3_GUIDE_DATA", {
                    "tooltip": "接 Lazy 导演台的「H3分镜数据」输出口。",
                }),
            },
            "optional": {
                "备用参考图": ("IMAGE", {
                    "tooltip": "词里没有 @资产名、资产库也没图时，才用这张兜底。有 @ 但读不到会直接报错，不会静默用黑图或备用图。",
                }),
                "备用人声": ("AUDIO", {
                    "tooltip": "导演台没绑驱动音时用这段。不是官方声锚，不要接到复合桥的 voice_anchor。",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "dynamicPrompts": False,
                    "tooltip": "给连跑控件读词用的文本格。前端会按导演台分段词自动同步；真正跑图时仍以「H3分镜数据」为准，不要手改来覆盖导演台。",
                }),
            },
        }

    # 前 6 路槽位保持不变，避免已有连线错位。
    # 参考图0 仍走第 3 槽（「参考图」）；参考图1-8、视频/音频追加在后面。
    RETURN_TYPES = (
        "STRING", "INT", "IMAGE", "AUDIO", "STRING", "STRING",
        "STRING",
        "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE",
        "IMAGE", "IMAGE", "IMAGE",
        "AUDIO", "AUDIO", "AUDIO",
        "AUDIO", "AUDIO", "AUDIO",
    )
    RETURN_NAMES = (
        "分段词", "段数", "参考图", "人声", "报告", "段帧数",
        "段衔接",
        "参考图1", "参考图2", "参考图3", "参考图4",
        "参考图5", "参考图6", "参考图7", "参考图8",
        "参考视频0", "参考视频1", "参考视频2",
        "参考视频音0", "参考视频音1", "参考视频音2",
        "参考音频0", "参考音频1", "参考音频2",
    )
    FUNCTION = "bridge"
    CATEGORY = "WB / H3 Relay"
    DESCRIPTION = (
        "导演台时间线 → H3 Relay：分段词用 --- 分隔；按 @资产名 从资产库读取最多 9 张参考图、"
        "3 路参考视频/音频，并把标签改写成与槽位对齐的 <Picture N> / <Video K> / <Audio J>。"
        "词里写了 @资产但库里没有时会直接报错，不会输出黑图占位。"
    )

    def bridge(self, 分镜数据=None, 备用参考图=None, 备用人声=None, prompt=""):
        gd = 分镜数据 if isinstance(分镜数据, dict) else {}
        segs = [s for s in (gd.get("segments") or []) if isinstance(s, dict)]
        _ = prompt  # 只给连跑控件前端读，不参与实际分词
        notes = []

        # ---- 1. 分段词 + 每段帧数 + 衔接：与 H3RelayChain 的 --- 分块一一对应 ----
        texts = []
        frames = []
        links = []
        for s in segs:
            p = str(s.get("prompt") or "").strip()
            texts.append(p)  # 空词保留占位
            try:
                f = int(round(float(s.get("length") or s.get("length_raw") or 0)))
            except (TypeError, ValueError):
                f = 0
            frames.append(f)
            links.append(str(s.get("link") or s.get("h3Join") or "cut").strip() or "cut")
        if not texts:
            texts.append(str(gd.get("global_prompt") or "").strip())
            frames.append(0)
            links.append("cut")
        prompts = "\n---\n".join(texts)
        frame_str = ",".join(str(f) for f in frames)
        link_str = ",".join(links)
        n_seg = len(texts)
        notes.append("分段词 %d 块" % n_seg)
        notes.append("衔接 " + " → ".join(links))

        # ---- 2. 参考图 / 视频 / 音频：@资产名 → 资产库，标签改写成官方 <Picture N> 等 ----
        assets = _lazy_assets()
        all_names = []
        for s in segs:
            for name in (s.get("asset_names") or []):
                nm = str(name).strip()
                if nm and nm not in all_names:
                    all_names.append(nm)
        if not all_names and assets:
            extract_asset_names = assets[0]
            for s in segs:
                for nm in extract_asset_names(str(s.get("prompt") or "")):
                    if nm not in all_names:
                        all_names.append(nm)

        ref_images = [None] * _MAX_REF_IMAGES
        ref_videos = [None] * _MAX_REF_VIDEOS
        ref_video_audios = [None] * _MAX_REF_VIDEOS
        ref_audios = [None] * _MAX_REF_AUDIOS
        picture_of = {}
        video_of = {}
        audio_of = {}
        loaded_any_file = False

        if all_names and not assets:
            msg = "无法读取导演台资产库（lazy 资产模块不可用），参考图没有接入。需要的资产：%s" % "、".join(all_names)
            log.error("[WB.RelayBridge] %s", msg)
            raise RuntimeError(msg)

        if assets and all_names:
            try:
                w = int(gd.get("width") or 0)
                h = int(gd.get("height") or 0)
                fps = float(gd.get("frame_rate") or 24.0)
                pack = assets[1](all_names, width=w, height=h, fps=fps) or {}
                images = pack.get("images") or {}
                videos = pack.get("videos") or {}
                audios = pack.get("audios") or {}
                picture_of = pack.get("picture_of") or {}
                video_of = pack.get("video_of") or {}
                audio_of = pack.get("audio_of") or {}

                for i in range(_MAX_REF_IMAGES):
                    ten = images.get("ref_image_%d" % i)
                    ref_images[i] = _as_image(ten)
                    if ref_images[i] is not None:
                        loaded_any_file = True
                for i in range(_MAX_REF_VIDEOS):
                    ten = videos.get("ref_video_%d" % i)
                    ref_videos[i] = _as_video(ten)
                    if ref_videos[i] is not None:
                        loaded_any_file = True
                    aud = audios.get("ref_video_audio_%d" % i)
                    if isinstance(aud, dict) and aud.get("waveform") is not None:
                        ref_video_audios[i] = aud
                for i in range(_MAX_REF_AUDIOS):
                    aud = audios.get("ref_audio_%d" % i)
                    if isinstance(aud, dict) and aud.get("waveform") is not None:
                        ref_audios[i] = aud
                        loaded_any_file = True

                n_img = sum(1 for x in ref_images if x is not None)
                n_vid = sum(1 for x in ref_videos if x is not None)
                n_aud = sum(1 for x in ref_audios if x is not None)
                notes.append("资产图 %d 张" % n_img)
                if n_vid:
                    notes.append("资产视频 %d 路" % n_vid)
                if n_aud:
                    notes.append("资产音频 %d 路" % n_aud)
                if picture_of:
                    pic_map = "，".join("%s→<Picture %s>" % (k, picture_of[k]) for k in picture_of)
                    notes.append("图槽 " + pic_map)
            except RuntimeError:
                raise
            except Exception as e:
                msg = "资产读取失败: %s（需要的资产：%s）" % (str(e)[:120], "、".join(all_names) or "无")
                log.error("[WB.RelayBridge] %s", msg)
                raise RuntimeError(msg) from e

            missing = []
            for name in all_names:
                key = str(name).casefold()
                if key not in picture_of and key not in video_of and key not in audio_of:
                    missing.append(name)
            if missing:
                msg = (
                    "导演台资产库找不到参考素材，已中止（不会用黑图占位、也不会只靠提示词跑）：%s。"
                    "请确认资产库里有同名图片或视频。"
                    % "、".join(missing)
                )
                log.error("[WB.RelayBridge] %s", msg)
                raise RuntimeError(msg)

        # 词里没有 @资产时，才允许主轨图 / 备用图兜底（明确写进报告）
        if not all_names and ref_images[0] is None:
            for s in segs:
                im = _as_image(s.get("image"))
                if im is not None:
                    ref_images[0] = im
                    notes.append("用主轨图兜底（词里没有 @资产）")
                    break
        if not all_names and ref_images[0] is None and isinstance(备用参考图, torch.Tensor) and 备用参考图.numel() > 0:
            ref_images[0] = _as_image(备用参考图)
            notes.append("用备用参考图（词里没有 @资产）")

        if not all_names and ref_images[0] is None:
            notes.append("无参考图（词里没有 @资产，按文生）")

        # @名 → <Picture N> / <Video K> / <Audio J>：与上面灌进官方节点的槽位一致
        if assets and (picture_of or video_of or audio_of):
            try:
                prompts = assets[2](prompts, picture_of, video_of, audio_of or {})
                notes.append("资产标签已改写")
            except Exception as e:
                notes.append("资产标签改写失败:%s" % str(e)[:60])
                log.warning("[WB.RelayBridge] 标签改写失败: %s", e)

        # ---- 3. 人声：导演台驱动音。这不是官方 voice_anchor，默认不要接到复合桥 ----
        audio = gd.get("drive_audio_original")
        if not (isinstance(audio, dict) and audio.get("waveform") is not None):
            if isinstance(备用人声, dict) and 备用人声.get("waveform") is not None:
                audio = 备用人声
                notes.append("用备用人声")
            else:
                sr = 32000
                audio = {
                    "waveform": torch.zeros(1, 1, sr, dtype=torch.float32),
                    "sample_rate": sr,
                }
                notes.append("无驱动音，输出静音占位（未接声锚）")
        else:
            notes.append("驱动音已接入（不是声锚）")

        report = " | ".join(notes)
        log.info("[WB.RelayBridge] %s", report)
        # 标记 loaded_any_file 仅为可读性，避免 linter 认为未用
        _ = loaded_any_file
        return (
            prompts, n_seg, ref_images[0], audio, report, frame_str,
            link_str,
            *ref_images[1:],
            *ref_videos,
            *ref_video_audios,
            *ref_audios,
        )


NODE_CLASS_MAPPINGS = {
    "WBH3RelayBridge": WBH3RelayBridge,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "WBH3RelayBridge": "WB · 导演台桥（H3 Relay）",
}
