# -*- coding: utf-8 -*-
"""段切/首帧/尾帧时，不要把上一段 latent 送进官方 Copy Bridge 的 0 帧尾拷贝。

同时支持「外部替换 MP4 自动识别 + 编码指纹去重」：
当用户在片段目录（如 output/片段/{N}.mp4）放入 TELA/外部生成的第 N 段视频并需要
下一段段续（mc5/mc22）时，仅在满足以下全部条件时自动将外部 MP4 末尾拷贝帧编码为
对应 stage 潜空间并记录指纹：
  1. 候选 MP4 不带 ComfyUI 原生 prompt 元数据（非 ComfyUI 本机导出）；
  2. MP4 修改时间晚于上一段 latent（且不早于当前 run 第 1 段），防止旧残留误触发；
  3. (size, mtime_ns, 拷贝帧数) 与已记录指纹不同，避免重抽时重复编码。
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys

import torch

log = logging.getLogger("WB.CutGate")

_CUSTOM_NODES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CUSTOM_NODES not in sys.path:
    sys.path.insert(0, _CUSTOM_NODES)

_FFMPEG_CANDS = [
    r"D:\doubao\tools\ffmpeg\ffmpeg-9.0.2-essentials_build\bin\ffmpeg.exe",
    "ffmpeg",
]
_FFPROBE_CANDS = [
    r"D:\doubao\tools\ffmpeg\ffmpeg-9.0.2-essentials_build\bin\ffprobe.exe",
    "ffprobe",
]


def _pick_exe(cands):
    for c in cands:
        if c in ("ffmpeg", "ffprobe") or os.path.isfile(c):
            return c
    return cands[-1]


def _relay_core():
    import importlib
    return importlib.import_module("ComfyUI-H3-Latent-Relay.relay_core")


def _output_root():
    import folder_paths
    return folder_paths.get_output_directory()


def _stage_path(run_id: str, idx: int) -> str:
    rid = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in (run_id or "demo")).strip() or "demo"
    return os.path.join(_output_root(), "relay_kit", rid, "stage_%05d.safetensors" % int(idx))


def _fp_path(run_id: str, idx: int) -> str:
    rid = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in (run_id or "demo")).strip() or "demo"
    return os.path.join(_output_root(), "relay_kit", rid, ".ext_fp_%05d.json" % int(idx))


def _find_candidate_mp4(run_id: str, prev_stage: int):
    out_dir = _output_root()
    seg_num = prev_stage + 1
    rid = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in (run_id or "demo")).strip() or "demo"
    cands = [
        os.path.join(out_dir, "片段", f"{seg_num}.mp4"),
        os.path.join(out_dir, "z视频", rid, f"{seg_num}.mp4"),
        os.path.join(out_dir, "relay_kit", rid, f"external_{prev_stage:05d}.mp4"),
    ]
    existing = [p for p in cands if os.path.isfile(p)]
    if not existing:
        return None
    existing.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return existing[0]


def _probe_mp4(mp4_path: str):
    ffprobe = _pick_exe(_FFPROBE_CANDS)
    cmd = [
        ffprobe, "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_frames,duration:format=duration:format_tags=prompt",
        "-of", "json", mp4_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        return None
    try:
        data = json.loads(res.stdout or "{}")
    except Exception:
        return None
    st = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    tags = fmt.get("tags") or {}
    has_comfy_prompt = bool(str(tags.get("prompt") or "").strip())
    return {
        "width": int(st.get("width") or 0),
        "height": int(st.get("height") or 0),
        "duration": float(st.get("duration") or fmt.get("duration") or 0.0),
        "has_comfy_prompt": has_comfy_prompt,
    }


def _extract_tail_frames_tensor(mp4_path: str, tail_frames: int, target_w: int, target_h: int) -> torch.Tensor:
    import numpy as np
    ffmpeg = _pick_exe(_FFMPEG_CANDS)
    # Seek near the end (enough margin for tail_frames at 24fps) to avoid decoding the whole video
    margin_sec = max(1.5, tail_frames / 24.0 + 1.0)
    cmd = [
        ffmpeg, "-v", "error",
        "-sseof", f"-{margin_sec:.2f}",
        "-i", mp4_path,
        "-vf", f"scale={target_w}:{target_h}:flags=lanczos",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or not res.stdout:
        # Fallback from beginning if video is shorter than margin_sec
        cmd_full = [
            ffmpeg, "-v", "error",
            "-i", mp4_path,
            "-vf", f"scale={target_w}:{target_h}:flags=lanczos",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        res = subprocess.run(cmd_full, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0 or not res.stdout:
            raise RuntimeError("ffmpeg 读取外部 MP4 尾帧失败")

    frame_bytes = target_w * target_h * 3
    total_frames = len(res.stdout) // frame_bytes
    if total_frames < tail_frames:
        raise RuntimeError(f"外部 MP4 有效帧数不足（{total_frames} < {tail_frames}）")
    raw = res.stdout[(total_frames - tail_frames) * frame_bytes : total_frames * frame_bytes]
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(tail_frames, target_h, target_w, 3).copy()
    return torch.from_numpy(arr).to(torch.float32) / 255.0


def _extract_tail_audio_waveform(mp4_path: str, target_sec: float = 5.17):
    import numpy as np
    ffmpeg = _pick_exe(_FFMPEG_CANDS)
    sr = 32000
    cmd = [
        ffmpeg, "-v", "error",
        "-sseof", f"-{target_sec:.3f}",
        "-i", mp4_path,
        "-vn", "-ac", "2", "-ar", str(sr),
        "-f", "f32le", "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or not res.stdout:
        samples = int(round(sr * target_sec))
        return torch.zeros((1, 2, samples), dtype=torch.float32)
    arr = np.frombuffer(res.stdout, dtype=np.float32).copy()
    n = (len(arr) // 2) * 2
    if n <= 0:
        samples = int(round(sr * target_sec))
        return torch.zeros((1, 2, samples), dtype=torch.float32)
    wav = torch.from_numpy(arr[:n].reshape(-1, 2)).t().unsqueeze(0).contiguous()
    return wav


def _try_encode_external_mp4(context_latent, copy_frames: int, stage: int, run_id: str,
                             video_vae, audio_vae, target_w: int, target_h: int):
    if copy_frames <= 0 or stage <= 0 or video_vae is None:
        return None
    prev_stage = stage - 1
    mp4_path = _find_candidate_mp4(run_id, prev_stage)
    if not mp4_path:
        return None

    st = os.stat(mp4_path)
    mp4_mtime = st.st_mtime
    prev_lat_path = _stage_path(run_id, prev_stage)
    stage0_path = _stage_path(run_id, 0)

    # 防旧残留误判：若已有 stage0 且 MP4 早于本次开跑的 stage0，说明是旧残留
    if prev_stage > 0 and os.path.isfile(stage0_path):
        if mp4_mtime < os.path.getmtime(stage0_path) - 2.0:
            return None

    # 若已有对应段 latent 且 MP4 没有比它更晚修改，走原 latent
    if os.path.isfile(prev_lat_path) and mp4_mtime <= os.path.getmtime(prev_lat_path) + 2.0:
        return None

    # 指纹去重：已编码过的相同文件不重复编
    fp_file = _fp_path(run_id, prev_stage)
    cur_fp = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "frames": copy_frames, "path": mp4_path}
    if os.path.isfile(fp_file):
        try:
            old_fp = json.loads(open(fp_file, "r", encoding="utf-8").read())
            if (old_fp.get("size") == cur_fp["size"]
                    and old_fp.get("mtime_ns") == cur_fp["mtime_ns"]
                    and old_fp.get("frames") == cur_fp["frames"]):
                return None
        except Exception:
            pass

    meta = _probe_mp4(mp4_path)
    prev_mtime = os.path.getmtime(prev_lat_path) if os.path.isfile(prev_lat_path) else 0.0
    if not meta or (
        meta["has_comfy_prompt"]
        and os.path.isfile(prev_lat_path)
        and (mp4_mtime - prev_mtime <= 120.0)
    ):
        # 正常同轮 ComfyUI 出片（MP4 比 latent 晚几十秒保存）不重复编码；
        # 若 latent 缺失，或 MP4 比旧 latent 晚超过 2 分钟（手动替换/回退），则重编码接续。
        return None

    core = _relay_core()
    # 目标宽高优先对齐原 context_latent，避免跨分辨率接缝报错
    enc_w, enc_h = int(target_w or 0), int(target_h or 0)
    old_audio = None
    if isinstance(context_latent, dict) and context_latent.get("samples") is not None:
        try:
            parts = core.streams_from_latent(context_latent)
            v_old = parts[0]
            enc_h = int(v_old.shape[3]) * 16
            enc_w = int(v_old.shape[4]) * 16
            if len(parts) > 1:
                old_audio = parts[1].detach().cpu().to(torch.float32)
        except Exception:
            pass
    if enc_w <= 0 or enc_h <= 0:
        enc_w = max(256, int(round((meta["width"] or 1280) / 32.0)) * 32)
        enc_h = max(256, int(round((meta["height"] or 704) / 32.0)) * 32)

    vid_ten = _extract_tail_frames_tensor(mp4_path, copy_frames, enc_w, enc_h)
    v_lat = video_vae.encode(vid_ten).detach().cpu().to(torch.float32)

    if audio_vae is not None:
        wav = _extract_tail_audio_waveform(mp4_path, target_sec=max(5.17, copy_frames / 24.0 + 0.5))
        a_lat = audio_vae.encode(wav[:1].movedim(1, -1)).detach().cpu().to(torch.float32)
    elif old_audio is not None:
        a_lat = old_audio
    else:
        a_lat = torch.zeros((1, 32, 2, 207), dtype=torch.float32)

    import comfy.nested_tensor
    nested = comfy.nested_tensor.NestedTensor((v_lat, a_lat))
    av_latent = {"samples": nested}

    core.save_av_latent(
        av_latent,
        prev_lat_path,
        note=f"external_mp4:{os.path.basename(mp4_path)}({copy_frames}f)",
        lineage={"run_id": run_id, "stage_index": prev_stage, "parent_stage": prev_stage - 1 if prev_stage > 0 else ""},
    )
    os.makedirs(os.path.dirname(fp_file), exist_ok=True)
    with open(fp_file, "w", encoding="utf-8") as f:
        json.dump(cur_fp, f, ensure_ascii=False)

    msg = f"检测到外部替换视频 {os.path.basename(mp4_path)} → 已仅编码末尾 {copy_frames} 帧更新 stage {prev_stage} 潜空间并记录指纹。"
    log.info("[WB.CutGate] %s", msg)
    print("[WB.CutGate] %s" % msg, flush=True)
    return av_latent, msg


class WBH3CutGate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "context_latent": ("LATENT", {
                    "tooltip": "接「读上段潜空间」的 context_latent。",
                }),
                "拷贝帧数": ("INT", {
                    "default": 0, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "接「按段取时长」的拷贝帧数。0 = 段切/首帧/尾帧，走硬切直通。",
                }),
                "stage_index": ("INT", {
                    "default": 0, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "本段段号（第 1 段=0）。硬切时输出给桥的段号会改成 0，段续时原样转发。",
                }),
            },
            "optional": {
                "run_id": ("STRING", {
                    "default": "demo",
                    "tooltip": "片名，与 H3RelayChain 一致，用于自动识别外部替换 MP4。",
                }),
                "video_vae": ("VAE", {
                    "tooltip": "可选：接视频 VAE 后，自动识别外部替换 MP4 末尾帧并编码接力。",
                }),
                "audio_vae": ("VAE", {
                    "tooltip": "可选：接音频 VAE，用于编码外部替换 MP4 的末尾音频。",
                }),
                "目标宽": ("INT", {
                    "default": 0, "min": 0, "max": 16384, "step": 32,
                    "tooltip": "0 = 自动匹配原潜空间或视频宽度。",
                }),
                "目标高": ("INT", {
                    "default": 0, "min": 0, "max": 16384, "step": 32,
                    "tooltip": "0 = 自动匹配原潜空间或视频高度。",
                }),
            },
        }

    RETURN_TYPES = ("LATENT", "INT", "STRING")
    RETURN_NAMES = ("context_latent", "桥段号", "报告")
    FUNCTION = "gate"
    CATEGORY = "WB / H3 Relay"
    DESCRIPTION = (
        "段切/首帧/尾帧（拷贝帧数=0）时走硬切直通；段续（拷贝帧数>0）时自动检测是否有外部替换 MP4，"
        "仅编码末尾拷贝帧并记录指纹，原版文件 0 耗时跳过。"
    )

    def gate(self, context_latent, 拷贝帧数=0, stage_index=0,
             run_id="demo", video_vae=None, audio_vae=None, 目标宽=0, 目标高=0):
        try:
            frames = int(拷贝帧数)
        except (TypeError, ValueError):
            frames = 0
        try:
            stage = max(0, int(stage_index))
        except (TypeError, ValueError):
            stage = 0

        if frames <= 0:
            report = (
                "硬切：拷贝帧数=0，不把上一段 latent 送进官方 0 帧尾拷贝；"
                "交空上下文、桥段号=0，走直通（独立段）。"
            )
            log.info("[WB.CutGate] %s", report)
            print("[WB.CutGate] %s" % report, flush=True)
            return ({"samples": None}, 0, report)

        try:
            ext = _try_encode_external_mp4(
                context_latent, frames, stage, str(run_id or "demo"),
                video_vae, audio_vae, int(目标宽 or 0), int(目标高 or 0),
            )
            if ext is not None:
                return (ext[0], stage, ext[1])
        except Exception as e:
            log.warning("[WB.CutGate] 外部 MP4 检测/编码回退原潜空间: %s", e)
            print("[WB.CutGate] 外部 MP4 检测/编码失败（回退原潜空间）: %s" % e, flush=True)

        report = "段续：拷贝 %d 帧，桥段号 %d，原样转发上一段 latent。" % (frames, stage)
        return (context_latent, stage, report)


NODE_CLASS_MAPPINGS = {
    "WBH3CutGate": WBH3CutGate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "WBH3CutGate": "WB · 硬切门（段切直通）",
}
