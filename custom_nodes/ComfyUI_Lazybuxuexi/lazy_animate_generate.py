"""按工作流参数逐段做动作迁移或角色替换，拼接后总帧数与主轨一致。"""
from __future__ import annotations

import json
import logging
import os
import subprocess

import numpy as np
import torch

import folder_paths
import nodes as comfy_nodes

from .lazy_animate_spec import load_spec, normalize_mode, plan_chunks
from .lazy_animate_workbench import normalize_job

log = logging.getLogger("Lazy")
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _node(name: str):
    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None:
        raise RuntimeError(f"缺少节点 {name}。")
    return cls


def _first(result):
    if isinstance(result, dict) and "result" in result:
        result = result["result"]
    if hasattr(result, "args"):
        result = result.args
    if isinstance(result, (list, tuple)):
        return result[0]
    return result


def _resolve_input(name: str, subfolder: str = "") -> str:
    name = str(name or "").strip()
    if not name:
        return ""
    if os.path.isfile(name):
        return name
    base = folder_paths.get_input_directory()
    candidates = []
    if subfolder:
        candidates.append(os.path.join(base, subfolder, name))
    candidates.append(os.path.join(base, name))
    try:
        candidates.append(folder_paths.get_annotated_filepath(name))
    except Exception:
        pass
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return ""


def _load_image(path: str) -> torch.Tensor:
    from PIL import Image

    im = Image.open(path).convert("RGB")
    arr = np.asarray(im).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _video_duration(path: str) -> float:
    import av

    with av.open(path) as container:
        if container.duration is not None:
            return max(0.0, float(container.duration) / float(av.time_base))
        stream = container.streams.video[0]
        if stream.duration is not None and stream.time_base is not None:
            return max(0.0, float(stream.duration * stream.time_base))
    return 0.0


def _clip_span(path: str, fps: float, in_sec: float, out_sec: float):
    """和读视频同一套起止时间、帧数。"""
    fps = max(1.0, float(fps))
    in_sec = max(0.0, float(in_sec))
    out_sec = float(out_sec)
    if out_sec <= in_sec:
        dur = _video_duration(path)
        out_sec = dur if dur > in_sec else in_sec + 1.0 / fps
    n = max(1, int(round((out_sec - in_sec) * fps)))
    return in_sec, out_sec, n


def _load_window(pieces, fps: float, width: int, height: int, seek: int, need: int, fit: str = "contain"):
    """只读拼好的时间线上 [seek, seek+need) 帧。"""
    fps = max(1.0, float(fps))
    seek = max(0, int(seek))
    need = max(1, int(need))
    parts = []
    src_w, src_h = int(width), int(height)
    got_src = False
    cursor = 0
    for piece in pieces:
        n = int(piece["n"])
        start = cursor
        end = cursor + n
        cursor = end
        if end <= seek or n <= 0:
            continue
        if start >= seek + need:
            break
        local_a = max(0, seek - start)
        local_b = min(n, seek + need - start)
        if local_b <= local_a:
            continue
        in_sec = float(piece["in_sec"]) + (local_a / fps)
        out_sec = float(piece["in_sec"]) + (local_b / fps)
        part, (pw, ph) = _load_video(piece["path"], fps, width, height, in_sec, out_sec, fit)
        if not got_src:
            src_w, src_h = int(pw), int(ph)
            got_src = True
        parts.append(part)
    if not parts:
        raise RuntimeError("这一段没有可读画面。")
    frames = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    have = int(frames.shape[0])
    if have > need:
        frames = frames[:need].contiguous()
    elif have < need:
        frames = torch.cat((frames, frames[-1:].repeat(need - have, 1, 1, 1)), dim=0)
    return frames, (int(src_w), int(src_h))


def _cover_box(src_w: int, src_h: int, width: int, height: int):
    """和加载视频一样：先按目标比例居中裁，再铺满。"""
    src_w = max(1, int(src_w))
    src_h = max(1, int(src_h))
    width = max(1, int(width))
    height = max(1, int(height))
    old_aspect = src_w / float(src_h)
    new_aspect = width / float(height)
    x = 0
    y = 0
    if old_aspect > new_aspect + 1e-6:
        x = int(round((src_w - src_w * (new_aspect / old_aspect)) / 2.0))
    elif old_aspect < new_aspect - 1e-6:
        y = int(round((src_h - src_h * (old_aspect / new_aspect)) / 2.0))
    x = max(0, min(src_w - 1, x))
    y = max(0, min(src_h - 1, y))
    crop_w = max(1, min(src_w - x, src_w - 2 * x))
    crop_h = max(1, min(src_h - y, src_h - 2 * y))
    return x, y, crop_w, crop_h


def _content_box(src_w: int, src_h: int, width: int, height: int):
    """源片整幅放进目标画面后的位置。旧点按这套从像素还原。"""
    src_w = max(1, int(src_w))
    src_h = max(1, int(src_h))
    width = max(1, int(width))
    height = max(1, int(height))
    scale = min(width / float(src_w), height / float(src_h))
    new_w = max(1, min(width, int(round(src_w * scale))))
    new_h = max(1, min(height, int(round(src_h * scale))))
    x0 = max(0, (width - new_w) // 2)
    y0 = max(0, (height - new_h) // 2)
    return x0, y0, new_w, new_h


def _fit_cover(rgb, width: int, height: int):
    """铺满目标宽高，多出来的居中裁掉。和参考流程加载视频一致。"""
    import cv2

    src_h, src_w = int(rgb.shape[0]), int(rgb.shape[1])
    width = max(1, int(width))
    height = max(1, int(height))
    if src_w == width and src_h == height:
        return rgb
    x, y, crop_w, crop_h = _cover_box(src_w, src_h, width, height)
    if x or y or crop_w != src_w or crop_h != src_h:
        rgb = np.ascontiguousarray(rgb[y:y + crop_h, x:x + crop_w])
    if int(rgb.shape[1]) != width or int(rgb.shape[0]) != height:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    return rgb


def _fit_contain(rgb, width: int, height: int):
    """整幅按比例放进目标宽高，多出来的地方留黑边，不裁上下。"""
    import cv2

    src_h, src_w = int(rgb.shape[0]), int(rgb.shape[1])
    width = max(1, int(width))
    height = max(1, int(height))
    if src_w == width and src_h == height:
        return rgb
    _, _, new_w, new_h = _content_box(src_w, src_h, width, height)
    scale = min(width / float(src_w), height / float(src_h))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    if new_w != src_w or new_h != src_h:
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
    if int(rgb.shape[1]) == width and int(rgb.shape[0]) == height:
        return rgb
    canvas = np.zeros((height, width, rgb.shape[2]), dtype=rgb.dtype)
    x0 = max(0, (width - int(rgb.shape[1])) // 2)
    y0 = max(0, (height - int(rgb.shape[0])) // 2)
    canvas[y0:y0 + int(rgb.shape[0]), x0:x0 + int(rgb.shape[1])] = rgb
    return canvas


def _point_norm(p: dict, src_w: int, src_h: int):
    """点在源片上的比例。nx/ny 直接用；旧数据是某次生成分辨率上的像素。"""
    if p.get("nx") is not None and p.get("ny") is not None:
        return (
            min(1.0, max(0.0, float(p["nx"]))),
            min(1.0, max(0.0, float(p["ny"]))),
        )
    ref_w = int(float(p.get("refW") or 0))
    ref_h = int(float(p.get("refH") or 0))
    if ref_w > 1 and ref_h > 1 and p.get("x") is not None and p.get("y") is not None:
        x0, y0, new_w, new_h = _content_box(src_w, src_h, ref_w, ref_h)
        nx = (float(p["x"]) - x0) / float(max(1, new_w))
        ny = (float(p["y"]) - y0) / float(max(1, new_h))
        return min(1.0, max(0.0, nx)), min(1.0, max(0.0, ny))
    return None


def _points_for_canvas(points, src_w: int, src_h: int, width: int, height: int):
    """点在源片上的位置，按居中裁切后落到生成画面。换分辨率仍打在同一处。"""
    crop_x, crop_y, crop_w, crop_h = _cover_box(src_w, src_h, width, height)
    out = []
    for p in points or []:
        if not isinstance(p, dict):
            continue
        norm = _point_norm(p, src_w, src_h)
        if norm is None:
            try:
                x = int(round(float(p.get("x") or 0)))
                y = int(round(float(p.get("y") or 0)))
            except Exception:
                continue
        else:
            nx, ny = norm
            x = int(round((float(nx) * src_w - crop_x) / float(crop_w) * width))
            y = int(round((float(ny) * src_h - crop_y) / float(crop_h) * height))
        x = max(0, min(int(width) - 1, x))
        y = max(0, min(int(height) - 1, y))
        out.append({"x": x, "y": y})
    return out


def _match_frames(tensor, n: int):
    """帧数和主轨对齐。少了补最后一帧，多了截掉。"""
    if tensor is None:
        return None
    have = int(tensor.shape[0])
    n = int(n)
    if have == n:
        return tensor
    if have > n:
        return tensor[:n].contiguous()
    if have < 1:
        raise RuntimeError("预处理没有画面。")
    pad = tensor[-1:].repeat((n - have,) + (1,) * (tensor.ndim - 1))
    return torch.cat((tensor, pad), dim=0)


def _load_video(path: str, fps: float, width: int, height: int, in_sec: float, out_sec: float, fit: str = "contain"):
    """对齐到目标帧率，再放到生成宽高。角色替换铺满裁切，动作迁移整幅放入。"""
    import av

    fps = max(1.0, float(fps))
    in_sec = max(0.0, float(in_sec))
    if out_sec <= in_sec:
        dur = _video_duration(path)
        out_sec = dur if dur > in_sec else in_sec + 1.0 / fps
    n_want = max(1, int(round((out_sec - in_sec) * fps)))

    src_w = 0
    src_h = 0

    def _read(do_seek: bool):
        nonlocal src_w, src_h
        frames = []
        rate = None
        with av.open(path) as container:
            stream = container.streams.video[0]
            # 多线程解码只读一段就关闭时，解码线程打日志会和主线程抢锁，进程直接冻住。
            stream.thread_type = "NONE"
            try:
                stream.codec_context.thread_count = 1
            except Exception:
                pass
            try:
                rate = float(stream.average_rate) if stream.average_rate else None
            except Exception:
                rate = None
            if do_seek and in_sec > 0:
                try:
                    if stream.time_base:
                        seek_pts = int(max(0.0, in_sec - 0.5) / float(stream.time_base))
                    else:
                        seek_pts = int(max(0.0, in_sec - 0.5) * av.time_base)
                    container.seek(seek_pts, stream=stream, backward=True)
                except Exception:
                    pass
            span = max(1.0 / fps, float(out_sec) - float(in_sec))
            limit = max(n_want + 4, int(round(span * (rate or fps) * 2)) + 4)
            for frame in container.decode(stream):
                t = frame.time
                if t is None and frame.pts is not None and stream.time_base is not None:
                    t = float(frame.pts * stream.time_base)
                if t is None:
                    t = len(frames) / (rate or fps)
                t = float(t)
                if t < in_sec - (1.0 / max(rate or fps, 1.0)):
                    continue
                if t > out_sec + (1.0 / max(rate or fps, 1.0)) or len(frames) >= limit:
                    break
                rgb = frame.to_ndarray(format="rgb24")
                if src_w <= 0:
                    src_h = int(rgb.shape[0])
                    src_w = int(rgb.shape[1])
                    log.info(
                        "[Lazy动作] 读取主轨 %s，源 %dx%d，只要 %.2f 秒",
                        os.path.basename(path), src_w, src_h, span,
                    )
                if rgb.shape[1] != width or rgb.shape[0] != height:
                    if fit == "cover":
                        rgb = _fit_cover(rgb, width, height)
                    else:
                        rgb = _fit_contain(rgb, width, height)
                frames.append((t, rgb))
        return frames, rate

    timed, src_rate = _read(True)
    if not timed and in_sec > 0:
        timed, src_rate = _read(False)
    if not timed:
        raise RuntimeError(f"视频没有可读帧: {os.path.basename(path)}")
    if src_rate and abs(src_rate - fps) < 0.05:
        arrs = [x[1] for x in timed[:n_want]]
    else:
        arrs = []
        j = 0
        last_t = timed[-1][0]
        for i in range(n_want):
            target = min(in_sec + i / fps, last_t)
            while j + 1 < len(timed) and timed[j + 1][0] <= target:
                j += 1
            if j + 1 < len(timed) and abs(timed[j + 1][0] - target) < abs(timed[j][0] - target):
                j += 1
            arrs.append(timed[j][1])
    if len(arrs) < n_want:
        arrs.extend([arrs[-1]] * (n_want - len(arrs)))
    elif len(arrs) > n_want:
        arrs = arrs[:n_want]
    arr = np.stack(arrs, axis=0).astype(np.float32) / 255.0
    if src_w <= 0 or src_h <= 0:
        src_w, src_h = int(width), int(height)
    log.info("[Lazy动作] 主轨已读入 %d 帧，源 %dx%d", int(arr.shape[0]), int(src_w), int(src_h))
    return torch.from_numpy(arr), (int(src_w), int(src_h))


def _decode_audio(path: str):
    import av

    try:
        with av.open(path) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                return None
            frames = []
            sr = int(stream.rate or stream.codec_context.sample_rate or 48000)
            for frame in container.decode(stream):
                data = frame.to_ndarray()
                channels = int(getattr(frame.layout, "nb_channels", 0) or 1)
                # 打包格式是左右声道交错排在一行里，不拆开就会少掉后半段。
                if frame.format.is_planar:
                    if data.ndim == 1:
                        data = data.reshape(1, -1)
                    data = np.ascontiguousarray(data[: max(1, channels)])
                else:
                    flat = np.ascontiguousarray(data).reshape(-1)
                    channels = max(1, channels)
                    usable = (flat.shape[0] // channels) * channels
                    data = flat[:usable].reshape(-1, channels).T
                frames.append(np.ascontiguousarray(data))
            if not frames:
                return None
            wave = np.concatenate(frames, axis=-1).astype(np.float32)
            if wave.size and float(np.max(np.abs(wave))) > 1.5:
                wave = wave / 32768.0
            if wave.shape[0] == 1:
                wave = np.concatenate([wave, wave], axis=0)
            elif wave.shape[0] > 2:
                wave = wave[:2]
            return {"waveform": torch.from_numpy(wave).unsqueeze(0), "sample_rate": sr}
    except Exception as e:
        log.warning("[Lazy动作] 音频读取失败 %s: %s", os.path.basename(path), e)
        return None


def _slice_audio(audio: dict, in_sec: float, out_sec: float, n_frames: int, fps: float):
    if not audio:
        return None
    sr = int(audio["sample_rate"])
    wave = audio["waveform"]
    a = max(0, int(round(in_sec * sr)))
    need = max(1, int(round(n_frames / max(fps, 1.0) * sr)))
    piece = wave[:, :, a:a + need]
    if piece.shape[-1] < need:
        pad = piece[:, :, -1:].repeat(1, 1, need - piece.shape[-1]) if piece.shape[-1] else torch.zeros(1, wave.shape[1], need)
        if piece.shape[-1]:
            piece = torch.cat((piece, pad), dim=-1)
        else:
            piece = pad
    elif piece.shape[-1] > need:
        piece = piece[:, :, :need]
    return {"waveform": piece.contiguous(), "sample_rate": sr}


def _cat_audio(parts: list[dict]):
    usable = [p for p in parts if p and p.get("waveform") is not None and p["waveform"].shape[-1] > 0]
    if not usable:
        return None
    sr = int(usable[0]["sample_rate"])
    waves = []
    for p in usable:
        w = p["waveform"]
        if int(p["sample_rate"]) != sr and w.shape[-1] > 1:
            n = max(1, int(round(w.shape[-1] * sr / float(p["sample_rate"]))))
            w = torch.nn.functional.interpolate(w, size=n, mode="linear", align_corners=False)
        if w.shape[1] == 1:
            w = w.repeat(1, 2, 1)
        elif w.shape[1] > 2:
            w = w[:, :2]
        waves.append(w)
    return {"waveform": torch.cat(waves, dim=-1).contiguous(), "sample_rate": sr}


def _pixel_perfect(height: int, width: int) -> int:
    # 画面已经是生成尺寸时，Pixel Perfect 的 Just Resize 等于短边。
    return int(round(min(int(height), int(width))))


def _resize_ref(image: torch.Tensor, spec: dict, width: int, height: int) -> torch.Tensor:
    cls = _node("ImageResizeKJv2")
    out = cls().resize(
        image=image,
        width=int(width),
        height=int(height),
        keep_proportion=str(spec.get("resize") or "crop"),
        upscale_method=str(spec.get("upscale") or "area"),
        divisible_by=int(spec.get("divisible_by") or 16),
        pad_color=str(spec.get("pad_color") or "0, 0, 0"),
        crop_position=str(spec.get("crop_position") or "center"),
        unique_id=None,
        device="cpu",
    )
    return _first(out)


def _prep_motion(frames: torch.Tensor, spec: dict, width: int, height: int):
    dw = _node("DWPreprocessor")()
    res = _pixel_perfect(height, width)
    pose_kw = dict(spec.get("dw_pose") or {})
    face_kw = dict(spec.get("dw_face") or {})
    pose = _first(dw.estimate_pose(image=frames, resolution=res, **pose_kw))
    face = _first(dw.estimate_pose(image=frames, resolution=res, **face_kw))
    return pose, face, None, None


def _prep_replace(frames: torch.Tensor, spec: dict, width: int, height: int, points_pos, points_neg):
    if not points_pos:
        raise ValueError("角色替换请在画面上点选角色。")
    det = _node("OnnxDetectionModelLoader")().loadmodel(
        str(spec.get("vitpose")),
        str(spec.get("yolo")),
        str(spec.get("onnx_device") or "CUDAExecutionProvider"),
    )
    pose_pack = _node("PoseAndFaceDetection")().process(
        model=_first(det),
        images=frames,
        width=int(width),
        height=int(height),
        face_padding=int(spec.get("face_padding") or 0),
    )
    pose_data = pose_pack[0]
    face = pose_pack[1]
    pose = _first(_node("DrawViTPose")().process(
        pose_data=pose_data,
        width=int(width),
        height=int(height),
        retarget_padding=int(spec.get("retarget_padding", 16)),
        body_stick_width=int(spec.get("body_stick_width", -1)),
        hand_stick_width=int(spec.get("hand_stick_width", -1)),
        draw_head=bool(spec.get("draw_head", True)),
    ))
    sam = _node("DownloadAndLoadSAM2Model")().loadmodel(
        str(spec.get("sam_model")),
        str(spec.get("sam_segmentor") or "video"),
        str(spec.get("sam_device") or "cuda"),
        str(spec.get("sam_precision") or "fp16"),
    )
    pos = json.dumps(points_pos, ensure_ascii=False)
    neg = json.dumps(points_neg, ensure_ascii=False) if points_neg else None
    mask = _first(_node("Sam2Segmentation")().segment(
        image=frames,
        sam2_model=_first(sam),
        keep_model_loaded=False,
        coordinates_positive=pos,
        coordinates_negative=neg,
        individual_objects=False,
    ))
    if mask.ndim == 4:
        mask = mask.reshape(-1, mask.shape[-2], mask.shape[-1])
    elif mask.ndim == 2:
        mask = mask.unsqueeze(0)
    from comfy_extras.nodes_mask import GrowMask

    grown = _first(GrowMask.execute(
        mask,
        int(spec.get("grow", 10)),
        bool(spec.get("tapered", True)),
    ))
    blocked = _first(_node("BlockifyMask")().process(
        masks=grown,
        block_size=int(spec.get("block", 32)),
        device="cpu",
    ))
    background = _first(_node("DrawMaskOnImage")().apply(
        image=frames,
        mask=blocked,
        color=str(spec.get("mask_color") or "0, 0, 0"),
        device="cpu",
    ))
    return pose, face, background, blocked


def _write_video(path: str, frames_iter, width: int, height: int, fps: float):
    import av
    from fractions import Fraction

    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=int(round(fps)))
    stream.width = int(width)
    stream.height = int(height)
    stream.pix_fmt = "yuv420p"
    stream.time_base = Fraction(1, int(round(fps)))
    stream.options = {"crf": "19", "preset": "veryfast"}
    index = 0
    try:
        for rgb in frames_iter:
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            index += 1
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    if index < 1:
        raise RuntimeError("没有写出画面。")
    return index


def _mux_audio(video_path: str, audio: dict, fps: float) -> str:
    if not audio:
        return video_path
    try:
        from .lazy_h3_sequential import _find_ffmpeg, _write_temp_wav
    except Exception:
        return video_path
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        log.warning("[Lazy动作] 未找到 ffmpeg，成片不含音频。")
        return video_path
    wav = video_path + ".wav"
    out = video_path + ".mux.mp4"
    try:
        if not _write_temp_wav(audio, wav):
            return video_path
        cmd = [
            ffmpeg, "-y",
            "-i", video_path,
            "-i", wav,
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            out,
        ]
        subprocess.run(cmd, capture_output=True, timeout=600, creationflags=_CREATE_NO_WINDOW)
        if os.path.isfile(out) and os.path.getsize(out) > 0:
            os.replace(out, video_path)
    except Exception as e:
        log.warning("[Lazy动作] 混流失败: %s", e)
    finally:
        for p in (wav, out):
            if os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
    return video_path


def _conditioning_cpu(cond):
    """编码结果留在显卡上会占着碎片，卸模型前先挪到内存。"""
    moved = []
    for item in cond or []:
        if not isinstance(item, (list, tuple)) or not item:
            moved.append(item)
            continue
        tensor = item[0].detach().cpu() if torch.is_tensor(item[0]) else item[0]
        if len(item) < 2 or not isinstance(item[1], dict):
            moved.append([tensor])
            continue
        extra = {}
        for key, value in item[1].items():
            extra[key] = value.detach().cpu() if torch.is_tensor(value) else value
        moved.append([tensor, extra])
    return moved


def _vram_free_mb():
    if not torch.cuda.is_available():
        return None
    try:
        free, _total = torch.cuda.mem_get_info()
        return int(free // (1024 * 1024))
    except Exception:
        return None


def _release_gpu(mm, *patchers):
    """把已载入的模型卸回内存并交还显存。视觉编码不会主动挤掉文本模型。"""
    import gc

    for patcher in patchers:
        if patcher is None:
            continue
        try:
            mm.unload_model_and_clones(patcher)
        except Exception:
            log.warning("[Lazy动作] 卸载指定模型失败")
    try:
        mm.unload_all_models()
    except Exception:
        log.warning("[Lazy动作] 卸载模型失败")
    if hasattr(mm, "cleanup_models"):
        try:
            mm.cleanup_models()
        except Exception:
            pass
    gc.collect()
    try:
        mm.soft_empty_cache()
    except Exception:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _save_path(prefix: str, width: int, height: int):
    folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
        prefix or "wan2.2/animate",
        folder_paths.get_output_directory(),
        int(width),
        int(height),
    )
    name = f"{filename}_{counter:05}_.mp4"
    return os.path.join(folder, name), name, subfolder


class LazyAnimateGenerate:
    """读工作台任务，按当前模式的工作流逐段生成。"""

    @classmethod
    def INPUT_TYPES(cls):
        try:
            import comfy.samplers
            samplers = list(comfy.samplers.KSampler.SAMPLERS)
            schedulers = list(comfy.samplers.KSampler.SCHEDULERS)
        except Exception:
            samplers = ["euler"]
            schedulers = ["simple"]
        return {
            "required": {
                "动作模型": ("MODEL", {"tooltip": "模型。"}),
                "替换模型": ("MODEL", {"tooltip": "模型。"}),
                "CLIP": ("CLIP", {"tooltip": "文本编码器。"}),
                "VAE": ("VAE", {"tooltip": "视频 VAE。"}),
                "视觉": ("CLIP_VISION", {"tooltip": "视觉编码器。"}),
                "任务": ("STRING", {"forceInput": True, "tooltip": "工作台数据。"}),
                "种子": ("INT", {
                    "default": 77, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "随机种子。",
                }),
                "步数": ("INT", {
                    "default": 6, "min": 1, "max": 100, "step": 1,
                    "tooltip": "采样步数。",
                }),
                "CFG": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1,
                    "tooltip": "提示词强度。",
                }),
                "采样器": (samplers, {
                    "default": "euler" if "euler" in samplers else samplers[0],
                    "tooltip": "采样器。",
                }),
                "调度器": (schedulers, {
                    "default": "simple" if "simple" in schedulers else schedulers[0],
                    "tooltip": "调度器。",
                }),
                "文件名": ("STRING", {
                    "default": "wan2.2/animate",
                    "tooltip": "保存前缀。",
                }),
            },
            "optional": {
                "参考图": ("IMAGE", {"tooltip": "参考图。"}),
            },
        }

    RETURN_TYPES = ("VIDEO", "IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("视频", "预览", "音频", "信息")
    FUNCTION = "run"
    CATEGORY = "Lazy/动作"
    OUTPUT_NODE = True
    DESCRIPTION = "Lazy 动作生成"

    def run(self, **kwargs):
        import comfy.model_management as mm
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3
        from comfy_extras.nodes_wan import TrimVideoLatent, WanAnimateToVideo
        from comfy_api.input_impl import VideoFromFile

        g = kwargs.get
        clip = g("CLIP")
        vae = g("VAE")
        vision = g("视觉")
        if clip is None or vae is None or vision is None:
            raise ValueError("请接上 CLIP、VAE 和视觉。")

        job = normalize_job(g("任务"))
        mode = normalize_mode(job["mode"])
        model = g("替换模型") if mode == "角色替换" else g("动作模型")
        if model is None:
            model = g("模型")
        if model is None:
            raise ValueError("请接上替换模型。" if mode == "角色替换" else "请接上动作模型。")
        spec = load_spec(mode)
        width = int(job["width"])
        height = int(job["height"])
        fps = float(job["fps"])
        length = int(spec["length"])
        overlap = int(spec["overlap"])
        if (length - 1) % 4 != 0:
            raise ValueError(f"段长 {length} 不符合 4n+1。")

        raws = []
        wired = g("参考图")
        if isinstance(wired, torch.Tensor) and wired.ndim == 3:
            wired = wired.unsqueeze(0)
        if isinstance(wired, torch.Tensor) and wired.shape[0] > 0:
            raws.append(wired.float().cpu())
        for item in job["refs"]:
            path = _resolve_input(item["fileName"], item.get("subfolder") or "")
            if not path:
                raise ValueError(f"找不到参考图 {item['fileName']}")
            raws.append(_load_image(path))
        if not raws:
            raise ValueError("请添加参考图。")
        if mode != "角色替换":
            raws = raws[:1]
        resized = [_resize_ref(t, spec, width, height) for t in raws]
        ref = torch.cat(resized, dim=0)
        if len(raws) == 1:
            vision_image = raws[0]
        elif all(t.shape == raws[0].shape for t in raws):
            vision_image = torch.cat(raws, dim=0)
        else:
            vision_image = raws[0]

        pieces = []
        audios = []
        total = 0
        for seg in job["segments"]:
            path = _resolve_input(seg["fileName"], seg.get("subfolder") or "")
            if not path:
                raise ValueError(f"找不到视频 {seg['fileName']}")
            in_sec, out_sec, n = _clip_span(path, fps, seg["inSec"], seg["outSec"])
            pieces.append({"path": path, "in_sec": in_sec, "n": n})
            total += n
            audios.append(_slice_audio(_decode_audio(path), in_sec, out_sec, n, fps))
        if not pieces or total < 1:
            raise ValueError("请在主轨添加视频。")
        audio = _cat_audio(audios)
        del audios
        chunks = plan_chunks(total, length, overlap)
        log.info(
            "[Lazy动作] %s 源片 %d 帧，%d 段，段长 %d，重叠 %d，只留当前段",
            mode, total, len(chunks), length, overlap,
        )

        _release_gpu(mm)

        shift = float(spec.get("shift", 8))
        model = ModelSamplingSD3().patch(model, shift)[0]
        positive = _conditioning_cpu(comfy_nodes.CLIPTextEncode().encode(clip, job["positive"])[0])
        negative = _conditioning_cpu(comfy_nodes.CLIPTextEncode().encode(clip, job["negative"])[0])
        # 文本模型约 10GB，编码后仍留在显卡。16GB 上再载视觉模型，Windows 驱动会直接冻住，且没有报错。
        _release_gpu(mm, getattr(clip, "patcher", None))
        log.info("[Lazy动作] 文本已编码，已卸下文本模型，空闲显存 %sMB", _vram_free_mb())
        if torch.is_tensor(vision_image):
            vision_image = vision_image.detach().float().cpu()
        crop = str(spec.get("crop") or "none")
        try:
            clip_vis = comfy_nodes.CLIPVisionEncode().encode(vision, vision_image, crop)[0]
        except Exception:
            clip_vis = comfy_nodes.CLIPVisionEncode().encode(vision, vision_image[:1], crop)[0]
        _release_gpu(mm, getattr(vision, "patcher", None))
        log.info("[Lazy动作] 视觉已编码，已卸下视觉模型，空闲显存 %sMB", _vram_free_mb())

        out_path, out_name, subfolder = _save_path(str(g("文件名") or "wan2.2/animate"), width, height)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp_path = out_path + ".tmp.mp4"
        seed = int(g("种子") or 0)
        steps = int(g("步数") or spec.get("steps") or 6)
        cfg = float(g("CFG") if g("CFG") not in (None, "") else spec.get("cfg") or 1)
        sampler = str(g("采样器") or spec.get("sampler") or "euler")
        scheduler = str(g("调度器") or spec.get("scheduler") or "simple")
        denoise = float(spec.get("denoise") or 1)
        tail = None
        written = 0
        preview = None
        # 参考流程：遮罩、姿态、脸、背景整段只算一次，每段接同一条，再用上一段给出的偏移续。
        full_pose = full_face = full_bg = full_mask = None
        frame_offset = 0
        if mode == "角色替换":
            full, src_hw = _load_window(pieces, fps, width, height, 0, total, "cover")
            pos = _points_for_canvas(job["pointsPositive"], src_hw[0], src_hw[1], width, height)
            neg = _points_for_canvas(job["pointsNegative"], src_hw[0], src_hw[1], width, height)
            log.info(
                "[Lazy动作] 整段追踪遮罩 %d 帧，源片 %dx%d，点 %s",
                int(full.shape[0]), src_hw[0], src_hw[1], pos,
            )
            full_pose, full_face, full_bg, full_mask = _prep_replace(
                full, spec, width, height, pos, neg,
            )
            n_full = int(full.shape[0])
            del full
            full_pose = _match_frames(full_pose, n_full).float().cpu().contiguous()
            full_face = _match_frames(full_face, n_full).float().cpu().contiguous()
            full_bg = _match_frames(full_bg, n_full).float().cpu().contiguous()
            full_mask = _match_frames(full_mask, n_full).float().cpu().contiguous()
            mm.soft_empty_cache()

        def frames_out():
            nonlocal tail, written, preview, frame_offset
            for i, chunk in enumerate(chunks):
                mm.throw_exception_if_processing_interrupted()
                seek = int(chunk["seek"])
                if mode == "角色替换":
                    pose, face, background, char_mask = full_pose, full_face, full_bg, full_mask
                    v_off = int(frame_offset)
                else:
                    window, _src_hw = _load_window(pieces, fps, width, height, seek, int(length))
                    pose, face, background, char_mask = _prep_motion(window, spec, width, height)
                    del window
                    v_off = int(chunk["offset"]) - seek
                passed = 0 if chunk["first"] or tail is None else int(tail.shape[0])
                start = max(0, int(v_off) - passed)
                if mode == "角色替换" and int(full_pose.shape[0]) <= start:
                    raise RuntimeError(f"第 {i + 1} 段没有可替换的画面。")
                mm.soft_empty_cache()
                # 首段没有上一段。参考图锁一帧，人物区域才不会整段发糊；这帧稍后丢掉。
                anchor = None
                if mode == "角色替换" and chunk["first"]:
                    anchor = ref[:1].detach().float().cpu().contiguous().clone()
                wan_out = WanAnimateToVideo.execute(
                    positive,
                    negative,
                    vae,
                    int(width),
                    int(height),
                    int(length),
                    int(spec.get("batch") or 1),
                    int(overlap),
                    v_off,
                    reference_image=ref,
                    clip_vision_output=clip_vis,
                    face_video=face,
                    pose_video=pose,
                    continue_motion=anchor if anchor is not None else (None if chunk["first"] else tail),
                    background_video=background,
                    character_mask=char_mask,
                )
                if mode != "角色替换":
                    del pose, face, background, char_mask
                mm.soft_empty_cache()
                pos_i, neg_i, latent, trim_latent, _trim_image, next_offset = wan_out.args
                sampled = comfy_nodes.KSampler().sample(
                    model, seed, steps, cfg, sampler, scheduler,
                    pos_i, neg_i, latent, denoise=denoise,
                )[0]
                trimmed = _first(TrimVideoLatent.execute(sampled, int(trim_latent)))
                decoded = comfy_nodes.VAEDecode().decode(vae, trimmed)[0]
                decoded = decoded.float().cpu()
                skip = 0
                if anchor is not None:
                    skip = max(0, min(int(_trim_image), int(decoded.shape[0]) - 1))
                body = decoded[skip:]
                keep = min(int(chunk["keep"]), int(body.shape[0]))
                if anchor is not None and keep < int(chunk["keep"]) and int(body.shape[0]) > 0:
                    need = int(chunk["keep"]) - int(body.shape[0])
                    body = torch.cat((body[:1].repeat(need, 1, 1, 1), body), dim=0)
                    keep = int(chunk["keep"])
                if keep < 1:
                    raise RuntimeError(f"第 {i + 1} 段没有画面。")
                piece = body[:keep]
                if preview is None:
                    preview = piece[:1].clone()
                tail_n = min(int(overlap), int(decoded.shape[0]))
                tail = decoded[-tail_n:].detach().cpu().contiguous().clone()
                if mode == "角色替换":
                    frame_offset = int(next_offset)
                expected = int(start) + int(length)
                if int(next_offset) != int(expected):
                    log.warning(
                        "[Lazy动作] 段#%d 偏移 %s，预期 %s",
                        i + 1, next_offset, expected,
                    )
                log.info("[Lazy动作] 段 %d/%d 从第 %d 帧续，写入 %d 帧", i + 1, len(chunks), start, keep)
                for frame in piece:
                    rgb = (frame.clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
                    written += 1
                    yield rgb
                del decoded, piece, sampled, latent
                mm.soft_empty_cache()

        try:
            count = _write_video(tmp_path, frames_out(), width, height, fps)
            if count != total:
                raise RuntimeError(f"成片 {count} 帧，源片 {total} 帧。")
            os.replace(tmp_path, out_path)
            _mux_audio(out_path, audio, fps)
        finally:
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

        if preview is None:
            preview = torch.zeros(1, int(height), int(width), 3)
        if audio is None:
            audio = {"waveform": torch.zeros(1, 2, 1), "sample_rate": 16000}
        video = VideoFromFile(out_path)
        info = f"{mode} {width}x{height} {total}帧 {len(chunks)}段"
        preview_ui = {
            "filename": out_name,
            "subfolder": subfolder,
            "type": "output",
            "format": "video/h264-mp4",
            "frame_rate": fps,
        }
        log.info("[Lazy动作] 完成 %s", info)
        return {
            "ui": {"gifs": [preview_ui]},
            "result": (video, preview, audio, info),
        }
