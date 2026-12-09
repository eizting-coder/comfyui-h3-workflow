"""WB 合并工作流专用节点。

把 Lazy 导演台的 H3_GUIDE_DATA 拆成 H3 Relay 接力流能直接吃的输入。
依赖 ComfyUI_Lazybuxuexi 的资产读取函数（只读调用，不改它的代码）。
"""
from .wb_relay_bridge import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .wb_seg_frames import (
    NODE_CLASS_MAPPINGS as _SEG_FRAMES_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _SEG_FRAMES_NAMES,
)
from .wb_ercai_switch import (
    NODE_CLASS_MAPPINGS as _ERCAI_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _ERCAI_NAMES,
)
from .wb_cut_gate import (
    NODE_CLASS_MAPPINGS as _CUT_GATE_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _CUT_GATE_NAMES,
)
from .wb_accel_lora import (
    NODE_CLASS_MAPPINGS as _ACCEL_LORA_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _ACCEL_LORA_NAMES,
)

NODE_CLASS_MAPPINGS.update(_SEG_FRAMES_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_ERCAI_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_CUT_GATE_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_ACCEL_LORA_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_SEG_FRAMES_NAMES)
NODE_DISPLAY_NAME_MAPPINGS.update(_ERCAI_NAMES)
NODE_DISPLAY_NAME_MAPPINGS.update(_CUT_GATE_NAMES)
NODE_DISPLAY_NAME_MAPPINGS.update(_ACCEL_LORA_NAMES)

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]


# ---------------------------------------------------------------------------
# 把官方拼好的成片从 output/<run_id>.mp4 挪到用户指定的目录。
# 官方 /h3relay/concat 只写 output 根目录，并把「成片路径」格覆盖成那个文件；
# 前端记下用户目录后再调这里。只允许在 ComfyUI output 目录内移动。
# ---------------------------------------------------------------------------
def _register_relocate_route():
    try:
        from server import PromptServer
    except Exception:
        return
    inst = getattr(PromptServer, "instance", None)
    if inst is None:
        print("[WB.H3Relay] ⚠ PromptServer.instance 尚未创建 ⇒ /wbh3relay/relocate_concat 未注册")
        return

    import os
    import shutil

    try:
        import folder_paths
        from aiohttp import web
    except Exception as err:
        print("[WB.H3Relay] ⚠ 成片挪目录路由未注册：%s" % err)
        return

    def _abs(path):
        return os.path.abspath(os.path.normpath(str(path or "")))

    def _under(root, path):
        root = _abs(root)
        path = _abs(path)
        try:
            return os.path.commonpath([root, path]) == root
        except ValueError:
            return False

    @inst.routes.post("/wbh3relay/relocate_concat")
    async def wb_relocate_concat(request):  # pragma: no cover - 需要运行中的宿主
        try:
            data = await request.json()
        except Exception:
            data = {}
        data = data if isinstance(data, dict) else {}
        src = _abs(data.get("src") or "")
        dest_dir = _abs(data.get("dest_dir") or "")

        output_dir = _abs(folder_paths.get_output_directory())
        if not src or not dest_dir:
            return web.json_response({"ok": False, "error": "缺少 src 或 dest_dir"}, status=400)
        if not _under(output_dir, src) or not _under(output_dir, dest_dir):
            return web.json_response({
                "ok": False,
                "error": "只允许在 ComfyUI output 目录内移动成片",
                "output_dir": output_dir,
            }, status=400)
        if not os.path.isfile(src):
            return web.json_response({"ok": False, "error": "成片文件不存在：%s" % src})

        try:
            os.makedirs(dest_dir, exist_ok=True)
        except Exception as exc:
            return web.json_response({"ok": False, "error": "无法创建目录：%s" % exc})

        name = os.path.basename(src)
        stem, ext = os.path.splitext(name)
        out_path = os.path.join(dest_dir, name)
        n = 2
        while os.path.exists(out_path):
            if _abs(out_path) == src:
                return web.json_response({"ok": True, "out": src, "moved": False})
            out_path = os.path.join(dest_dir, "%s-%d%s" % (stem, n, ext))
            n += 1
        try:
            shutil.move(src, out_path)
        except Exception as exc:
            return web.json_response({"ok": False, "error": "移动失败：%s" % exc})
        return web.json_response({"ok": True, "out": out_path, "moved": True})


_register_relocate_route()


# ---------------------------------------------------------------------------
# 段视频：SaveVideo 先写成 片段/合并工作流/段NN_*.mp4，再复制到
# output/片段/N.mp4（导演台视频轨）。成功后改写 Comfy 的
# history 路径并删掉存档，只留这一份，这样官方 /h3relay/concat 仍能
# 从 history 找到文件。清除视频时再把轨上的片段和旧存档一起删掉。
# ---------------------------------------------------------------------------
_ARCHIVE_SUBFOLDER = "片段/合并工作流"
_TRACK_FOLDER = "片段"
_VIDEO_EXT = {".mp4", ".webm", ".mkv", ".mov"}


def _norm_sub(value):
    return str(value or "").replace("\\", "/").strip("/")


def _history_dict():
    try:
        from server import PromptServer
    except Exception:
        return None
    inst = getattr(PromptServer, "instance", None)
    queue = getattr(inst, "prompt_queue", None) if inst is not None else None
    hist = getattr(queue, "history", None)
    return hist if isinstance(hist, dict) else None


def _rewrite_history_video(src_filename, src_subfolder, dest_filename, dest_subfolder, dest_abs, prompt_id=None):
    """把 history 里指向存档的段视频改写成导演台视频轨路径。返回改写条数。"""
    hist = _history_dict()
    if not hist:
        return 0
    want_fn = os_basename(src_filename)
    want_sub = _norm_sub(src_subfolder)
    dest_fn = os_basename(dest_filename)
    dest_sub = _norm_sub(dest_subfolder)
    if not want_fn or not dest_fn:
        return 0

    if prompt_id and prompt_id in hist:
        items = [(prompt_id, hist.get(prompt_id))]
    else:
        items = list(hist.items())

    changed = 0
    for _pid, entry in items:
        if isinstance(entry, dict):
            changed += _rewrite_outputs(
                entry.get("outputs"), want_fn, want_sub, dest_fn, dest_sub, dest_abs,
            )
    return changed


def os_basename(value):
    import os
    return os.path.basename(str(value or "").replace("\\", "/"))


def _rewrite_outputs(node, want_fn, want_sub, dest_fn, dest_sub, dest_abs):
    if isinstance(node, dict):
        fn = node.get("filename") or node.get("file") or node.get("name")
        if isinstance(fn, str) and fn.lower().endswith(tuple(_VIDEO_EXT)):
            got_fn = os_basename(fn)
            got_sub = _norm_sub(node.get("subfolder"))
            if got_fn == want_fn and got_sub == want_sub:
                node["filename"] = dest_fn
                node["subfolder"] = dest_sub
                node["type"] = node.get("type") or "output"
                node["abs_path"] = dest_abs
                if "file" in node:
                    node["file"] = dest_fn
                if "name" in node and str(node["name"]).lower().endswith(tuple(_VIDEO_EXT)):
                    node["name"] = dest_fn
                return 1
        return sum(
            _rewrite_outputs(v, want_fn, want_sub, dest_fn, dest_sub, dest_abs)
            for v in node.values()
        )
    if isinstance(node, list):
        return sum(
            _rewrite_outputs(v, want_fn, want_sub, dest_fn, dest_sub, dest_abs)
            for v in node
        )
    return 0


def _scrub_history_segment_videos():
    """清除视频后，从 history 里摘掉段视频记录，避免拼接再去捡已删的旧存档。"""
    hist = _history_dict()
    if not hist:
        return 0
    archive = _norm_sub(_ARCHIVE_SUBFOLDER)
    track = _norm_sub(_TRACK_FOLDER)
    removed = 0

    def is_segment_item(item):
        if not isinstance(item, dict):
            return False
        fn = item.get("filename") or item.get("file") or item.get("name")
        if not isinstance(fn, str) or not fn.lower().endswith(tuple(_VIDEO_EXT)):
            return False
        sub = _norm_sub(item.get("subfolder"))
        abs_path = _norm_sub(item.get("abs_path") or item.get("fullpath") or "")
        if sub == archive or sub == track:
            return True
        if ("/%s/" % archive) in ("/" + abs_path + "/") or abs_path.endswith("/" + archive) or abs_path.endswith("/" + archive + "/" + os_basename(fn)):
            return True
        if ("/%s/" % track) in ("/" + abs_path + "/") or ("/" + track + "/") in ("/" + abs_path + "/"):
            return True
        return False

    def scrub(node):
        nonlocal removed
        if isinstance(node, list):
            kept = []
            for item in node:
                if is_segment_item(item):
                    removed += 1
                    continue
                scrub(item)
                kept.append(item)
            node[:] = kept
            return
        if isinstance(node, dict):
            if is_segment_item(node):
                # 单个对象在 list 里处理；这里只往下走
                pass
            for v in list(node.values()):
                scrub(v)

    for entry in list(hist.values()):
        if isinstance(entry, dict):
            scrub(entry.get("outputs"))
    return removed


def _register_install_prompt_clip_route():
    try:
        from server import PromptServer
    except Exception:
        return
    inst = getattr(PromptServer, "instance", None)
    if inst is None:
        print("[WB.H3Relay] ⚠ PromptServer.instance 尚未创建 ⇒ /wbh3relay/install_prompt_clip 未注册")
        return

    import asyncio
    import os
    import re
    import shutil

    try:
        import folder_paths
        from aiohttp import web
    except Exception as err:
        print("[WB.H3Relay] ⚠ 视频轨复制路由未注册：%s" % err)
        return

    def _abs(path):
        return os.path.abspath(os.path.normpath(str(path or "")))

    def _under(root, path):
        root = _abs(root)
        path = _abs(path)
        try:
            return os.path.commonpath([root, path]) == root
        except ValueError:
            return False

    def _safe_track_folder(name):
        s = str(name or "").strip()
        s = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", s)
        s = s.strip(" .")[:120]
        return s or _TRACK_FOLDER

    @inst.routes.post("/wbh3relay/install_prompt_clip")
    async def wb_install_prompt_clip(request):  # pragma: no cover - 需要运行中的宿主
        try:
            data = await request.json()
        except Exception:
            data = {}
        data = data if isinstance(data, dict) else {}

        output_dir = _abs(folder_paths.get_output_directory())
        filename = os.path.basename(str(data.get("filename") or ""))
        subfolder = _norm_sub(data.get("subfolder"))
        if ".." in subfolder.split("/"):
            return web.json_response({"ok": False, "error": "非法 subfolder"}, status=400)
        try:
            index = int(data.get("index") or 0)
        except (TypeError, ValueError):
            index = 0
        folder = _safe_track_folder(data.get("folder") or _TRACK_FOLDER)
        prompt_id = str(data.get("prompt_id") or data.get("promptId") or "").strip() or None
        if not filename:
            return web.json_response({"ok": False, "error": "缺少 filename"}, status=400)
        if index < 1 or index > 999:
            return web.json_response({"ok": False, "error": "非法段号"}, status=400)

        src = _abs(os.path.join(output_dir, subfolder, filename) if subfolder else os.path.join(output_dir, filename))
        dest_dir = _abs(os.path.join(output_dir, folder))
        dest = _abs(os.path.join(dest_dir, "%d.mp4" % index))

        if not _under(output_dir, src) or not _under(output_dir, dest_dir) or not _under(output_dir, dest):
            return web.json_response({
                "ok": False,
                "error": "只允许在 ComfyUI output 目录内复制段视频",
                "output_dir": output_dir,
            }, status=400)
        if not os.path.isfile(src):
            # 可能上次已经复制并删了存档；若轨上已有目标文件，视为成功。
            if os.path.isfile(dest) and _norm_sub(subfolder) == _norm_sub(_ARCHIVE_SUBFOLDER):
                rewritten = _rewrite_history_video(
                    filename, subfolder, os.path.basename(dest), folder, dest, prompt_id,
                )
                return web.json_response({
                    "ok": True, "out": dest, "index": index, "folder": folder,
                    "copied": False, "removed_src": False, "history_rewritten": rewritten,
                    "already_on_track": True,
                })
            return web.json_response({"ok": False, "error": "源视频不存在：%s" % src})

        try:
            os.makedirs(dest_dir, exist_ok=True)
        except Exception as exc:
            return web.json_response({"ok": False, "error": "无法创建视频轨目录：%s" % exc})

        copied = False
        if src != dest:
            try:
                shutil.copy2(src, dest)
                copied = True
            except Exception as exc:
                return web.json_response({"ok": False, "error": "复制失败：%s" % exc})

        rewritten = 0
        for _attempt in range(8):
            rewritten = _rewrite_history_video(
                filename, subfolder, os.path.basename(dest), folder, dest, prompt_id,
            )
            if rewritten:
                break
            await asyncio.sleep(0.05)

        removed_src = False
        remove_warning = ""
        # 只删「片段/合并工作流」这类存档，绝不删已经在视频轨上的那一份。
        should_remove = (
            src != dest
            and os.path.isfile(dest)
            and _norm_sub(subfolder) == _norm_sub(_ARCHIVE_SUBFOLDER)
            and _under(output_dir, src)
        )
        if should_remove and rewritten:
            try:
                os.remove(src)
                removed_src = True
            except Exception as exc:
                remove_warning = "history 已改写，但存档删除失败：%s" % exc
        elif should_remove and not rewritten:
            # 还没改到 history 就删，官方拼接会找不到文件。先留着存档。
            remove_warning = "history 尚未改写，存档暂留，以免打断拼接"

        return web.json_response({
            "ok": True,
            "out": dest,
            "index": index,
            "folder": folder,
            "copied": copied,
            "removed_src": removed_src,
            "history_rewritten": rewritten,
            "warning": remove_warning,
        })

    @inst.routes.post("/wbh3relay/clear_segment_archives")
    async def wb_clear_segment_archives(request):  # pragma: no cover - 需要运行中的宿主
        """清除视频的补充：删掉旧的 片段/合并工作流 存档，并摘掉 history 里的段视频记录。

        不删 z视频/demo 成片。不主动清空导演台视频轨（官方 清除视频 已经删了）。
        """
        output_dir = _abs(folder_paths.get_output_directory())
        archive_dir = _abs(os.path.join(output_dir, *_ARCHIVE_SUBFOLDER.split("/")))
        removed = []
        errors = []
        if os.path.isdir(archive_dir) and _under(output_dir, archive_dir):
            try:
                names = os.listdir(archive_dir)
            except OSError as exc:
                names = []
                errors.append("无法列出存档目录：%s" % exc)
            for name in names:
                ext = os.path.splitext(name)[1].lower()
                if ext not in _VIDEO_EXT:
                    continue
                path = _abs(os.path.join(archive_dir, name))
                if not _under(archive_dir, path) or not os.path.isfile(path):
                    continue
                try:
                    os.remove(path)
                    removed.append(path)
                except OSError as exc:
                    errors.append("删除失败 %s：%s" % (name, exc))
        history_scrubbed = _scrub_history_segment_videos()
        return web.json_response({
            "ok": True,
            "removed": len(removed),
            "removed_paths": removed,
            "history_scrubbed": history_scrubbed,
            "errors": errors,
        })


_register_install_prompt_clip_route()
