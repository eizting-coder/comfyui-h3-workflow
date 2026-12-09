"""H3 导演台资产库。

目录在 custom_nodes/ComfyUI_Lazybuxuexi_zidingyi 下：
人物 / 音频 / 视频 / 场景 / 道具，以及用户自己加的文件夹。
旧名「图片 / 参考图 / 参考音频 / 参考视频」会改成新名。
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
from urllib.parse import quote

log = logging.getLogger(__name__)

_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif"}
_AUDIO_EXT = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma"}
_VIDEO_EXT = {".mp4", ".webm", ".mkv", ".avi", ".mov", ".m4v"}

KIND_DIR = {
    "image": "人物",
    "audio": "音频",
    "video": "视频",
}
OLD_KIND_DIR = {
    "image": "参考图",
    "audio": "参考音频",
    "video": "参考视频",
}
DIR_KIND = {v: k for k, v in KIND_DIR.items()}
SCENE_DIR = "场景"
PROP_DIR = "道具"
# 这些文件是地点，不是人物。建「场景」时从原文件夹挪过去。
_SCENE_FILES = ("停车场.jpg", "马路.jpg")

_MANIFEST = "h3_asset_folders.json"
_FOLDER_ROLES = {
    "人物": "image",
    "场景": "image",
    "分镜": "image",
    "音频": "audio",
    "视频": "video",
}
_RESERVED = {
    "人物", "图片", "音频", "视频", SCENE_DIR, PROP_DIR,
    "参考图", "参考音频", "参考视频",
    "krea2", "merge", "qwen", "yue2",
}
_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WIN_DEVICE = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)", re.I)
# 跟音频文件名绑在一起。在资源管理器里改名后，这个小文件对不上，标题就没了。
_TITLE_SUFFIX = ".title"
_TITLE_MAX = 40

# 只有 @<名字> 是素材。<d>、</d>、<Picture 1> 这种没有 @ 的尖括号不动。
_TAG_RE = re.compile(r"@<([^<>\n]{1,80})>")
_OFFICIAL_TAG = re.compile(r"^(picture|video|audio)\s*\d+$", re.I)

_registered = set()
_pending = []


def asset_root() -> str:
    from .lazy_user_store import user_root

    return user_root()


def kind_dir(kind: str) -> str:
    folder = KIND_DIR.get(kind)
    if not folder:
        raise ValueError("资产类型无效")
    return os.path.join(asset_root(), folder)


def _manifest_path() -> str:
    return os.path.join(asset_root(), _MANIFEST)


def _folder_reserved(name: str) -> bool:
    key = str(name or "").casefold()
    return any(key == item.casefold() for item in _RESERVED)


def _clean_folder_name(name: str) -> str:
    raw = str(name or "").strip()
    raw = raw.replace("\\", "/").split("/")[-1].strip().strip(". ")
    if not raw or raw in (".", "..") or ".." in raw:
        raise ValueError("文件夹名无效")
    if _ILLEGAL.search(raw) or _WIN_DEVICE.match(raw):
        raise ValueError("文件夹名无效")
    if len(raw) > 40:
        raise ValueError("文件夹名太长")
    if _folder_reserved(raw):
        raise ValueError("这个名字不能用")
    return raw


def _parse_folder_row(item) -> dict | None:
    if isinstance(item, str):
        name = item.strip()
        role = ""
    elif isinstance(item, dict):
        name = str(item.get("name") or "").strip()
        role = str(item.get("role") or "").strip()
        if role not in _FOLDER_ROLES:
            role = ""
    else:
        return None
    if not name or _folder_reserved(name):
        return None
    return {"name": name, "role": role}


def load_custom_folder_rows() -> list:
    path = _manifest_path()
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    raw = data.get("folders") if isinstance(data, dict) else None
    out = []
    seen = set()
    for item in raw or []:
        row = _parse_folder_row(item)
        if not row:
            continue
        key = row["name"].casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def load_custom_folders() -> list:
    return [row["name"] for row in load_custom_folder_rows()]


def _custom_role(folder_name: str) -> str:
    key = str(folder_name or "").strip().casefold()
    if not key:
        return ""
    for row in load_custom_folder_rows():
        if row["name"].casefold() == key:
            return row.get("role") or ""
    return ""


def _save_custom_folder_rows(rows: list) -> None:
    payload = []
    for row in rows or []:
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        role = str(row.get("role") or "").strip()
        if role in _FOLDER_ROLES:
            payload.append({"name": name, "role": role})
        else:
            payload.append(name)
    root = asset_root()
    os.makedirs(root, exist_ok=True)
    path = _manifest_path()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"folders": payload}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _save_custom_folders(names: list) -> None:
    rows = []
    known = {row["name"].casefold(): row for row in load_custom_folder_rows()}
    for name in names or []:
        raw = str(name or "").strip()
        if not raw:
            continue
        prev = known.get(raw.casefold())
        rows.append(prev if prev else {"name": raw, "role": ""})
    _save_custom_folder_rows(rows)


def builtin_folders() -> list:
    return [
        {"name": KIND_DIR["image"], "builtin": True, "kind": "image"},
        {"name": KIND_DIR["audio"], "builtin": True, "kind": "audio"},
        {"name": KIND_DIR["video"], "builtin": True, "kind": "video"},
        {"name": SCENE_DIR, "builtin": True, "kind": "image"},
        {"name": PROP_DIR, "builtin": True, "kind": "image"},
    ]


def folder_info(name: str) -> dict | None:
    raw = str(name or "").strip()
    if not raw:
        return None
    for row in builtin_folders():
        if row["name"].casefold() == raw.casefold():
            return dict(row)
    for custom in load_custom_folder_rows():
        if custom["name"].casefold() == raw.casefold():
            role = custom.get("role") or ""
            return {
                "name": custom["name"],
                "builtin": False,
                "kind": _FOLDER_ROLES.get(role, ""),
                "role": role,
            }
    return None


def _require_inside_root(path: str) -> str:
    root = os.path.realpath(asset_root())
    real = os.path.realpath(path)
    if os.path.normcase(real) == os.path.normcase(root):
        raise ValueError("文件夹无效")
    if not real.startswith(root + os.sep):
        raise ValueError("文件夹无效")
    return real


def _merge_dir(src: str, dst: str) -> None:
    os.makedirs(dst, exist_ok=True)
    try:
        names = os.listdir(src)
    except Exception:
        names = []
    for name in names:
        sp = os.path.join(src, name)
        if not os.path.isfile(sp):
            continue
        dest = os.path.join(dst, name)
        if os.path.exists(dest):
            dest = _unique_path(dst, name)
        try:
            shutil.move(sp, dest)
        except Exception as e:
            log.warning("[LazyH3] 迁移资产失败 %s: %s", name, e)
    try:
        if not os.listdir(src):
            os.rmdir(src)
    except Exception:
        pass


def _migrate_kind_dir(root: str, old_name: str, new_name: str) -> None:
    old_path = os.path.join(root, old_name)
    new_path = os.path.join(root, new_name)
    if os.path.isdir(old_path) and not os.path.exists(new_path):
        try:
            os.rename(old_path, new_path)
            log.info("[LazyH3] 资产文件夹 %s → %s", old_name, new_name)
        except Exception as e:
            log.warning("[LazyH3] 文件夹改名失败 %s: %s", old_name, e)
    elif os.path.isdir(old_path) and os.path.isdir(new_path):
        _merge_dir(old_path, new_path)
        log.info("[LazyH3] 已合并资产文件夹 %s → %s", old_name, new_name)
    try:
        if not os.path.isdir(new_path):
            os.makedirs(new_path, exist_ok=True)
    except Exception as e:
        log.warning("[LazyH3] 创建资产文件夹失败 %s: %s", new_name, e)


def _is_scene_file(path: str) -> bool:
    parent = os.path.basename(os.path.dirname(os.path.abspath(path or "")))
    if parent.casefold() == SCENE_DIR.casefold():
        return True
    return _custom_role(parent) == "场景"


def _image_role(path: str) -> str:
    """人物、场景、道具。道具文件夹优先于场景判断。"""
    parent = os.path.basename(os.path.dirname(os.path.abspath(path or "")))
    if parent.casefold() == PROP_DIR.casefold():
        return "prop"
    if _is_scene_file(path):
        return "scene"
    return "person"


def _rows_image_order(rows: list) -> list:
    """人物图在前，然后场景，道具最后。同一类保持原来的先后。"""
    def rank(row):
        if row.get("prop"):
            return 2
        if row.get("scene"):
            return 1
        return 0

    ordered = [row for row in rows or [] if row.get("image")]
    ordered.sort(key=rank)
    return ordered


_GAP_PREFIX = "\x00gap:"


def _plan_character_audios(person_names: list, audio_names: list) -> dict:
    """人物音频按人物序号占槽。人物2没有就空着，人物3仍在第3槽。

    空槽只在后面还有音频时占位，避免把后面的音频往前挤。
    对不上人物的音频排在人物槽后面，不补进空槽。最多 3 槽。
    """
    persons = []
    seen_p = set()
    for name in person_names or []:
        key = str(name or "").strip().casefold()
        if not key or key in seen_p:
            continue
        seen_p.add(key)
        persons.append(key)
    persons = persons[:3]
    have = []
    seen_a = set()
    for name in audio_names or []:
        key = str(name or "").strip().casefold()
        if not key or key in seen_a:
            continue
        seen_a.add(key)
        have.append(key)
    have_set = set(have)
    last_real = -1
    for i, key in enumerate(persons):
        if key in have_set:
            last_real = i
    slots = {}
    audio_of = {}
    used = set()
    for i, key in enumerate(persons):
        if key in have_set:
            slots[i] = ("file", key)
            audio_of[key] = i + 1
            used.add(key)
        elif i < last_real:
            slots[i] = ("gap", None)
            audio_of[f"{_GAP_PREFIX}{i + 1}"] = i + 1
    next_i = len(persons)
    for key in have:
        if key in used or next_i >= 3:
            continue
        slots[next_i] = ("file", key)
        audio_of[key] = next_i + 1
        used.add(key)
        next_i += 1
    if slots:
        for i in range(max(slots)):
            if i in slots:
                continue
            slots[i] = ("gap", None)
            audio_of[f"{_GAP_PREFIX}{i + 1}"] = i + 1
    return {"slots": slots, "audio_of": audio_of}


def _move_scene_files(root: str) -> None:
    """把地点图放进「场景」。人物图留在原来的文件夹。"""
    dst_dir = os.path.join(root, SCENE_DIR)
    os.makedirs(dst_dir, exist_ok=True)
    skip = {item.casefold() for item in ("krea2", "merge", "qwen", "yue2", SCENE_DIR)}
    want = {name.casefold() for name in _SCENE_FILES}
    try:
        folders = os.listdir(root)
    except Exception:
        return
    for folder in folders:
        if folder.casefold() in skip:
            continue
        src_dir = os.path.join(root, folder)
        if not os.path.isdir(src_dir):
            continue
        try:
            names = os.listdir(src_dir)
        except Exception:
            continue
        for name in names:
            if name.casefold() not in want:
                continue
            src = os.path.join(src_dir, name)
            if not os.path.isfile(src):
                continue
            dst = os.path.join(dst_dir, name)
            if os.path.exists(dst):
                continue
            try:
                shutil.move(src, dst)
                log.info("[LazyH3] 场景图 %s → %s", name, SCENE_DIR)
            except Exception as e:
                log.warning("[LazyH3] 场景图移动失败 %s: %s", name, e)


def ensure_asset_dirs() -> str:
    root = asset_root()
    os.makedirs(root, exist_ok=True)
    for kind, new_name in KIND_DIR.items():
        _migrate_kind_dir(root, OLD_KIND_DIR[kind], new_name)
    _migrate_kind_dir(root, "图片", KIND_DIR["image"])
    try:
        os.makedirs(os.path.join(root, SCENE_DIR), exist_ok=True)
    except Exception as e:
        log.warning("[LazyH3] 创建场景文件夹失败: %s", e)
    try:
        os.makedirs(os.path.join(root, PROP_DIR), exist_ok=True)
    except Exception as e:
        log.warning("[LazyH3] 创建道具文件夹失败: %s", e)
    _move_scene_files(root)
    for name in load_custom_folders():
        try:
            os.makedirs(os.path.join(root, name), exist_ok=True)
        except Exception as e:
            log.warning("[LazyH3] 创建自定义文件夹失败 %s: %s", name, e)
    return root


def kind_from_name(name: str) -> str | None:
    ext = os.path.splitext(str(name or ""))[1].lower()
    if ext in _IMAGE_EXT:
        return "image"
    if ext in _AUDIO_EXT:
        return "audio"
    if ext in _VIDEO_EXT:
        return "video"
    return None


def _safe_name(name: str) -> str:
    base = os.path.basename(str(name or "").replace("\\", "/")).strip()
    base = base.replace("\x00", "")
    if not base or base in (".", ".."):
        raise ValueError("文件名无效")
    return base


def _unique_path(folder: str, name: str) -> str:
    name = _safe_name(name)
    stem, ext = os.path.splitext(name)
    dest = os.path.join(folder, name)
    n = 2
    while os.path.exists(dest):
        dest = os.path.join(folder, f"{stem}_{n}{ext}")
        n += 1
    return dest


def _inside(folder: str, path: str) -> bool:
    root = os.path.realpath(folder)
    real = os.path.realpath(path)
    return real == root or real.startswith(root + os.sep)


def _audio_title_path(audio_path: str) -> str:
    return str(audio_path) + _TITLE_SUFFIX


def _clean_audio_title(title: str) -> str:
    text = " ".join(str(title or "").replace("\x00", "").split())
    if len(text) > _TITLE_MAX:
        raise ValueError("标题太长")
    return text


def _read_audio_title(audio_path: str) -> str:
    """只给资产卡片认人。不进提示词，也不参与生成。"""
    path = _audio_title_path(audio_path)
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read(256)
    except Exception:
        return ""
    text = " ".join(str(raw).replace("\x00", "").split())
    if len(text) > _TITLE_MAX:
        text = text[:_TITLE_MAX]
    return text


def _write_audio_title(audio_path: str, title: str) -> str:
    text = _clean_audio_title(title)
    path = _audio_title_path(audio_path)
    parent = os.path.dirname(os.path.abspath(audio_path))
    if not _inside(parent, path):
        raise ValueError("标题无效")
    if not text:
        if os.path.isfile(path):
            os.remove(path)
        return ""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
    return text


def _move_audio_title(src_audio: str, dest_audio: str) -> None:
    src = _audio_title_path(src_audio)
    dest = _audio_title_path(dest_audio)
    if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(dest)):
        return
    if os.path.isfile(src):
        if os.path.lexists(dest):
            if not os.path.isfile(dest):
                raise ValueError("标题无效")
            os.remove(dest)
        os.rename(src, dest)
        return
    if os.path.isfile(dest):
        os.remove(dest)


def _item(kind: str, folder_name: str, name: str) -> dict:
    stem = os.path.splitext(name)[0]
    mtime = 0
    size = 0
    try:
        st = os.stat(os.path.join(asset_root(), folder_name, name))
        mtime = int(getattr(st, "st_mtime_ns", 0) or int(st.st_mtime * 1000000000))
        size = int(st.st_size)
    except Exception:
        mtime = 0
        size = 0
    row = {
        "kind": kind,
        "name": name,
        "stem": stem,
        "folder": folder_name,
        "mtime": mtime,
        "size": size,
        "url": (
            f"/lazy_h3/assets/file?folder={quote(folder_name)}"
            f"&kind={quote(kind)}&name={quote(name)}"
        ),
    }
    if kind == "audio":
        row["title"] = _read_audio_title(os.path.join(asset_root(), folder_name, name))
    return row


def _scan_folder(folder_name: str, force_kind: str | None) -> list:
    folder = os.path.join(asset_root(), folder_name)
    items = []
    try:
        names = os.listdir(folder)
    except Exception:
        return items
    for name in names:
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        kind = kind_from_name(name)
        if not kind:
            continue
        if force_kind and kind != force_kind:
            continue
        items.append(_item(kind, folder_name, name))
    items.sort(key=lambda x: x["stem"].lower())
    return items


def list_assets() -> dict:
    ensure_asset_dirs()
    folders = builtin_folders()
    for custom in load_custom_folder_rows():
        role = custom.get("role") or ""
        folders.append({
            "name": custom["name"],
            "builtin": False,
            "kind": _FOLDER_ROLES.get(role, ""),
            "role": role,
        })
    out = {"image": [], "audio": [], "video": [], "folders": folders, "items": []}
    for row in folders:
        force = row["kind"] if row.get("kind") else None
        items = _scan_folder(row["name"], force)
        kind = row.get("kind")
        if kind in out:
            out[kind].extend(items)
        out["items"].extend(items)
    return out


def save_upload(filename: str, data: bytes, kind: str | None = None, folder: str | None = None) -> dict:
    ensure_asset_dirs()
    name = _safe_name(filename)
    file_kind = kind_from_name(name)
    if file_kind is None:
        raise ValueError("只接收图片、音频、视频")
    if kind and kind in KIND_DIR and kind != file_kind:
        raise ValueError("文件类型和文件夹不一致")
    if folder:
        info = folder_info(folder)
        if not info:
            raise ValueError("文件夹不存在")
        if info.get("kind") and info["kind"] != file_kind:
            raise ValueError("文件类型和文件夹不一致")
        target = os.path.join(asset_root(), info["name"])
        folder_label = info["name"]
    else:
        got = kind if kind in KIND_DIR else file_kind
        target = kind_dir(got)
        folder_label = KIND_DIR[got]
    os.makedirs(target, exist_ok=True)
    dest = _unique_path(target, name)
    with open(dest, "wb") as f:
        f.write(data)
    saved = os.path.basename(dest)
    log.info("[LazyH3] 资产已写入 %s/%s", folder_label, saved)
    return {"kind": file_kind, "name": saved, "stem": os.path.splitext(saved)[0], "folder": folder_label}


def _resolve_comfy_file(filename: str, subfolder: str = "", media_type: str = "input") -> str | None:
    import folder_paths

    filename = str(filename or "").replace("\\", "/").strip()
    subfolder = str(subfolder or "").replace("\\", "/").strip().strip("/")
    if not filename or ".." in filename.split("/") or ".." in subfolder.split("/"):
        return None
    roots = []
    mt = (media_type or "input").lower()
    getters = {
        "input": folder_paths.get_input_directory,
        "output": folder_paths.get_output_directory,
        "temp": folder_paths.get_temp_directory,
    }
    order = [mt] if mt in getters else []
    for key in ("input", "output", "temp"):
        if key not in order:
            order.append(key)
    for key in order:
        try:
            roots.append(getters[key]())
        except Exception:
            pass
    rel_parts = [p for p in (subfolder.split("/") + filename.split("/")) if p and p != "."]
    for root in roots:
        if not root:
            continue
        cand = os.path.normpath(os.path.join(root, *rel_parts))
        if os.path.isfile(cand) and _inside(root, cand):
            return cand
    return None


def import_comfy_file(filename: str, subfolder: str = "", media_type: str = "input", folder: str | None = None) -> dict:
    src = _resolve_comfy_file(filename, subfolder, media_type)
    if not src:
        raise FileNotFoundError("找不到要导入的文件")
    with open(src, "rb") as f:
        data = f.read()
    return save_upload(os.path.basename(src), data, folder=folder)


def asset_path(kind: str, name: str, folder: str | None = None) -> str:
    base = _safe_name(name)
    file_kind = kind_from_name(base)
    if file_kind is None:
        raise FileNotFoundError("资产不存在")
    if folder:
        info = folder_info(folder)
        if not info:
            raise FileNotFoundError("资产不存在")
        if info.get("kind") and file_kind != info["kind"]:
            raise FileNotFoundError("资产不存在")
        if kind and kind in KIND_DIR and kind != file_kind:
            raise FileNotFoundError("资产不存在")
        parent = os.path.join(asset_root(), info["name"])
    else:
        if kind not in KIND_DIR or file_kind != kind:
            raise FileNotFoundError("资产不存在")
        parent = kind_dir(kind)
    path = os.path.join(parent, base)
    if not os.path.isfile(path) or not _inside(parent, path):
        raise FileNotFoundError("资产不存在")
    return path


def rename_asset(kind: str, name: str, new_name: str, folder: str | None = None) -> dict:
    src = asset_path(kind, name, folder)
    raw = _safe_name(new_name)
    stem, ext = os.path.splitext(raw)
    if not stem:
        raise ValueError("名称无效")
    old_ext = os.path.splitext(src)[1]
    if not ext:
        ext = old_ext
    if ext.lower() != old_ext.lower():
        raise ValueError("不能改成别的文件类型")
    file_kind = kind_from_name(stem + ext)
    if file_kind != kind_from_name(os.path.basename(src)):
        raise ValueError("不能改成别的文件类型")
    dest = os.path.join(os.path.dirname(src), stem + ext)
    same = os.path.normcase(os.path.realpath(dest)) == os.path.normcase(os.path.realpath(src))
    if not same:
        if os.path.exists(dest):
            raise FileExistsError("已经有同名资产")
        os.rename(src, dest)
        if file_kind == "audio":
            try:
                _move_audio_title(src, dest)
            except Exception:
                try:
                    os.rename(dest, src)
                except Exception:
                    pass
                raise
    saved = os.path.basename(dest if not same else src)
    parent = os.path.basename(os.path.dirname(src if same else dest))
    return {"kind": file_kind, "name": saved, "stem": os.path.splitext(saved)[0], "folder": parent}


def delete_asset(kind: str, name: str, folder: str | None = None) -> None:
    path = asset_path(kind, name, folder)
    os.remove(path)
    if kind_from_name(os.path.basename(path)) == "audio":
        side = _audio_title_path(path)
        if os.path.isfile(side):
            try:
                os.remove(side)
            except Exception as e:
                log.warning("[LazyH3] 音频标题删除失败 %s: %s", os.path.basename(path), e)


def set_audio_title(kind: str, name: str, title: str, folder: str | None = None) -> dict:
    path = asset_path(kind, name, folder)
    if kind_from_name(os.path.basename(path)) != "audio":
        raise ValueError("只有音频可以加标题")
    _write_audio_title(path, title)
    parent = os.path.basename(os.path.dirname(path))
    return _item("audio", parent, os.path.basename(path))


def create_asset_folder(name: str, role: str = "") -> dict:
    ensure_asset_dirs()
    picked = str(role or "").strip()
    if picked not in _FOLDER_ROLES:
        raise ValueError("请选择类型")
    clean = _clean_folder_name(name)
    existing = load_custom_folder_rows()
    for item in existing:
        if item["name"].casefold() == clean.casefold():
            raise FileExistsError("已经有同名文件夹")
    path = os.path.join(asset_root(), clean)
    _require_inside_root(path)
    if os.path.exists(path):
        raise FileExistsError("已经有同名文件夹")
    os.makedirs(path)
    try:
        _save_custom_folder_rows(existing + [{"name": clean, "role": picked}])
    except Exception:
        try:
            os.rmdir(path)
        except Exception:
            pass
        raise
    return {"name": clean, "builtin": False, "kind": _FOLDER_ROLES[picked], "role": picked}


def rename_asset_folder(name: str, new_name: str) -> dict:
    ensure_asset_dirs()
    info = folder_info(name)
    if not info or info["builtin"]:
        raise ValueError("这个文件夹不能改名")
    clean = _clean_folder_name(new_name)
    role = info.get("role") or ""
    if clean.casefold() == info["name"].casefold():
        return {"name": info["name"], "builtin": False, "kind": info.get("kind") or "", "role": role}
    existing = load_custom_folder_rows()
    for item in existing:
        if item["name"].casefold() == clean.casefold():
            raise FileExistsError("已经有同名文件夹")
    src = os.path.join(asset_root(), info["name"])
    dst = os.path.join(asset_root(), clean)
    _require_inside_root(src)
    _require_inside_root(dst)
    if os.path.exists(dst):
        raise FileExistsError("已经有同名文件夹")
    os.rename(src, dst)
    updated = []
    for item in existing:
        if item["name"].casefold() == info["name"].casefold():
            updated.append({"name": clean, "role": item.get("role") or ""})
        else:
            updated.append(item)
    try:
        _save_custom_folder_rows(updated)
    except Exception:
        try:
            os.rename(dst, src)
        except Exception:
            pass
        raise
    return {"name": clean, "builtin": False, "kind": _FOLDER_ROLES.get(role, ""), "role": role}


def delete_asset_folder(name: str) -> None:
    ensure_asset_dirs()
    info = folder_info(name)
    if not info or info["builtin"]:
        raise ValueError("这个文件夹不能删除")
    path = os.path.join(asset_root(), info["name"])
    existing = load_custom_folder_rows()
    updated = [item for item in existing if item["name"].casefold() != info["name"].casefold()]
    _save_custom_folder_rows(updated)
    try:
        if os.path.isdir(path):
            shutil.rmtree(_require_inside_root(path))
    except Exception:
        try:
            _save_custom_folder_rows(existing)
        except Exception:
            pass
        raise


def _asset_tag_name(raw: str) -> str:
    name = (raw or "").strip()
    if not name or name.startswith("/") or _OFFICIAL_TAG.match(name):
        return ""
    return name


def extract_asset_names(text: str) -> list:
    """提示词里的 @<名称>。没有 @ 的尖括号，以及 <Picture 1> 这类官方标签，不算资产。"""
    found = []
    seen = set()
    for m in _TAG_RE.finditer(text or ""):
        raw = _asset_tag_name(m.group(1))
        if not raw:
            continue
        key = raw.casefold()
        if key in seen:
            continue
        seen.add(key)
        found.append(raw)
    return found


def strip_asset_tags(text: str, names: list) -> str:
    out = text or ""
    for name in names or []:
        if not name:
            continue
        out = re.sub(r"@<\s*" + re.escape(str(name)) + r"\s*>", "", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def rewrite_asset_tags(text: str, picture_of: dict | None = None, video_of: dict | None = None, audio_of: dict | None = None) -> str:
    """把 @<名字> 换成 <Picture N> / <Video K>。音频不写进身份句。对不上的留着。没有 @ 的尖括号不动。"""
    # audio_of 仍由调用方传入。音色绑定不在这里写。
    _ = audio_of
    pictures = {str(k).casefold(): int(v) for k, v in (picture_of or {}).items() if str(k).strip()}
    videos = {str(k).casefold(): int(v) for k, v in (video_of or {}).items() if str(k).strip()}

    def _repl(m):
        raw = _asset_tag_name(m.group(1))
        if not raw:
            return m.group(0)
        key = raw.casefold()
        bits = []
        if key in pictures:
            bits.append(f"<Picture {pictures[key]}>")
        if key in videos:
            bits.append(f"<Video {videos[key]}>")
        return " ".join(bits) if bits else m.group(0)

    return _TAG_RE.sub(_repl, text or "")


def _match_kinds(folder: str, stem: str, force: str | None) -> dict:
    if not os.path.isdir(folder):
        return {}
    want = stem.casefold()
    found = {}
    try:
        names = os.listdir(folder)
    except Exception:
        return {}
    for name in names:
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        kind = kind_from_name(name)
        if not kind or (force and kind != force):
            continue
        got = os.path.splitext(name)[0]
        rank = 2 if got == stem else (1 if got.casefold() == want else 0)
        if not rank:
            continue
        prev = found.get(kind)
        if prev is None or rank > prev[0]:
            found[kind] = (rank, path)
    return {kind: item[1] for kind, item in found.items()}


def find_asset_files(names: list) -> list:
    """按提示词出现顺序找出素材。同一个名字可以同时有图、声音、视频。

    图在「场景」文件夹里时，scene=True。道具文件夹里 prop=True。人物图不是场景。
    """
    ensure_asset_dirs()
    roots = [(os.path.join(asset_root(), folder_name), kind) for kind, folder_name in KIND_DIR.items()]
    roots.append((os.path.join(asset_root(), SCENE_DIR), "image"))
    roots.append((os.path.join(asset_root(), PROP_DIR), "image"))
    for folder_name in load_custom_folders():
        roots.append((os.path.join(asset_root(), folder_name), None))
    rows = []
    for name in names or []:
        stem = str(name or "").strip()
        if not stem:
            continue
        hit = {"name": stem, "image": None, "audio": None, "video": None, "scene": False, "prop": False}
        for folder, force in roots:
            for kind, path in _match_kinds(folder, stem, force).items():
                if hit[kind] is None:
                    hit[kind] = path
                    if kind == "image":
                        role = _image_role(path)
                        hit["scene"] = role == "scene"
                        hit["prop"] = role == "prop"
        if hit["image"] or hit["audio"] or hit["video"]:
            rows.append(hit)
        else:
            log.warning("[LazyH3] 提示词资产 <%s> 没有对应素材", stem)
    return rows


def load_assets_by_names(names: list, *, width: int = 0, height: int = 0, fps: float = 24.0) -> dict:
    """读成参考生用的 dict。没有命中则三个表都是空的。"""
    rows = find_asset_files(names)
    images = {}
    videos = {}
    audios = {}
    picture_of = {}
    video_of = {}
    audio_of = {}
    scene_pictures = []
    prop_pictures = []
    empty = {
        "images": None,
        "videos": None,
        "audios": None,
        "names": [],
        "picture_of": {},
        "video_of": {},
        "audio_of": {},
        "scene_pictures": [],
        "prop_pictures": [],
    }
    if not rows:
        return empty

    from .lazy_h3_director import (
        H3_REF_MAX_SHORT,
        _decode_audio_file,
        _load_motion_video_at_fps,
        _video_file_duration,
        prepare_h3_ref_image_tensor,
    )
    from .lazy_h3_common import empty_audio, h3_max_frames, h3_plan_lengths, tensor_has_image
    import numpy as np
    import torch
    from PIL import Image

    used = []
    pending_audio = []
    for row in rows:
        used.append(row["name"])
        if row.get("audio"):
            pending_audio.append((str(row["name"]), row["audio"]))
        if row["video"] and len(videos) < 3:
            try:
                dur = float(_video_file_duration(row["video"]) or 0)
                cap = h3_max_frames(fps)
                n_want = cap if dur <= 0 else min(int(cap), max(5, int(round(dur * float(fps)))))
                ten = _load_motion_video_at_fps(row["video"], float(fps), n_want / float(fps))
                if isinstance(ten, torch.Tensor) and ten.ndim >= 3:
                    if ten.ndim == 3:
                        ten = ten.unsqueeze(0)
                    n = int(ten.shape[0])
                    if n >= 5:
                        target = int(h3_plan_lengths(n, fps)[0])
                        if n > target:
                            ten = ten[:target].contiguous()
                        elif n < target:
                            ten = torch.cat([ten, ten[-1:].repeat(target - n, 1, 1, 1)], dim=0).contiguous()
                        videos[f"ref_video_{len(videos)}"] = ten
                        video_of[str(row["name"]).casefold()] = len(videos)
                        log.info("[LazyH3] 资产参考视频 <%s> %d帧", row["name"], int(ten.shape[0]))
                    else:
                        log.warning("[LazyH3] 资产参考视频 <%s> 不足 5 帧", row["name"])
            except Exception as e:
                log.warning("[LazyH3] 资产参考视频 <%s> 读取失败: %s", row["name"], e)

    # 先人物图，再场景，最后道具。视频仍按提示词里的先后。
    person_order = []
    for row in _rows_image_order(rows):
        if not row.get("image") or len(images) >= 9:
            continue
        try:
            img = Image.open(row["image"]).convert("RGB")
            arr = np.array(img, dtype=np.float32) / 255.0
            ten = torch.from_numpy(arr).unsqueeze(0)
            ten = prepare_h3_ref_image_tensor(
                ten, target_w=int(width or 0), target_h=int(height or 0), max_short=H3_REF_MAX_SHORT
            )
            if tensor_has_image(ten):
                images[f"ref_image_{len(images)}"] = ten
                idx = len(images)
                key = str(row["name"]).casefold()
                picture_of[key] = idx
                if row.get("scene"):
                    scene_pictures.append(idx)
                    mark = " 场景"
                elif row.get("prop"):
                    prop_pictures.append(idx)
                    mark = " 道具"
                else:
                    person_order.append(key)
                    mark = ""
                log.info(
                    "[LazyH3] 资产参考图 <%s> %s%s",
                    row["name"],
                    os.path.basename(row["image"]),
                    mark,
                )
        except Exception as e:
            log.warning("[LazyH3] 资产参考图 <%s> 读取失败: %s", row["name"], e)

    # 音频槽跟人物序号对齐。人物2没有就空着，人物3的音频仍在第3槽。
    audio_by_name = {}
    audio_names = []
    for name, path in pending_audio:
        key = str(name).casefold()
        if key and key not in audio_by_name:
            audio_by_name[key] = (name, path)
            audio_names.append(key)
    plan = _plan_character_audios(person_order, audio_names)
    for i in sorted(plan["slots"]):
        kind, key = plan["slots"][i]
        if kind == "gap":
            audios[f"ref_audio_{i}"] = empty_audio(2.0)
            audio_of[f"{_GAP_PREFIX}{i + 1}"] = i + 1
            log.info("[LazyH3] 人物%d无同名音频，音频槽%d空出", i + 1, i + 1)
            continue
        name, path = audio_by_name[key]
        aud = _decode_audio_file(path)
        if isinstance(aud, dict) and aud.get("waveform") is not None:
            audios[f"ref_audio_{i}"] = aud
            audio_of[key] = i + 1
            log.info("[LazyH3] 资产参考音频 <%s> 槽%d", name, i + 1)
        else:
            log.warning("[LazyH3] 资产参考音频 <%s> 读取失败", name)
            if any(j > i for j in plan["slots"]):
                audios[f"ref_audio_{i}"] = empty_audio(2.0)
                audio_of[f"{_GAP_PREFIX}{i + 1}"] = i + 1

    return {
        "images": images or None,
        "videos": videos or None,
        "audios": audios or None,
        "names": used,
        "picture_of": picture_of,
        "video_of": video_of,
        "audio_of": audio_of,
        "scene_pictures": scene_pictures,
        "prop_pictures": prop_pictures,
    }


def _live_route_exists(router, method: str, path: str) -> bool:
    method = method.upper()
    try:
        for route in router.routes():
            if getattr(route, "method", "") != method:
                continue
            info = route.get_info() or {}
            if info.get("path") == path:
                return True
    except Exception:
        return False
    return False


def _add_live_route(server, method: str, path: str, fn) -> None:
    """服务起来之后，只写 RouteTableDef 不会进正在运行的路由。POST 会被只登记了 GET 的兜底路由挡成 405。"""
    app = server.app
    router = app.router
    method_up = method.upper()
    app_frozen = getattr(app, "_frozen", False)
    router_frozen = getattr(router, "_frozen", False)
    app._frozen = False
    router._frozen = False
    try:
        for live_path in (path, "/api" + path):
            if _live_route_exists(router, method_up, live_path):
                continue
            router.add_route(method_up, live_path, fn)
    finally:
        app._frozen = app_frozen
        router._frozen = router_frozen


def _try_register(method: str, path: str, fn) -> bool:
    key = (method, path)
    if key in _registered:
        return True
    try:
        from server import PromptServer

        server = getattr(PromptServer, "instance", None)
        if server is None or not hasattr(server, "routes"):
            return False
        getattr(server.routes, method)(path)(fn)
        app = getattr(server, "app", None)
        if app is not None and getattr(app, "frozen", False):
            _add_live_route(server, method, path, fn)
        _registered.add(key)
        log.info("[LazyH3] 资产路由 %s %s", method.upper(), path)
        return True
    except Exception as e:
        log.warning("[LazyH3] 资产路由失败 %s %s: %s", method, path, e)
    return False


def ensure_h3_asset_routes() -> None:
    still = []
    for method, path, fn in _pending:
        if not _try_register(method, path, fn):
            still.append((method, path, fn))
    _pending[:] = still


def _route(method, path):
    def deco(fn):
        if not _try_register(method, path, fn):
            _pending.append((method, path, fn))
        return fn
    return deco


@_route("get", "/lazy_h3/assets")
async def _route_list(request):
    from aiohttp import web

    try:
        data = list_assets()
        return web.json_response({"ok": True, **data})
    except Exception as e:
        log.warning("[LazyH3] 资产列表失败: %s", e)
        return web.json_response(
            {"ok": False, "error": str(e), "image": [], "audio": [], "video": [], "folders": [], "items": []},
            status=500,
        )


@_route("get", "/lazy_h3/assets/file")
async def _route_file(request):
    from aiohttp import web

    kind = request.query.get("kind") or ""
    name = request.query.get("name") or ""
    folder = request.query.get("folder") or ""
    try:
        path = asset_path(kind, name, folder or None)
    except Exception:
        return web.Response(status=404, text="找不到资产")
    return web.FileResponse(path)


@_route("post", "/lazy_h3/assets/upload")
async def _route_upload(request):
    from aiohttp import web

    try:
        post = await request.post()
        item = post.get("file")
        if item is None:
            return web.json_response({"ok": False, "error": "没有文件"}, status=400)
        raw_name = getattr(item, "filename", None) or post.get("filename") or "asset.bin"
        blob = item.file.read() if hasattr(item, "file") else None
        if blob is None:
            return web.json_response({"ok": False, "error": "没有文件"}, status=400)
        kind = post.get("kind") or None
        folder = post.get("folder") or None
        if isinstance(kind, str):
            kind = kind.strip() or None
        if isinstance(folder, str):
            folder = folder.strip() or None
        saved = save_upload(str(raw_name), blob, kind if kind else None, folder if folder else None)
        return web.json_response({"ok": True, "item": saved})
    except Exception as e:
        log.warning("[LazyH3] 资产上传失败: %s", e)
        return web.json_response({"ok": False, "error": str(e)}, status=400)


@_route("post", "/lazy_h3/assets/import")
async def _route_import(request):
    from aiohttp import web

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        saved = import_comfy_file(
            body.get("filename") or body.get("name") or "",
            body.get("subfolder") or "",
            body.get("type") or body.get("mediaType") or "input",
            body.get("folder") or None,
        )
        return web.json_response({"ok": True, "item": saved})
    except Exception as e:
        log.warning("[LazyH3] 资产导入失败: %s", e)
        return web.json_response({"ok": False, "error": str(e)}, status=400)


@_route("post", "/lazy_h3/assets/rename")
async def _route_rename(request):
    from aiohttp import web

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        saved = rename_asset(
            body.get("kind") or "",
            body.get("name") or "",
            body.get("new_name") or body.get("newName") or "",
            body.get("folder") or None,
        )
        return web.json_response({"ok": True, "item": saved})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


@_route("post", "/lazy_h3/assets/delete")
async def _route_delete(request):
    from aiohttp import web

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        delete_asset(body.get("kind") or "", body.get("name") or "", body.get("folder") or None)
        return web.json_response({"ok": True})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


@_route("post", "/lazy_h3/assets/title")
async def _route_title(request):
    from aiohttp import web

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        saved = set_audio_title(
            body.get("kind") or "",
            body.get("name") or "",
            body.get("title") if body.get("title") is not None else "",
            body.get("folder") or None,
        )
        return web.json_response({"ok": True, "item": saved})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


@_route("post", "/lazy_h3/assets/folder")
async def _route_folder_create(request):
    from aiohttp import web

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        saved = create_asset_folder(body.get("name") or "", body.get("role") or "")
        return web.json_response({"ok": True, "folder": saved})
    except Exception as e:
        log.warning("[LazyH3] 新建资产文件夹失败: %s", e)
        return web.json_response({"ok": False, "error": str(e)}, status=400)


@_route("post", "/lazy_h3/assets/folder/rename")
async def _route_folder_rename(request):
    from aiohttp import web

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        saved = rename_asset_folder(body.get("name") or "", body.get("new_name") or body.get("newName") or "")
        return web.json_response({"ok": True, "folder": saved})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


@_route("post", "/lazy_h3/assets/folder/delete")
async def _route_folder_delete(request):
    from aiohttp import web

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        delete_asset_folder(body.get("name") or "")
        return web.json_response({"ok": True})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


# 模块导入时先挂一次；PromptServer 还没好就等导演台执行时再补
try:
    ensure_asset_dirs()
except Exception:
    pass

try:
    ensure_h3_asset_routes()
except Exception:
    pass
