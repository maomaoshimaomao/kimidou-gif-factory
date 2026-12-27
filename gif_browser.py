#!/usr/bin/env python3
"""Kimidou GIF Browser — Local visual gallery with simple categories & 1-click clipboard copy.

Zero third-party dependencies beyond Python 3.11 stdlib.
Run directly, via `kimidou_cli.py browse`, or double-click `打开GIF图库.bat`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser

REPO_ROOT = Path(__file__).resolve().parent
WORK_DIR = REPO_ROOT / "work"
DEFAULT_PUBLISHED = WORK_DIR / "v24" / "production_batch" / "published.json"
DEFAULT_USER_TAGS = WORK_DIR / "gif_user_tags.json"

CATEGORIES = (
    "炸毛威吓",
    "趣味打斗",
    "表情反应",
    "整活日常",
    "跨物种",
    "萌趣互动",
)


def classify_item(raw_category: str = "", title: str = "", filename: str = "") -> str:
    """Map free-form category/title metadata into 6 clean everyday buckets."""
    text = f"{raw_category} {title} {filename}".lower()
    if any(k in text for k in ("跨物种", "interspecies", "dog_", "狗", "犬", "乌鸦", "鸟", "鼠", "鸡", "鸭", "鹅", "大鹅", "猫狗", "膏药猴", "猴")):
        return "跨物种"
    if any(k in text for k in ("炸毛", "棘背龙", "拱背", "弓背", "蟹步", "螃蟹", "海胆", "蓬松", "哈气", "威吓", "rearing", "飞机耳", "立身", "直立")):
        return "炸毛威吓"
    if any(
        k in text
        for k in (
            "打斗", "互殴", "抱摔", "飞扑", "扑击", "连招", "乱斗", "翻滚", "抱滚",
            "出拳", "出爪", "推落", "对峙", "追逐", "追跑", "duel", "brawl", "pounce",
            "tumble", "grapple", "rolling", "swipe", "slap", "paw_exchange", "fence_bounce",
        )
    ):
        return "趣味打斗"
    if any(
        k in text
        for k in (
            "道具", "整活", "吃播", "肉条", "排骨", "食物", "叼", "外卖", "货架", "袋",
            "纸板", "蓝牙", "电摩", "鬼火", "水柱", "瀑布", "淋", "节拍器", "琴",
            "单杠", "纸片", "棉签", "餐单", "栅门", "货架", "箱", "盖板", "镜子",
            "镜前", "打滑", "巡街", "进食", "啃", "脚", "生姜", "comedy_fail", "comedy_pose",
        )
    ):
        return "整活日常"
    if any(
        k in text
        for k in (
            "表情", "瞪眼", "张嘴", "闭口", "歪头", "惊吓", "起跳", "逃窜", "干呕",
            "臭晕", "凝视", "仰视", "回望", "扭头", "瞥", "眯眼", "龇齿", "吐舌",
            "face", "reaction", "glance", "startle", "comedy_gag", "委屈", "耳螨",
        )
    ):
        return "表情反应"
    return "萌趣互动"


def _dir_from_env_ps1(env_ps1: Path = REPO_ROOT / "KIMIDOU_ENV.ps1") -> Path | None:
    if not env_ps1.is_file():
        return None
    try:
        text = env_ps1.read_text(encoding="utf-8-sig")
    except Exception:
        return None
    m = re.search(r"""\$env:KIMIDOU_GIF_DIR\s*=\s*['"]([^'"]+)['"]""", text)
    if not m:
        return None
    candidate = Path(m.group(1).strip())
    return candidate.resolve() if candidate.is_dir() else None


def _dir_from_published(published_path: Path = DEFAULT_PUBLISHED) -> Path | None:
    rows = _load_json(published_path, [])
    for row in reversed(rows):
        if not isinstance(row, dict):
            continue
        pf = row.get("published_file")
        if pf:
            parent = Path(pf).parent
            if parent.is_dir():
                return parent.resolve()
    return None


def resolve_gif_dir(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    env = os.environ.get("KIMIDOU_GIF_DIR", "").strip()
    if env:
        p = Path(env).resolve()
        if p.is_dir():
            return p
    from_ps1 = _dir_from_env_ps1()
    if from_ps1 is not None:
        return from_ps1
    from_pub = _dir_from_published()
    if from_pub is not None:
        return from_pub
    return (REPO_ROOT / "output_gifs").resolve()


def _load_json(path: Path, default, *, strict: bool = False):
    if not path.is_file():
        return default
    last_err = None
    for attempt in range(4):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.05 * (attempt + 1))
        except Exception as exc:
            if strict:
                raise
            return default
    if strict and last_err is not None:
        raise last_err
    return default


def _save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        for attempt in range(6):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def safe_gif_path(gif_dir: Path, filename: str) -> Path:
    """Resolve a filename strictly inside gif_dir; reject traversal or non-GIFs."""
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise ValueError("Invalid filename")
    candidate = (gif_dir / filename).resolve()
    root = gif_dir.resolve()
    if candidate.parent != root or candidate.suffix.lower() != ".gif" or not candidate.is_file():
        raise FileNotFoundError("GIF not found in library directory")
    return candidate


def load_library_items(
    gif_dir: Path,
    published_path: Path = DEFAULT_PUBLISHED,
    user_tags_path: Path = DEFAULT_USER_TAGS,
) -> dict:
    pub_rows = _load_json(published_path, [])
    by_name = {r.get("filename"): r for r in pub_rows if isinstance(r, dict) and r.get("filename")}
    user_tags = _load_json(user_tags_path, {})
    if not isinstance(user_tags, dict):
        user_tags = {}

    items = []
    disk_files = sorted(gif_dir.glob("*.gif"), key=lambda p: p.name, reverse=True) if gif_dir.is_dir() else []
    for p in disk_files:
        fn = p.name
        meta = by_name.get(fn, {})
        ut = user_tags.get(fn, {}) if isinstance(user_tags.get(fn), dict) else {}
        raw_cat = str(meta.get("category") or "")
        title = str(meta.get("title") or p.stem)
        auto_cat = classify_item(raw_cat, title, fn)
        chosen_cat = ut.get("category") if ut.get("category") in CATEGORIES else auto_cat
        size_bytes = meta.get("gif_bytes") or p.stat().st_size
        pub_date = str(meta.get("published_date") or fn[:10] if len(fn) >= 10 and fn[4:5] == "-" else "")
        publisher = str(meta.get("publisher") or "本地")
        start = meta.get("start")
        end = meta.get("end")
        duration = round(float(end) - float(start), 2) if (start is not None and end is not None) else None
        items.append(
            {
                "filename": fn,
                "url": "/gif/" + urllib.parse.quote(fn),
                "title": title,
                "category": chosen_cat,
                "auto_category": auto_cat,
                "raw_category": raw_cat,
                "publisher": publisher,
                "published_date": pub_date,
                "bvid": str(meta.get("bvid") or ""),
                "source_url": str(meta.get("source_url") or ""),
                "bytes": int(size_bytes),
                "mb": round(int(size_bytes) / (1024 * 1024), 2),
                "frames": meta.get("gif_frames"),
                "duration": duration,
                "favorite": bool(ut.get("favorite", False)),
            }
        )

    cat_counts = Counter(it["category"] for it in items)
    pub_counts = Counter(it["publisher"] for it in items)
    fav_count = sum(1 for it in items if it["favorite"])
    return {
        "gif_dir": str(gif_dir),
        "total": len(items),
        "favorites": fav_count,
        "categories": [{"name": c, "count": cat_counts.get(c, 0)} for c in CATEGORIES],
        "publishers": [{"name": k, "count": v} for k, v in pub_counts.most_common()],
        "items": items,
    }


def copy_gif_file_to_clipboard(path: Path) -> tuple[bool, str]:
    """Place the actual GIF file onto the OS clipboard (Windows Ctrl+V directly into WeChat/QQ/etc.)."""
    sys_name = platform.system().lower()
    if sys_name == "windows":
        env = dict(os.environ)
        env["KIMIDOU_CLIP_PATH"] = str(path)
        ps_cmd = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$c = New-Object System.Collections.Specialized.StringCollection; "
            "[void]$c.Add($env:KIMIDOU_CLIP_PATH); "
            "[System.Windows.Forms.Clipboard]::SetFileDropList($c)"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-STA", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
        )
        if proc.returncode == 0:
            return True, "已复制GIF文件，去微信/QQ聊天框直接 Ctrl+V 发送"
        return False, (proc.stderr or proc.stdout or "SetFileDropList 失败").strip()
    if sys_name == "darwin":
        proc = subprocess.run(
            [
                "osascript",
                "-e",
                "on run argv",
                "-e",
                "set the clipboard to POSIX file (item 1 of argv)",
                "-e",
                "end run",
                "--",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            return True, "已复制GIF文件到剪贴板"
        return False, (proc.stderr or "osascript 失败").strip()
    return False, f"当前系统暂不支持直接复制文件对象，路径：{path}"


def reveal_in_file_manager(path: Path) -> tuple[bool, str]:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        subprocess.Popen(["explorer", f"/select,{path}"])
        return True, "已在资源管理器中定位文件"
    if sys_name == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
        return True, "已在 Finder 中定位文件"
    subprocess.Popen(["xdg-open", str(path.parent)])
    return True, "已打开所在目录"


def open_folder(folder: Path) -> tuple[bool, str]:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        subprocess.Popen(["explorer", str(folder)])
        return True, "已打开GIF目录"
    if sys_name == "darwin":
        subprocess.Popen(["open", str(folder)])
        return True, "已打开GIF目录"
    subprocess.Popen(["xdg-open", str(folder)])
    return True, "已打开GIF目录"


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>基米斗 GIF 选图台</title>
<style>
  :root {
    --bg: #111318;
    --panel: #191d26;
    --panel-2: #222836;
    --border: #2c3345;
    --text: #edf1f7;
    --muted: #93a0b8;
    --accent: #f59e0b;
    --accent-soft: rgba(245, 158, 11, 0.16);
    --green: #22c55e;
    --green-soft: rgba(34, 197, 94, 0.18);
    --card-w: 240px;
  }
  body.light {
    --bg: #f4f5f7;
    --panel: #ffffff;
    --panel-2: #eef1f6;
    --border: #dce2ec;
    --text: #1b2230;
    --muted: #5c687d;
    --accent: #d97706;
    --accent-soft: rgba(217, 119, 6, 0.12);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  header {
    position: sticky;
    top: 0;
    z-index: 30;
    background: color-mix(in srgb, var(--panel) 94%, transparent);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 12px 18px;
  }
  .top-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    justify-content: space-between;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 18px;
  }
  .badge {
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid color-mix(in srgb, var(--accent) 45%, transparent);
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 12px;
    font-weight: 600;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    flex: 1;
    justify-content: flex-end;
  }
  input[type="search"], select {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 7px 12px;
    font-size: 13px;
    outline: none;
  }
  input[type="search"] {
    width: min(290px, 100%);
  }
  input[type="search"]:focus, select:focus {
    border-color: var(--accent);
  }
  .btn {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 7px 12px;
    font-size: 13px;
    cursor: pointer;
    transition: 0.15s ease;
    white-space: nowrap;
  }
  .btn:hover {
    border-color: var(--accent);
    color: var(--accent);
  }
  .btn-primary {
    background: var(--accent);
    color: #111318;
    border-color: var(--accent);
    font-weight: 600;
  }
  .btn-primary:hover {
    filter: brightness(1.08);
    color: #111318;
  }
  .btn-copied {
    background: var(--green-soft) !important;
    color: var(--green) !important;
    border-color: var(--green) !important;
  }
  .cats-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
    align-items: center;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 13px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--text);
    font-size: 13px;
    cursor: pointer;
    user-select: none;
    transition: 0.15s ease;
  }
  .pill:hover { border-color: var(--accent); }
  .pill.active {
    background: var(--accent);
    color: #111318;
    border-color: var(--accent);
    font-weight: 700;
  }
  .pill .cnt {
    font-size: 11px;
    opacity: 0.8;
  }
  main {
    padding: 16px 18px 48px;
  }
  .status-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 12px;
    flex-wrap: wrap;
    gap: 8px;
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(var(--card-w), 1fr));
    gap: 14px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: transform 0.14s ease, border-color 0.14s ease;
  }
  .card:hover {
    transform: translateY(-2px);
    border-color: color-mix(in srgb, var(--accent) 65%, var(--border));
  }
  .thumb-wrap {
    position: relative;
    background: #0a0c10;
    aspect-ratio: 4 / 3;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    cursor: pointer;
  }
  .thumb-wrap img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }
  .cat-tag {
    position: absolute;
    left: 8px;
    top: 8px;
    background: rgba(17, 19, 24, 0.78);
    color: #f8fafc;
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.14);
    backdrop-filter: blur(4px);
  }
  .fav-btn {
    position: absolute;
    right: 8px;
    top: 8px;
    width: 30px;
    height: 30px;
    border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.16);
    background: rgba(17, 19, 24, 0.72);
    color: #cbd5e1;
    cursor: pointer;
    font-size: 15px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .fav-btn.on {
    color: #fbbf24;
    border-color: #fbbf24;
    background: rgba(245, 158, 11, 0.25);
  }
  .card-body {
    padding: 10px 11px 11px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    flex: 1;
  }
  .title {
    font-size: 13px;
    font-weight: 600;
    line-height: 1.35;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 35px;
  }
  .meta {
    font-size: 11px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    gap: 6px;
  }
  .actions {
    display: flex;
    gap: 6px;
    margin-top: auto;
  }
  .actions .btn {
    padding: 6px 8px;
    font-size: 12px;
    flex: 1;
    text-align: center;
  }
  .actions .btn-icon {
    flex: 0 0 auto;
    padding: 6px 9px;
  }
  .empty {
    text-align: center;
    padding: 60px 20px;
    color: var(--muted);
    font-size: 15px;
  }
  /* Lightbox modal */
  .modal-bg {
    position: fixed;
    inset: 0;
    z-index: 60;
    background: rgba(0, 0, 0, 0.8);
    backdrop-filter: blur(6px);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }
  .modal-bg.open { display: flex; }
  .modal {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    max-width: 820px;
    width: 100%;
    max-height: 92vh;
    overflow: auto;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .modal-img-wrap {
    background: #080a0e;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    max-height: 62vh;
    overflow: hidden;
  }
  .modal-img-wrap img {
    max-width: 100%;
    max-height: 62vh;
    object-fit: contain;
  }
  .modal-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .toast {
    position: fixed;
    bottom: 24px;
    left: 50%;
    transform: translateX(-50%) translateY(20px);
    background: #10b981;
    color: #062118;
    font-weight: 700;
    font-size: 13px;
    padding: 10px 18px;
    border-radius: 999px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.45);
    opacity: 0;
    pointer-events: none;
    transition: 0.2s ease;
    z-index: 90;
  }
  .toast.show {
    opacity: 1;
    transform: translateX(-50%) translateY(0);
  }
  .toast.err {
    background: #ef4444;
    color: #fff;
  }
</style>
</head>
<body>
<header>
  <div class="top-row">
    <div class="brand">
      <span>🐱 基米斗 GIF 选图台</span>
      <span class="badge" id="totalBadge">加载中...</span>
    </div>
    <div class="controls">
      <input type="search" id="searchInput" placeholder="搜索标题 / 动作 / 作者 / BV号..." />
      <select id="pubFilter" title="按作者筛选">
        <option value="ALL">全部作者</option>
      </select>
      <select id="sortSelect" title="排序方式">
        <option value="newest">最新优先</option>
        <option value="random">手气随机</option>
        <option value="smallest">体积从小到大</option>
        <option value="largest">体积从大到小</option>
      </select>
      <select id="sizeSelect" title="卡片大小">
        <option value="200">紧凑</option>
        <option value="245" selected>标准</option>
        <option value="320">大图</option>
      </select>
      <button class="btn" id="openDirBtn" title="在资源管理器打开成品目录">📂 打开目录</button>
      <button class="btn" id="refreshBtn" title="重新扫描目录">🔄 刷新</button>
      <button class="btn" id="themeBtn" title="切换深浅色">🌓</button>
    </div>
  </div>
  <div class="cats-row" id="catsRow"></div>
</header>

<main>
  <div class="status-bar">
    <span id="filterSummary">正在加载图库...</span>
    <span>提示：点击「📋 复制GIF」后可直接去微信 / QQ / 飞书按 Ctrl+V 发送；点图可放大并用 ← → 切换</span>
  </div>
  <div class="grid" id="grid"></div>
  <div class="empty" id="emptyState" style="display:none;">没有找到符合条件的 GIF，换个关键词或分类试试～</div>
</main>

<div class="modal-bg" id="modalBg">
  <div class="modal" id="modalBox">
    <div class="modal-row">
      <strong id="mTitle" style="font-size:15px;"></strong>
      <button class="btn" id="mClose">✕ 关闭 (Esc)</button>
    </div>
    <div class="modal-img-wrap"><img id="mImg" src="" alt="" /></div>
    <div class="modal-row" style="font-size:12px; color:var(--muted);">
      <span id="mMeta"></span>
      <label style="display:inline-flex; align-items:center; gap:6px;">
        归类到：
        <select id="mCatSelect"></select>
      </label>
    </div>
    <div class="modal-row">
      <div style="display:flex; gap:8px;">
        <button class="btn" id="mPrev">← 上一张</button>
        <button class="btn" id="mNext">下一张 →</button>
      </div>
      <div style="display:flex; gap:8px; flex-wrap:wrap;">
        <button class="btn" id="mFav">⭐ 收藏</button>
        <button class="btn" id="mReveal">📂 定位文件</button>
        <button class="btn btn-primary" id="mCopy">📋 复制GIF文件 (C)</button>
      </div>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
const CATEGORIES = ["炸毛威吓", "趣味打斗", "表情反应", "整活日常", "跨物种", "萌趣互动"];
let state = {
  items: [],
  filtered: [],
  category: "ALL",
  publisher: "ALL",
  query: "",
  sort: "newest",
  randomSeed: [],
  modalIndex: -1,
};

const $ = (id) => document.getElementById(id);
let toastTimer = null;
function showToast(msg, isErr = false) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.toggle("err", isErr);
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2200);
}

const CSRF_TOKEN = "__KIMIDOU_CSRF_TOKEN__";

async function apiPost(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Kimidou-Token": CSRF_TOKEN,
    },
    body: JSON.stringify(payload || {}),
  });
  return res.json();
}

async function loadData() {
  const res = await fetch("/api/items?_=" + Date.now());
  const data = await res.json();
  state.items = data.items || [];
  state.randomSeed = state.items.map((_, i) => Math.random());
  $("totalBadge").textContent = `${data.total} 条 GIF`;

  // Populate publishers
  const pubSel = $("pubFilter");
  const curPub = state.publisher;
  pubSel.innerHTML = `<option value="ALL">全部作者 (${data.total})</option>`;
  for (const p of data.publishers || []) {
    const opt = document.createElement("option");
    opt.value = p.name;
    opt.textContent = `${p.name} (${p.count})`;
    pubSel.appendChild(opt);
  }
  pubSel.value = curPub;

  // Populate modal category select
  const mCat = $("mCatSelect");
  mCat.innerHTML = CATEGORIES.map((c) => `<option value="${c}">${c}</option>`).join("");

  renderPills();
  applyFilter();
}

function renderPills() {
  const counts = {};
  let favCount = 0;
  for (const it of state.items) {
    counts[it.category] = (counts[it.category] || 0) + 1;
    if (it.favorite) favCount++;
  }
  const pills = [
    { key: "ALL", label: "全部", count: state.items.length },
    { key: "FAV", label: "⭐ 收藏", count: favCount },
    ...CATEGORIES.map((c) => ({ key: c, label: c, count: counts[c] || 0 })),
  ];
  const row = $("catsRow");
  row.innerHTML = "";
  for (const p of pills) {
    const btn = document.createElement("button");
    btn.className = "pill" + (state.category === p.key ? " active" : "");
    btn.innerHTML = `<span>${p.label}</span><span class="cnt">${p.count}</span>`;
    btn.onclick = () => {
      state.category = p.key;
      renderPills();
      applyFilter();
    };
    row.appendChild(btn);
  }
}

function applyFilter() {
  const q = state.query.trim().toLowerCase();
  let list = state.items.map((item, idx) => ({ item, idx })).filter(({ item }) => {
    if (state.category === "FAV" && !item.favorite) return false;
    if (state.category !== "ALL" && state.category !== "FAV" && item.category !== state.category) return false;
    if (state.publisher !== "ALL" && item.publisher !== state.publisher) return false;
    if (q) {
      const hay = `${item.title} ${item.raw_category} ${item.category} ${item.publisher} ${item.bvid} ${item.filename}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (state.sort === "newest") {
    list.sort((a, b) => (b.item.published_date + b.item.filename).localeCompare(a.item.published_date + a.item.filename));
  } else if (state.sort === "smallest") {
    list.sort((a, b) => a.item.bytes - b.item.bytes);
  } else if (state.sort === "largest") {
    list.sort((a, b) => b.item.bytes - a.item.bytes);
  } else if (state.sort === "random") {
    list.sort((a, b) => state.randomSeed[a.idx] - state.randomSeed[b.idx]);
  }

  state.filtered = list.map((x) => x.item);
  $("filterSummary").textContent = `当前显示 ${state.filtered.length} / ${state.items.length} 条`;
  renderGrid();
}

function renderGrid() {
  const grid = $("grid");
  grid.innerHTML = "";
  $("emptyState").style.display = state.filtered.length ? "none" : "block";
  const frag = document.createDocumentFragment();
  state.filtered.forEach((item, idx) => {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <div class="thumb-wrap">
        <img src="${item.url}" alt="${escapeHtml(item.title)}" loading="lazy" decoding="async" />
        <span class="cat-tag">${escapeHtml(item.category)}</span>
        <button class="fav-btn ${item.favorite ? "on" : ""}" title="收藏/取消收藏">${item.favorite ? "★" : "☆"}</button>
      </div>
      <div class="card-body">
        <div class="title" title="${escapeHtml(item.title)}">${escapeHtml(item.title)}</div>
        <div class="meta">
          <span>${escapeHtml(item.publisher)} · ${escapeHtml(item.published_date || "-")}</span>
          <span>${item.mb.toFixed(2)} MB</span>
        </div>
        <div class="actions">
          <button class="btn btn-primary copy-btn">📋 复制GIF</button>
          <button class="btn btn-icon reveal-btn" title="在资源管理器中定位文件">📂</button>
        </div>
      </div>
    `;
    card.querySelector(".thumb-wrap").onclick = (e) => {
      if (e.target.closest(".fav-btn")) return;
      openModal(idx);
    };
    card.querySelector(".fav-btn").onclick = async (e) => {
      e.stopPropagation();
      await toggleFavorite(item);
    };
    const copyBtn = card.querySelector(".copy-btn");
    copyBtn.onclick = async () => {
      await copyGif(item.filename, copyBtn);
    };
    card.querySelector(".reveal-btn").onclick = async () => {
      const r = await apiPost("/api/reveal", { filename: item.filename });
      showToast(r.message || "已定位文件", !r.ok);
    };
    frag.appendChild(card);
  });
  grid.appendChild(frag);
}

function escapeHtml(s) {
  return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function copyGif(filename, btnEl = null) {
  const r = await apiPost("/api/copy", { filename });
  if (r.ok) {
    showToast(r.message || "已复制GIF文件，去聊天框 Ctrl+V");
    if (btnEl) {
      const old = btnEl.textContent;
      btnEl.textContent = "✅ 已复制";
      btnEl.classList.add("btn-copied");
      setTimeout(() => {
        btnEl.textContent = old;
        btnEl.classList.remove("btn-copied");
      }, 1400);
    }
  } else {
    showToast(r.message || "复制失败", true);
  }
}

async function toggleFavorite(item) {
  const next = !item.favorite;
  const r = await apiPost("/api/meta", { filename: item.filename, favorite: next });
  if (r.ok) {
    item.favorite = next;
    renderPills();
    applyFilter();
    if (state.modalIndex >= 0 && state.filtered[state.modalIndex]?.filename === item.filename) {
      updateModal();
    }
  }
}

function openModal(idx) {
  state.modalIndex = idx;
  $("modalBg").classList.add("open");
  updateModal();
}

function closeModal() {
  state.modalIndex = -1;
  $("modalBg").classList.remove("open");
}

function updateModal() {
  const item = state.filtered[state.modalIndex];
  if (!item) return closeModal();
  $("mTitle").textContent = item.title;
  $("mImg").src = item.url;
  const parts = [
    item.publisher,
    item.published_date,
    `${item.mb.toFixed(2)} MB`,
    item.frames ? `${item.frames} 帧` : null,
    item.duration ? `${item.duration}s` : null,
    item.bvid || null,
  ].filter(Boolean);
  $("mMeta").textContent = parts.join(" · ");
  $("mCatSelect").value = item.category;
  $("mFav").textContent = item.favorite ? "★ 已收藏" : "☆ 收藏";
}

$("mClose").onclick = closeModal;
$("modalBg").onclick = (e) => { if (e.target === $("modalBg")) closeModal(); };
$("mPrev").onclick = () => {
  if (!state.filtered.length) return;
  state.modalIndex = (state.modalIndex - 1 + state.filtered.length) % state.filtered.length;
  updateModal();
};
$("mNext").onclick = () => {
  if (!state.filtered.length) return;
  state.modalIndex = (state.modalIndex + 1) % state.filtered.length;
  updateModal();
};
$("mCopy").onclick = () => {
  const item = state.filtered[state.modalIndex];
  if (item) copyGif(item.filename, $("mCopy"));
};
$("mReveal").onclick = async () => {
  const item = state.filtered[state.modalIndex];
  if (!item) return;
  const r = await apiPost("/api/reveal", { filename: item.filename });
  showToast(r.message || "已定位文件", !r.ok);
};
$("mFav").onclick = () => {
  const item = state.filtered[state.modalIndex];
  if (item) toggleFavorite(item);
};
$("mCatSelect").onchange = async (e) => {
  const item = state.filtered[state.modalIndex];
  if (!item) return;
  const newCat = e.target.value;
  const r = await apiPost("/api/meta", { filename: item.filename, category: newCat });
  if (r.ok) {
    item.category = newCat;
    showToast(`已归类到「${newCat}」`);
    renderPills();
    applyFilter();
  }
};

document.addEventListener("keydown", (e) => {
  if (!$("modalBg").classList.contains("open")) return;
  if (e.key === "Escape") closeModal();
  else if (e.key === "ArrowLeft") $("mPrev").click();
  else if (e.key === "ArrowRight") $("mNext").click();
  else if (e.key.toLowerCase() === "c" && !e.ctrlKey && !e.metaKey) $("mCopy").click();
});

$("searchInput").oninput = (e) => {
  state.query = e.target.value;
  applyFilter();
};
$("pubFilter").onchange = (e) => {
  state.publisher = e.target.value;
  applyFilter();
};
$("sortSelect").onchange = (e) => {
  state.sort = e.target.value;
  if (state.sort === "random") {
    state.randomSeed = state.items.map(() => Math.random());
  }
  applyFilter();
};
$("sizeSelect").onchange = (e) => {
  document.documentElement.style.setProperty("--card-w", e.target.value + "px");
};
$("openDirBtn").onclick = async () => {
  const r = await apiPost("/api/open-dir", {});
  showToast(r.message || "已打开目录", !r.ok);
};
$("refreshBtn").onclick = async () => {
  await loadData();
  showToast("已刷新图库");
};
$("themeBtn").onclick = () => {
  document.body.classList.toggle("light");
  localStorage.setItem("kimidou_theme", document.body.classList.contains("light") ? "light" : "dark");
};
if (localStorage.getItem("kimidou_theme") === "light") {
  document.body.classList.add("light");
}

loadData();
</script>
</body>
</html>
"""


def create_server(
    gif_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    published_path: Path = DEFAULT_PUBLISHED,
    user_tags_path: Path = DEFAULT_USER_TAGS,
) -> ThreadingHTTPServer:
    root_dir = Path(gif_dir).resolve()
    pub_path = Path(published_path).resolve()
    tags_path = Path(user_tags_path).resolve()
    csrf_token = secrets.token_urlsafe(32)
    tags_lock = threading.Lock()
    action_lock = threading.Lock()
    last_spawn_ts = [0.0]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _allowed_hosts(self) -> set[str]:
            bound_port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{bound_port}", f"localhost:{bound_port}", f"[::1]:{bound_port}"}
            if host:
                hosts.add(f"{host}:{bound_port}")
            return hosts

        def _check_host(self) -> bool:
            req_host = (self.headers.get("Host") or "").strip().lower()
            return req_host in {h.lower() for h in self._allowed_hosts()}

        def _check_post_security(self) -> tuple[bool, str]:
            if not self._check_host():
                return False, "Forbidden Host header"
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_site and sec_site not in ("same-origin", "none"):
                return False, "Cross-site request blocked"
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin:
                allowed_origins = {f"http://{h.lower()}" for h in self._allowed_hosts()}
                if origin not in allowed_origins:
                    return False, "Forbidden Origin header"
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                return False, "Content-Type must be application/json"
            token = (self.headers.get("X-Kimidou-Token") or "").strip()
            if not token or not secrets.compare_digest(token, csrf_token):
                return False, "Missing or invalid CSRF token"
            return True, ""

        def _send_json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            if not self._check_host():
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden Host")
                return
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path in ("/", "/index.html"):
                body = INDEX_HTML.replace("__KIMIDOU_CSRF_TOKEN__", csrf_token).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Frame-Options", "DENY")
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/items":
                with tags_lock:
                    payload = load_library_items(root_dir, pub_path, tags_path)
                self._send_json(payload)
                return

            if parsed.path.startswith("/gif/"):
                fn = urllib.parse.unquote(parsed.path[len("/gif/") :])
                try:
                    p = safe_gif_path(root_dir, fn)
                except (ValueError, FileNotFoundError):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                data = p.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/gif")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            ok_sec, err_msg = self._check_post_security()
            if not ok_sec:
                self._send_json({"ok": False, "message": err_msg}, HTTPStatus.FORBIDDEN)
                return
            parsed = urllib.parse.urlsplit(self.path)
            try:
                body = self._read_json()
                if not isinstance(body, dict):
                    raise ValueError("JSON object required")
            except Exception:
                self._send_json({"ok": False, "message": "Invalid JSON"}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/copy":
                fn = str(body.get("filename") or "")
                try:
                    p = safe_gif_path(root_dir, fn)
                except (ValueError, FileNotFoundError) as exc:
                    self._send_json({"ok": False, "message": str(exc)}, HTTPStatus.NOT_FOUND)
                    return
                with action_lock:
                    ok, msg = copy_gif_file_to_clipboard(p)
                self._send_json({"ok": ok, "message": msg})
                return

            if parsed.path == "/api/reveal":
                fn = str(body.get("filename") or "")
                try:
                    p = safe_gif_path(root_dir, fn)
                except (ValueError, FileNotFoundError) as exc:
                    self._send_json({"ok": False, "message": str(exc)}, HTTPStatus.NOT_FOUND)
                    return
                with action_lock:
                    now = time.monotonic()
                    if now - last_spawn_ts[0] < 0.35:
                        self._send_json({"ok": False, "message": "操作过快，请稍后再试"}, HTTPStatus.TOO_MANY_REQUESTS)
                        return
                    last_spawn_ts[0] = now
                    ok, msg = reveal_in_file_manager(p)
                self._send_json({"ok": ok, "message": msg})
                return

            if parsed.path == "/api/open-dir":
                with action_lock:
                    now = time.monotonic()
                    if now - last_spawn_ts[0] < 0.35:
                        self._send_json({"ok": False, "message": "操作过快，请稍后再试"}, HTTPStatus.TOO_MANY_REQUESTS)
                        return
                    last_spawn_ts[0] = now
                    ok, msg = open_folder(root_dir)
                self._send_json({"ok": ok, "message": msg})
                return

            if parsed.path == "/api/meta":
                fn = str(body.get("filename") or "")
                try:
                    safe_gif_path(root_dir, fn)
                except (ValueError, FileNotFoundError) as exc:
                    self._send_json({"ok": False, "message": str(exc)}, HTTPStatus.NOT_FOUND)
                    return
                if "category" in body and str(body["category"]) not in CATEGORIES:
                    self._send_json({"ok": False, "message": "Unsupported category"}, HTTPStatus.BAD_REQUEST)
                    return
                with tags_lock:
                    try:
                        tags = _load_json(tags_path, {}, strict=True)
                    except Exception:
                        self._send_json(
                            {"ok": False, "message": "标签文件读取失败，已拒绝覆写以保护现有标签"},
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                        return
                    if not isinstance(tags, dict):
                        self._send_json(
                            {"ok": False, "message": "标签文件格式异常，已拒绝覆写以保护现有标签"},
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                        return
                    rec = dict(tags.get(fn)) if isinstance(tags.get(fn), dict) else {}
                    if "category" in body:
                        rec["category"] = str(body["category"])
                    if "favorite" in body:
                        rec["favorite"] = bool(body["favorite"])
                    tags[fn] = rec
                    _save_json(tags_path, tags)
                self._send_json({"ok": True, "filename": fn, "meta": rec})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.csrf_token = csrf_token
    return srv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the local visual Kimidou GIF browser.")
    parser.add_argument("--dir", dest="gif_dir", default=None, help="GIF folder (defaults to KIMIDOU_GIF_DIR or ./output_gifs)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind (0 for auto)")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the system browser")
    args = parser.parse_args(argv)

    gdir = resolve_gif_dir(args.gif_dir)
    try:
        server = create_server(gdir, host=args.host, port=args.port)
    except OSError:
        server = create_server(gdir, host=args.host, port=0)

    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/"
    print(f"Kimidou GIF Browser running at {url}", flush=True)
    print(f"Library folder: {gdir}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
