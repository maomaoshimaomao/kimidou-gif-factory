"""Generate a self-contained local interactive HTML curation gallery for all published GIFs."""
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
WORKFLOW_ROOT = BASE.parents[2]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from apply_length_revision import FINAL, read

OUT_HTML = WORKFLOW_ROOT / "review_gallery.html"
OUT_AUDIT_JSON = BASE / "cull_hold" / "gallery_prescreen_156.json"

R21_24_PLAIN_GRAPPLE = {
    "BV1AZpN6EESG",
    "BV1Cdkbz2EtX",
    "BV1AHCNz1ENh",
    "BV1A9kSzBEj7",
    "BV1p8yBzGExS",
    "BV1VSyBzbEjX",
    "BV1drsc68E6q",
    "BV1A2WN6SE6Y",
    "BV1pm1az8Ej1",
    "BV1NiHa6sEKq",
    "BV1YWsa6VEHB",
    "BV1jSsz6zEQW",
}

SPECIAL_MEME_KEYWORDS = (
    "鸡", "狗", "鼠", "玩具", "熊", "镜", "纸片", "挡风", "车", "铁丝网",
    "蒲公英", "勾拳", "巴掌", "拍地", "瞪眼", "歪头", "炸毛", "表情",
    "弓背", "偷看", "瞥镜头", "桌下", "0帧", "跨物种", "windshield",
    "fence", "swipe_slap", "interspecies", "pounce_jab", "pounce_slam",
)

BORING_WALK_KEYWORDS = (
    "慢走", "缓慢", "迈步", "走路", "转身", "舔毛", "静坐", "趴卧",
    "headlift", "抬头", "站稳",
)

GENERIC_GRAPPLE_KEYWORDS = (
    "抱滚", "抱摔", "缠斗", "互殴", "滚地", "翻滚", "rolling", "tumble_grapple",
    "pounce_tumble", "rooftop_tumble",
)


def _measure_gif(path: Path):
    with Image.open(path) as im:
        w, h = im.size
        nf = im.n_frames
        durs = []
        sample_idxs = sorted({0, nf // 2, max(0, nf - 1)})
        laps = []
        for i in range(nf):
            im.seek(i)
            durs.append(int(im.info.get("duration", 0)))
            if i in sample_idxs:
                rgb = np.asarray(im.convert("RGB"))
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                if w != 360 and w > 0:
                    nh = max(16, round(h * 360 / w))
                    gray = cv2.resize(gray, (360, nh), interpolation=cv2.INTER_AREA)
                laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    tot_ms = sum(durs)
    eff_fps = (nf / (tot_ms / 1000.0)) if tot_ms > 0 else 0.0
    max_hold = max(durs) if durs else 0
    sharpness = float(np.median(laps)) if laps else 0.0
    return dict(
        w=w,
        h=h,
        area=w * h,
        frames=nf,
        tot_s=round(tot_ms / 1000.0, 2),
        eff_fps=round(eff_fps, 1),
        max_hold=max_hold,
        sharpness=round(sharpness, 1),
    )


def _classify(item, r21_24_names):
    flags = []
    score = 0  # higher = stronger cull recommendation

    text = f"{item['category']} {item['title']} {item['review']}"
    has_special = any(k in text for k in SPECIAL_MEME_KEYWORDS)

    if item["dur"] < 1.50:
        flags.append("动作过短(<1.5s)")
        score += 3
    elif item["dur"] < 1.80:
        flags.append("偏短(1.5-1.8s)")
        score += 1

    if item["mib"] < 1.40:
        flags.append("早期过小(<1.4MB)")
        score += 3
    elif item["mib"] < 2.00:
        flags.append("体积偏小(<2MB)")
        score += 1

    if item["w"] < 340:
        flags.append(f"分辨率小({item['w']}w)")
        score += 2
    elif item["w"] < 360:
        flags.append(f"偏窄({item['w']}w)")
        score += 1

    if item["sharpness"] < 65:
        flags.append(f"画面偏糊(锐度{int(item['sharpness'])})")
        score += 3
    elif item["sharpness"] < 110:
        flags.append(f"略软(锐度{int(item['sharpness'])})")
        score += 1

    if item["max_hold"] >= 180 or item["eff_fps"] < 10.0:
        flags.append(f"帧间隔偏卡({item['max_hold']}ms)")
        score += 3
    if item["area"] > 360_000:
        flags.append(f"高像素易卡({item['w']}x{item['h']})")
        score += 2

    if any(k in item["category"] for k in BORING_WALK_KEYWORDS) and not has_special:
        flags.append("疑似慢走/平淡")
        score += 2

    if item["bvid"] in R21_24_PLAIN_GRAPPLE:
        flags.append("普通双猫缠斗")
        score += 3
    elif any(k in item["category"] for k in GENERIC_GRAPPLE_KEYWORDS) and not has_special:
        flags.append("疑似普通缠斗")
        score += 1

    if score >= 3:
        tier = "cull"
    elif score >= 1:
        tier = "review"
    else:
        tier = "keep"

    default_reason = "；".join(flags) if flags else "不够有趣"
    return tier, score, flags, default_reason


def _to_file_url(path: Path) -> str:
    posix = path.resolve().as_posix()
    # Keep drive letter colon (C:) unescaped while escaping spaces/Chinese
    if len(posix) >= 2 and posix[1] == ":":
        return "file:///" + posix[:2] + quote(posix[2:], safe="/")
    return "file:///" + quote(posix, safe="/")


def build():
    pub = read(BASE / "published.json")
    cov = read(BASE / "coverage.json")

    r21_24_names = set()
    for rn in (21, 22, 23, 24):
        r21_24_names.update(cov.get(f"round{rn}_filenames", []))

    cards = []
    for row in pub:
        p = FINAL / row["filename"]
        m = _measure_gif(p)
        item = dict(
            filename=row["filename"],
            bvid=row["bvid"],
            date=row.get("published_date", ""),
            publisher=row.get("publisher", ""),
            title=row.get("title", ""),
            category=row.get("category", ""),
            review=row.get("output_review", ""),
            dur=round(row["end"] - row["start"], 2),
            mib=round(row["gif_bytes"] / 1048576, 2),
            batch="R21-24" if row["filename"] in r21_24_names else "历史137",
            src=_to_file_url(p),
            **m,
        )
        tier, score, flags, default_reason = _classify(item, r21_24_names)
        item.update(tier=tier, cull_score=score, flags=flags, default_reason=default_reason)
        cards.append(item)

    cards.sort(key=lambda x: (-x["cull_score"], x["sharpness"], x["mib"], x["filename"]))

    OUT_AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT_JSON.write_text(json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")

    counts = {
        "all": len(cards),
        "cull": sum(c["tier"] == "cull" for c in cards),
        "review": sum(c["tier"] == "review" for c in cards),
        "keep": sum(c["tier"] == "keep" for c in cards),
        "r21_24": sum(c["batch"] == "R21-24" for c in cards),
        "hist": sum(c["batch"] == "历史137" for c in cards),
        "laowu": sum(c["publisher"] == "老吴TV" for c in cards),
        "qingjiao": sum(c["publisher"] == "青椒基米斗" for c in cards),
    }

    cards_json = json.dumps(cards, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>基米斗 GIF 精选审片画廊（{counts['all']} 条）</title>
<style>
  :root {{
    --bg: #0f1117;
    --panel: #171a23;
    --card: #1d212d;
    --border: #2c3244;
    --text: #eef1f7;
    --muted: #9aa4b8;
    --red: #ff5c6c;
    --red-bg: rgba(255, 92, 108, 0.16);
    --amber: #ffb84d;
    --amber-bg: rgba(255, 184, 77, 0.14);
    --green: #4cd98c;
    --green-bg: rgba(76, 217, 140, 0.13);
    --blue: #5ca8ff;
    --col-min: 270px;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0 0 84px 0;
    background: var(--bg); color: var(--text);
    font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
  }}
  header {{
    position: sticky; top: 0; z-index: 50;
    background: rgba(15, 17, 23, 0.94); backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 12px 18px;
  }}
  .top-row {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    margin-bottom: 10px;
  }}
  h1 {{ margin: 0; font-size: 18px; font-weight: 700; letter-spacing: 0.2px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  input[type="search"], select {{
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 13px; outline: none;
  }}
  input[type="search"]:focus, select:focus {{ border-color: var(--blue); }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .pill {{
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    border-radius: 999px; padding: 5px 12px; font-size: 12.5px; cursor: pointer;
    transition: all 0.12s ease; user-select: none;
  }}
  .pill:hover {{ border-color: var(--blue); color: var(--text); }}
  .pill.active {{ background: var(--blue); color: #09111f; border-color: var(--blue); font-weight: 700; }}
  .pill.cull.active {{ background: var(--red); border-color: var(--red); color: #fff; }}
  .pill.review.active {{ background: var(--amber); border-color: var(--amber); color: #191206; }}
  .pill.keep.active {{ background: var(--green); border-color: var(--green); color: #062113; }}
  .btn {{
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; font-size: 12.5px; cursor: pointer; font-weight: 600;
  }}
  .btn:hover {{ border-color: var(--blue); }}
  .btn-danger {{ background: var(--red); border-color: var(--red); color: #fff; }}
  .btn-danger:hover {{ opacity: 0.92; }}
  .btn-primary {{ background: var(--blue); border-color: var(--blue); color: #09111f; }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(var(--col-min), 1fr));
    gap: 14px; padding: 16px 18px;
  }}
  .card {{
    background: var(--card); border: 2px solid var(--border); border-radius: 12px;
    overflow: hidden; display: flex; flex-direction: column;
    transition: transform 0.12s ease, border-color 0.12s ease, box-shadow 0.12s ease;
  }}
  .card:hover {{ border-color: #4a5578; }}
  .card.selected {{
    border-color: var(--red);
    box-shadow: 0 0 0 2px rgba(255, 92, 108, 0.35);
    background: #271a20;
  }}
  .thumb-wrap {{
    position: relative; background: #090b10; cursor: pointer;
    aspect-ratio: 4 / 3; display: flex; align-items: center; justify-content: center;
    overflow: hidden;
  }}
  .thumb-wrap img {{
    max-width: 100%; max-height: 100%; object-fit: contain; display: block;
  }}
  .tier-badge {{
    position: absolute; top: 8px; left: 8px; padding: 2px 8px; border-radius: 999px;
    font-size: 11px; font-weight: 700; backdrop-filter: blur(4px);
  }}
  .tier-cull {{ background: rgba(255, 92, 108, 0.9); color: #fff; }}
  .tier-review {{ background: rgba(255, 184, 77, 0.92); color: #1a1204; }}
  .tier-keep {{ background: rgba(76, 217, 140, 0.88); color: #052012; }}
  .sel-overlay {{
    position: absolute; top: 8px; right: 8px; padding: 3px 9px; border-radius: 999px;
    font-size: 11.5px; font-weight: 800; background: var(--red); color: #fff;
    display: none;
  }}
  .card.selected .sel-overlay {{ display: inline-block; }}
  .meta {{ padding: 10px 11px; display: flex; flex-direction: column; gap: 6px; flex: 1; }}
  .meta-head {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 11.5px; color: var(--muted); }}
  .batch-tag {{
    padding: 1px 6px; border-radius: 5px; font-size: 11px; font-weight: 600;
    background: #283047; color: #c9d6ff;
  }}
  .batch-tag.qj {{ background: #223d34; color: #8af0c4; }}
  .fname {{ font-size: 12px; font-weight: 700; color: var(--text); word-break: break-all; line-height: 1.3; }}
  .sub {{ font-size: 11.5px; color: var(--muted); line-height: 1.35; }}
  .flags {{ display: flex; flex-wrap: wrap; gap: 4px; }}
  .flag {{
    font-size: 10.5px; padding: 2px 6px; border-radius: 5px;
    background: var(--red-bg); color: #ff99a3; border: 1px solid rgba(255,92,108,0.28);
  }}
  .reasons {{
    display: flex; flex-wrap: wrap; gap: 4px; margin-top: auto; padding-top: 6px;
    border-top: 1px dashed var(--border);
  }}
  .rchip {{
    font-size: 11px; padding: 2px 7px; border-radius: 6px; cursor: pointer;
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    user-select: none;
  }}
  .rchip:hover {{ border-color: var(--red); color: var(--text); }}
  .rchip.on {{ background: var(--red); color: #fff; border-color: var(--red); font-weight: 700; }}
  footer {{
    position: fixed; bottom: 0; left: 0; right: 0; z-index: 60;
    background: rgba(15, 17, 23, 0.96); backdrop-filter: blur(10px);
    border-top: 1px solid var(--border);
    padding: 12px 18px; display: flex; flex-wrap: wrap; gap: 10px;
    align-items: center; justify-content: space-between;
  }}
  .stat-bar {{ font-size: 13.5px; font-weight: 600; }}
  .stat-bar b {{ color: var(--red); font-size: 15px; }}
  .modal-bg {{
    position: fixed; inset: 0; background: rgba(0,0,0,0.72); z-index: 100;
    display: none; align-items: center; justify-content: center; padding: 20px;
  }}
  .modal-bg.open {{ display: flex; }}
  .modal {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    width: min(760px, 96vw); max-height: 85vh; display: flex; flex-direction: column;
    padding: 16px; gap: 10px;
  }}
  .modal textarea {{
    width: 100%; height: 340px; background: #0c0e14; color: #c7f3d5;
    border: 1px solid var(--border); border-radius: 8px; padding: 10px;
    font-family: Consolas, monospace; font-size: 12px; resize: vertical;
  }}
  .toast {{
    position: fixed; bottom: 72px; right: 20px; z-index: 120;
    background: var(--green); color: #052012; font-weight: 700;
    padding: 8px 14px; border-radius: 8px; font-size: 13px;
    opacity: 0; pointer-events: none; transition: opacity 0.2s ease;
  }}
  .toast.show {{ opacity: 1; }}
</style>
</head>
<body>
<header>
  <div class="top-row">
    <h1>🐾 基米斗 GIF 审片画廊（当前正式库 {counts['all']} 条 · 点击卡片直接勾选淘汰）</h1>
    <div class="controls">
      <input id="search" type="search" placeholder="搜索文件名 / BV / 标题 / 动作..." />
      <select id="sort">
        <option value="cull_desc">排序：AI 建议淘汰优先</option>
        <option value="sharp_asc">排序：锐度从低到高（先看最糊）</option>
        <option value="dur_asc">排序：时长从短到长</option>
        <option value="mib_asc">排序：体积从小到大</option>
        <option value="date_desc">排序：日期从新到旧</option>
      </select>
      <select id="size">
        <option value="270px">卡片：中</option>
        <option value="210px">卡片：小（一屏看更多）</option>
        <option value="360px">卡片：大（看细节）</option>
      </select>
      <button class="btn" id="btnSelectVisibleCull">全选当前筛选的 AI建议淘汰</button>
      <button class="btn" id="btnClear">清空勾选</button>
    </div>
  </div>
  <div class="pills" id="filters">
    <button class="pill active" data-filter="all">全部 ({counts['all']})</button>
    <button class="pill cull" data-filter="cull">🔴 AI建议淘汰 ({counts['cull']})</button>
    <button class="pill review" data-filter="review">🟡 边缘待核 ({counts['review']})</button>
    <button class="pill keep" data-filter="keep">🟢 精品候选 ({counts['keep']})</button>
    <button class="pill" data-filter="r21_24">第21–24轮 ({counts['r21_24']})</button>
    <button class="pill" data-filter="hist">历史137条 ({counts['hist']})</button>
    <button class="pill" data-filter="laowu">老吴TV ({counts['laowu']})</button>
    <button class="pill" data-filter="qingjiao">青椒基米斗 ({counts['qingjiao']})</button>
    <button class="pill cull" data-filter="selected" id="pillSelected">🗑️ 已勾选淘汰 (0)</button>
  </div>
</header>

<main class="grid" id="grid"></main>

<footer>
  <div class="stat-bar" id="statBar">已勾选淘汰 <b>0</b> 条 · 保留 {counts['all']} 条（移入 quality_hold 暂存，随时可撤回）</div>
  <div class="controls">
    <button class="btn" id="btnPreview">👁️ 预览清单 JSON</button>
    <button class="btn btn-primary" id="btnCopy">📋 复制淘汰清单（直接粘给 Gemini）</button>
    <button class="btn btn-danger" id="btnDownload">💾 下载 cull_list.json</button>
  </div>
</footer>

<div class="modal-bg" id="modalBg">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <strong>淘汰清单 JSON（可直接复制发给 Gemini，或保存为 cull_list.json）</strong>
      <button class="btn" id="btnCloseModal">关闭</button>
    </div>
    <textarea id="modalText" readonly></textarea>
    <div style="display:flex;gap:8px;justify-content:flex-end;">
      <button class="btn btn-primary" id="btnModalCopy">复制内容</button>
    </div>
  </div>
</div>
<div class="toast" id="toast">已复制到剪贴板！</div>

<script>
const CARDS = {cards_json};
const REASONS = ["糊", "卡", "过短", "动作不全", "慢走无聊", "普通缠斗", "不够有趣"];
const STORAGE_KEY = "kimidou_cull_selection_v1";

let selected = {{}};
try {{
  const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
  if (saved && typeof saved === "object") selected = saved;
}} catch (e) {{}}

// Remove stale keys not in current CARDS
const validNames = new Set(CARDS.map(c => c.filename));
for (const k of Object.keys(selected)) {{
  if (!validNames.has(k)) delete selected[k];
}}

let currentFilter = "all";
let currentSort = "cull_desc";
let searchQuery = "";

function persist() {{
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(selected)); }} catch (e) {{}}
}}

function showToast(msg) {{
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2000);
}}

function filteredCards() {{
  const q = searchQuery.trim().toLowerCase();
  let list = CARDS.filter(c => {{
    if (currentFilter === "cull" && c.tier !== "cull") return false;
    if (currentFilter === "review" && c.tier !== "review") return false;
    if (currentFilter === "keep" && c.tier !== "keep") return false;
    if (currentFilter === "r21_24" && c.batch !== "R21-24") return false;
    if (currentFilter === "hist" && c.batch !== "历史137") return false;
    if (currentFilter === "laowu" && c.publisher !== "老吴TV") return false;
    if (currentFilter === "qingjiao" && c.publisher !== "青椒基米斗") return false;
    if (currentFilter === "selected" && !selected[c.filename]) return false;
    if (q) {{
      const hay = (c.filename + " " + c.title + " " + c.category + " " + c.flags.join(" ")).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
  list.sort((a, b) => {{
    if (currentSort === "cull_desc") return (b.cull_score - a.cull_score) || (a.sharpness - b.sharpness) || (a.mib - b.mib);
    if (currentSort === "sharp_asc") return (a.sharpness - b.sharpness) || (a.mib - b.mib);
    if (currentSort === "dur_asc") return (a.dur - b.dur) || (a.mib - b.mib);
    if (currentSort === "mib_asc") return (a.mib - b.mib) || (a.dur - b.dur);
    if (currentSort === "date_desc") return b.filename.localeCompare(a.filename);
    return 0;
  }});
  return list;
}}

function updateStats() {{
  const n = Object.keys(selected).length;
  document.getElementById("pillSelected").textContent = `🗑️ 已勾选淘汰 (${{n}})`;
  document.getElementById("statBar").innerHTML =
    `已勾选淘汰 <b>${{n}}</b> 条 · 保留 ${{CARDS.length - n}} 条（移入 quality_hold 暂存，随时可撤回）`;
}}

function toggleCard(cardObj, cardEl) {{
  const fn = cardObj.filename;
  if (selected[fn]) {{
    delete selected[fn];
  }} else {{
    selected[fn] = cardObj.default_reason || "不够有趣";
  }}
  persist();
  syncCardEl(cardObj, cardEl);
  updateStats();
  if (currentFilter === "selected") render();
}}

function toggleReason(cardObj, reason, cardEl) {{
  const fn = cardObj.filename;
  if (!selected[fn]) {{
    selected[fn] = reason;
  }} else {{
    const parts = selected[fn].split("；").map(s => s.trim()).filter(Boolean);
    const idx = parts.indexOf(reason);
    if (idx >= 0) {{
      parts.splice(idx, 1);
      if (parts.length === 0) delete selected[fn];
      else selected[fn] = parts.join("；");
    }} else {{
      // Replace default auto-reason on first manual click if not in REASONS
      const manualOnly = parts.filter(p => REASONS.includes(p));
      manualOnly.push(reason);
      selected[fn] = manualOnly.join("；");
    }}
  }}
  persist();
  syncCardEl(cardObj, cardEl);
  updateStats();
}}

function syncCardEl(c, el) {{
  const val = selected[c.filename];
  el.classList.toggle("selected", Boolean(val));
  const activeParts = val ? val.split("；").map(s => s.trim()) : [];
  el.querySelectorAll(".rchip").forEach(ch => {{
    ch.classList.toggle("on", activeParts.includes(ch.dataset.r));
  }});
}}

function render() {{
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  const list = filteredCards();
  const frag = document.createDocumentFragment();
  for (const c of list) {{
    const el = document.createElement("div");
    el.className = "card" + (selected[c.filename] ? " selected" : "");
    const tierText = c.tier === "cull" ? "AI 建议淘汰" : (c.tier === "review" ? "边缘待核" : "精品候选");
    const tierCls = c.tier === "cull" ? "tier-cull" : (c.tier === "review" ? "tier-review" : "tier-keep");
    const pubCls = c.publisher === "青椒基米斗" ? "batch-tag qj" : "batch-tag";
    const flagsHtml = c.flags.map(f => `<span class="flag">${{f}}</span>`).join("");
    const reasonsHtml = REASONS.map(r => `<span class="rchip" data-r="${{r}}">${{r}}</span>`).join("");

    el.innerHTML = `
      <div class="thumb-wrap">
        <img src="${{c.src}}" loading="lazy" alt="${{c.filename}}" />
        <span class="tier-badge ${{tierCls}}">${{tierText}}</span>
        <span class="sel-overlay">已选淘汰</span>
      </div>
      <div class="meta">
        <div class="meta-head">
          <span><span class="${{pubCls}}">${{c.publisher}}</span> <span class="batch-tag">${{c.batch}}</span></span>
          <span>${{c.mib.toFixed(2)}}M · ${{c.dur.toFixed(2)}}s · ${{c.w}}×${{c.h}} · ${{c.eff_fps}}fps</span>
        </div>
        <div class="fname">${{c.filename}}</div>
        <div class="sub">${{c.title}} · ${{c.category}}</div>
        ${{flagsHtml ? `<div class="flags">${{flagsHtml}}</div>` : ""}}
        <div class="reasons">${{reasonsHtml}}</div>
      </div>
    `;
    el.querySelector(".thumb-wrap").addEventListener("click", () => toggleCard(c, el));
    el.querySelectorAll(".rchip").forEach(ch => {{
      ch.addEventListener("click", (e) => {{
        e.stopPropagation();
        toggleReason(c, ch.dataset.r, el);
      }});
    }});
    syncCardEl(c, el);
    frag.appendChild(el);
  }}
  grid.appendChild(frag);
  updateStats();
}}

document.getElementById("filters").addEventListener("click", (e) => {{
  const btn = e.target.closest(".pill");
  if (!btn) return;
  document.querySelectorAll("#filters .pill").forEach(p => p.classList.remove("active"));
  btn.classList.add("active");
  currentFilter = btn.dataset.filter;
  render();
}});
document.getElementById("sort").addEventListener("change", (e) => {{ currentSort = e.target.value; render(); }});
document.getElementById("size").addEventListener("change", (e) => {{
  document.documentElement.style.setProperty("--col-min", e.target.value);
}});
document.getElementById("search").addEventListener("input", (e) => {{ searchQuery = e.target.value; render(); }});

document.getElementById("btnSelectVisibleCull").addEventListener("click", () => {{
  let added = 0;
  for (const c of filteredCards()) {{
    if (c.tier === "cull" && !selected[c.filename]) {{
      selected[c.filename] = c.default_reason || "AI建议淘汰";
      added++;
    }}
  }}
  persist();
  render();
  showToast(`已勾选 ${{added}} 条 AI 建议淘汰项`);
}});

document.getElementById("btnClear").addEventListener("click", () => {{
  selected = {{}};
  persist();
  render();
  showToast("已清空全部勾选");
}});

function getExportJson() {{
  const ordered = {{}};
  for (const k of Object.keys(selected).sort()) ordered[k] = selected[k];
  return JSON.stringify(ordered, null, 2);
}}

async function copyExport() {{
  const txt = getExportJson();
  try {{
    await navigator.clipboard.writeText(txt);
    showToast(`已复制 ${{Object.keys(selected).length}} 条淘汰清单！直接粘贴给 Gemini 即可`);
  }} catch (err) {{
    document.getElementById("modalText").value = txt;
    document.getElementById("modalBg").classList.add("open");
  }}
}}

document.getElementById("btnCopy").addEventListener("click", copyExport);
document.getElementById("btnModalCopy").addEventListener("click", () => {{
  const ta = document.getElementById("modalText");
  ta.select();
  document.execCommand("copy");
  showToast("已复制！");
}});
document.getElementById("btnPreview").addEventListener("click", () => {{
  document.getElementById("modalText").value = getExportJson();
  document.getElementById("modalBg").classList.add("open");
}});
document.getElementById("btnCloseModal").addEventListener("click", () => {{
  document.getElementById("modalBg").classList.remove("open");
}});
document.getElementById("btnDownload").addEventListener("click", () => {{
  const blob = new Blob([getExportJson()], {{ type: "application/json;charset=utf-8" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "cull_list.json";
  a.click();
  URL.revokeObjectURL(a.href);
  showToast("已下载 cull_list.json");
}});

render();
</script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(json.dumps(dict(html=str(OUT_HTML), audit=str(OUT_AUDIT_JSON), counts=counts), ensure_ascii=False))


main = build


if __name__ == "__main__":
    build()
