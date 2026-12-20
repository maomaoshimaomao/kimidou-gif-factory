"""Zero-dependency Gemini Decisions API (gemini-decision-1) radar for Kimidou GIF workflow.

Provides calibrated, zero-output-token pre-screening and defect alerts:
  - leads:     rank next_unprocessed_leads.json in <=1000-question batches
  - overview:  multimodal pre-screening & time-window routing on overview_*.jpg
  - endpoints: pre-QA defect alarm on visual_evidence/gif_001.jpg

Never substitutes for final visual acceptance (`record --accept`); degrades
gracefully (skipped=True) when no API key is configured or KIMIDOU_NO_RADAR=1.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "gemini-decision-1"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"
BATCH_DIR = Path(__file__).resolve().parent
WORKFLOW_ROOT = BATCH_DIR.parents[2]


def resolve_api_key():
    if os.environ.get("KIMIDOU_NO_RADAR", "").strip() in {"1", "true", "TRUE", "yes"}:
        return None, "disabled:KIMIDOU_NO_RADAR"
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(name, "").strip()
        if val:
            return val, f"env:{name}"
    candidates = [
        WORKFLOW_ROOT / ".env",
        WORKFLOW_ROOT.parent / "novel_jiegeng" / ".env",
        WORKFLOW_ROOT.parent / ".env",
    ]
    for path in candidates:
        if path.is_file():
            txt = path.read_text(encoding="utf-8-sig", errors="ignore")
            m = re.search(r'^\s*(?:GEMINI_API_KEY|GOOGLE_API_KEY)\s*=\s*["\']?([^"\'\r\n]+)["\']?', txt, re.M)
            if m and m.group(1).strip():
                return m.group(1).strip(), f"file:{path.parent.name}/{path.name}"
    cfg = Path.home() / ".config" / "gemini-api" / "config.yaml"
    if cfg.is_file():
        txt = cfg.read_text(encoding="utf-8-sig", errors="ignore")
        m = re.search(r'^\s*(?:api_key|apiKey)\s*:\s*["\']?([^"\'\r\n]+)["\']?', txt, re.M)
        if m and m.group(1).strip():
            return m.group(1).strip(), "file:.config/gemini-api/config.yaml"
    return None, None


def _save_json(path, data):
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def call_decisions(input_payload, questions, api_key, *, timeout=30, max_attempts=4):
    body = json.dumps({
        "model": MODEL,
        "input": input_payload,
        "questions": questions,
    }, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    for attempt in range(1, max_attempts + 1):
        t0 = time.perf_counter()
        req = Request(ENDPOINT, data=body, headers=headers, method="POST")
        try:
            with urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data, round((time.perf_counter() - t0) * 1000)
        except HTTPError as err:
            err_text = ""
            try:
                err_text = err.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if err.code in (429, 500, 502, 503, 504) and attempt < max_attempts:
                m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", err_text, re.I)
                wait_s = int(float(m.group(1))) + 2 if m else min(30, 5 * attempt)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"Gemini Decisions API HTTP {err.code}: {err_text[:300]}") from err
        except (URLError, TimeoutError, OSError) as err:
            if attempt < max_attempts:
                time.sleep(3 * attempt)
                continue
            raise RuntimeError(f"Gemini Decisions API network error: {err}") from err
    raise RuntimeError("Gemini Decisions API failed after retries")


def _image_block(path: Path, mime_type="image/jpeg"):
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image", "data": data, "mime_type": mime_type}


def rank_leads(leads, *, min_dur=6, max_dur=90, top_k=25, out_path=None):
    key, source = resolve_api_key()
    if not key:
        skipped = {"model": MODEL, "mode": "leads", "skipped": True,
                   "reason": source or "No GEMINI_API_KEY / GOOGLE_API_KEY configured",
                   "ranked": []}
        _save_json(out_path, skipped)
        return skipped

    eligible = []
    filtered_out = 0
    for row in leads:
        dur = row.get("duration") or 0
        title = str(row.get("title") or "")
        if not (min_dur <= dur <= max_dur) or "合集" in title:
            filtered_out += 1
            continue
        eligible.append(row)

    # 3 questions per lead -> 330 * 3 = 990 <= 1000 Decisions API limit
    chunk_size = 330
    scored = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_latency_ms = 0
    calls = 0

    for offset in range(0, len(eligible), chunk_size):
        chunk = eligible[offset:offset + chunk_size]
        lines = [
            "根据下列B站小动物视频的编号、时长与标题，严选最适合剪成【有梗、好笑、辨识度极高】表情包GIF的候选（优先：卡通连扇巴掌/右勾拳、原地弹射起飞/翻车、0帧神反应/搞笑反转、夸张瞪眼/高弓背/炸毛表情、跨物种名场面如猫vs狗/鸡/人、搞笑道具/车顶/铁丝网互动；严控淘汰：普通千篇一律的“两猫抱团滚地/普通缠斗”、单猫慢走、纯听猫叫/静止对骂/舔毛/看病、夜景暗糊、合集复用）：",
        ]
        questions = {}
        for idx, row in enumerate(chunk, 1):
            lid = f"L{idx:03d}"
            dur = int(row.get("duration") or 0)
            title = str(row.get("title") or "").replace("\n", " ").strip()
            lines.append(f"[{lid}] {row['bvid']} | {dur}s | {title}")
            questions[f"{lid}_comp"] = {
                "type": "noul",
                "instructions": f"{lid}是否为多片段合集、盘点、几分钟纯享等易含旧素材复用的视频？",
            }
            questions[f"{lid}_static"] = {
                "type": "noul",
                "instructions": f"{lid}标题是否明显偏向纯听猫叫/静止对骂/单猫慢走/舔毛/夜景暗拍/无趣普通缠斗？",
            }
            questions[f"{lid}_act"] = {
                "type": "score",
                "instructions": f"{lid}包含【鲜明笑点/表情包梗感/高辨识度动作】的潜力档位（宁缺毋滥，普通双猫打架滚地最高给1分）",
                "criteria": [
                    "0: 纯叫声/静止/慢走/夜景糊片",
                    "1: 普通双猫滚地缠斗或平淡试探，缺乏笑点与记忆点",
                    "2: 清晰有趣的连环出爪/受惊弹跳/夸张弓背或微表情梗",
                    "3: 爆笑名场面：卡通勾拳互扇/原地起飞翻车/0帧反杀/跨物种喜剧/强道具反差",
                ],
            }
        resp, latency_ms = call_decisions("\n".join(lines), questions, key)
        calls += 1
        total_latency_ms += latency_ms
        usage = resp.get("usage") or {}
        total_input_tokens += int(usage.get("total_input_tokens") or usage.get("total_tokens") or 0)
        total_output_tokens += int(usage.get("total_output_tokens") or 0)
        answers = resp.get("answers") or {}
        for idx, row in enumerate(chunk, 1):
            lid = f"L{idx:03d}"
            p_comp = float((answers.get(f"{lid}_comp") or {}).get("noul", 0.5))
            p_static = float((answers.get(f"{lid}_static") or {}).get("noul", 0.5))
            act_score = float((answers.get(f"{lid}_act") or {}).get("score", 0.0))
            dur = int(row.get("duration") or 0)
            dur_bonus = 0.03 if 8 <= dur <= 28 else 0.0
            priority = round((act_score / 3.0) * (1.0 - p_comp) * (1.0 - 0.55 * p_static) + dur_bonus, 4)
            scored.append({
                "bvid": row["bvid"],
                "title": row.get("title"),
                "duration": dur,
                "owner": row.get("owner"),
                "priority": priority,
                "action_score": round(act_score, 3),
                "p_compilation": round(p_comp, 3),
                "p_static": round(p_static, 3),
            })

    scored.sort(key=lambda r: (-r["priority"], -r["action_score"], r["duration"], r["bvid"]))
    result = {
        "model": MODEL,
        "mode": "leads",
        "skipped": False,
        "key_source": source,
        "total_leads": len(leads),
        "filtered_out": filtered_out,
        "evaluated": len(scored),
        "calls": calls,
        "latency_ms": total_latency_ms,
        "usage": {
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
        },
        "top_k": scored[:top_k],
        "ranked": scored,
    }
    _save_json(out_path, result)
    return result


def _derive_focus_window(duration, best_quarter, top_peaks):
    if not duration or duration <= 0:
        return None
    q_map = {
        "q1": (0.0, duration * 0.25),
        "q2": (duration * 0.25, duration * 0.50),
        "q3": (duration * 0.50, duration * 0.75),
        "q4": (duration * 0.75, duration),
    }
    lo, hi = q_map.get(best_quarter, (0.0, duration))
    peaks = [p for p in (top_peaks or []) if lo - 1.0 <= float(p.get("time", -99)) <= hi + 1.0]
    if peaks:
        center = float(max(peaks, key=lambda p: float(p.get("score", 0.0)))["time"])
        return [round(max(0.0, center - 2.0), 2), round(min(duration, center + 3.0), 2)]
    span = hi - lo
    if span > 6.0:
        mid = (lo + hi) / 2.0
        return [round(max(0.0, mid - 2.5), 2), round(min(duration, mid + 2.5), 2)]
    return [round(max(0.0, lo - 0.5), 2), round(min(duration, hi + 0.5), 2)]


def scan_overview(bvid, overview_pages, *, duration_seconds=None, max_score=None,
                  top_peaks=None, review_gaps=None, out_path=None):
    key, source = resolve_api_key()
    if not key:
        skipped = {"model": MODEL, "mode": "overview", "bvid": bvid, "skipped": True,
                   "reason": source or "No GEMINI_API_KEY / GOOGLE_API_KEY configured"}
        _save_json(out_path, skipped)
        return skipped

    pages = [Path(p) for p in overview_pages[:2] if Path(p).is_file()]
    if not pages:
        raise FileNotFoundError(f"No overview image files found for {bvid}")

    meta_text = (
        f"以下是B站实拍视频 {bvid} 的原片概览联系表（按时间从左到右、从上到下排列，每格左上角标有帧号与秒数）。\n"
        f"时长: {round(duration_seconds, 2) if duration_seconds else '未知'}秒; "
        f"局部变化最大分: {max_score}; 运动峰值: {json.dumps(top_peaks or [], ensure_ascii=False)}; "
        f"抽样间隙提示: {json.dumps(review_gaps or [], ensure_ascii=False)}\n"
        f"请按【宁缺毋滥、20%精品率】严审标准判断（6条红线一票否决：单猫缓慢走路/平淡日常、动作不全、动作过短、夜景或远景虚焦模糊、贴图/卡通遮挡、普通无笑点的双猫滚地缠斗）：\n"
    )
    input_blocks = [{"type": "text", "text": meta_text}]
    for page in pages:
        input_blocks.append(_image_block(page, "image/jpeg"))

    questions = {
        "night_or_distant": {
            "type": "noul",
            "instructions": "画面是否整体夜景暗光模糊、原画虚焦发糊，或拍摄距离过远导致动物主体极小、大片空地占主体？",
        },
        "sticker_or_intro_heavy": {
            "type": "noul",
            "instructions": "实拍主体区是否被大块贴图气泡、白闪示意帧或卡通圆框包装严重遮挡而缺乏干净实拍段？",
        },
        "static_or_walk_only": {
            "type": "noul",
            "instructions": "全片是否仅为静止趴卧、站立对叫、单猫缓慢走路/挪步、舔毛，或缺乏笑点与戏剧反差的普通双猫滚地缠斗？",
        },
        "has_qualifying_action": {
            "type": "noul",
            "instructions": "画面中是否存在至少一轮清晰锐利、时长充足且真正好笑有梗的精品瞬间（卡通站立连扇巴掌、原地弹射起飞、0帧暴起反转、夸张微表情/高弓背、搞笑道具/车顶/铁丝网互动、跨物种名场面等；普通双猫抱团滚地不算）？",
        },
        "action_kind": {
            "type": "choice",
            "instructions": "若存在精品趣味动作，最主要属于哪一类？",
            "criteria": {
                "tumble_grapple": "极具爆发力或戏剧反差的空翻抱摔/爆毛弹飞（非普通缠斗）",
                "pounce_leap": "高空飞扑、弹射起飞、滑挡风玻璃/弹铁丝网翻车",
                "swipe_slap": "卡通站立互扇、右勾拳连拍、双掌拍地",
                "startle_turn_threat": "搞笑微表情、瞪眼歪头、受惊起跳、极致高弓背威吓",
                "interspecies": "猫与鸡、狗、鼠、玩具、人等跨物种搞笑互动",
                "none": "无合格精品动作（含普通双猫缠斗或慢走）",
            },
        },
        "quality_tier": {
            "type": "score",
            "instructions": "该原片作为精品表情包GIF候选的综合质量档位（严苛打分，普通双猫缠斗最高1分）",
            "criteria": [
                "0: 明显不合格(夜景/糊/过远/慢走/静止/遮挡)",
                "1: 普通双猫缠斗或动作过短/不完整，趣味不足不建议收",
                "2: 清晰完整且有明显喜感/反差，值得focus精剪",
                "3: 爆笑名场面：近景清晰、构图绝佳、动作完整极具表情包潜质",
            ],
        },
        "best_quarter": {
            "type": "choice",
            "instructions": "最值得focus细看的动作主要落在全片哪一个1/4时间段？",
            "criteria": {
                "q1": "前1/4时段",
                "q2": "第2个1/4时段",
                "q3": "第3个1/4时段",
                "q4": "最后1/4时段",
            },
        },
    }

    resp, latency_ms = call_decisions(input_blocks, questions, key)
    answers = resp.get("answers") or {}
    usage = resp.get("usage") or {}

    p_night = float((answers.get("night_or_distant") or {}).get("noul", 0.0))
    p_sticker = float((answers.get("sticker_or_intro_heavy") or {}).get("noul", 0.0))
    p_static = float((answers.get("static_or_walk_only") or {}).get("noul", 0.0))
    p_action = float((answers.get("has_qualifying_action") or {}).get("noul", 0.0))
    action_kind = (answers.get("action_kind") or {}).get("choice", "none")
    quality_tier = float((answers.get("quality_tier") or {}).get("score", 0.0))
    best_quarter = (answers.get("best_quarter") or {}).get("choice", "q1")

    if quality_tier < 1.3 or (p_action < 0.35 and (p_night > 0.7 or p_static > 0.7 or p_sticker > 0.75)):
        route = "fast_reject_candidate"
    elif quality_tier >= 2.2 and p_action >= 0.72:
        route = "high_priority_focus"
    else:
        route = "focus_recommended"

    suggested_window = None if route == "fast_reject_candidate" else _derive_focus_window(
        duration_seconds, best_quarter, top_peaks
    )
    summary = {
        "route": route,
        "quality_tier": round(quality_tier, 3),
        "p_action": round(p_action, 3),
        "action_kind": action_kind,
        "best_quarter": best_quarter,
        "suggested_focus_window": suggested_window,
        "flags": [
            name for name, prob in (
                ("night_or_distant", p_night),
                ("sticker_or_intro_heavy", p_sticker),
                ("static_or_walk_only", p_static),
            ) if prob >= 0.65
        ],
    }
    result = {
        "model": MODEL,
        "mode": "overview",
        "bvid": bvid,
        "skipped": False,
        "key_source": source,
        "latency_ms": latency_ms,
        "usage": {
            "total_input_tokens": int(usage.get("total_input_tokens") or usage.get("total_tokens") or 0),
            "total_output_tokens": int(usage.get("total_output_tokens") or 0),
        },
        "summary": summary,
        "answers": answers,
    }
    _save_json(out_path, result)
    return result


def check_endpoints(endpoint_jpg, *, out_path=None):
    key, source = resolve_api_key()
    if not key:
        skipped = {"model": MODEL, "mode": "endpoints", "skipped": True,
                   "reason": source or "No GEMINI_API_KEY / GOOGLE_API_KEY configured",
                   "alarms": []}
        _save_json(out_path, skipped)
        return skipped

    jpg = Path(endpoint_jpg)
    if not jpg.is_file():
        raise FileNotFoundError(f"Endpoint contact sheet not found: {jpg}")

    input_blocks = [
        {"type": "text", "text": "以下是已导出压缩GIF的首尾2帧对照图（左为#0首帧，右为尾帧）。请检查是否存在裁切、水印、空地过多或色带画质瑕疵：\n"},
        _image_block(jpg, "image/jpeg"),
    ]
    questions = {
        "border_clipped": {
            "type": "noul",
            "instructions": "左图(#0首帧)或右图(尾帧)中，核心动作主体的头、脸或主要躯干是否被画面四边生硬截断或紧贴边缘缺乏余量？",
        },
        "watermark_or_caption": {
            "type": "noul",
            "instructions": "画面内是否残留右上角平台台标水印(如老吴TV/bilibili)或大块字幕贴条压住主体？",
        },
        "empty_ground_heavy": {
            "type": "noul",
            "instructions": "画面是否留了过多无关空地导致动物主体占比过小？",
        },
        "severe_banding": {
            "type": "noul",
            "instructions": "画面是否出现明显色彩断层色带、大块平色糊斑或暗部细节严重丢失(建议升档420宽/256色)？",
        },
        "pass_tier": {
            "type": "score",
            "instructions": "成品首尾帧构图与画质预检档位",
            "criteria": [
                "0: 明显裁断/水印/糊片不合格",
                "1: 边缘偏紧或有瑕疵建议重裁",
                "2: 首尾构图完整清晰合格",
                "3: 首尾构图居中、余量舒展、画质极佳",
            ],
        },
    }

    resp, latency_ms = call_decisions(input_blocks, questions, key)
    answers = resp.get("answers") or {}
    usage = resp.get("usage") or {}
    pass_tier = float((answers.get("pass_tier") or {}).get("score", 0.0))
    alarms = []
    for k in ("border_clipped", "watermark_or_caption", "empty_ground_heavy", "severe_banding"):
        prob = float((answers.get(k) or {}).get("noul", 0.0))
        if prob >= 0.65:
            alarms.append({"flag": k, "p": round(prob, 3)})

    summary = {
        "pass_tier": round(pass_tier, 3),
        "alarms": alarms,
        "ok": pass_tier >= 1.5 and not alarms,
    }
    result = {
        "model": MODEL,
        "mode": "endpoints",
        "skipped": False,
        "key_source": source,
        "latency_ms": latency_ms,
        "usage": {
            "total_input_tokens": int(usage.get("total_input_tokens") or usage.get("total_tokens") or 0),
            "total_output_tokens": int(usage.get("total_output_tokens") or 0),
        },
        "summary": summary,
        "answers": answers,
    }
    _save_json(out_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_leads = sub.add_parser("leads", help="Rank unprocessed leads by action potential")
    p_leads.add_argument("--leads", type=Path, default=BATCH_DIR / "next_unprocessed_leads.json")
    p_leads.add_argument("--out", type=Path, default=None)
    p_leads.add_argument("--top", type=int, default=20)
    p_leads.add_argument("--min-dur", type=int, default=6)
    p_leads.add_argument("--max-dur", type=int, default=90)

    p_ov = sub.add_parser("overview", help="Pre-screen overview contact sheet(s)")
    p_ov.add_argument("bvid")
    p_ov.add_argument("images", type=Path, nargs="+")
    p_ov.add_argument("--duration", type=float, default=None)
    p_ov.add_argument("--out", type=Path, default=None)

    p_ep = sub.add_parser("endpoints", help="Pre-QA check on gif_001.jpg endpoint sheet")
    p_ep.add_argument("image", type=Path)
    p_ep.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.mode == "leads":
        leads = json.loads(args.leads.read_text(encoding="utf-8-sig"))["videos"]
        res = rank_leads(leads, min_dur=args.min_dur, max_dur=args.max_dur, top_k=args.top, out_path=args.out)
        brief = {k: v for k, v in res.items() if k != "ranked"}
        print(json.dumps(brief, ensure_ascii=False, indent=2))
    elif args.mode == "overview":
        res = scan_overview(args.bvid, args.images, duration_seconds=args.duration, out_path=args.out)
        print(json.dumps({k: v for k, v in res.items() if k != "answers"}, ensure_ascii=False, indent=2))
    else:
        res = check_endpoints(args.image, out_path=args.out)
        print(json.dumps({k: v for k, v in res.items() if k != "answers"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
