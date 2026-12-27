#!/usr/bin/env python3
"""Kimidou GIF Factory V1.0 — Unified Single-Source CLI.

Works identically for human operators and any AI coding agent (Claude Code,
Codex, Cursor, Antigravity, Gemini CLI, etc.) without hardcoding local paths.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
WORK_DIR = REPO_ROOT / "work"
V24_DIR = WORK_DIR / "v24"
BATCH_DIR = V24_DIR / "production_batch"


def gif_dir() -> Path:
    env = os.environ.get("KIMIDOU_GIF_DIR", "").strip()
    if env:
        return Path(env).resolve()
    legacy = REPO_ROOT / "GIF精选_青椒基米斗_老吴TV"
    if legacy.is_dir():
        return legacy.resolve()
    return (REPO_ROOT / "output_gifs").resolve()


def _load_json(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def init_workspace(out_dir: Path | None = None, *, batch_dir: Path | None = None, work_dir: Path | None = None) -> dict:
    """Create clean empty ledgers for a fresh clone without touching existing ledgers."""
    bdir = Path(batch_dir).resolve() if batch_dir else BATCH_DIR
    wdir = Path(work_dir).resolve() if work_dir else WORK_DIR
    gdir = Path(out_dir).resolve() if out_dir else gif_dir()
    bdir.mkdir(parents=True, exist_ok=True)
    gdir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    defaults = {
        bdir / "catalog.json": {
            "schema": "bilibili_verified_catalog_v1",
            "date_timezone": "Asia/Shanghai",
            "updated_utc": now,
            "scope": "Fresh workspace initialized by kimidou_cli.py",
            "videos": [],
        },
        bdir / "published.json": [],
        bdir / "coverage.json": {
            "public_total": 0,
            "verified_local_sources": 0,
            "reviewed_local_sources": 0,
            "published_gifs": 0,
            "coverage": [],
        },
        bdir / "quality_hold.json": [],
        bdir / "next_unprocessed_leads.json": {"videos": []},
        wdir / "CURRENT_STATE.json": {
            "version": "1.0",
            "v24": {
                "production_batch": {
                    "reviewed_sources": 0,
                    "approved_gifs": 0,
                    "remaining_known_leads": 0,
                    "quality_held_gifs": 0,
                }
            },
        },
    }
    created = []
    preserved = []
    for path, payload in defaults.items():
        if path.is_file():
            preserved.append(str(path))
        else:
            _save_json(path, payload)
            created.append(str(path))
    return {"gif_dir": str(gdir), "created": created, "preserved": preserved}


def verify_library(
    *,
    gdir: Path | None = None,
    published_path: Path | None = None,
    check_caps: bool = False,
    round_bvids: set[str] | None = None,
) -> dict:
    """Recompute SHA-256, byte size, and optional anti-stutter caps from actual files on disk."""
    target_dir = Path(gdir).resolve() if gdir else gif_dir()
    pub_file = Path(published_path).resolve() if published_path else (BATCH_DIR / "published.json")
    rows = _load_json(pub_file, [])
    disk_files = {p.name for p in target_dir.glob("*.gif")} if target_dir.is_dir() else set()
    listed_files = {r["filename"] for r in rows}

    seen_names: set[str] = set()
    duplicate_rows: list[str] = []
    for r in rows:
        fn = r["filename"]
        if fn in seen_names:
            duplicate_rows.append(fn)
        seen_names.add(fn)

    missing = sorted(listed_files - disk_files)
    extra = sorted(disk_files - listed_files)
    bad_size = []
    bad_hash = []
    bad_caps = []
    pending_journal = (pub_file.parent / ".pending_publication.json").exists()
    for row in rows:
        fn = row["filename"]
        p = target_dir / fn
        if not p.is_file():
            continue
        data = p.read_bytes()
        if row.get("gif_bytes") is not None and len(data) != row["gif_bytes"]:
            bad_size.append(fn)
        if row.get("gif_sha256") and hashlib.sha256(data).hexdigest() != row["gif_sha256"]:
            bad_hash.append(fn)
        if check_caps and (round_bvids is None or row.get("bvid") in round_bvids):
            with Image.open(p) as im:
                w, h = im.size
                n = im.n_frames
                total_ms = 0
                for idx in range(n):
                    im.seek(idx)
                    total_ms += im.info.get("duration", 67)
                fps = (n / (total_ms / 1000.0)) if total_ms > 0 else 999.0
                if w > 540 or (w * h) > 325_000 or fps > 18.5:
                    bad_caps.append(
                        {"filename": fn, "width": w, "height": h, "pixels": w * h, "fps": round(fps, 2)}
                    )

    ok = not (missing or extra or duplicate_rows or pending_journal or bad_size or bad_hash or bad_caps)
    return {
        "ok": ok,
        "gif_dir": str(target_dir),
        "published_count": len(rows),
        "disk_count": len(disk_files),
        "missing": missing,
        "extra": extra,
        "duplicate_rows": duplicate_rows,
        "pending_journal": pending_journal,
        "bad_size": bad_size,
        "bad_hash": bad_hash,
        "bad_caps": bad_caps,
    }


def cmd_status(_args) -> int:
    gdir = gif_dir()
    pub = _load_json(BATCH_DIR / "published.json", [])
    leads = _load_json(BATCH_DIR / "next_unprocessed_leads.json", {"videos": []})
    cat = _load_json(BATCH_DIR / "catalog.json", {"videos": []})
    cookie_path = Path(os.environ.get("KIMIDOU_BILI_COOKIES") or (WORK_DIR / ".bili_cookies.txt"))
    usage = shutil.disk_usage(REPO_ROOT)
    summary = {
        "version": "1.2",
        "repo_root": str(REPO_ROOT),
        "gif_dir": str(gdir),
        "published_gifs": len(pub),
        "reviewed_sources": len(cat.get("videos", [])),
        "remaining_leads": len(leads.get("videos", [])),
        "bili_cookies_present": cookie_path.is_file(),
        "disk_free_gb": round(usage.free / (1024**3), 2),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_init_workspace(args) -> int:
    res = init_workspace(Path(args.gif_dir) if args.gif_dir else None)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_init_round(args) -> int:
    rdir = BATCH_DIR / f"resume_round{args.round_id}"
    rev_dir = BATCH_DIR / f"resume{args.round_id}_review_root"
    rdir.mkdir(parents=True, exist_ok=True)
    rev_dir.mkdir(parents=True, exist_ok=True)

    cat = _load_json(BATCH_DIR / "catalog.json", {"videos": []})
    done = {v["bvid"] for v in cat.get("videos", [])}
    selected = []
    if args.bvids:
        if not args.uid:
            raise SystemExit("--uid is required when specifying explicit --bvids")
        for bv in args.bvids:
            if bv in done:
                continue
            selected.append(
                {
                    "bvid": bv,
                    "title": "",
                    "pubdate": None,
                    "duration": None,
                    "owner": {"name": args.author_name or f"UID_{args.uid}", "mid": args.uid},
                    "rights": None,
                }
            )
    else:
        leads = _load_json(BATCH_DIR / "next_unprocessed_leads.json", {"videos": []}).get("videos", [])
        for v in leads:
            bv = v.get("bvid", "")
            mid = (v.get("owner") or {}).get("mid")
            if not bv or bv in done:
                continue
            if args.uid and mid != args.uid:
                continue
            selected.append(v)
            if args.count > 0 and len(selected) >= args.count:
                break

    leads_path = rdir / "selected_leads.json"
    _save_json(leads_path, {"round": args.round_id, "videos": selected})
    print(
        json.dumps(
            {
                "round": args.round_id,
                "round_dir": str(rdir),
                "review_dir": str(rev_dir),
                "selected_count": len(selected),
                "selected_leads": str(leads_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _run_py(script: Path, argv: list[str]) -> int:
    proc = subprocess.run([sys.executable, "-B", str(script), *argv])
    return proc.returncode


def cmd_login(args) -> int:
    script = BATCH_DIR / "bili_qr_login.py"
    return _run_py(script, args.extra)


def cmd_acquire(args) -> int:
    script = BATCH_DIR / "acquire_public_template.py"
    rdir = BATCH_DIR / f"resume_round{args.round_id}"
    rev_dir = Path(args.review_dir).resolve() if args.review_dir else (BATCH_DIR / f"resume{args.round_id}_review_root")

    uid = args.uid
    bvids = list(args.bvids or [])
    if args.from_leads:
        sel = _load_json(rdir / "selected_leads.json", {"videos": []}).get("videos", [])
        if uid is not None:
            sel = [v for v in sel if (v.get("owner") or {}).get("mid") == uid]
        elif sel:
            uid = (sel[0].get("owner") or {}).get("mid")
            sel = [v for v in sel if (v.get("owner") or {}).get("mid") == uid]
        bvids = [v["bvid"] for v in sel if v.get("bvid")]
    if uid is None or not bvids:
        raise SystemExit("Provide --uid and BVIDs, or use --from-leads after init-round.")

    cmd = ["--round", str(args.round_id), "--prebuild-overview", str(rev_dir)]
    if args.skip_unavailable:
        cmd.append("--skip-unavailable")
    if args.target_count > 0:
        cmd.extend(["--target-count", str(args.target_count)])
    if args.with_radar:
        cmd.append("--with-radar")
    if args.allow_any_author:
        cmd.append("--allow-any-author")
    if args.min_interval is not None:
        cmd.extend(["--min-interval", str(args.min_interval)])
    if args.decode_workers is not None:
        cmd.extend(["--decode-workers", str(args.decode_workers)])
    cmd.append(str(uid))
    cmd.extend(bvids)
    return _run_py(script, cmd)


def _load_batch_jobs(spec_path: Path) -> list[dict]:
    doc = _load_json(Path(spec_path).resolve(), None)
    if isinstance(doc, dict) and isinstance(doc.get("jobs"), list):
        return doc["jobs"]
    if isinstance(doc, list):
        return doc
    raise SystemExit(f"Expected a JSON list or {{\"jobs\": [...]}} in {spec_path}")


def cmd_batch_focus(args) -> int:
    if str(BATCH_DIR) not in sys.path:
        sys.path.insert(0, str(BATCH_DIR))
    import source_review
    rev_dir = Path(args.review_dir).resolve() if args.review_dir else (BATCH_DIR / f"resume{args.round_id}_review_root")
    jobs = _load_batch_jobs(Path(args.spec_json))
    report = source_review.batch_focus_jobs(rev_dir, args.round_id, jobs, workers=args.workers)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["failed"] == 0 else 1


def cmd_batch_render(args) -> int:
    if str(BATCH_DIR) not in sys.path:
        sys.path.insert(0, str(BATCH_DIR))
    import source_review
    rev_dir = Path(args.review_dir).resolve() if args.review_dir else (BATCH_DIR / f"resume{args.round_id}_review_root")
    jobs = _load_batch_jobs(Path(args.spec_json))
    report = source_review.batch_render_jobs(rev_dir, args.round_id, jobs, workers=args.workers)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["failed"] == 0 else 1


def cmd_review(args) -> int:
    script = BATCH_DIR / "source_review.py"
    rev_dir = Path(args.review_dir).resolve() if args.review_dir else (BATCH_DIR / f"resume{args.round_id}_review_root")
    return _run_py(script, [str(rev_dir), str(args.round_id), args.bvid, args.action, *args.extra])


def cmd_finalize(args) -> int:
    script = BATCH_DIR / "finalize_reviewed_rounds.py"
    cmd = [str(r) for r in args.round_ids]
    if args.cleanup:
        cmd.append("--cleanup")
    if args.gallery:
        cmd.append("--rebuild-gallery")
    rc = _run_py(script, cmd)
    if rc != 0:
        return rc
    if not args.skip_verify:
        round_bvids = None
        if args.check_caps and not getattr(args, "check_all_caps", False):
            round_bvids = set()
            for r in args.round_ids:
                vc = _load_json(BATCH_DIR / f"resume_round{r}" / "verified_catalog.json", {"videos": []})
                round_bvids.update(v["bvid"] for v in vc.get("videos", []) if v.get("bvid"))
        report = verify_library(check_caps=args.check_caps, round_bvids=round_bvids)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["ok"]:
            return 1
    return 0


def cmd_verify(args) -> int:
    report = verify_library(check_caps=args.check_caps)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def cmd_gallery(_args) -> int:
    return _run_py(BATCH_DIR / "build_review_gallery.py", [])


def cmd_browse(args) -> int:
    cmd = ["--port", str(args.port)]
    if args.dir:
        cmd.extend(["--dir", args.dir])
    if args.no_open:
        cmd.append("--no-open")
    return _run_py(REPO_ROOT / "gif_browser.py", cmd)


def cmd_local_prepare(args) -> int:
    cmd = ["prepare", str(Path(args.video).resolve()), str(Path(args.run_dir).resolve())]
    if not args.with_sam:
        cmd.append("--skip-sam")
    cmd.extend(args.extra)
    return _run_py(V24_DIR / "review_workflow.py", cmd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kimidou_cli.py",
        description="Kimidou GIF Factory V1.2 — Unified CLI for HD comedy/action GIF production.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("status", help="Show library count, leads count, Bilibili login status, and disk headroom.")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("init-workspace", help="Initialize empty ledgers for a fresh clone (preserves existing files).")
    s.add_argument("--gif-dir", default=None, help="Optional output GIF directory (defaults to KIMIDOU_GIF_DIR or ./output_gifs)")
    s.set_defaults(func=cmd_init_workspace)

    s = sub.add_parser("login", help="Manage Bilibili QR login / cookie refresh (forwards args to bili_qr_login.py).")
    s.set_defaults(func=cmd_login, _passthrough=True)

    s = sub.add_parser("init-round", help="Stage selected_leads.json and review_root for round N.")
    s.add_argument("round_id", type=int)
    s.add_argument("--count", type=int, default=35, help="Max leads to pull from next_unprocessed_leads.json")
    s.add_argument("--uid", type=int, default=None, help="Filter/specify author UID")
    s.add_argument("--author-name", default=None)
    s.add_argument("--bvids", nargs="*", default=None, help="Explicit BV list instead of next_unprocessed_leads.json")
    s.set_defaults(func=cmd_init_round)

    s = sub.add_parser("acquire", help="Download verified HD sources and prebuild overview sheets for round N.")
    s.add_argument("round_id", type=int)
    s.add_argument("--uid", type=int, default=None)
    s.add_argument("--from-leads", action="store_true", help="Read BVIDs from resume_round<N>/selected_leads.json")
    s.add_argument("--review-dir", default=None)
    s.add_argument("--target-count", type=int, default=0)
    s.add_argument("--skip-unavailable", action="store_true", default=True)
    s.add_argument("--no-skip-unavailable", dest="skip_unavailable", action="store_false")
    s.add_argument("--with-radar", action="store_true")
    s.add_argument("--allow-any-author", action="store_true")
    s.add_argument("--min-interval", type=float, default=None, help="Polite spacing in seconds between downloads (default 4.0)")
    s.add_argument("--decode-workers", type=int, default=None, help="Background CPU decode/overview workers (default 2)")
    s.add_argument("bvids", nargs="*")
    s.set_defaults(func=cmd_acquire)

    s = sub.add_parser("review", help="Run overview / focus / render / record for a video in round N.")
    s.add_argument("round_id", type=int)
    s.add_argument("bvid")
    s.add_argument("action", choices=("overview", "focus", "render", "record"))
    s.add_argument("--review-dir", default=None)
    s.set_defaults(func=cmd_review, _passthrough=True)

    s = sub.add_parser("batch-focus", help="Build focus contact sheets concurrently from a JSON job list.")
    s.add_argument("round_id", type=int)
    s.add_argument("spec_json", help="Path to JSON list (or {\"jobs\": [...]}) of {bvid, start, end, label?, rate?}")
    s.add_argument("--workers", type=int, default=2)
    s.add_argument("--review-dir", default=None)
    s.set_defaults(func=cmd_batch_focus)

    s = sub.add_parser("batch-render", help="Render GIF clips concurrently from a JSON job list (zero cold-start overhead).")
    s.add_argument("round_id", type=int)
    s.add_argument("spec_json", help="Path to JSON list (or {\"jobs\": [...]}) of {bvid, start, end, crop, label?, width?, fps?}")
    s.add_argument("--workers", type=int, default=2)
    s.add_argument("--review-dir", default=None)
    s.set_defaults(func=cmd_batch_render)

    s = sub.add_parser("finalize", help="Publish completed round(s), clean intermediate caches, rebuild gallery, and verify SHA-256.")
    s.add_argument("round_ids", type=int, nargs="+")
    s.add_argument("--cleanup", action="store_true")
    s.add_argument("--gallery", action="store_true")
    s.add_argument("--check-caps", action="store_true", help="Check anti-stutter caps on the finalized round(s)")
    s.add_argument("--check-all-caps", action="store_true", help="With --check-caps, audit the entire GIF library instead of only finalized round(s)")
    s.add_argument("--skip-verify", action="store_true")
    s.set_defaults(func=cmd_finalize)

    s = sub.add_parser("verify", help="Recompute SHA-256, byte size, and optional anti-stutter caps from disk.")
    s.add_argument("--check-caps", action="store_true")
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser("gallery", help="Rebuild review_gallery.html.")
    s.set_defaults(func=cmd_gallery)

    s = sub.add_parser("browse", help="Launch the local visual GIF browser with categories & 1-click clipboard copy.")
    s.add_argument("--dir", default=None, help="Optional GIF folder override")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-open", action="store_true")
    s.set_defaults(func=cmd_browse)

    s = sub.add_parser("local-prepare", help="Prepare a local video file for single-video review/render.")
    s.add_argument("video")
    s.add_argument("run_dir")
    s.add_argument("--with-sam", action="store_true")
    s.set_defaults(func=cmd_local_prepare, _passthrough=True)

    return p


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if raw and raw[0] == "login":
        extra = raw[1:]
        if extra and extra[0] == "--":
            extra = extra[1:]
        return argparse.Namespace(command="login", func=cmd_login, extra=extra)
    if raw and raw[0] in ("review", "local-prepare"):
        args, unknown = parser.parse_known_args(raw)
        if unknown and unknown[0] == "--":
            unknown = unknown[1:]
        args.extra = unknown
        return args
    if raw and raw[0] == "acquire":
        sub_action = next(a for a in parser._subparsers._actions if isinstance(a, argparse._SubParsersAction))
        args = sub_action.choices["acquire"].parse_intermixed_args(raw[1:])
        args.command = "acquire"
        return args
    return parser.parse_args(raw)


def main(argv: list[str] | None = None) -> int:
    args = parse_cli_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
