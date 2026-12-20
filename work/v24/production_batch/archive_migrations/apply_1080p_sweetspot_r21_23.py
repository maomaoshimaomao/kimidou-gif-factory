"""Transactional 1080P/high-bitrate sweet-spot upgrade for all 15 Round 21-23 GIFs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import time

import av
from PIL import Image
import yt_dlp

BASE = Path(__file__).resolve().parent
WORK = BASE.parents[1]
for p in (BASE, WORK / "shared", WORK / "v24"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import acquire_public_template as acq
from apply_length_revision import FINAL, digest, read, replace, save
from publish_batch import file_signature, production_lock
import render_cycle
from review_media import make_export_packets

Q = BASE / "quality_repair_1080p_r21_23"
RAW_1080 = Q / "raw_1080p"
REENCODE = Q / "reencode"
MANIFEST = Q / "prepare_manifest.json"
VERDICTS = Q / "visual_verdicts.json"
QR_ARTIFACT_PNG = Path(os.environ.get("KIMIDOU_QR_OUT", "bilibili_login_qr.png"))


def _probe_local(path: Path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        dur = container.duration / 1e6 if container.duration else 0.0
        kbps = (path.stat().st_size * 8 / 1000.0 / dur) if dur > 0 else 0.0
        return dict(
            codec=stream.codec_context.name,
            kbps=round(kbps, 1),
            width=stream.width,
            height=stream.height,
            bytes=path.stat().st_size,
        )


def _scale_crop(base_crop, base_dims, new_dims):
    w0, h0 = base_dims
    w1, h1 = new_dims
    sx, sy = w1 / w0, h1 / h0
    if abs(sx - sy) > 0.03:
        raise ValueError(f"Aspect ratio mismatch: {base_dims} -> {new_dims} (sx={sx:.4f}, sy={sy:.4f})")
    x1 = max(0, min(w1 - 2, round(base_crop[0] * sx)))
    y1 = max(0, min(h1 - 2, round(base_crop[1] * sy)))
    x2 = max(x1 + 2, min(w1, round(base_crop[2] * sx)))
    y2 = max(y1 + 2, min(h1, round(base_crop[3] * sy)))
    return [int(x1), int(y1), int(x2), int(y2)]


def _verify_1080_variant(high_path: Path, orig_raw: Path, cat_entry: dict, row: dict):
    meta = acq.visual_stream(high_path, cat_entry["duration"])
    if abs(meta["duration_seconds"] - cat_entry["duration_seconds"]) > 0.30:
        raise ValueError(
            f"Duration mismatch: {meta['duration_seconds']:.3f}s vs {cat_entry['duration_seconds']:.3f}s"
        )
    scaled_crop = _scale_crop(row["crop"], cat_entry["dimensions"], meta["dimensions"])
    orig_rows, _, _ = render_cycle.prepare_clip(orig_raw, row["start"], row["end"], row["crop"], max_width=360)
    high_rows, _, _ = render_cycle.prepare_clip(high_path, row["start"], row["end"], scaled_crop, max_width=360)
    if abs(high_rows[0]["source_time"] - orig_rows[0]["source_time"]) > 0.06:
        raise ValueError(
            f"Clip start PTS shifted > 0.06s: {high_rows[0]['source_time']:.4f} vs {orig_rows[0]['source_time']:.4f}"
        )
    if abs((high_rows[-1]["display_end_us"] / 1e6) - (row["end"] - row["start"])) > 0.03:
        raise ValueError("Clip display end shifted > 0.03s")
    qv = dict(
        path=str(high_path.resolve()),
        bytes=high_path.stat().st_size,
        decoded_frames=meta["decoded_frames"],
        duration_seconds=meta["duration_seconds"],
        dimensions=meta["dimensions"],
        audio_streams=meta["audio_streams"],
        complete=True,
        native_pts_strict=True,
    )
    return qv, scaled_crop


def _get_r21_23_targets(rows, cat_by_bv):
    targets = [
        r for r in rows
        if cat_by_bv.get(r["bvid"], {}).get("raw") and Path(cat_by_bv[r["bvid"]]["raw"]).is_file()
    ]
    targets.sort(key=lambda r: r["filename"])
    if len(targets) != 15:
        raise ValueError(f"Expected 15 Round 21-23 clips with local raw, found {len(targets)}")
    return targets


def _try_fetch_1080_raw(bv: str, cat_entry: dict, row: dict, cookiefile: str, last_net_ts: list):
    orig_raw = Path(cat_entry["raw"]).resolve(strict=True)
    existing_qv = cat_entry.get("quality_variant")
    cur_best = (
        Path(existing_qv["path"]).resolve()
        if existing_qv and existing_qv.get("path") and Path(existing_qv["path"]).is_file()
        else orig_raw
    )
    cur_info = _probe_local(cur_best)
    RAW_1080.mkdir(parents=True, exist_ok=True)
    high_path = RAW_1080 / f"{bv}.mp4"

    if high_path.is_file():
        try:
            qv, scaled_crop = _verify_1080_variant(high_path, orig_raw, cat_entry, row)
            hi = _probe_local(high_path)
            return high_path, scaled_crop, qv, f"reused_{hi['width']}x{hi['height']}_{hi['codec']}_{hi['kbps']}k"
        except Exception:
            high_path.unlink(missing_ok=True)

    if last_net_ts[0] is not None:
        rem = 6.0 - (time.monotonic() - last_net_ts[0])
        if rem > 0:
            time.sleep(rem)

    probe_opts = dict(
        format="bv[ext=mp4]",
        format_sort=["+hdr", "res:1080", "fps", "tbr", "vbr"],
        cookiefile=cookiefile,
        noplaylist=True,
        retries=1,
        fragment_retries=1,
        extractor_retries=1,
        socket_timeout=30,
        cachedir=False,
        quiet=True,
    )
    try:
        with yt_dlp.YoutubeDL(probe_opts) as dl:
            info = dl.extract_info(cat_entry["source_url"], download=False)
        last_net_ts[0] = time.monotonic()
        sel_w = int(info.get("width") or 0)
        sel_h = int(info.get("height") or 0)
        sel_tbr = float(info.get("tbr") or info.get("vbr") or 0.0)
        sel_vcodec = str(info.get("vcodec") or "")
        sel_fid = str(info.get("format_id") or "")

        higher_res = (sel_w * sel_h) > (cur_info["width"] * cur_info["height"])
        higher_br = (sel_w * sel_h) >= (cur_info["width"] * cur_info["height"]) and sel_tbr > cur_info["kbps"] * 1.15
        better_codec = (
            (sel_w * sel_h) >= (cur_info["width"] * cur_info["height"])
            and sel_vcodec.startswith("avc")
            and cur_info["codec"] != "h264"
        )
        if not (higher_res or higher_br or better_codec):
            cur_crop = _scale_crop(row["crop"], cat_entry["dimensions"], [cur_info["width"], cur_info["height"]])
            return (
                cur_best,
                cur_crop,
                None,
                f"kept_best_local_{cur_info['width']}x{cur_info['height']}_{cur_info['codec']}_{cur_info['kbps']}k(remote_{sel_fid}_{sel_w}x{sel_h}_{round(sel_tbr)}k)",
            )

        dl_opts = dict(
            probe_opts,
            outtmpl=str(RAW_1080 / f"{bv}.%(ext)s"),
            overwrites=False,
            noprogress=True,
        )
        with yt_dlp.YoutubeDL(dl_opts) as dl:
            dl.extract_info(cat_entry["source_url"], download=True)
        last_net_ts[0] = time.monotonic()
        if not high_path.is_file():
            raise FileNotFoundError(f"Expected download not found: {high_path}")
        qv, scaled_crop = _verify_1080_variant(high_path, orig_raw, cat_entry, row)
        hi = _probe_local(high_path)
        return (
            high_path,
            scaled_crop,
            qv,
            f"fetched_{sel_fid}_{hi['width']}x{hi['height']}_{hi['codec']}_{hi['kbps']}k_vs_{cur_info['width']}x{cur_info['height']}_{cur_info['kbps']}k",
        )
    except Exception as exc:
        last_net_ts[0] = time.monotonic()
        for stray in RAW_1080.glob(f"{bv}.*"):
            stray.unlink(missing_ok=True)
        cur_crop = _scale_crop(row["crop"], cat_entry["dimensions"], [cur_info["width"], cur_info["height"]])
        return (
            cur_best,
            cur_crop,
            None,
            f"fallback_local_{cur_info['width']}x{cur_info['height']}_{cur_info['kbps']}k({type(exc).__name__}: {exc})",
        )


def prepare():
    cookiefile = acq.resolve_cookiefile()
    if not cookiefile:
        raise RuntimeError("Authenticated cookie file (.bili_cookies.txt) is required; run bili_qr_login.py first.")

    rows = read(BASE / "published.json")
    catalog = read(BASE / "catalog.json")
    cat_by_bv = {v["bvid"]: v for v in catalog["videos"]}
    targets = _get_r21_23_targets(rows, cat_by_bv)

    Q.mkdir(parents=True, exist_ok=True)
    REENCODE.mkdir(parents=True, exist_ok=True)
    last_net_ts = [None]
    items = []

    for row in targets:
        bv = row["bvid"]
        cat_entry = cat_by_bv[bv]
        chosen_source, chosen_crop, quality_variant, source_note = _try_fetch_1080_raw(
            bv, cat_entry, row, cookiefile, last_net_ts
        )

        stem = Path(row["filename"]).stem
        out_dir = REENCODE / stem
        if out_dir.exists():
            shutil.rmtree(out_dir)

        audit = render_cycle.export_sweet_spot_cycle(
            chosen_source,
            row["start"],
            row["end"],
            chosen_crop,
            out_dir,
            write_mp4_preview=False,
            min_bytes=4 * 1024 * 1024,
            force_256_colors=True,
        )
        make_export_packets(
            out_dir / "clip.gif",
            None,
            out_dir / "visual_evidence",
            mp4_mode="none",
            gif_mode="endpoints",
        )
        src_dims = audit["source_size"]
        entry = dict(
            bvid=bv,
            filename=row["filename"],
            old_bytes=row["gif_bytes"],
            old_mib=round(row["gif_bytes"] / 1048576, 2),
            new_bytes=audit["gif"]["bytes"],
            new_mib=round(audit["gif"]["bytes"] / 1048576, 2),
            old_crop=row["crop"],
            chosen_crop=chosen_crop,
            source_size=src_dims,
            width=audit["gif"]["width"],
            height=audit["gif"]["height"],
            colors=audit["gif"]["colors"],
            fps=audit["gif"]["requested_fps"],
            frames=audit["gif"]["decoded_frames"],
            used_new_1080_raw=quality_variant is not None,
            source_note=source_note,
            quality_variant=quality_variant,
            candidate=str((out_dir / "clip.gif").resolve()),
            endpoint_sheet=str((out_dir / "visual_evidence" / "gif_001.jpg").resolve()),
        )
        items.append(entry)
        print(
            f"{bv} | {entry['old_mib']:.2f}M -> {entry['new_mib']:.2f}M | "
            f"src={src_dims[0]}x{src_dims[1]} crop={chosen_crop} | "
            f"out={entry['width']}x{entry['height']} {entry['colors']}c {entry['fps']}fps ({entry['frames']}f) | "
            f"{entry['source_note']}",
            flush=True,
        )

    save(MANIFEST, dict(prepared_utc=datetime.now(timezone.utc).isoformat(), items=items))
    print(f"PREPARED {len(items)} clips -> {MANIFEST}", flush=True)


def _strip_prior_sweetspot_note(text: str) -> str:
    return re.sub(r"\s*甜点画质升级（[^）]*）：.*$", "", text or "").strip()


def commit():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Run --prepare first: {MANIFEST}")
    if not VERDICTS.is_file():
        raise FileNotFoundError(f"Visual verdicts required before commit: {VERDICTS}")

    manifest = read(MANIFEST)
    verdicts = read(VERDICTS)
    items_by_bv = {x["bvid"]: x for x in manifest["items"]}
    if len(items_by_bv) != 15:
        raise ValueError(f"Expected 15 items in manifest, got {len(items_by_bv)}")
    for bv in items_by_bv:
        if not isinstance(verdicts.get(bv), str) or not verdicts[bv].strip():
            raise ValueError(f"Missing visual verdict for {bv}")

    paths = {
        "published": BASE / "published.json",
        "coverage": BASE / "coverage.json",
        "catalog": BASE / "catalog.json",
        "state": WORK / "CURRENT_STATE.json",
    }
    journal = Q / "revision"
    if journal.exists():
        raise FileExistsError(f"Revision journal already exists: {journal}")

    with production_lock(BASE):
        rows = read(paths["published"])
        coverage = read(paths["coverage"])
        catalog = read(paths["catalog"])
        state = read(paths["state"])

        if {r["filename"] for r in rows} != {p.name for p in FINAL.glob("*.gif")}:
            raise ValueError("FINAL GIF directory does not match published.json")

        existing_hashes = {r["gif_sha256"] for r in rows}
        plans = []
        for row in rows:
            bv = row["bvid"]
            if bv not in items_by_bv:
                continue
            item = items_by_bv[bv]
            dest = FINAL / row["filename"]
            if dest.parent.resolve() != FINAL.resolve() or digest(dest) != row["gif_sha256"]:
                raise ValueError(f"Unexpected original file {dest}")
            candidate = Path(item["candidate"]).resolve(strict=True)
            audit = read(candidate.with_name("audit.json"))
            assert audit["start"] == row["start"] and audit["end"] == row["end"]
            assert audit["crop"] == item["chosen_crop"]
            assert audit["gif"]["colors"] == 256 and audit["gif"]["cadence"] == "adaptive"
            assert audit["gif"]["width"] <= item["chosen_crop"][2] - item["chosen_crop"][0]
            assert audit["content_speed"] == 1 and audit["concatenated_segments"] == 1
            with Image.open(candidate) as im:
                assert im.format == "GIF" and im.n_frames == audit["gif"]["decoded_frames"]
                total = 0
                for i in range(im.n_frames):
                    im.seek(i)
                    im.load()
                    total += im.info["duration"]
                assert total == audit["gif"]["duration_ms"]
                assert abs(total / 1000.0 - (row["end"] - row["start"])) <= 0.011
            new_hash = digest(candidate)
            if new_hash in existing_hashes and new_hash != row["gif_sha256"]:
                raise ValueError(f"Duplicate output hash for {bv}")
            existing_hashes.add(new_hash)
            plans.append((row, dest, candidate, audit, item, new_hash))

        assert len(plans) == 15

        before = journal / "before"
        before.mkdir(parents=True)
        for k, path in paths.items():
            shutil.copy2(path, journal / f"{k}_before.json")
        for row, dest, _, _, _, _ in plans:
            shutil.copy2(dest, before / row["filename"])

        updates = []
        touched = []
        superseded_720_raws = []
        try:
            cat_by_bv = {v["bvid"]: v for v in catalog["videos"]}
            for row, dest, candidate, audit, item, new_hash in plans:
                bv = row["bvid"]
                old_bytes = row["gif_bytes"]
                old_crop = row["crop"]
                replace(candidate, dest)
                touched.append(dest)
                assert digest(dest) == new_hash
                new_sig = file_signature(dest)
                w = audit["gif"]["width"]
                fps = audit["gif"]["requested_fps"]
                src_w, src_h = audit["source_size"]
                verdict_text = verdicts[bv].strip()
                base_review = _strip_prior_sweetspot_note(row["output_review"])
                src_tag = f"登录高画质源{src_w}x{src_h}" if item["used_new_1080_raw"] else f"本地最优源{src_w}x{src_h}"
                row.update(
                    crop=item["chosen_crop"],
                    source_gif=str(candidate.resolve()),
                    source_gif_retention="redundant_stage_deleted_final_preserved",
                    retained_source_audit=str(candidate.with_name("audit.json").resolve()),
                    published_file=str(dest.resolve()),
                    gif_sha256=new_hash,
                    gif_bytes=dest.stat().st_size,
                    gif_frames=audit["gif"]["decoded_frames"],
                    verified_file_stat=new_sig,
                    output_review=(
                        base_review
                        + f" 1080P甜点画质升级（{w}w/256色/{fps}fps自适应/{src_tag}）：新GIF首尾2帧视觉复核，{verdict_text}"
                    ),
                    quality_revision=dict(
                        colors=256,
                        width=w,
                        fps=fps,
                        previous_bytes=old_bytes,
                        previous_crop=old_crop,
                        source_dimensions=[src_w, src_h],
                        authenticated_1080p_source=bool(item["used_new_1080_raw"]),
                    ),
                )
                if item.get("quality_variant"):
                    old_qv = cat_by_bv[bv].get("quality_variant")
                    if old_qv and old_qv.get("path"):
                        old_p = Path(old_qv["path"])
                        if (
                            old_p.is_file()
                            and old_p.parent == (BASE / "quality_repair_r21_23" / "raw_high").resolve()
                            and old_p.resolve() != Path(item["quality_variant"]["path"]).resolve()
                        ):
                            superseded_720_raws.append(old_p)
                    cat_by_bv[bv]["quality_variant"] = item["quality_variant"]

                updates.append(
                    dict(
                        bvid=bv,
                        filename=row["filename"],
                        old_bytes=old_bytes,
                        new_bytes=row["gif_bytes"],
                        source_dimensions=[src_w, src_h],
                        old_crop=old_crop,
                        new_crop=item["chosen_crop"],
                        width=w,
                        height=audit["gif"]["height"],
                        colors=256,
                        fps=fps,
                        frames=row["gif_frames"],
                        authenticated_1080p_source=bool(item["used_new_1080_raw"]),
                        source_note=item["source_note"],
                        native_interval=[row["start"], row["end"]],
                        reason=verdict_text,
                    )
                )

            by_filename = {r["filename"]: r for r in rows}
            for round_num in (21, 22, 23):
                fn_key = f"round{round_num}_filenames"
                fr_key = f"round{round_num}_new_frames"
                if fn_key in coverage and fr_key in coverage:
                    coverage[fr_key] = sum(
                        by_filename[fn]["gif_frames"] for fn in coverage[fn_key] if fn in by_filename
                    )

            for v in coverage["coverage"]:
                bv = v["bvid"]
                if bv in items_by_bv:
                    v["reviews"].append(
                        dict(
                            review=str((journal / "revision.json").resolve()),
                            status="quality_reencode",
                            note=f"1080P/高码率甜点画质升级（新GIF首尾2帧视觉复核）：{verdicts[bv].strip()}",
                        )
                    )

            coverage.update(
                bytes=sum(r["gif_bytes"] for r in rows),
                decoded_gif_frames=sum(r["gif_frames"] for r in rows),
                quality_revision_latest=str((journal / "revision.json").resolve()),
            )
            state["v24"]["production_batch"]["quality_revision_latest"] = str((journal / "revision.json").resolve())

            receipt = dict(
                committed_utc=datetime.now(timezone.utc).isoformat(),
                scope="第21-23轮全部15条新增成品登录态1080P/高码率重切升级（4-5 MiB甜点，长片单次缩放+256色）；新GIF首尾2帧视觉复核。",
                reencoded=updates,
                backup_dir=str(before.resolve()),
            )
            for k, value in (("published", rows), ("coverage", coverage), ("catalog", catalog), ("state", state)):
                save(paths[k], value)
            assert {r["filename"] for r in rows} == {p.name for p in FINAL.glob("*.gif")}
            save(journal / "revision.json", receipt)
        except Exception:
            for dest in touched:
                replace(before / dest.name, dest)
            for k, path in paths.items():
                prev = journal / f"{k}_before.json"
                if prev.is_file():
                    replace(prev, path)
            raise

        # Clean up redundant staged GIFs/JPEGs and superseded 720p raw_high files
        cleaned_files = 0
        reclaimed_bytes = 0
        for item in manifest["items"]:
            cand_dir = Path(item["candidate"]).parent
            for p in list(cand_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".gif", ".jpg", ".jpeg", ".png"}:
                    reclaimed_bytes += p.stat().st_size
                    p.unlink()
                    cleaned_files += 1
        for old_p in superseded_720_raws:
            if old_p.is_file():
                reclaimed_bytes += old_p.stat().st_size
                old_p.unlink()
                cleaned_files += 1
        if QR_ARTIFACT_PNG.is_file():
            QR_ARTIFACT_PNG.unlink(missing_ok=True)

    print(
        json.dumps(
            dict(
                upgraded=len(updates),
                total_gifs=len(rows),
                total_bytes=coverage["bytes"],
                cleaned_files=cleaned_files,
                reclaimed_bytes=reclaimed_bytes,
                receipt=str((journal / "revision.json").resolve()),
            ),
            ensure_ascii=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--commit", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        commit()


if __name__ == "__main__":
    main()
