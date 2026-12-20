"""Transactional sweet-spot (4-5 MiB) quality upgrade for sub-3 MiB Round 21-23 GIFs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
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

Q = BASE / "quality_repair_r21_23"
RAW_HIGH = Q / "raw_high"
REENCODE = Q / "reencode"
MANIFEST = Q / "prepare_manifest.json"
VERDICTS = Q / "visual_verdicts.json"

TARGET_BVIDS = [
    "BV1ERp96yErD",
    "BV1Bspx6hEJv",
    "BV1U1sb6hEZx",
    "BV1A9kSzBEj7",
    "BV1AZpN6EESG",
    "BV1YWsa6VEHB",
    "BV1p8yBzGExS",
    "BV1YLHr6fEJp",
    "BV1jSsz6zEQW",
    "BV1Cdkbz2EtX",
]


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


def _verify_high_variant(high_path: Path, orig_raw: Path, cat_entry: dict, row: dict):
    meta = acq.visual_stream(high_path, cat_entry["duration"])
    if meta["dimensions"] != cat_entry["dimensions"]:
        raise ValueError(f"Dimension mismatch: {meta['dimensions']} != {cat_entry['dimensions']}")
    if meta["decoded_frames"] != cat_entry["decoded_frames"]:
        raise ValueError(f"Frame count mismatch: {meta['decoded_frames']} != {cat_entry['decoded_frames']}")
    orig_rows, _, _ = render_cycle.prepare_clip(orig_raw, row["start"], row["end"], row["crop"], max_width=360)
    high_rows, _, _ = render_cycle.prepare_clip(high_path, row["start"], row["end"], row["crop"], max_width=360)
    if abs(len(high_rows) - len(orig_rows)) > 1:
        raise ValueError(f"Clip native frame count mismatch: {len(high_rows)} vs {len(orig_rows)}")
    if abs(high_rows[0]["source_time"] - orig_rows[0]["source_time"]) > 0.04:
        raise ValueError("Clip start PTS shifted > 0.04s")
    if abs(high_rows[-1]["source_time"] - orig_rows[-1]["source_time"]) > 0.04:
        raise ValueError("Clip end PTS shifted > 0.04s")
    return dict(
        path=str(high_path.resolve()),
        bytes=high_path.stat().st_size,
        decoded_frames=meta["decoded_frames"],
        duration_seconds=meta["duration_seconds"],
        dimensions=meta["dimensions"],
        audio_streams=meta["audio_streams"],
        complete=True,
        native_pts_strict=True,
    )


def _try_fetch_high_raw(bv: str, cat_entry: dict, row: dict, last_net_ts: list):
    orig_raw = Path(cat_entry["raw"]).resolve(strict=True)
    local_info = _probe_local(orig_raw)
    RAW_HIGH.mkdir(parents=True, exist_ok=True)
    high_path = RAW_HIGH / f"{bv}.mp4"

    if high_path.is_file():
        try:
            qv = _verify_high_variant(high_path, orig_raw, cat_entry, row)
            hi = _probe_local(high_path)
            return high_path, qv, f"reused_high_{hi['codec']}_{hi['kbps']}k_vs_{local_info['codec']}_{local_info['kbps']}k"
        except Exception:
            high_path.unlink(missing_ok=True)

    if local_info["codec"] == "h264" and local_info["kbps"] >= 1200:
        return orig_raw, None, f"kept_orig_{local_info['codec']}_{local_info['kbps']}k"

    if last_net_ts[0] is not None:
        rem = 10.0 - (time.monotonic() - last_net_ts[0])
        if rem > 0:
            time.sleep(rem)

    probe_opts = dict(
        format="bv[ext=mp4]",
        format_sort=["res", "fps", "tbr", "vbr"],
        noplaylist=True,
        retries=0,
        fragment_retries=0,
        extractor_retries=0,
        socket_timeout=20,
        cachedir=False,
        quiet=True,
    )
    try:
        with yt_dlp.YoutubeDL(probe_opts) as dl:
            info = dl.extract_info(cat_entry["source_url"], download=False)
        last_net_ts[0] = time.monotonic()
        sel_tbr = float(info.get("tbr") or info.get("vbr") or 0.0)
        sel_vcodec = str(info.get("vcodec") or "")
        sel_dims = [int(info.get("width") or 0), int(info.get("height") or 0)]
        better_codec = sel_vcodec.startswith("avc") and local_info["codec"] != "h264"
        better_bitrate = sel_tbr > local_info["kbps"] * 1.15
        if sel_dims != cat_entry["dimensions"] or not (better_codec or better_bitrate):
            return orig_raw, None, f"kept_orig_{local_info['codec']}_{local_info['kbps']}k_best_public_{sel_vcodec}_{round(sel_tbr)}k"

        dl_opts = dict(
            probe_opts,
            outtmpl=str(RAW_HIGH / f"{bv}.%(ext)s"),
            overwrites=False,
            noprogress=True,
        )
        with yt_dlp.YoutubeDL(dl_opts) as dl:
            dl.extract_info(cat_entry["source_url"], download=True)
        last_net_ts[0] = time.monotonic()
        if not high_path.is_file():
            raise FileNotFoundError(f"Expected download not found: {high_path}")
        qv = _verify_high_variant(high_path, orig_raw, cat_entry, row)
        hi = _probe_local(high_path)
        return high_path, qv, f"fetched_{info.get('format_id')}_{hi['codec']}_{hi['kbps']}k_vs_{local_info['codec']}_{local_info['kbps']}k"
    except Exception as exc:
        last_net_ts[0] = time.monotonic()
        for stray in RAW_HIGH.glob(f"{bv}.*"):
            stray.unlink(missing_ok=True)
        return orig_raw, None, f"fallback_orig_{local_info['codec']}_{local_info['kbps']}k({type(exc).__name__}: {exc})"


def prepare():
    rows = read(BASE / "published.json")
    catalog = read(BASE / "catalog.json")
    cat_by_bv = {v["bvid"]: v for v in catalog["videos"]}
    targets = [r for r in rows if r["bvid"] in TARGET_BVIDS]
    targets.sort(key=lambda r: TARGET_BVIDS.index(r["bvid"]))
    if len(targets) != len(TARGET_BVIDS):
        raise ValueError(f"Expected {len(TARGET_BVIDS)} targets, found {len(targets)}")

    Q.mkdir(parents=True, exist_ok=True)
    REENCODE.mkdir(parents=True, exist_ok=True)
    last_net_ts = [None]
    items = []

    for row in targets:
        bv = row["bvid"]
        if row["gif_bytes"] >= 3 * 1024 * 1024:
            raise ValueError(f"Target {bv} is already >= 3 MiB ({row['gif_bytes']})")
        cat_entry = cat_by_bv[bv]
        chosen_source, quality_variant, source_note = _try_fetch_high_raw(bv, cat_entry, row, last_net_ts)

        stem = Path(row["filename"]).stem
        out_dir = REENCODE / stem
        if out_dir.exists():
            shutil.rmtree(out_dir)

        audit = render_cycle.export_sweet_spot_cycle(
            chosen_source,
            row["start"],
            row["end"],
            row["crop"],
            out_dir,
            write_mp4_preview=False,
        )
        make_export_packets(
            out_dir / "clip.gif",
            None,
            out_dir / "visual_evidence",
            mp4_mode="none",
            gif_mode="endpoints",
        )
        entry = dict(
            bvid=bv,
            filename=row["filename"],
            old_bytes=row["gif_bytes"],
            old_mib=round(row["gif_bytes"] / 1048576, 2),
            new_bytes=audit["gif"]["bytes"],
            new_mib=round(audit["gif"]["bytes"] / 1048576, 2),
            width=audit["gif"]["width"],
            height=audit["gif"]["height"],
            colors=audit["gif"]["colors"],
            fps=audit["gif"]["requested_fps"],
            frames=audit["gif"]["decoded_frames"],
            used_high_raw=quality_variant is not None,
            source_note=source_note,
            quality_variant=quality_variant,
            candidate=str((out_dir / "clip.gif").resolve()),
            endpoint_sheet=str((out_dir / "visual_evidence" / "gif_001.jpg").resolve()),
        )
        items.append(entry)
        print(
            f"{bv} | {entry['old_mib']:.2f}M -> {entry['new_mib']:.2f}M | "
            f"{entry['width']}x{entry['height']} {entry['colors']}c {entry['fps']}fps ({entry['frames']}f) | "
            f"{entry['source_note']}",
            flush=True,
        )

    save(MANIFEST, dict(prepared_utc=datetime.now(timezone.utc).isoformat(), items=items))
    print(f"PREPARED {len(items)} clips -> {MANIFEST}", flush=True)


def commit():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Run --prepare first: {MANIFEST}")
    if not VERDICTS.is_file():
        raise FileNotFoundError(f"Visual verdicts required before commit: {VERDICTS}")

    manifest = read(MANIFEST)
    verdicts = read(VERDICTS)
    items_by_bv = {x["bvid"]: x for x in manifest["items"]}
    if set(items_by_bv) != set(TARGET_BVIDS):
        raise ValueError("Manifest BV set mismatch")
    for bv in TARGET_BVIDS:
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
            assert audit["start"] == row["start"] and audit["end"] == row["end"] and audit["crop"] == row["crop"]
            assert audit["gif"]["colors"] == 256 and audit["gif"]["cadence"] == "adaptive"
            assert audit["gif"]["width"] <= row["crop"][2] - row["crop"][0]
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
            if new_hash in existing_hashes:
                raise ValueError(f"Duplicate output hash for {bv}")
            existing_hashes.add(new_hash)
            plans.append((row, dest, candidate, audit, item, new_hash))

        assert len(plans) == len(TARGET_BVIDS)

        before = journal / "before"
        before.mkdir(parents=True)
        for k, path in paths.items():
            shutil.copy2(path, journal / f"{k}_before.json")
        for row, dest, _, _, _, _ in plans:
            shutil.copy2(dest, before / row["filename"])

        updates = []
        touched = []
        try:
            cat_by_bv = {v["bvid"]: v for v in catalog["videos"]}
            for row, dest, candidate, audit, item, new_hash in plans:
                bv = row["bvid"]
                old_bytes = row["gif_bytes"]
                replace(candidate, dest)
                touched.append(dest)
                assert digest(dest) == new_hash
                new_sig = file_signature(dest)
                w = audit["gif"]["width"]
                fps = audit["gif"]["requested_fps"]
                verdict_text = verdicts[bv].strip()
                src_tag = "高码率公开30064源" if item["used_high_raw"] else "原留存公开源"
                row.update(
                    source_gif=str(candidate.resolve()),
                    source_gif_retention="redundant_stage_deleted_final_preserved",
                    retained_source_audit=str(candidate.with_name("audit.json").resolve()),
                    published_file=str(dest.resolve()),
                    gif_sha256=new_hash,
                    gif_bytes=dest.stat().st_size,
                    gif_frames=audit["gif"]["decoded_frames"],
                    verified_file_stat=new_sig,
                    output_review=(
                        row["output_review"]
                        + f" 甜点画质升级（{w}w/256色/{fps}fps自适应/{src_tag}）：新GIF首尾2帧视觉复核，{verdict_text}"
                    ),
                    quality_revision=dict(
                        colors=256,
                        width=w,
                        fps=fps,
                        previous_bytes=old_bytes,
                        high_bitrate_public_source=bool(item["used_high_raw"]),
                    ),
                )
                if item.get("quality_variant"):
                    cat_by_bv[bv]["quality_variant"] = item["quality_variant"]
                updates.append(
                    dict(
                        bvid=bv,
                        filename=row["filename"],
                        old_bytes=old_bytes,
                        new_bytes=row["gif_bytes"],
                        width=w,
                        height=audit["gif"]["height"],
                        colors=256,
                        fps=fps,
                        frames=row["gif_frames"],
                        high_bitrate_public_source=bool(item["used_high_raw"]),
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
                    coverage[fr_key] = sum(by_filename[fn]["gif_frames"] for fn in coverage[fn_key] if fn in by_filename)

            for v in coverage["coverage"]:
                bv = v["bvid"]
                if bv in items_by_bv:
                    v["reviews"].append(
                        dict(
                            review=str((journal / "revision.json").resolve()),
                            status="quality_reencode",
                            note=f"甜点画质升级（新GIF首尾2帧视觉复核）：{verdicts[bv].strip()}",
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
                scope="第21-23轮全部10条低于3 MiB的新增成品甜点画质升级（4-5 MiB）；新GIF首尾2帧视觉复核。",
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

        # Clean up redundant staged GIFs/JPEGs after verified commit; keep audit.json, raw_high, and revision/
        cleaned_files = 0
        reclaimed_bytes = 0
        for item in manifest["items"]:
            cand_dir = Path(item["candidate"]).parent
            for p in list(cand_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".gif", ".jpg", ".jpeg", ".png"}:
                    reclaimed_bytes += p.stat().st_size
                    p.unlink()
                    cleaned_files += 1

    print(
        json.dumps(
            dict(
                upgraded=len(updates),
                total_gifs=len(rows),
                total_bytes=coverage["bytes"],
                cleaned_stage_files=cleaned_files,
                reclaimed_stage_bytes=reclaimed_bytes,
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
