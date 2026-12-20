"""Apply the visually reviewed November 29 quality corrections once."""
from collections import Counter
from pathlib import Path
import json
import shutil

from PIL import Image
from apply_length_revision import BASE, FINAL, digest, read, replace, save

Q = BASE / "quality_repair"

# These are reviewed decisions, not an automatic sharpness-score threshold.
REENCODE = {
    "BV1PhhJ6kEkX": "马与狗的边缘及毛发层次改善，天空和马身色带减少。",
    "BV16Cat6bEpQ": "原生裁框不放大，黑狗眼鼻、头部渐变和背景色块改善。",
    "BV17eah6AEau": "起势时远处主体仍小；新导出增加原有细节，保留幼猫摔坐完整动作。",
    "BV185sZ6LEzM": "暗场原画仍软，但较大色带减轻；双猫跳上贴近的动作可辨。",
    "BV1casc6qEVL": "减少毛色块，保留原版完整动作周期与固定裁框；原片快速翻滚仍有真实运动拖影。",
}
HOLD = {
    "BV1eMsZ6JEHg": "用户点名。已取得正常公开720p完整原片，原帧时间一致；换源、提尺寸和色数仍无法让关键抱滚姿态清晰，不进入精选。",
    "BV1V11JzVExA": "原片核心扑动阶段甩镜造成全画面拖影，稳定尾帧不足以补救完整动作；不通过截短来掩盖。",
}


def main():
    paths = {k: BASE / (k + ".json") for k in ("published", "coverage", "catalog", "quality_hold")}
    paths["state"] = BASE.parents[1] / "CURRENT_STATE.json"
    rows = read(paths["published"])
    coverage = read(paths["coverage"])
    catalog = read(paths["catalog"])
    state = read(paths["state"])
    held = read(paths["quality_hold"]) if paths["quality_hold"].exists() else []
    journal = Q / "revision"
    if journal.exists():
        raise FileExistsError(journal)
    plans = []
    for row in rows:
        bv = row["bvid"]
        if bv not in REENCODE and bv not in HOLD:
            continue
        filename = row["filename"]
        dest = FINAL / filename
        if dest.parent.resolve() != FINAL.resolve() or digest(dest) != row["gif_sha256"]:
            raise ValueError(f"Unexpected original file {dest}")
        if bv in HOLD:
            plans.append((row, dest, None, None))
            continue
        candidate = Q / "reencode" / Path(filename).stem / "clip.gif"
        audit = read(candidate.with_name("audit.json"))
        assert audit["start"] == row["start"] and audit["end"] == row["end"] and audit["crop"] == row["crop"]
        assert audit["gif"]["colors"] == 256 and audit["gif"]["cadence"] == "adaptive"
        assert audit["content_speed"] == 1 and audit["concatenated_segments"] == 1
        with Image.open(candidate) as im:
            assert im.format == "GIF" and im.n_frames == audit["gif"]["decoded_frames"]
            total = 0
            for i in range(im.n_frames):
                im.seek(i)
                im.load()
                total += im.info["duration"]
            assert total == audit["gif"]["duration_ms"]
            assert abs(total / 1000 - (row["end"] - row["start"])) <= .01
        plans.append((row, dest, candidate, audit))
    assert len(plans) == 9 and sum(p[2] is None for p in plans) == 2
    before = journal / "before"
    hold_dir = Q / "held"
    before.mkdir(parents=True)
    hold_dir.mkdir(exist_ok=True)
    for k, path in paths.items():
        if path.exists():
            shutil.copy2(path, journal / (k + "_before.json"))
    for row, path, _, _ in plans:
        shutil.copy2(path, before / row["filename"])
    updates, withdrawn, touched = [], [], []
    try:
        for row, dest, candidate, audit in plans:
            bv = row["bvid"]
            touched.append(dest)
            if candidate is None:
                target = hold_dir / row["filename"]
                if target.exists():
                    raise FileExistsError(target)
                dest.replace(target)
                hold_row = dict(row, status="quality_hold", held_file=str(target.resolve()), quality_reason=HOLD[bv])
                hold_row.pop("published_file", None)
                held.append(hold_row)
                withdrawn.append(dict(bvid=bv, filename=row["filename"], reason=HOLD[bv], held_file=str(target)))
                continue
            old_bytes = row["gif_bytes"]
            replace(candidate, dest)
            new_hash = digest(dest)
            assert new_hash == digest(candidate)
            row.update(
                source_gif=str(candidate.resolve()), source_gif_retention="redundant_stage_deleted_final_preserved",
                retained_source_audit=str(candidate.with_name("audit.json").resolve()),
                published_file=str(dest.resolve()), gif_sha256=new_hash, gif_bytes=dest.stat().st_size,
                gif_frames=audit["gif"]["decoded_frames"],
                output_review=row["output_review"] + " 画质复审：实际新旧GIF同时间画面对照；新GIF全帧核看。" + REENCODE[bv],
                quality_revision=dict(colors=256, width=audit["gif"]["width"], previous_bytes=old_bytes),
            )
            updates.append(dict(bvid=bv, filename=row["filename"], old_bytes=old_bytes, new_bytes=row["gif_bytes"],
                                frames=row["gif_frames"], native_interval=[row["start"], row["end"]],
                                reason=REENCODE[bv]))
        rows = [r for r in rows if r["bvid"] not in HOLD]
        names_by_bv = {}
        for row in rows:
            names_by_bv.setdefault(row["bvid"], []).append(row["filename"])
        for v in coverage["coverage"]:
            bv = v["bvid"]
            if bv in HOLD:
                v["status"] = "quality_hold"
                v["clips"] = []
                v["quality_hold"] = HOLD[bv]
            if bv in HOLD or bv in REENCODE:
                v["reviews"].append(dict(review=str(journal / "revision.json"),
                                         status="quality_hold" if bv in HOLD else "quality_reencode",
                                         note=HOLD.get(bv) or REENCODE[bv]))
        receipt = dict(reencoded=updates, held=withdrawn,
                       screened_other_gifs=45, high_source_check=str(Q / "quality_source_BV1eMsZ6JEHg.json"),
                       scope="所有既有成品代表帧筛查；七条新导出逐帧核看；非完整原片漏检评测。")
        coverage.update(
            published_gifs=len(rows), published_source_count=len(names_by_bv),
            author_gifs=dict(Counter(r["publisher"] for r in rows)),
            bytes=sum(r["gif_bytes"] for r in rows), decoded_gif_frames=sum(r["gif_frames"] for r in rows),
            no_qualified_count=sum(v["status"] == "no_qualified" for v in coverage["coverage"]),
            quality_held_count=len(held), quality_held_source_count=len({r["bvid"] for r in held}),
            source_limited=sum(bool(r.get("source_limited")) for r in rows),
            quality_revision_latest=str(journal / "revision.json"),
        )
        # Keep historical no-qualifying-clip semantics even if author-review
        # status names differ from the current spelling.
        coverage["no_qualified_count"] = len(coverage["coverage"]) - len(names_by_bv) - len({r["bvid"] for r in held} - names_by_bv.keys())
        high = read(Q / "quality_source_BV1eMsZ6JEHg.json")["higher_raw"]
        next(v for v in catalog["videos"] if v["bvid"] == "BV1eMsZ6JEHg")["quality_variant"] = high
        batch = state["v24"]["production_batch"]
        batch.update(approved_gifs=len(rows), quality_held_gifs=len(held), quality_revision_latest=str(journal / "revision.json"))
        for k, value in (("published", rows), ("coverage", coverage), ("catalog", catalog), ("quality_hold", held), ("state", state)):
            save(paths[k], value)
        assert {r["filename"] for r in rows} == {p.name for p in FINAL.glob("*.gif")}
        save(journal / "revision.json", receipt)
    except Exception:
        for p in touched:
            replace(before / p.name, p)
            h = hold_dir / p.name
            if h.is_file():
                h.unlink()
        for k, p in paths.items():
            previous = journal / (k + "_before.json")
            if previous.is_file():
                replace(previous, p)
            elif p.is_file():
                p.unlink()
        raise
    print(json.dumps(dict(remaining=len(rows), improved=len(updates), held=len(withdrawn),
                          current_bytes=coverage["bytes"], frames=sum(r["frames"] for r in updates)), ensure_ascii=False))


if __name__ == "__main__":
    main()
