"""Transactional filename-based withdrawal of reviewed GIFs into quality_hold.

Reusable for both manual user selections and review_gallery.html exports.
Never permanently deletes media; moves withdrawn GIFs to cull_hold/<batch_id>/held/
and updates published.json, coverage.json, quality_hold.json, and CURRENT_STATE.json.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

BASE = Path(__file__).resolve().parent
WORK = BASE.parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from apply_length_revision import FINAL, digest, read, replace, save
from publish_batch import production_lock


def apply_cull(cull_map: dict, batch_id: str, *, note_prefix: str = "用户审片撤出"):
    if not cull_map:
        raise ValueError("Cull map is empty")
    for fn, reason in cull_map.items():
        if not isinstance(fn, str) or not fn.endswith(".gif") or "/" in fn or "\\" in fn:
            raise ValueError(f"Invalid GIF filename: {fn}")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Non-empty reason required for {fn}")

    cull_root = BASE / "cull_hold" / batch_id
    journal = cull_root / "revision"
    hold_dir = cull_root / "held"
    if journal.exists():
        raise FileExistsError(f"Batch journal already exists: {journal}")

    paths = {
        "published": BASE / "published.json",
        "coverage": BASE / "coverage.json",
        "quality_hold": BASE / "quality_hold.json",
        "state": WORK / "CURRENT_STATE.json",
    }

    with production_lock(BASE):
        rows = read(paths["published"])
        coverage = read(paths["coverage"])
        held = read(paths["quality_hold"]) if paths["quality_hold"].exists() else []
        state = read(paths["state"])

        if {r["filename"] for r in rows} != {p.name for p in FINAL.glob("*.gif")}:
            raise ValueError("FINAL GIF directory does not match published.json")

        by_filename = {r["filename"]: r for r in rows}
        missing = [fn for fn in cull_map if fn not in by_filename]
        if missing:
            raise KeyError(f"Filenames not in published.json: {missing}")

        plans = []
        for fn, reason in cull_map.items():
            row = by_filename[fn]
            dest = FINAL / fn
            if dest.parent.resolve() != FINAL.resolve() or digest(dest) != row["gif_sha256"]:
                raise ValueError(f"File integrity mismatch before withdrawal: {dest}")
            plans.append((row, dest, reason.strip()))

        journal.mkdir(parents=True)
        hold_dir.mkdir(parents=True, exist_ok=True)
        for k, path in paths.items():
            if path.exists():
                shutil.copy2(path, journal / f"{k}_before.json")

        moved = []
        withdrawn = []
        try:
            for row, dest, reason in plans:
                target = hold_dir / row["filename"]
                if target.exists():
                    raise FileExistsError(target)
                dest.replace(target)
                moved.append((dest, target))
                hold_row = dict(
                    row,
                    status="quality_hold",
                    held_file=str(target.resolve()),
                    quality_reason=f"{note_prefix}：{reason}",
                    withdrawn_utc=datetime.now(timezone.utc).isoformat(),
                )
                hold_row.pop("published_file", None)
                held.append(hold_row)
                withdrawn.append(
                    dict(
                        bvid=row["bvid"],
                        filename=row["filename"],
                        bytes=row["gif_bytes"],
                        reason=reason,
                        held_file=str(target.resolve()),
                    )
                )

            removed_names = set(cull_map.keys())
            rows = [r for r in rows if r["filename"] not in removed_names]

            names_by_bv = {}
            for row in rows:
                names_by_bv.setdefault(row["bvid"], []).append(row["filename"])

            removed_by_bv = {}
            for row, _, reason in plans:
                removed_by_bv.setdefault(row["bvid"], []).append((row["filename"], reason))

            receipt_path = (journal / "revision.json").resolve()
            for v in coverage["coverage"]:
                bv = v["bvid"]
                if bv not in removed_by_bv:
                    continue
                remaining_clips = names_by_bv.get(bv, [])
                v["clips"] = remaining_clips
                reasons_joined = "；".join(f"{fn}({rsn})" for fn, rsn in removed_by_bv[bv])
                if not remaining_clips:
                    v["status"] = "quality_hold"
                    v["quality_hold"] = f"{note_prefix}：{reasons_joined}"
                v["reviews"].append(
                    dict(
                        review=str(receipt_path),
                        status="quality_hold",
                        note=f"{note_prefix}：{reasons_joined}",
                    )
                )

            held_bvs = {r["bvid"] for r in held}
            coverage.update(
                published_gifs=len(rows),
                published_source_count=len(names_by_bv),
                author_gifs=dict(Counter(r["publisher"] for r in rows)),
                bytes=sum(r["gif_bytes"] for r in rows),
                decoded_gif_frames=sum(r["gif_frames"] for r in rows),
                quality_held_count=len(held),
                quality_held_source_count=len(held_bvs),
                source_limited=sum(bool(r.get("source_limited")) for r in rows),
                quality_revision_latest=str(receipt_path),
            )
            coverage["no_qualified_count"] = (
                len(coverage["coverage"]) - len(names_by_bv) - len(held_bvs - names_by_bv.keys())
            )

            batch = state["v24"]["production_batch"]
            batch.update(
                approved_gifs=len(rows),
                quality_held_gifs=len(held),
                quality_revision_latest=str(receipt_path),
            )

            receipt = dict(
                batch_id=batch_id,
                committed_utc=datetime.now(timezone.utc).isoformat(),
                withdrawn_count=len(withdrawn),
                remaining_published=len(rows),
                reclaimed_final_bytes=sum(x["bytes"] for x in withdrawn),
                withdrawn=withdrawn,
            )
            for k, val in (("published", rows), ("coverage", coverage), ("quality_hold", held), ("state", state)):
                save(paths[k], val)
            assert {r["filename"] for r in rows} == {p.name for p in FINAL.glob("*.gif")}
            save(receipt_path, receipt)
        except Exception:
            for dest, target in reversed(moved):
                if target.is_file() and not dest.exists():
                    target.replace(dest)
            for k, path in paths.items():
                prev = journal / f"{k}_before.json"
                if prev.is_file():
                    replace(prev, path)
            raise

    print(
        json.dumps(
            dict(
                batch_id=batch_id,
                withdrawn=len(withdrawn),
                remaining=len(rows),
                quality_held_total=len(held),
                receipt=str(receipt_path),
            ),
            ensure_ascii=False,
        )
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, help="Unique batch name, e.g. user_cull_01")
    parser.add_argument("--cull-json", type=Path, required=True, help="JSON dict mapping filename -> reason")
    parser.add_argument("--note-prefix", default="用户审片撤出")
    args = parser.parse_args()
    raw = json.loads(args.cull_json.read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        cull_map = {item["filename"]: item.get("reason", "用户审片淘汰") for item in raw}
    elif isinstance(raw, dict):
        cull_map = raw
    else:
        raise ValueError("cull JSON must be a dict {filename: reason} or list of {filename, reason}")
    apply_cull(cull_map, args.batch_id, note_prefix=args.note_prefix)


if __name__ == "__main__":
    main()
