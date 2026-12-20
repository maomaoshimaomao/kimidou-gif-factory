"""Publish reviewed longer source intervals and archive superseded short GIFs."""
from collections import Counter
from pathlib import Path
import argparse
import json
import shutil

from PIL import Image

from apply_length_revision import BASE, FINAL, digest, read, replace, save
from publish_batch import overlap


def validate_interval(new, old, unrelated):
    start, end = new["start"], new["end"]
    if not old or not 0 <= start < end:
        raise ValueError("Missing or invalid original interval")
    for row in old:
        dur = row["end"] - row["start"]
        intersection = min(end, row["end"]) - max(start, row["start"])
        if row["bvid"] != new["bvid"] or end - start <= dur or intersection < .8 * dur:
            raise ValueError("Revision drops the old action or crosses source videos")
    if any(r["bvid"] == new["bvid"] and overlap(r, new) for r in unrelated):
        raise ValueError("Revision also overlaps another published event")


def apply(plan, journal):
    manifest, coverage_path = BASE / "published.json", BASE / "coverage.json"
    state_path = BASE.parents[1] / "CURRENT_STATE.json"
    rows, coverage, state = read(manifest), read(coverage_path), read(state_path)
    old_by_name = {r["filename"]: r for r in rows}
    if {f.name for f in FINAL.glob("*.gif")} != old_by_name.keys():
        raise ValueError("GIF folder and manifest differ")
    taken, new_rows, prepared = set(), [], []
    hashes = {r["gif_sha256"] for r in rows}
    for c in plan:
        names = c["replaces"]
        if not names or len(set(names)) != len(names) or taken.intersection(names):
            raise ValueError("Repeated or missing replacement names")
        old = [old_by_name[n] for n in names]
        chosen = min(names)
        new = old_by_name[chosen].copy()
        validate_interval(c, old, [r for r in rows if r["filename"] not in names])
        g = Path(c["gif"]).resolve(strict=True)
        if BASE not in g.parents or g.suffix != ".gif" or not c["note"]:
            raise ValueError("Missing local reviewed GIF")
        audit = read(g.with_name("audit.json"))
        frames = c["reviewed_gif_frames"]
        raw = Path(audit["source"]).resolve(strict=True)
        if (any(abs(audit[k] - c[k]) > 1e-5 for k in ("start", "end"))
                or audit["crop"] != c["crop"] or new["bvid"].casefold() not in raw.name.casefold()
                or audit["gif"]["cadence"] != "adaptive" or audit["gif"]["decoded_frames"] != frames):
            raise ValueError(f"Output evidence disagrees: {chosen}")
        with Image.open(g) as im:
            if im.format != "GIF" or im.n_frames != frames:
                raise ValueError("Invalid GIF or mismatched review count")
            duration_ms = 0
            for i in range(frames):
                im.seek(i)
                im.load()
                duration_ms += im.info["duration"]
            if abs(duration_ms / 1000 - (c["end"] - c["start"])) > .011:
                raise ValueError("GIF length differs from the native source interval")
        new_hash = digest(g)
        if new_hash in hashes:
            raise ValueError("Revision is a duplicate")
        hashes.add(new_hash)
        for row in old:
            if digest(FINAL / row["filename"]) != row["gif_sha256"]:
                raise ValueError("Existing output changed")
        new.update(start=c["start"], end=c["end"], crop=c["crop"], category=c["category"],
                   source_gif=str(g), gif_sha256=new_hash, gif_frames=frames, gif_bytes=g.stat().st_size,
                   output_review=c["note"], source_limited=bool(c.get("source_limited", new.get("source_limited"))))
        new_rows.append(new)
        taken.update(names)
        prepared.append((new, names, g))

    if not prepared or journal.exists() or journal.parent != BASE:
        raise ValueError("Expected a new local revision journal and nonempty plan")
    final_rows = sorted([r for r in rows if r["filename"] not in taken] + new_rows,
                        key=lambda r: r["filename"])
    before = journal / "before"
    before.mkdir(parents=True)
    for name in sorted(taken):
        shutil.copy2(FINAL / name, before / name)
    metadata_files = (manifest, coverage_path, state_path)
    for p in metadata_files:
        shutil.copy2(p, before / p.name)
    changes = []
    try:
        for row, names, g in prepared:
            f = FINAL / row["filename"]
            replace(g, f)
            if digest(f) != row["gif_sha256"]:
                raise ValueError(f"Replacement copy failed: {f}")
            for retired in set(names) - {f.name}:
                (FINAL / retired).unlink()
            changes.append(dict(bvid=row["bvid"], replaces=names, file=f.name,
                                start=row["start"], end=row["end"], frames=row["gif_frames"]))
        if {f.name for f in FINAL.glob("*.gif")} != {r["filename"] for r in final_rows}:
            raise ValueError("Unexpected final folder contents")
        by_bvid = {}
        for r in final_rows:
            by_bvid.setdefault(r["bvid"], []).append(r["filename"])
        coverage.update(published_gifs=len(final_rows), author_gifs=dict(Counter(r["publisher"] for r in final_rows)),
                        bytes=sum(r["gif_bytes"] for r in final_rows), decoded_gif_frames=sum(r["gif_frames"] for r in final_rows))
        for r in coverage["coverage"]:
            if r["bvid"] in by_bvid:
                r["clips"] = by_bvid[r["bvid"]]
        revision = dict(changes=changes, archive=str(before))
        coverage.setdefault("continuity_revisions", []).append(revision)
        state["v24"]["production_batch"]["approved_gifs"] = len(final_rows)
        save(manifest, final_rows)
        save(coverage_path, coverage)
        save(state_path, state)
        save(journal / "revision.json", revision)
    except Exception:
        for n in taken:
            replace(before / n, FINAL / n)
        for p in metadata_files:
            replace(before / p.name, p)
        raise
    print(json.dumps(dict(total=len(final_rows), changes=changes), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("journal", type=Path)
    args = parser.parse_args()
    apply(read(args.plan), args.journal.resolve())
