"""Replace only the latest batch's reviewed GIFs; preserve the previous files."""
from pathlib import Path
import hashlib
import json
import os
import shutil

from PIL import Image

BASE = Path(__file__).resolve().parent


def _resolve_final_dir() -> Path:
    env = os.environ.get("KIMIDOU_GIF_DIR", "").strip()
    if env:
        return Path(env).resolve()
    legacy = BASE.parents[2] / "GIF精选_青椒基米斗_老吴TV"
    if legacy.is_dir():
        return legacy.resolve()
    return (BASE.parents[2] / "output_gifs").resolve()


FINAL = _resolve_final_dir()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    tmp = path.with_suffix(".pending.json")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(source, target):
    tmp = target.with_name(target.name + ".pending")
    shutil.copy2(source, tmp)
    tmp.replace(target)


def main():
    published_path, coverage_path = BASE / "published.json", BASE / "coverage.json"
    rows, coverage = read(published_path), read(coverage_path)
    current = {r["bvid"]: r for r in rows if r["filename"] in coverage["round3_filenames"]}
    if len(current) != 6:
        raise ValueError("Expected six entries from the latest batch")
    revisions, notes, evidence = {}, {}, {}
    for path in sorted(BASE.glob("length_review_*/records.json")):
        record = read(path)
        for bv, v in record["videos"].items():
            if bv not in current or bv in notes:
                raise ValueError(f"Unexpected or repeated review: {bv}")
            notes[bv] = v
            evidence[bv] = str(path)
        for c in record["clips"]:
            bv = c.get("BV") or c["bvid"]
            if bv in revisions:
                raise ValueError(f"Multiple revisions: {bv}")
            revisions[bv] = c
    if notes.keys() != current.keys() or not revisions.keys() <= current.keys():
        raise ValueError("Every latest-batch GIF needs a final review")

    journal = BASE / "length_revision"
    backup = journal / "before"
    if journal.exists():
        raise FileExistsError("The length-revision checkpoint already exists")
    plans = []
    for bv, c in revisions.items():
        row = current[bv]
        f = FINAL / row["filename"]
        g = Path(c["gif"]).resolve(strict=True)
        if BASE not in g.parents or f.parent != FINAL or g.suffix.lower() != ".gif":
            raise ValueError("Unapproved GIF path")
        a = read(g.with_name("audit.json"))
        prev = row["end"] - row["start"]
        duration = c["end"] - c["start"]
        if (duration <= prev or c["end"] <= row["start"] or row["end"] <= c["start"]
                or a["start"] != c["start"] or a["end"] != c["end"] or a["crop"] != c["crop"]
                or a["gif"]["cadence"] != "adaptive" or digest(f) != row["gif_sha256"]):
            raise ValueError(f"Revision does not match a longer reviewed interval: {bv}")
        with Image.open(g) as im:
            if im.format != "GIF" or im.n_frames != c["reviewed_gif_frames"]:
                raise ValueError(f"Actual output frame count changed: {bv}")
            for i in range(im.n_frames):
                im.seek(i)
                im.load()
        new_hash = digest(g)
        if any(r["gif_sha256"] == new_hash for r in rows):
            raise ValueError(f"Duplicate output: {bv}")
        plans.append((bv, c, row, f, g, prev, duration, new_hash))

    backup.mkdir(parents=True)
    shutil.copy2(published_path, journal / "published_before.json")
    shutil.copy2(coverage_path, journal / "coverage_before.json")
    for _, _, row, f, _, _, _, _ in plans:
        shutil.copy2(f, backup / row["filename"])
    changes = []
    touched = []
    try:
        for bv, c, row, f, g, prev, duration, new_hash in plans:
            replace(g, f)
            touched.append(f)
            if digest(f) != new_hash:
                raise ValueError("Replacement verification failed")
            changes.append(dict(bvid=bv, file=f.name, old_seconds=prev, new_seconds=duration,
                                previous_sha256=row["gif_sha256"], current_sha256=new_hash))
            row.update(start=c["start"], end=c["end"], crop=c["crop"], category=c["category"],
                       source_gif=str(g), gif_sha256=new_hash, gif_frames=c["reviewed_gif_frames"],
                       gif_bytes=f.stat().st_size, output_review=c["note"])
        revision = dict(reviews=notes, updated=changes, old_outputs=str(backup))
        coverage["round3_length_revision"] = revision
        coverage["round3_new_frames"] = sum(x["gif_frames"] for x in current.values())
        coverage["bytes"] = sum((FINAL / x["filename"]).stat().st_size for x in rows)
        coverage["decoded_gif_frames"] = sum(x["gif_frames"] for x in rows)
        for v in coverage.get("coverage", []):
            if v["bvid"] in current:
                n = notes[v["bvid"]]
                v["reviews"].append(dict(review=evidence[v["bvid"]], status=n["status"], note=n["note"]))
        save(published_path, rows)
        save(coverage_path, coverage)
        save(journal / "revision.json", revision)
    except Exception:
        for f in touched:
            replace(backup / f.name, f)
        replace(journal / "published_before.json", published_path)
        replace(journal / "coverage_before.json", coverage_path)
        raise
    print(json.dumps(changes, ensure_ascii=False))


if __name__ == "__main__":
    main()

