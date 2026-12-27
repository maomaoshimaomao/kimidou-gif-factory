"""Collect only explicitly reviewed GIFs with verified Bilibili upload dates.

Run from any directory. Preserve existing file names and avoid overwriting media.
The review records and the full account-coverage ledger remain internal.
"""
from collections import Counter
from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import os
import re
import shutil

from PIL import Image

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
DEFAULT_ALLOWED_UIDS = frozenset({1249005795, 21084648})
_WIN_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_UNSAFE_FILENAME_RE = re.compile(r"""[<>:"/\\|?*\[\]'\u2018\u2019\u201a\u201b\u201c\u201d`$;!\x00-\x1f\x7f]+""")


def resolve_final_dir(repo_root: Path = ROOT) -> Path:
    env = os.environ.get("KIMIDOU_GIF_DIR", "").strip()
    if env:
        return Path(env).resolve()
    legacy = repo_root / "GIF精选_青椒基米斗_老吴TV"
    if legacy.is_dir():
        return legacy.resolve()
    return (repo_root / "output_gifs").resolve()


def allowed_uids() -> set[int]:
    uids = set(DEFAULT_ALLOWED_UIDS)
    raw = os.environ.get("KIMIDOU_AUTHORS", "").strip()
    if raw:
        for item in raw.split(","):
            part = item.strip()
            if not part:
                continue
            uid_s = part.split(":", 1)[0].strip()
            if uid_s:
                uids.add(int(uid_s))
    return uids


def is_uid_allowed(uid, *, allow_any: bool = False) -> bool:
    if allow_any or os.environ.get("KIMIDOU_ALLOW_ANY_AUTHOR", "").strip().lower() in ("1", "true", "yes"):
        return isinstance(uid, int) and uid > 0
    return uid in allowed_uids()


def sanitize_filename_segment(text: str, fallback: str = "author", max_len: int = 48) -> str:
    cleaned = _UNSAFE_FILENAME_RE.sub("_", str(text or ""))
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    if not cleaned or cleaned.upper() in _WIN_RESERVED_NAMES:
        cleaned = fallback
    return cleaned[:max_len].rstrip("._ ") or fallback


FINAL = resolve_final_dir(ROOT)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_signature(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev]


def checked_hash(row, final):
    path = final / row["filename"]
    signature = file_signature(path)
    expected = row.get("gif_sha256")
    if expected and row.get("verified_file_stat") == signature:
        return expected, signature
    actual = sha(path)
    if expected and actual != expected:
        raise ValueError(f"Published file changed: {path}")
    return actual, signature


@contextmanager
def production_lock(base):
    """Serialize production commands and release the lock when the process exits."""
    with (base / ".publication.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def overlap(a, b):
    intersection = min(a["end"], b["end"]) - max(a["start"], b["start"])
    return intersection > 0.4 * min(a["end"] - a["start"], b["end"] - b["start"])


def plan_publication(metadata, published, held, records, *, scoped=False, allow_any_author=False):
    """Validate the candidate subset and build the index before copying any GIFs."""
    published = [dict(row) for row in published]
    hashes = set()
    if scoped:
        for row in published:
            digest, signature = checked_hash(row, FINAL)
            hashes.add(digest)
            row.update(gif_sha256=digest, verified_file_stat=signature)
    else:
        hashes = {sha(FINAL / row["filename"]) for row in published}
    counters = Counter()
    previous = {}
    for row in published + held:
        counters[row["bvid"]] = max(counters[row["bvid"]], int(row["filename"].rsplit("_", 1)[-1].split(".")[0]))
        previous.setdefault(row["bvid"], []).append(row)
    copies = []
    skipped = 0
    for c, include_limited in records:
        bv = c.get("bvid") or c.get("BV")
        v = metadata.get(bv)
        row_allow_any = bool(allow_any_author or (v and v.get("allow_any_author")))
        if v is None or not is_uid_allowed(v.get("uid"), allow_any=row_allow_any):
            raise ValueError(f"Unverified uploader/date: {bv}")
        if c.get("source_limited") and not include_limited:
            continue  # exceptions need an explicit consolidated decision
        verdict = c.get("visual_verdict") or c.get("note") or c.get("qa")
        source = Path(c["gif"]).resolve()
        if BASE not in source.parents or source.suffix.lower() != ".gif" or not verdict:
            raise ValueError(f"Missing accepted review: {source}")
        start, end = float(c["start"]), float(c["end"])
        if not 0 <= start < end <= v["duration"] + 1.5:
            raise ValueError(f"Invalid source interval: {bv} {start}–{end}")
        candidate = dict(bvid=bv, start=start, end=end)
        if any(overlap(x, candidate) for x in previous.get(bv, ())):
            # The verified current output supersedes this review interval.
            # Its redundant staged media may have been cleaned after publication.
            skipped += 1
            continue
        source = source.resolve(strict=True)
        if scoped:
            # The finalizer has already decoded this GIF and checked its full timeline.
            frames = c["reviewed_gif_frames"]
        else:
            with Image.open(source) as gif:
                frames = gif.n_frames
                if frames < 2 or (c.get("reviewed_gif_frames") is not None and c["reviewed_gif_frames"] != frames):
                    raise ValueError(f"Review frame count mismatch: {source}")
        content = sha(source)
        if content in hashes:
            skipped += 1
            continue
        date = v["published"]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            raise ValueError(f"Invalid release date: {date}")
        counters[bv] += 1
        safe_author = sanitize_filename_segment(v["author"], fallback=f"UID_{v['uid']}")
        filename = f"{date}_{safe_author}_{bv}_{counters[bv]:02d}.gif"
        output = FINAL / filename
        if output.exists():
            raise FileExistsError(output)
        row = dict(candidate, filename=filename, publisher=v["author"], mid=v["uid"],
                              published_date=date, title=v["title"], category=c["category"], crop=c["crop"],
                              source_url=v["source_url"], source_gif=str(source), output_review=verdict,
                              gif_frames=frames, gif_bytes=source.stat().st_size, gif_sha256=content,
                              source_limited=bool(c.get("source_limited")))
        published.append(row)
        previous.setdefault(bv, []).append(row)
        copies.append(row)
        hashes.add(content)
    published.sort(key=lambda x: x["filename"])
    return published, copies, skipped


def copy_planned_gif(row, final):
    """Use a sibling staging file and refuse to overwrite a different existing GIF."""
    final.mkdir(parents=True, exist_ok=True)
    output = final / row["filename"]
    if output.exists():
        if sha(output) != row["gif_sha256"]:
            raise FileExistsError(output)
        return
    target = output.with_suffix(".gif.pending")
    shutil.copy2(row["source_gif"], target)
    if sha(target) != row["gif_sha256"]:
        raise ValueError(f"Staged file changed since review: {row['source_gif']}")
    target.replace(output)


def main():
    with production_lock(BASE):
        if (BASE / ".pending_publication.json").exists():
            raise RuntimeError("Resume the interrupted batch finalizer before running legacy publication.")
        metadata = {r["bvid"]: r for r in read(BASE / "catalog.json")["videos"]}
        path = BASE / "published.json"
        published = read(path) if path.exists() else []
        hold_path = BASE / "quality_hold.json"
        held = read(hold_path) if hold_path.exists() else []
        FINAL.mkdir(parents=True, exist_ok=True)
        records = ((c, p.parent.name == "root") for p in sorted(BASE.glob("*/records.json")) for c in read(p).get("clips", []))
        published, copies, skipped = plan_publication(metadata, published, held, records)
        for row in copies:
            copy_planned_gif(row, FINAL)
        tmp = path.with_suffix(".pending.json")
        tmp.write_text(json.dumps(published, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    print("Published:", len(published), "by uploader:", dict(Counter(r["publisher"] for r in published)))
    print("Skipped duplicates or already-published:", skipped)


if __name__ == "__main__":
    main()

