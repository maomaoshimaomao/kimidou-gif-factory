"""Remove completed production-only waste; preserve source/evidence needed to recut.

Run only after acquisition, visual reviews and publication have concluded.
Use --apply after reviewing the default dry-run totals.
"""
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import re

from apply_length_revision import BASE, FINAL, digest, read, save
from publish_batch import checked_hash, overlap, production_lock

MEDIA = {".gif", ".mp4", ".webm", ".mkv", ".avi", ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".pyc"}


def under(path, root):
    p = path.resolve(strict=True)
    if root not in p.parents or path.is_symlink() or not p.is_file():
        raise ValueError(f"Unsafe cleanup path: {path}")
    return p


def retained_partial_paths(m):
    """Acquisition receipts have historically used both a string and a list."""
    value = m.get("retained_incomplete")
    if value is None or value == [] or value == "":
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise ValueError(f"Invalid partial-file record: {m.get('bvid')}")


def inventory(round_ids=None, *, reuse_verified=False):
    published = read(BASE / "published.json")
    hold_path = BASE / "quality_hold.json"
    held = read(hold_path) if hold_path.exists() else []
    catalog = read(BASE / "catalog.json")
    coverage = read(BASE / "coverage.json")
    by_id = {v["bvid"]: v for v in catalog["videos"]}
    seen = {x["bvid"] for x in coverage["coverage"]}
    if seen != by_id.keys() or {x["filename"] for x in published} != {p.name for p in FINAL.glob("*.gif")}:
        raise ValueError("Publication/catalogue incomplete; cleanup refused")
    # Verify the irreplaceable published copies before removing derivatives.
    for row in published:
        p = FINAL / row["filename"]
        actual = checked_hash(row, FINAL)[0] if reuse_verified else digest(p)
        if actual != row["gif_sha256"]:
            raise ValueError(f"Published file does not match: {p}")

    retain_bv = {r["bvid"] for r in published + held}
    consumed = {Path(r["source_gif"]).resolve() for r in published + held if r.get("source_gif")}
    required_stage = set()
    complete_reviews = set()
    for f in BASE.glob("*/records.json"):
        if round_ids is not None and not any(f.parent.name == f"resume{n}_review_{suffix}" for n in round_ids for suffix in ("a", "b", "root")):
            continue
        data = read(f)
        reviewed = data.get("videos", {})
        ids = set(reviewed) if isinstance(reviewed, dict) else {v["bvid"] for v in reviewed}
        if not ids:
            m_round = re.fullmatch(r"resume(\d+)_review_(?:a|b|root)", f.parent.name)
            owning_vc = (BASE / f"resume_round{m_round.group(1)}" / "verified_catalog.json") if m_round else None
            if owning_vc is None or not owning_vc.is_file():
                raise ValueError(f"Empty/active review found: {f}")
            owning_data = read(owning_vc)
            owning_ids = {v["bvid"] for v in owning_data.get("videos", [])}
            if not owning_data.get("acquisition_completed_utc") or not owning_ids or not owning_ids <= seen:
                raise ValueError(f"Empty/active review found: {f}")
        if not ids <= seen:
            raise ValueError(f"Active/unpublished review found: {f}")
        complete_reviews.add(f.parent)
        for c in data.get("clips", []):
            bv = c.get("bvid") or c["BV"]
            src = Path(c["gif"]).resolve()
            retain_bv.add(bv)
            if any(r["bvid"] == bv and overlap(r, c) for r in published + held):
                consumed.add(src)
            elif not (c.get("source_limited") and f.parent.name in {"a", "b"}):
                required_stage.add(src)
    # These are completed re-edit work areas; never touch their separate rollback journals.
    for f in BASE.glob("continuity_review_*/revisions.json"):
        if round_ids is None:
            complete_reviews.add(f.parent)
    for p in required_stage:
        if not p.is_file():
            raise ValueError(f"Unpublished distinct review media missing: {p}")

    plan = {}
    def add(path, kind, bv=None):
        path = under(path, BASE)
        if path in required_stage:
            return
        plan[path] = dict(path=str(path), kind=kind, bvid=bv, bytes=path.stat().st_size)

    for d in sorted(complete_reviews):
        d = d.resolve(strict=True)
        if d.parent != BASE:
            raise ValueError("Review directory escaped production workspace")
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in MEDIA:
                reason = "published_or_superseded_stage" if p.resolve() in consumed else "finished_review_derivative"
                add(p, reason)
    for p in BASE.glob("collection_*.jpg"):
        if round_ids is None:
            add(p, "finished_review_derivative")

    round_catalogs = {}
    for d in BASE.glob("resume_round*"):
        if not re.fullmatch(r"resume_round\d+", d.name):
            continue
        if round_ids is not None and int(d.name.removeprefix("resume_round")) not in round_ids:
            continue
        f = d / "verified_catalog.json"
        if not f.is_file():
            continue
        z = read(f)
        if round_ids is not None and not z.get("acquisition_completed_utc"):
            raise ValueError(f"Round acquisition not finalized: {d}")
        ids = {v["bvid"] for v in z.get("videos", [])}
        if not ids <= seen:
            raise ValueError(f"Round not fully reviewed: {d}")
        round_catalogs[f] = z
        for row in z.get("videos", []):
            bv = row["bvid"]
            if bv in retain_bv or not row.get("raw"):
                continue
            master = by_id[bv]
            p = Path(row["raw"]).resolve()
            if (p.parent != (d / "raw").resolve() or p.name != bv + ".mp4"
                    or not row.get("complete") or not row.get("native_pts_strict")
                    or master.get("raw") != row.get("raw")):
                raise ValueError(f"Uncertain raw retention: {bv}")
            if p.is_file():
                if p.stat().st_size != row["bytes"]:
                    raise ValueError(f"Raw file changed: {p}")
                add(p, "reviewed_no_published_clip_raw", bv)
        for m in z.get("missing", []):
            for retained in retained_partial_paths(m):
                p = Path(retained).resolve()
                if p.is_file() and p.parent == (d / "incomplete").resolve() and p.suffix == ".part":
                    add(p, "failed_partial_download", m.get("bvid"))
    return list(plan.values()), catalog, coverage, published, round_catalogs


def main(apply=False, round_ids=None, *, reuse_verified=False, _lock_held=False):
    lock_ctx = nullcontext() if (_lock_held or not apply) else production_lock(BASE)
    with lock_ctx:
        plan, catalog, coverage, published, rounds = inventory(round_ids, reuse_verified=reuse_verified)
        totals = Counter(r["kind"] for r in plan)
        summary = dict(files=len(plan), bytes=sum(r["bytes"] for r in plan), by_kind=dict(totals))
        print(json.dumps(summary, ensure_ascii=False))
        if not apply or not plan:
            return
        # Record the precise approved target list before any deletion.
        journal = BASE / "completed_cleanup"
        journal.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        receipt = journal / (stamp + ".json")
        save(receipt, dict(status="planned", summary=summary, targets=plan))
        deleted, failures = [], []
        for r in plan:
            p = Path(r["path"])
            try:
                safe = under(p, BASE)
                if safe != p or p.stat().st_size != r["bytes"]:
                    raise ValueError("File changed since inventory")
                p.unlink()
                deleted.append(r)
            except (OSError, ValueError) as error:
                failures.append(dict(r, error=str(error)))
        # Checkpoint the actual unlink outcomes before updating auxiliary manifests.
        save(receipt, dict(status="deletion_finished", summary=summary, deleted=deleted, failures=failures))
        return finalize_metadata(receipt, summary, deleted, failures, catalog, coverage, published, rounds)


def finalize_metadata(receipt, summary, deleted, failures, catalog, coverage, published, rounds, *, recovered=False):
    removed = {r["path"]: r for r in deleted}
    discarded = {r["bvid"] for r in deleted if r["kind"] == "reviewed_no_published_clip_raw"}
    for z in [catalog, *rounds.values()]:
        for r in z.get("videos", []):
            if r.get("raw") in removed and r["bvid"] in discarded:
                r["former_raw"] = r.pop("raw")
                r["raw"] = None
                r["raw_retention"] = "deleted_after_completed_review_no_published_clip"
        for m in z.get("missing", []):
            retained = retained_partial_paths(m)
            gone = [item for item in retained if item in removed]
            if gone:
                remaining = [item for item in retained if item not in removed]
                was_list = isinstance(m["retained_incomplete"], list)
                previous = m.get("former_incomplete")
                previous = previous if isinstance(previous, list) else [previous] if previous else []
                former = list(dict.fromkeys(previous + gone))
                m["former_incomplete"] = former if was_list or len(former) > 1 else former[0]
                if remaining:
                    m["retained_incomplete"] = remaining
                else:
                    m.pop("retained_incomplete")
                m["incomplete_retention"] = "partially_deleted_failed_partial" if remaining else "deleted_failed_partial"
    for row in published:
        if not row.get("source_gif"):
            continue
        path = str(Path(row["source_gif"]).resolve())
        if path in removed:
            row["source_gif_retention"] = "redundant_stage_deleted_final_preserved"
            row["published_file"] = str(FINAL / row["filename"])
            audit = Path(path).with_name("audit.json")
            if audit.is_file():
                row["retained_source_audit"] = str(audit)
    historical = sum(v.get("raw_retention") == "deleted_after_completed_review_no_published_clip" for v in catalog["videos"])
    catalog["scope"] = (f"历史累计核验并审校 {len(catalog['videos'])} 条完整原片；"
                        f"其中 {historical} 条无成片价值的生产原片已清理。已发布原片与冻结回归库保留。全量账号目录尚未取得。")
    save(BASE / "catalog.json", catalog)
    for f, z in rounds.items():
        save(f, z)
    save(BASE / "published.json", published)
    coverage["historically_verified_sources"] = len(catalog["videos"])
    coverage["discarded_completed_production_raw_count"] = historical
    coverage["production_cleanup_latest"] = str(receipt)
    save(BASE / "coverage.json", coverage)
    result = dict(status="complete" if not failures else "partial", summary=summary,
                  deleted=deleted, failures=failures)
    if recovered:
        result["recovered_after_verified_absence"] = True
    save(receipt, result)
    actual = dict(deleted_files=len(deleted), reclaimed_bytes=sum(r["bytes"] for r in deleted),
                  failed_files=len(failures), deleted_raw=len(discarded), receipt=str(receipt))
    print(json.dumps(actual, ensure_ascii=False))
    return actual


def recover_receipt(receipt, round_ids=None, *, _lock_held=False):
    """Reconcile already-unlinked planned targets without deleting any more files."""
    lock_ctx = nullcontext() if _lock_held else production_lock(BASE)
    with lock_ctx:
        receipt = Path(receipt).resolve(strict=True)
        if receipt.parent != (BASE/"completed_cleanup").resolve() or receipt.suffix != ".json":
            raise ValueError("Receipt is outside the cleanup journal")
        data = read(receipt)
        if data["status"] == "planned":
            deleted, failures = data["targets"], []
        elif data["status"] == "deletion_finished":
            deleted, failures = data["deleted"], data["failures"]
        else:
            raise ValueError("Receipt does not need recovery")
        for item in deleted:
            path = Path(item["path"])
            if BASE not in path.resolve().parents or path.exists() or path.is_symlink():
                raise ValueError(f"Cannot verify past deletion: {path}")
            if item["kind"] not in {"finished_review_derivative", "published_or_superseded_stage",
                                     "reviewed_no_published_clip_raw", "failed_partial_download"}:
                raise ValueError(f"Unexpected cleanup target type: {item}")
        _, catalog, coverage, published, rounds = inventory(round_ids)
        # A previous target must not have become a selected source since the plan.
        held_path = BASE/"quality_hold.json"
        held = read(held_path) if held_path.exists() else []
        retained = {row["bvid"] for row in published + held}
        if any(x["kind"] == "reviewed_no_published_clip_raw" and x["bvid"] in retained for x in deleted):
            raise ValueError("A previously planned raw source is now needed")
        finalize_metadata(receipt, data["summary"], deleted, failures, catalog, coverage, published, rounds, recovered=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--recover-receipt", type=Path)
    p.add_argument("--round", dest="round_ids", type=int, nargs="+", help="Only clean named finalized production rounds; never touch active batches.")
    args = p.parse_args()
    if args.recover_receipt:
        recover_receipt(args.recover_receipt, args.round_ids)
    else:
        main(args.apply, args.round_ids)
