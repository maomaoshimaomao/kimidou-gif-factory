"""Merge completed, independently reviewed production rounds without re-publishing old events."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import json
import re
import sys

from PIL import Image

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from apply_length_revision import FINAL, read, save
from publish_batch import copy_planned_gif, file_signature, is_uid_allowed, plan_publication, production_lock, sha


def _require(cond, msg=""):
    if not cond:
        raise ValueError(msg or "Publication invariant check failed")


def related_leads(source, known, *, allow_any_author=False):
    path = Path(source["verification_source"])
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    html = data.decode("utf-8-sig")
    m = re.search(r"window\.__INITIAL_STATE__\s*=\s*", html)
    if not m:
        return []
    state, _ = json.JSONDecoder().raw_decode(html[m.end():])
    leads = []
    for v in state.get("related", []):
        bv = v.get("bvid", "")
        author = v.get("owner", {})
        if not re.fullmatch(r"BV[A-Za-z0-9]{10}", bv) or bv in known or not is_uid_allowed(author.get("mid"), allow_any=allow_any_author):
            continue
        known.add(bv)
        leads.append(dict(bvid=bv, title=v.get("title"), pubdate=None, duration=v.get("duration"),
                          owner=author, rights=None, lead_source=str(path)))
    return leads


def prepare_transaction(round_ids):
    ROUND = BASE/f"resume_round{round_ids[0]}"
    catalog, coverage = read(BASE/"catalog.json"), read(BASE/"coverage.json")
    old_published = read(BASE/"published.json")
    old_names = {r["filename"] for r in old_published}
    disk_names = {p.name for p in FINAL.glob("*.gif")} if FINAL.is_dir() else set()
    _require(old_names == disk_names, "Published index does not match existing GIF folder")
    held = read(BASE/"quality_hold.json")
    acquisition_paths = {n: BASE/f"resume_round{n}"/"verified_catalog.json" for n in round_ids}
    acquisitions = {n: read(p) for n, p in acquisition_paths.items()}
    any_allow_author = any(bool(a.get("allow_any_author")) for a in acquisitions.values())
    sources_by_round = {n: {x["bvid"]: x for x in a["videos"]} for n, a in acquisitions.items()}
    selected_by_round = {n: {x["bvid"]: x for x in read(BASE/f"resume_round{n}"/"selected_leads.json")["videos"]} for n in round_ids}
    sources = {bv: row for group in sources_by_round.values() for bv, row in group.items()}
    selected = {bv: row for group in selected_by_round.values() for bv, row in group.items()}
    _require(len(sources) == sum(map(len, sources_by_round.values())), "Duplicate BV across finalized rounds")
    old_bvs = {x["bvid"] for x in catalog["videos"]}
    _require(set(sources) <= set(selected) and not (set(sources) & old_bvs), "Sources outside selected leads or already cataloged")
    reviews = {}
    accepted = []
    for n in round_ids:
        found_for_round = False
        for suffix in ("a", "b", "root"):
            path = BASE/f"resume{n}_review_{suffix}"/"records.json"
            if not path.is_file():
                continue
            found_for_round = True
            rec = read(path)
            for bv, verdict in rec["videos"].items():
                _require(bv in sources_by_round[n] and bv not in reviews, f"Unexpected or duplicate review for {bv} in {path}")
                _require(verdict["source_frames"] == sources[bv]["decoded_frames"], f"Source frame count mismatch: {bv}")
                reviews[bv] = dict(review=str(path), status=verdict["status"], note=verdict["note"])
            for c in rec["clips"]:
                bv = c["bvid"]
                _require(bv in rec["videos"] and bv in sources, f"Clip references unreviewed or unknown source: {bv}")
                _require(bool(c.get("note") or c.get("visual_verdict")), f"Clip missing visual verdict: {bv}")
                _require(not c.get("source_limited"), "Quality-limited clip requires explicit decision")
                g = Path(c["gif"]).resolve(strict=True)
                _require(path.parent.resolve() in g.parents and g.suffix == ".gif", f"Clip path escaped review directory: {g}")
                a = read(g.with_name("audit.json"))
                # Only true raw-source, unmodified-time, complete-cycle exports.
                _require(Path(a["source"]).resolve() == Path(sources[bv]["raw"]).resolve(), f"Audit source mismatch: {bv}")
                _require(a["start"] == c["start"] and a["end"] == c["end"] and a["crop"] == c["crop"], f"Audit interval/crop mismatch: {bv}")
                _require(a["content_speed"] == 1 and a["concatenated_segments"] == 1, f"Non-native speed or concatenated clip: {bv}")
                _require(a["gif"]["colors"] >= 192 and a["gif"]["cadence"] == "adaptive", f"Invalid GIF profile: {bv}")
                with Image.open(g) as gif:
                    _require(gif.n_frames == c["reviewed_gif_frames"] == a["gif"]["decoded_frames"], f"GIF frame count mismatch: {g}")
                    _require(gif.n_frames > 1, f"GIF must have > 1 frame: {g}")
                    duration = 0
                    for i in range(gif.n_frames):
                        gif.seek(i)
                        gif.load()
                        duration += gif.info["duration"]
                    _require(abs(duration/1000 - (c["end"]-c["start"])) <= .011, f"GIF duration drift exceeds 11ms: {g}")
                accepted.append(c)
        _require(found_for_round, f"No records.json found under resume{n}_review_{{root,a,b}}")
    _require(set(reviews) == set(sources), f"Review coverage mismatch: missing={set(sources)-set(reviews)} extra={set(reviews)-set(sources)}")
    for bv, v in sources.items():
        _require(v["uid"] == selected[bv]["owner"]["mid"] and v["download"] == 1, f"Source UID/download mismatch: {bv}")
        _require(v["complete"] and v["native_pts_strict"] and Path(v["raw"]).stat().st_size == v["bytes"], f"Raw source verification failed: {bv}")
    published, copies, skipped = plan_publication(
        sources, old_published, held,
        ((dict(c, visual_verdict=c.get("note") or c["visual_verdict"]), False) for c in accepted),
        scoped=True,
        allow_any_author=any_allow_author,
    )
    new = copies
    # Publication uses the same reviewed candidate interval and the actual verified author/date.
    now = datetime.now(timezone.utc).isoformat()
    catalog["videos"] += list(sources.values())
    catalog["updated_utc"] = now
    catalog["scope"] = f"累计核验并审校 {len(catalog['videos'])} 条完整原片。账号全量目录尚未取得。"
    # Publication uses the same reviewed candidate interval; content duplicate exclusions are not published.
    grouped = {}
    for r in published:
        grouped.setdefault(r["bvid"], []).append(r["filename"])
    for bv,v in sources.items():
        coverage["coverage"].append(dict(bvid=bv,author=v["author"],published=v["published"],
                                         status="published" if bv in grouped else "reviewed_no_qualified",
                                         clips=grouped.get(bv,[]),reviews=[reviews[bv]]))
    leads = read(BASE/"next_unprocessed_leads.json")
    leads["videos"] = [r for r in leads["videos"] if r["bvid"] not in sources]
    known={r["bvid"] for r in catalog["videos"]} | {r["bvid"] for r in leads["videos"]}
    additional=[]
    for v in sources.values():
        additional.extend(related_leads(v,known))
    leads["videos"].extend(additional)
    pending=list(sorted(set(selected)-set(sources)))
    coverage.update(
        verified_local_sources=len(catalog["videos"]), reviewed_local_sources=len(coverage["coverage"]),
        historically_verified_sources=len(catalog["videos"]),remaining_known_leads=len(leads["videos"]),
        unlisted_remaining_baseline=max(0,coverage["public_total"]-len(catalog["videos"])),
        published_gifs=len(published),published_source_count=len(grouped),
        no_qualified_count=sum(v["status"]=="reviewed_no_qualified" for v in coverage["coverage"]),
        author_gifs=dict(Counter(r["publisher"] for r in published)),
        bytes=sum(r["gif_bytes"] for r in published),decoded_gif_frames=sum(r["gif_frames"] for r in published),
        source_limited=sum(bool(r.get("source_limited")) for r in published),
        quality_held_count=len(held),quality_held_source_count=len({r["bvid"] for r in held}),
        remaining_blocker=f"Whole-author inventory remains incomplete; rounds {round_ids} completed review of {len(sources)} authentic verified videos."
    )
    for n in round_ids:
        rn = [r for r in new if r["bvid"] in sources_by_round[n]]
        coverage.update({
            f"round{n}_sources": len(sources_by_round[n]),
            f"round{n}_pending": sorted(set(selected_by_round[n]) - set(sources_by_round[n])),
            f"round{n}_new_gifs": len(rn),
            f"round{n}_new_by_author": dict(Counter(r["publisher"] for r in rn)),
            f"round{n}_new_frames": sum(r["gif_frames"] for r in rn),
            f"round{n}_filenames": [r["filename"] for r in rn],
        })
    progress = coverage.get("production_to_100", {"start_total":60,"target":100,"completed_rounds":[],"new_filenames":[]})
    progress["completed_rounds"] += list(round_ids)
    progress["new_filenames"] += [r["filename"] for r in new]
    progress.update(current_total=len(published), reached=len(published)>=100)
    coverage["production_to_100"] = progress
    state_file=BASE.parents[1]/"CURRENT_STATE.json"
    state=read(state_file)
    state["v24"]["production_batch"].update(
        reviewed_sources=len(catalog["videos"]),approved_gifs=len(published),remaining_known_leads=len(leads["videos"]),
        quality_held_gifs=len(held),whole_catalog_status="not complete",
        user_batch_minimum_approved=15,production_to_100=progress
    )
    result=dict(round_ids=list(round_ids),real_sources=len(sources),pending=pending,added=len(new),total_gifs=len(published),
                new=[dict(filename=r["filename"],seconds=r["end"]-r["start"],frames=r["gif_frames"],bytes=r["gif_bytes"]) for r in new],
                duplicate_candidates=skipped, additional_leads=len(additional), production_to_100=progress)

    # Closing a selected batch leaves all unacquired items in the pending list.
    for items in acquisitions.values():
        if "acquisition_completed_utc" not in items:
            items["acquisition_completed_utc"] = now
            items["acquisition_close_note"] = "Selected batch closed after all acquired originals were reviewed."
    changes = {BASE/"catalog.json":catalog, BASE/"published.json":published,
               BASE/"coverage.json":coverage, BASE/"next_unprocessed_leads.json":leads, state_file:state}
    backup = ROUND/"merge_before"
    backup.mkdir(exist_ok=True)
    for path in changes:
        original = path.read_bytes()
        previous = backup/path.name
        if not previous.exists():
            previous.write_bytes(original)
        elif previous.read_bytes() != original:
            raise ValueError(f"Existing checkpoint does not match current data: {previous}")
    changes.update({acquisition_paths[n]: value for n, value in acquisitions.items()})
    changes[ROUND/"batch_result.json"] = result
    return dict(round_ids=list(round_ids), copies=copies, result=result, files=[
        dict(path=str(path), before=sha(path) if path.exists() else None, data=data)
        for path, data in changes.items()
    ])


def commit_transaction(journal, transaction):
    files = transaction["files"]
    published = next(f["data"] for f in files if Path(f["path"]) == BASE/"published.json")
    pending = []
    for entry in files:
        path = Path(entry["path"])
        if path.exists() and read(path) == entry["data"]:
            continue
        if (sha(path) if path.exists() else None) != entry["before"]:
            raise ValueError(f"Publication metadata changed outside this batch: {path}")
        pending.append(entry)
    for row in transaction["copies"]:
        copy_planned_gif(row, FINAL)
    FINAL.mkdir(parents=True, exist_ok=True)
    # Persist signatures from the actual installed files. On recovery retain the
    # recorded values so partially committed metadata remain comparable.
    if not transaction.get("installed"):
        names = {r["filename"] for r in transaction["copies"]}
        for row in published:
            if row["filename"] in names:
                row["verified_file_stat"] = file_signature(FINAL/row["filename"])
        transaction["installed"] = True
        save(journal, transaction)
    if {r["filename"] for r in published} != {p.name for p in FINAL.glob("*.gif")}:
        raise ValueError("Finished GIF folder does not match the planned index.")
    for entry in pending:
        save(Path(entry["path"]), entry["data"])
    journal.unlink()


def main(round_ids, *, cleanup=False, rebuild_gallery=False):
    round_ids = tuple(round_ids)
    if not round_ids or len(round_ids) != len(set(round_ids)) or min(round_ids) < 1:
        raise ValueError("Specify distinct completed round numbers >= 1")
    result_path = BASE/f"resume_round{round_ids[0]}"/"batch_result.json"
    journal = BASE/".pending_publication.json"
    with production_lock(BASE):
        if journal.exists():
            transaction = read(journal)
            if transaction["round_ids"] != list(round_ids):
                raise ValueError(f"Resume the pending round(s) first: {transaction['round_ids']}")
            commit_transaction(journal, transaction)
        elif not result_path.exists():
            transaction = prepare_transaction(round_ids)
            save(journal, transaction)
            commit_transaction(journal, transaction)
        result = read(result_path)
        if result.get("round_ids", [round_ids[0]]) != list(round_ids):
            raise ValueError("Existing batch result does not match the selected rounds.")
        if cleanup:
            from cleanup_completed_batch import main as clean
            cleaned = clean(True, round_ids, reuse_verified=True, _lock_held=True)
            if cleaned and cleaned.get("failed_files"):
                raise RuntimeError("Publication succeeded, but cleanup has pending files. See the cleanup receipt.")
    if rebuild_gallery:
        import build_review_gallery
        build_review_gallery.build()
    print(json.dumps(dict(rounds=round_ids, acquired=result["real_sources"], added=result["added"],
                          total=result["total_gifs"], pending=len(result["pending"]),
                          result=str(result_path)), ensure_ascii=False))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round_ids", type=int, nargs="+")
    parser.add_argument("--cleanup", action="store_true", help="Clean the named rounds after verified publication. Stop their download jobs before running.")
    parser.add_argument("--rebuild-gallery", action="store_true", help="Rebuild review_gallery.html after verified publication.")
    args = parser.parse_args()
    main(args.round_ids, cleanup=args.cleanup, rebuild_gallery=args.rebuild_gallery)
