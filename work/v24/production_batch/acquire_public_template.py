"""Conservative sequential acquisition of explicitly downloadable public videos.

Official HTML supplies identity/date/rights; the ordinary yt-dlp extractor
supplies the visual track without cookies, alternate proxies or retries.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from datetime import datetime, timedelta, timezone
import gzip
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen

import av
import numpy as np

HERE = Path(__file__).resolve().parent
BATCH_DIR = HERE if (HERE / 'source_review.py').is_file() else HERE.parent
import yt_dlp

RAW = HERE / 'raw'
PAGES = HERE / 'pages'
CATALOG = HERE / 'verified_catalog.json'
UA = 'Mozilla/5.0'
CN = timezone(timedelta(hours=8))
AUTHORS = {21084648: '老吴TV', 1249005795: '青椒基米斗'}


def configured_authors():
    authors = dict(AUTHORS)
    raw = os.environ.get('KIMIDOU_AUTHORS', '').strip()
    if raw:
        for item in raw.split(','):
            part = item.strip()
            if not part:
                continue
            if ':' in part:
                uid_s, name = part.split(':', 1)
                authors[int(uid_s.strip())] = name.strip() or f'UID_{uid_s.strip()}'
            else:
                uid_i = int(part)
                authors.setdefault(uid_i, f'UID_{uid_i}')
    return authors


def set_work_dir(work_dir: Path):
    global HERE, RAW, PAGES, CATALOG
    HERE = Path(work_dir).resolve()
    RAW = HERE / 'raw'
    PAGES = HERE / 'pages'
    CATALOG = HERE / 'verified_catalog.json'


class VideoUnavailableError(RuntimeError):
    """Raised when Bilibili explicitly reports 404 / private / deleted video."""


def verify_page(path, video_id, expected_uid):
    body = path.read_bytes()
    if body[:2] == b'\x1f\x8b':
        body = gzip.decompress(body)
    html = body.decode('utf-8-sig')
    m = re.search(r'window\.__INITIAL_STATE__\s*=\s*', html)
    if not m:
        raise RuntimeError('Official video metadata missing (possible access restriction); stop')
    state, _ = json.JSONDecoder().raw_decode(html[m.end():])
    err = state.get('error') or {}
    v = state.get('videoData') or {}
    if not v.get('bvid') and (err.get('code') == 404 or err.get('trueCode') in (-404, 62002, 62004, 62012)):
        raise VideoUnavailableError(f"Video unavailable: {err.get('trueCode') or err.get('code')} {err.get('message','')}")
    if v['bvid'] != video_id or int(v['owner']['mid']) != expected_uid:
        raise ValueError('BV or author mismatch')
    rights = v['rights']
    if rights.get('download') != 1 or any(rights.get(k) for k in ('pay','ugc_pay','arc_pay')):
        raise PermissionError('Not explicitly downloadable without payment')
    if v['videos'] != 1 or len(v['pages']) != 1:
        raise ValueError('Not single-P')
    return dict(
        bvid=video_id, uid=expected_uid, author=v['owner']['name'],
        published=datetime.fromtimestamp(v['pubdate'], CN).strftime('%Y-%m-%d'),
        title=v['title'], duration=v['duration'], download=1, pages=1,
        source_url=f'https://www.bilibili.com/video/{video_id}/',
        verification_source=str(path.resolve()),
    )


def fetch_page(video_id):
    path = PAGES / f'{video_id}.video_public.html'
    if path.exists():
        return path
    url = f'https://www.bilibili.com/video/{video_id}/'
    req = Request(url, headers={'User-Agent': UA, 'Accept-Encoding': 'identity'})
    with urlopen(req, timeout=20) as response:
        if response.status != 200:
            raise RuntimeError(f'Official page HTTP {response.status}; stop')
        if 'bilibili.com/video/' not in response.geturl():
            raise RuntimeError('Unexpected public-page redirect; stop')
        body = response.read(4 * 1024 * 1024 + 1)
        if len(body) > 4 * 1024 * 1024:
            raise RuntimeError('Unexpectedly oversized page; stop')
    with path.open('xb') as f:
        f.write(body)
    return path


def visual_stream(path, expected_duration, overview_dest=None):
    previous = None
    count = 0
    sr = None
    state = None
    times = []
    scores = []
    if str(BATCH_DIR) not in sys.path:
        sys.path.insert(0, str(BATCH_DIR))
    import source_review as sr
    if overview_dest is not None:
        state = sr.identity(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = sr.decode_thread_count()
        if overview_dest is not None:
            def samples():
                nonlocal previous, count
                prev_gray = None
                for index, frame in enumerate(container.decode(stream)):
                    if frame.pts is None or frame.is_corrupt:
                        raise ValueError('Corrupt frame or missing presentation timestamp')
                    pts = float(frame.pts * frame.time_base)
                    if previous is not None and pts <= previous:
                        raise ValueError('Non-increasing presentation timestamp')
                    previous = pts
                    count += 1
                    gray, luma_scale = sr.luma_80x80(frame)
                    score = 0.0
                    if prev_gray is not None:
                        tiles = np.abs(gray - prev_gray).reshape(5, 16, 5, 16).mean(axis=(1, 3))
                        score = float(tiles.max() - np.median(tiles)) * luma_scale
                    prev_gray = gray
                    times.append(pts)
                    scores.append(round(score, 3))
                    yield index, pts, score, frame
            overview_picks = sr.overview_frames(samples(), sr.thumbnail)
        else:
            for frame in container.decode(stream):
                if frame.pts is None or frame.is_corrupt:
                    raise ValueError('Corrupt frame or missing presentation timestamp')
                pts = float(frame.pts * frame.time_base)
                if previous is not None and pts <= previous:
                    raise ValueError('Non-increasing presentation timestamp')
                previous = pts
                count += 1
        if count == 0 or (stream.frames and count != stream.frames):
            raise ValueError('Incomplete stream decode')
        duration = container.duration / 1e6
        if abs(duration - expected_duration) > 1.5:
            raise ValueError(f'Decoded track duration {duration} != expected {expected_duration}')
        result = dict(decoded_frames=count, duration_seconds=duration,
                      dimensions=[stream.width, stream.height], audio_streams=len(container.streams.audio),
                      complete=True, native_pts_strict=True)
    if overview_dest is not None:
        if len(times) < 2 or sr.identity(path) != state:
            raise ValueError('Source changed or too short while prebuilding overview')
        pages = sr.contact_sheets(overview_picks, overview_dest, 'overview')
        data = dict(source=state, times=times, scores=scores,
                    overview_indices=[i for i, _, _ in overview_picks], pages=pages)
        staged = overview_dest / 'timeline.tmp'
        staged.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        staged.replace(overview_dest / 'timeline.json')
    return result


_COOKIE_LIVE_CACHE = {}


def _cookie_session_active(cookie_path: str) -> bool:
    if not hasattr(yt_dlp.YoutubeDL, 'urlopen'):
        return True
    p = Path(cookie_path)
    resolved = str(p.resolve())
    key = (resolved, p.stat().st_mtime_ns)
    if key in _COOKIE_LIVE_CACHE:
        return _COOKIE_LIVE_CACHE[key]
    active = False
    try:
        if str(BATCH_DIR) not in sys.path:
            sys.path.insert(0, str(BATCH_DIR))
        import bili_qr_login
        res = bili_qr_login.ensure_fresh_cookies(p, timeout=10)
        active = bool(res.get('active'))
        if res.get('refreshed'):
            print(
                f"COOKIE_AUTO_REFRESHED confirm_ok={res.get('confirm_ok')} count={res.get('refresh_count')}",
                flush=True,
            )
            key = (resolved, p.stat().st_mtime_ns)
        elif active and res.get('reason') == 'missing_refresh_token':
            print('COOKIE_ACTIVE_NO_REFRESH_TOKEN', flush=True)
    except Exception:
        try:
            ydl = yt_dlp.YoutubeDL({'cookiefile': str(p), 'quiet': True, 'socket_timeout': 10})
            resp = ydl.urlopen('https://api.bilibili.com/x/web-interface/nav')
            doc = json.loads(resp.read().decode('utf-8'))
            active = bool((doc.get('data') or {}).get('isLogin'))
        except Exception:
            active = False
    if not active:
        print('COOKIE_INACTIVE_FALLBACK_PUBLIC', flush=True)
    _COOKIE_LIVE_CACHE[key] = active
    return active


def resolve_cookiefile():
    env_path = os.environ.get('KIMIDOU_BILI_COOKIES')
    candidate = None
    if env_path and Path(env_path).is_file():
        candidate = str(Path(env_path).resolve())
    else:
        default_path = BATCH_DIR.parents[1] / '.bili_cookies.txt'
        if default_path.is_file():
            candidate = str(default_path.resolve())
    if candidate and _cookie_session_active(candidate):
        return candidate
    return None


def download_raw(v):
    cookiefile = resolve_cookiefile()
    opts = dict(outtmpl=str(RAW / '%(id)s.%(ext)s'),
                format='bv[ext=mp4]',
                format_sort=['+hdr', 'res:1080', 'fps', 'tbr', 'vbr'],
                noplaylist=True, retries=15, fragment_retries=15, extractor_retries=0,
                socket_timeout=30, cachedir=False, noprogress=True, overwrites=False)
    if cookiefile:
        opts['cookiefile'] = cookiefile
    with yt_dlp.YoutubeDL(opts) as dl:
        info = dl.extract_info(v['source_url'], download=True)
        path = Path(dl.prepare_filename(info)).resolve(strict=True)
    expected = RAW / f"{v['bvid']}.mp4"
    if path != expected.resolve() or path.suffix.lower() != '.mp4':
        raise ValueError(f'Unexpected output filename: {path}')
    mode = (
        'authenticated bilibili mp4 visual track (<=1080p SDR highest bitrate)'
        if cookiefile
        else 'explicitly downloadable public mp4 visual track; no login or premium track'
    )
    return path, mode


def _finalize_downloaded(v, path, mode, output, overview_dest=None, *, stream_meta=None):
    meta = stream_meta if stream_meta is not None else visual_stream(path, v['duration'], overview_dest=overview_dest)
    v.update(raw=str(path), **meta, bytes=path.stat().st_size,
             acquired_utc=datetime.now(timezone.utc).isoformat(),
             mode=mode)
    output['videos'].append(v)
    checkpoint(output)
    if overview_dest is not None:
        print('PREBUILT_OVERVIEW ' + v['bvid'] + ' ' + str(overview_dest.resolve()), flush=True)
    print('COMPLETE ' + json.dumps(v, ensure_ascii=False), flush=True)


def _cleanup_corrupt_raw(path: Path) -> None:
    """Remove an unverified/corrupt downloaded raw file so overwrites=False never deadlocks retries."""
    try:
        resolved = Path(path).resolve()
        if resolved.parent == RAW.resolve() and resolved.suffix.lower() == '.mp4' and resolved.is_file():
            resolved.unlink()
    except OSError:
        pass


def acquire(v, output, overview_dest=None):
    path, mode = download_raw(v)
    try:
        _finalize_downloaded(v, path, mode, output, overview_dest=overview_dest)
    except Exception:
        _cleanup_corrupt_raw(path)
        raise


def checkpoint(output):
    temp = HERE / 'verified_catalog.pending.json'
    temp.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    for attempt in range(6):
        try:
            temp.replace(CATALOG)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.35 * (attempt + 1))


def run_overview_radar(v, overview_dest):
    if str(BATCH_DIR) not in sys.path:
        sys.path.insert(0, str(BATCH_DIR))
    import kimidou_radar
    import source_review as sr
    data = json.loads((overview_dest / 'timeline.json').read_text(encoding='utf-8'))
    scores = data.get('scores', [])
    res = kimidou_radar.scan_overview(
        v['bvid'],
        data['pages'],
        duration_seconds=v.get('duration_seconds') or v.get('duration'),
        max_score=round(max(scores), 3) if scores else 0.0,
        top_peaks=sr.top_motion_peaks(data['times'], scores),
        review_gaps=sr.review_gaps(data),
        out_path=overview_dest / 'overview_radar.json',
    )
    brief = res.get('summary') if not res.get('skipped') else {'skipped': True, 'reason': res.get('reason')}
    print('OVERVIEW_RADAR ' + v['bvid'] + ' ' + json.dumps(brief, ensure_ascii=False), flush=True)
    return res


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('uid', type=int)
    parser.add_argument('bvids', nargs='+')
    parser.add_argument('--round', dest='round_id', type=int, default=None,
                        help='Target round number; writes into production_batch/resume_round<N> without copying this script')
    parser.add_argument('--work-dir', type=Path, default=None,
                        help='Explicit round directory override (takes precedence over --round)')
    parser.add_argument('--prebuild-overview', type=Path, action='append', default=None,
                        help='Review dir to prebuild overview contact sheets and timeline.json in the single verify decode pass (repeatable for multi-reviewer round-robin)')
    parser.add_argument('--with-radar', action='store_true',
                        help='Run gemini-decision-1 overview radar after prebuilding overview (overlapped with the 10s inter-video sleep)')
    parser.add_argument('--skip-unavailable', action='store_true',
                        help='Skip explicit Bilibili 404/deleted/private videos while still stopping on rate-limit or auth errors')
    parser.add_argument('--target-count', type=int, default=0,
                        help='Stop once verified_catalog.json reaches this many downloaded videos (0 = all args)')
    parser.add_argument('--allow-any-author', action='store_true',
                        help='Allow any public Bilibili author UID (in addition to default AUTHORS / KIMIDOU_AUTHORS)')
    parser.add_argument('--min-interval', type=float, default=4.0,
                        help='Minimum polite spacing in seconds between Bilibili downloads (measured from download finish, default 4.0)')
    parser.add_argument('--decode-workers', type=int, default=2,
                        help='Background CPU worker threads for PyAV stream verification + overview prebuild (default 2; set 1 for serial)')
    args = parser.parse_args(argv)
    if args.work_dir is not None:
        set_work_dir(args.work_dir)
    elif args.round_id is not None:
        set_work_dir(BATCH_DIR / f'resume_round{args.round_id}')
    HERE.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(exist_ok=True)
    PAGES.mkdir(exist_ok=True)
    output = json.loads(CATALOG.read_text(encoding='utf-8-sig')) if CATALOG.exists() else dict(
        schema='bilibili_verified_catalog_v1', date_timezone='Asia/Shanghai', videos=[], attempts=[])
    if args.allow_any_author:
        output['allow_any_author'] = True
    cat_path = BATCH_DIR / 'catalog.json'
    known = {v['bvid'] for v in json.loads(cat_path.read_text(encoding='utf-8-sig'))['videos']} if cat_path.is_file() else set()
    known.update(v['bvid'] for v in output['videos'])
    uid = args.uid
    allowed_authors = configured_authors()
    if not args.allow_any_author and uid not in allowed_authors:
        raise ValueError(f'Unapproved author UID {uid}; configure KIMIDOU_AUTHORS or pass --allow-any-author')
    review_dirs = [p.resolve() for p in (args.prebuild_overview or [])]
    min_interval = max(0.0, float(args.min_interval))
    decode_workers = max(1, min(4, int(args.decode_workers)))
    max_inflight = max(1, decode_workers + 1) if decode_workers > 1 else 1
    last_bilibili_ts = None
    in_flight = {}
    submitted_count = len(output['videos'])
    target_announced = False

    def _decode_job(v, path, overview_dest):
        try:
            meta = visual_stream(path, v['duration'], overview_dest=overview_dest)
        except Exception:
            _cleanup_corrupt_raw(path)
            raise
        radar_err = None
        if args.with_radar and overview_dest is not None:
            try:
                run_overview_radar(v, overview_dest)
            except Exception as err:
                radar_err = repr(err)
        return meta, radar_err

    def _drain(block_until_one=False, wait_all=False):
        while in_flight:
            done_futs = [f for f in in_flight if f.done()]
            if not done_futs:
                if wait_all:
                    done_set, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                    done_futs = list(done_set)
                elif block_until_one:
                    done_set, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                    done_futs = list(done_set)
                else:
                    break
            for fut in done_futs:
                video_id, v, path, mode, attempt, overview_dest = in_flight.pop(fut)
                try:
                    meta, radar_err = fut.result()
                except Exception as error:
                    attempt.update(status='stopped', error=repr(error))
                    output['attempts'].append(attempt)
                    output['stopped_utc'] = datetime.now(timezone.utc).isoformat()
                    checkpoint(output)
                    print('STOP ' + json.dumps(attempt, ensure_ascii=False), flush=True)
                    raise
                _finalize_downloaded(v, path, mode, output, overview_dest=overview_dest, stream_meta=meta)
                attempt.update(status='complete')
                output['attempts'].append(attempt)
                checkpoint(output)
                if radar_err is not None:
                    print('OVERVIEW_RADAR_ERROR ' + video_id + ' ' + radar_err, flush=True)
            if not wait_all:
                break

    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        try:
            for video_id in args.bvids:
                _drain(block_until_one=False)
                if args.target_count > 0:
                    while len(output['videos']) + len(in_flight) >= args.target_count and in_flight:
                        _drain(block_until_one=True)
                    if len(output['videos']) >= args.target_count:
                        print(f'TARGET_REACHED {len(output["videos"])}/{args.target_count}', flush=True)
                        target_announced = True
                        break
                if not re.fullmatch(r'BV[A-Za-z0-9]{10}', video_id) or video_id in known:
                    continue
                while len(in_flight) >= max_inflight:
                    _drain(block_until_one=True)
                if last_bilibili_ts is not None and min_interval > 0:
                    rem = min_interval - (time.monotonic() - last_bilibili_ts)
                    if rem > 0:
                        time.sleep(rem)
                _drain(block_until_one=False)
                print('START ' + video_id, flush=True)
                attempt = dict(bvid=video_id, begun_utc=datetime.now(timezone.utc).isoformat())
                try:
                    prev_page = BATCH_DIR / f'{video_id}.resume_public.html'
                    p = prev_page if prev_page.is_file() else fetch_page(video_id)
                    v = verify_page(p, video_id, uid)
                    if args.allow_any_author:
                        v['allow_any_author'] = True
                    overview_dest = None
                    if review_dirs:
                        slot = submitted_count % len(review_dirs)
                        overview_dest = review_dirs[slot] / video_id / 'source_review'
                    path, mode = download_raw(v)
                    last_bilibili_ts = time.monotonic()
                    known.add(video_id)
                    submitted_count += 1
                    if decode_workers == 1:
                        meta, radar_err = _decode_job(v, path, overview_dest)
                        _finalize_downloaded(v, path, mode, output, overview_dest=overview_dest, stream_meta=meta)
                        attempt.update(status='complete')
                        output['attempts'].append(attempt)
                        checkpoint(output)
                        if radar_err is not None:
                            print('OVERVIEW_RADAR_ERROR ' + video_id + ' ' + radar_err, flush=True)
                    else:
                        fut = pool.submit(_decode_job, v, path, overview_dest)
                        in_flight[fut] = (video_id, v, path, mode, attempt, overview_dest)
                except VideoUnavailableError as unavail:
                    last_bilibili_ts = time.monotonic()
                    attempt.update(status='unavailable', error=str(unavail))
                    output['attempts'].append(attempt)
                    checkpoint(output)
                    print('SKIP_UNAVAILABLE ' + json.dumps(attempt, ensure_ascii=False), flush=True)
                    bad_page = PAGES / f'{video_id}.video_public.html'
                    if bad_page.is_file():
                        bad_page.unlink()
                    if not args.skip_unavailable:
                        raise
                except Exception as error:
                    attempt.update(status='stopped', error=repr(error))
                    output['attempts'].append(attempt)
                    output['stopped_utc'] = datetime.now(timezone.utc).isoformat()
                    checkpoint(output)
                    print('STOP ' + json.dumps(attempt, ensure_ascii=False), flush=True)
                    raise
            _drain(wait_all=True)
            if args.target_count > 0 and not target_announced and len(output['videos']) >= args.target_count:
                print(f'TARGET_REACHED {len(output["videos"])}/{args.target_count}', flush=True)
        except BaseException:
            # Flush any already-completed decode jobs into the ledger before cancelling pending ones.
            for fut in [f for f in list(in_flight) if f.done()]:
                video_id, v, path, mode, attempt, overview_dest = in_flight.pop(fut)
                if fut.cancelled():
                    continue
                try:
                    meta, radar_err = fut.result()
                except Exception:
                    continue
                _finalize_downloaded(v, path, mode, output, overview_dest=overview_dest, stream_meta=meta)
                attempt.update(status='complete')
                output['attempts'].append(attempt)
                checkpoint(output)
                if radar_err is not None:
                    print('OVERVIEW_RADAR_ERROR ' + video_id + ' ' + radar_err, flush=True)
            for fut in list(in_flight):
                fut.cancel()
            raise


if __name__ == '__main__':
    main()
