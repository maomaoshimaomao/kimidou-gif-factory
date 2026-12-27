"""Official Bilibili Web QR code login + automatic cookie refresh helper.

Persists Netscape cookies (`work/.bili_cookies.txt`) for yt-dlp alongside a
companion session sidecar (`work/.bili_session.json`) holding `refresh_token`
(`ac_time_value`) so `SESSDATA` can be silently rotated via Bilibili's official
web cookie refresh protocol before expiry without re-scanning a QR code.
"""
import argparse
import base64
from datetime import datetime, timezone
import gzip
import hashlib
import http.cookiejar
import json
import os
from pathlib import Path
import re
import secrets
import sys
import time
from urllib.parse import parse_qs, urlencode, urlparse
import urllib.request

BASE = Path(__file__).resolve().parent
WORK = BASE.parents[1]
DEFAULT_COOKIE_OUT = WORK / ".bili_cookies.txt"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

# Official Bilibili Web Cookie Refresh RSA public key (1024-bit SPKI DER, Base64).
BILI_REFRESH_PUBKEY_B64 = (
    "MIGfMA0GCSqGSIb3DQEBAQUAA4GNADCBiQKBgQDLgd2OAkcGVtoE3ThUREbio0Eg"
    "Uc/prcajMKXvkCKFCWhJYJcLkcM2DKKcSeFpD/j6Boy538YXnR6VhcuUJOhH2x71"
    "nzPjfdTcqMz7djHum0qSZA0AyCBDABUqCrfNgCiJ00Ra7GmRj+YCK1NJEuewlb40"
    "JNrRuoEUXpabUzGB8QIDAQAB"
)


def session_meta_path(cookie_path: Path | str = DEFAULT_COOKIE_OUT) -> Path:
    p = Path(cookie_path)
    if p.name == ".bili_cookies.txt":
        return p.with_name(".bili_session.json")
    return p.with_suffix(".session.json")


def _read_der_len(buf: bytes, off: int) -> tuple[int, int]:
    b = buf[off]
    if b < 0x80:
        return b, off + 1
    n = b & 0x7F
    return int.from_bytes(buf[off + 1 : off + 1 + n], "big"), off + 1 + n


def _read_der_tlv(buf: bytes, off: int) -> tuple[int, bytes, int]:
    tag = buf[off]
    length, val_off = _read_der_len(buf, off + 1)
    return tag, buf[val_off : val_off + length], val_off + length


def parse_spki_rsa(b64_der: str) -> tuple[int, int]:
    """Parse an X.509 SubjectPublicKeyInfo RSA public key using only stdlib."""
    der = base64.b64decode(b64_der)
    tag, seq, _ = _read_der_tlv(der, 0)
    if tag != 0x30:
        raise ValueError("Invalid SPKI SEQUENCE")
    _, _, off = _read_der_tlv(seq, 0)  # AlgorithmIdentifier
    tag, bitstr, _ = _read_der_tlv(seq, off)
    if tag != 0x03 or not bitstr or bitstr[0] != 0:
        raise ValueError("Invalid SPKI BIT STRING")
    tag, pubseq, _ = _read_der_tlv(bitstr[1:], 0)
    if tag != 0x30:
        raise ValueError("Invalid RSAPublicKey SEQUENCE")
    tag, n_bytes, off = _read_der_tlv(pubseq, 0)
    if tag != 0x02:
        raise ValueError("Invalid RSA modulus INTEGER")
    tag, e_bytes, _ = _read_der_tlv(pubseq, off)
    if tag != 0x02:
        raise ValueError("Invalid RSA exponent INTEGER")
    return int.from_bytes(n_bytes, "big"), int.from_bytes(e_bytes, "big")


def _mgf1_sha256(seed: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(out[:length])


def rsa_oaep_sha256_encrypt(msg: bytes, n: int, e: int, seed: bytes | None = None) -> bytes:
    """RFC 8017 RSAES-OAEP encryption with SHA-256 and MGF1-SHA256 (stdlib only)."""
    k = (n.bit_length() + 7) // 8
    h_len = 32
    if len(msg) > k - 2 * h_len - 2:
        raise ValueError("Message too long for RSA-OAEP-SHA256")
    l_hash = hashlib.sha256(b"").digest()
    ps = b"\x00" * (k - len(msg) - 2 * h_len - 2)
    db = l_hash + ps + b"\x01" + msg
    if seed is None:
        seed = secrets.token_bytes(h_len)
    elif len(seed) != h_len:
        raise ValueError("OAEP seed must be 32 bytes")
    db_mask = _mgf1_sha256(seed, k - h_len - 1)
    masked_db = bytes(a ^ b for a, b in zip(db, db_mask))
    seed_mask = _mgf1_sha256(masked_db, h_len)
    masked_seed = bytes(a ^ b for a, b in zip(seed, seed_mask))
    em = b"\x00" + masked_seed + masked_db
    c = pow(int.from_bytes(em, "big"), e, n)
    return c.to_bytes(k, "big")


def make_correspond_path(timestamp_ms: int, *, pubkey_b64: str = BILI_REFRESH_PUBKEY_B64) -> str:
    n, e = parse_spki_rsa(pubkey_b64)
    return rsa_oaep_sha256_encrypt(f"refresh_{int(timestamp_ms)}".encode("utf-8"), n, e).hex()


def _decode_response_bytes(resp) -> bytes:
    raw = resp.read()
    enc = ""
    if getattr(resp, "headers", None) is not None:
        enc = (resp.headers.get("Content-Encoding") or "").lower()
    if enc == "gzip" or raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw


def _open_text(opener, url: str, *, data: dict | None = None, timeout: int = 15) -> str:
    headers = {
        "User-Agent": UA,
        "Referer": "https://www.bilibili.com/",
        "Origin": "https://www.bilibili.com",
        "Accept-Encoding": "gzip",
    }
    encoded = None
    if data is not None:
        encoded = urlencode(data).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(url, data=encoded, headers=headers)
    with opener.open(req, timeout=timeout) as resp:
        return _decode_response_bytes(resp).decode("utf-8", errors="replace")


def _open_json(opener, url: str, *, data: dict | None = None, timeout: int = 15) -> dict:
    return json.loads(_open_text(opener, url, data=data, timeout=timeout))


def _get_cookie(jar: http.cookiejar.CookieJar, name: str) -> str:
    for c in jar:
        if c.name == name and c.value:
            return c.value
    return ""


def _ensure_cookies_from_url(jar: http.cookiejar.CookieJar, login_url: str | None) -> None:
    present = {c.name for c in jar if c.value}
    if "SESSDATA" in present and "bili_jct" in present:
        return
    parsed = urlparse(login_url or "")
    qs = parse_qs(parsed.query)
    expires = int(time.time()) + 180 * 86400
    for name in ("DedeUserID", "DedeUserID__ckMd5", "SESSDATA", "bili_jct", "sid"):
        vals = qs.get(name)
        if not vals or name in present:
            continue
        c = http.cookiejar.Cookie(
            version=0,
            name=name,
            value=vals[0],
            port=None,
            port_specified=False,
            domain=".bilibili.com",
            domain_specified=True,
            domain_initial_dot=True,
            path="/",
            path_specified=True,
            secure=False,
            expires=expires,
            discard=False,
            comment=None,
            comment_url=None,
            rest={},
            rfc2109=False,
        )
        jar.set_cookie(c)


def _save_cookiejar_atomic(jar: http.cookiejar.MozillaCookieJar, cookie_path: Path) -> None:
    cookie_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cookie_path.with_name(cookie_path.name + ".tmp")
    jar.save(str(tmp), ignore_discard=True, ignore_expires=True)
    os.replace(tmp, cookie_path)


def _load_session_meta(cookie_path: Path) -> dict:
    meta_path = session_meta_path(cookie_path)
    if not meta_path.is_file():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_session_meta_atomic(cookie_path: Path, meta: dict) -> Path:
    meta_path = session_meta_path(cookie_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, meta_path)
    return meta_path


def _query_nav_status(opener, timeout: int = 15) -> dict:
    nav = _open_json(opener, "https://api.bilibili.com/x/web-interface/nav", timeout=timeout)
    nd = nav.get("data") or {}
    is_login = bool(nd.get("isLogin"))
    vip_status = int(nd.get("vipStatus") or 0)
    vip_label = (nd.get("vip_label") or {}).get("text") or ""
    if vip_status == 1:
        tier = vip_label or "大会员"
    elif is_login:
        tier = "普通登录"
    else:
        tier = "未登录"
    return {
        "is_login": is_login,
        "vip_status": vip_status,
        "tier": tier,
        "mid": nd.get("mid"),
    }


def _extract_refresh_csrf(html: str) -> str:
    m = re.search(r'id="1-name"[^>]*>([^<]+)<', html)
    return m.group(1).strip() if m else ""


def ensure_fresh_cookies(
    cookie_path: Path | str = DEFAULT_COOKIE_OUT,
    *,
    force: bool = False,
    check_only: bool = False,
    timeout: int = 15,
    opener_factory=None,
) -> dict:
    """Verify cookie login state and silently rotate via refresh_token if needed."""
    path = Path(cookie_path)
    if not path.is_file():
        return {
            "active": False,
            "refreshed": False,
            "has_refresh_token": False,
            "reason": "cookie_file_missing",
        }

    jar = http.cookiejar.MozillaCookieJar(str(path))
    try:
        jar.load(ignore_discard=True, ignore_expires=True)
    except Exception as exc:
        return {
            "active": False,
            "refreshed": False,
            "has_refresh_token": False,
            "reason": f"cookie_load_error:{type(exc).__name__}",
        }

    meta = _load_session_meta(path)
    old_refresh_token = str(meta.get("refresh_token") or "").strip()
    old_csrf = _get_cookie(jar, "bili_jct")
    if not _get_cookie(jar, "SESSDATA") or not old_csrf:
        return {
            "active": False,
            "refreshed": False,
            "has_refresh_token": bool(old_refresh_token),
            "reason": "missing_core_cookies",
        }

    opener = (
        opener_factory(jar)
        if opener_factory is not None
        else urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    )

    try:
        info = _open_json(
            opener,
            f"https://passport.bilibili.com/x/passport-login/web/cookie/info?csrf={old_csrf}",
            timeout=timeout,
        )
    except Exception as exc:
        try:
            nav = _query_nav_status(opener, timeout=timeout)
            return {
                "active": nav["is_login"],
                "refreshed": False,
                "has_refresh_token": bool(old_refresh_token),
                "reason": f"cookie_info_network_error:{type(exc).__name__}",
                "tier": nav["tier"],
            }
        except Exception:
            return {
                "active": False,
                "refreshed": False,
                "has_refresh_token": bool(old_refresh_token),
                "reason": f"network_error:{type(exc).__name__}",
            }

    info_code = info.get("code")
    if info_code == -101:
        return {
            "active": False,
            "refreshed": False,
            "has_refresh_token": bool(old_refresh_token),
            "reason": "session_expired",
            "code": info_code,
        }
    if info_code != 0:
        try:
            nav = _query_nav_status(opener, timeout=timeout)
            return {
                "active": nav["is_login"],
                "refreshed": False,
                "has_refresh_token": bool(old_refresh_token),
                "reason": f"cookie_info_code_{info_code}",
                "tier": nav["tier"],
            }
        except Exception:
            return {
                "active": False,
                "refreshed": False,
                "has_refresh_token": bool(old_refresh_token),
                "reason": f"cookie_info_code_{info_code}",
            }

    data = info.get("data") or {}
    needs_refresh = bool(data.get("refresh"))
    timestamp_ms = int(data.get("timestamp") or int(time.time() * 1000))

    if check_only or (not needs_refresh and not force):
        return {
            "active": True,
            "refreshed": False,
            "needs_refresh": needs_refresh,
            "has_refresh_token": bool(old_refresh_token),
            "reason": "check_only" if check_only else "fresh",
        }

    if not old_refresh_token:
        return {
            "active": True,
            "refreshed": False,
            "needs_refresh": needs_refresh,
            "has_refresh_token": False,
            "reason": "missing_refresh_token",
        }

    # Step 1: Fetch refresh_csrf via RSA-OAEP-SHA256 correspondPath
    try:
        correspond_path = make_correspond_path(timestamp_ms)
        html = _open_text(
            opener,
            f"https://www.bilibili.com/correspond/1/{correspond_path}",
            timeout=timeout,
        )
        refresh_csrf = _extract_refresh_csrf(html)
        if not refresh_csrf:
            return {
                "active": True,
                "refreshed": False,
                "needs_refresh": needs_refresh,
                "has_refresh_token": True,
                "reason": "refresh_csrf_not_found",
            }
    except Exception as exc:
        return {
            "active": True,
            "refreshed": False,
            "needs_refresh": needs_refresh,
            "has_refresh_token": True,
            "reason": f"correspond_error:{type(exc).__name__}",
        }

    # Step 2: Rotate SESSDATA + refresh_token
    try:
        refresh_resp = _open_json(
            opener,
            "https://passport.bilibili.com/x/passport-login/web/cookie/refresh",
            data={
                "csrf": old_csrf,
                "refresh_csrf": refresh_csrf,
                "source": "main_web",
                "refresh_token": old_refresh_token,
            },
            timeout=timeout,
        )
    except Exception as exc:
        return {
            "active": True,
            "refreshed": False,
            "needs_refresh": needs_refresh,
            "has_refresh_token": True,
            "reason": f"refresh_request_error:{type(exc).__name__}",
        }

    r_code = refresh_resp.get("code")
    r_data = refresh_resp.get("data") or {}
    new_refresh_token = str(r_data.get("refresh_token") or "").strip()
    if r_code != 0 or not new_refresh_token:
        return {
            "active": r_code != -101,
            "refreshed": False,
            "needs_refresh": needs_refresh,
            "has_refresh_token": True,
            "reason": f"refresh_failed_{r_code}",
            "message": refresh_resp.get("message") or "",
        }

    _ensure_cookies_from_url(jar, r_data.get("url"))
    new_csrf = _get_cookie(jar, "bili_jct") or old_csrf
    now_iso = datetime.now(timezone.utc).isoformat()

    # Persist rotated credentials BEFORE confirm/refresh so network hiccups cannot lose them.
    _save_cookiejar_atomic(jar, path)
    updated_meta = dict(meta)
    updated_meta.update(
        schema="bili_web_session_v1",
        refresh_token=new_refresh_token,
        updated_utc=now_iso,
        last_refreshed_utc=now_iso,
        refresh_count=int(meta.get("refresh_count") or 0) + 1,
        cookie_file=str(path.resolve()),
    )
    _save_session_meta_atomic(path, updated_meta)

    # Step 3: Confirm refresh (invalidates old refresh_token using NEW csrf + OLD refresh_token)
    confirm_code = None
    try:
        confirm_resp = _open_json(
            opener,
            "https://passport.bilibili.com/x/passport-login/web/confirm/refresh",
            data={
                "csrf": new_csrf,
                "refresh_token": old_refresh_token,
            },
            timeout=timeout,
        )
        confirm_code = confirm_resp.get("code")
    except Exception:
        confirm_code = -1

    updated_meta["last_confirm_code"] = confirm_code
    _save_session_meta_atomic(path, updated_meta)

    return {
        "active": True,
        "refreshed": True,
        "confirm_ok": confirm_code == 0,
        "confirm_code": confirm_code,
        "has_refresh_token": True,
        "refresh_count": updated_meta["refresh_count"],
        "reason": "refreshed",
    }


def qr_login(qr_out: Path, cookie_out: Path, timeout: int = 175) -> int:
    import segno

    qr_out.parent.mkdir(parents=True, exist_ok=True)
    cookie_out.parent.mkdir(parents=True, exist_ok=True)

    jar = http.cookiejar.MozillaCookieJar(str(cookie_out))
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

    # Populate buvid3 / b_nut session cookies first
    try:
        req = urllib.request.Request("https://www.bilibili.com/", headers={"User-Agent": UA})
        with opener.open(req, timeout=15) as resp:
            resp.read(4096)
    except Exception:
        pass

    gen = _open_json(
        opener,
        "https://passport.bilibili.com/x/passport-login/web/qrcode/generate?source=main-fe-header",
    )
    if gen.get("code") != 0 or not gen.get("data", {}).get("url"):
        print(f"QR_GENERATE_FAILED code={gen.get('code')} msg={gen.get('message')}", flush=True)
        return 1

    qr_url = gen["data"]["url"]
    qrcode_key = gen["data"]["qrcode_key"]

    segno.make(qr_url, error="m").save(
        str(qr_out), scale=10, border=4, light="white", dark="black"
    )
    print(f"QR_READY {qr_out.resolve()}", flush=True)

    deadline = time.monotonic() + max(30, timeout)
    scanned_announced = False
    while time.monotonic() < deadline:
        time.sleep(2.0)
        try:
            poll = _open_json(
                opener,
                f"https://passport.bilibili.com/x/passport-login/web/qrcode/poll?qrcode_key={qrcode_key}&source=main-fe-header",
            )
        except Exception:
            continue

        data = poll.get("data") or {}
        code = data.get("code")
        if code == 86101:
            continue
        if code == 86090:
            if not scanned_announced:
                print("QR_SCANNED_WAITING_CONFIRM", flush=True)
                scanned_announced = True
            continue
        if code == 86038:
            print("QR_EXPIRED", flush=True)
            return 2
        if code == 0:
            _ensure_cookies_from_url(jar, data.get("url"))
            _save_cookiejar_atomic(jar, cookie_out)
            url_qs = parse_qs(urlparse(data.get("url") or "").query)
            refresh_token = (
                str(data.get("refresh_token") or "").strip()
                or str((url_qs.get("refresh_token") or [""])[0]).strip()
                or _get_cookie(jar, "ac_time_value")
            )
            sess_days = 0.0
            now_ts = time.time()
            for c in jar:
                if c.name == "SESSDATA" and c.expires:
                    sess_days = round((c.expires - now_ts) / 86400.0, 1)
                    break
            nav = {"is_login": False, "vip_status": 0, "tier": "普通登录", "mid": None}
            try:
                nav = _query_nav_status(opener)
            except Exception:
                nav["is_login"] = bool(_get_cookie(jar, "SESSDATA"))

            now_iso = datetime.now(timezone.utc).isoformat()
            prev_meta = _load_session_meta(cookie_out)
            meta = {
                "schema": "bili_web_session_v1",
                "refresh_token": refresh_token,
                "updated_utc": now_iso,
                "last_login_utc": now_iso,
                "last_refreshed_utc": prev_meta.get("last_refreshed_utc"),
                "refresh_count": 0,
                "is_login": nav["is_login"],
                "vip_status": nav["vip_status"],
                "tier": nav["tier"],
                "mid": nav.get("mid"),
                "sess_days": sess_days,
                "cookie_file": str(cookie_out.resolve()),
            }
            _save_session_meta_atomic(cookie_out, meta)
            print(
                f"LOGIN_OK is_login={nav['is_login']} vip_status={nav['vip_status']} "
                f"tier={nav['tier']} sess_days={sess_days} has_refresh_token={bool(refresh_token)} "
                f"poll_keys={sorted(data.keys())}",
                flush=True,
            )
            return 0

    print("QR_TIMEOUT", flush=True)
    return 2


def main():
    default_cookie = Path(os.environ["KIMIDOU_BILI_COOKIES"]).resolve() if os.environ.get("KIMIDOU_BILI_COOKIES", "").strip() else DEFAULT_COOKIE_OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qr-out", type=Path, default=None)
    parser.add_argument("--cookie-out", type=Path, default=default_cookie)
    parser.add_argument("--timeout", type=int, default=175)
    parser.add_argument("--check", action="store_true", help="Check session status without refreshing")
    parser.add_argument("--refresh", action="store_true", help="Check and auto-refresh cookie if needed")
    parser.add_argument("--force-refresh", action="store_true", help="Force cookie rotation using saved refresh_token")
    args = parser.parse_args()

    if args.check or args.refresh or args.force_refresh:
        res = ensure_fresh_cookies(
            args.cookie_out,
            force=args.force_refresh,
            check_only=args.check and not (args.refresh or args.force_refresh),
        )
        print(json.dumps(res, ensure_ascii=False), flush=True)
        if args.force_refresh:
            sys.exit(0 if res.get("refreshed") else 2)
        sys.exit(0 if res.get("active") else 2)

    if args.qr_out is None:
        parser.error("Provide --qr-out <path> for QR login, or use --check / --refresh / --force-refresh.")

    sys.exit(qr_login(args.qr_out, args.cookie_out, timeout=args.timeout))


if __name__ == "__main__":
    main()
