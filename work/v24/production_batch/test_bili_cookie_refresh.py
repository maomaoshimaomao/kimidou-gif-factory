"""Focused unit tests for Bilibili Web cookie refresh_token persistence and rotation."""
import gzip
import http.cookiejar
import json
from pathlib import Path
import tempfile
import time
import unittest
from urllib.parse import parse_qs

import bili_qr_login as bql


def _make_cookie(name: str, value: str, expires: int) -> http.cookiejar.Cookie:
    return http.cookiejar.Cookie(
        version=0,
        name=name,
        value=value,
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


class _FakeResp:
    def __init__(self, body: bytes, headers: dict | None = None):
        self._body = body
        self.headers = headers or {}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class BiliCookieRefreshTests(unittest.TestCase):
    def test_correspond_path_format(self):
        n, e = bql.parse_spki_rsa(bql.BILI_REFRESH_PUBKEY_B64)
        self.assertEqual(n.bit_length(), 1024)
        self.assertEqual(e, 65537)
        cp = bql.make_correspond_path(1797513156906)
        self.assertEqual(len(cp), 256)
        self.assertRegex(cp, r"^[0-9a-f]{256}$")

    def test_full_refresh_cycle_and_confirm_uses_new_csrf_old_token(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cookie_path = Path(tmpdir) / ".bili_cookies.txt"
            jar = http.cookiejar.MozillaCookieJar(str(cookie_path))
            exp = int(time.time()) + 3600
            jar.set_cookie(_make_cookie("SESSDATA", "OLD_SESS", exp))
            jar.set_cookie(_make_cookie("bili_jct", "OLD_CSRF", exp))
            jar.set_cookie(_make_cookie("DedeUserID", "12345", exp))
            jar.save(str(cookie_path), ignore_discard=True, ignore_expires=True)
            bql._save_session_meta_atomic(
                cookie_path,
                {"schema": "bili_web_session_v1", "refresh_token": "OLD_RT", "refresh_count": 0},
            )

            calls = []

            class FakeOpener:
                def __init__(self, j):
                    self.jar = j

                def open(self, req, timeout=15):
                    url = req.full_url
                    body = req.data.decode("utf-8") if req.data else ""
                    form = {k: v[0] for k, v in parse_qs(body).items()} if body else {}
                    calls.append((url, form))
                    if "/cookie/info" in url:
                        payload = {"code": 0, "data": {"refresh": True, "timestamp": 1797513156906}}
                        return _FakeResp(json.dumps(payload).encode("utf-8"))
                    if "/correspond/1/" in url:
                        html = '<html><body><div id="1-name">RCSRF_32CHARS_OK</div></body></html>'.encode("utf-8")
                        return _FakeResp(gzip.compress(html), {"Content-Encoding": "gzip"})
                    if "/cookie/refresh" in url:
                        assert form["csrf"] == "OLD_CSRF"
                        assert form["refresh_csrf"] == "RCSRF_32CHARS_OK"
                        assert form["refresh_token"] == "OLD_RT"
                        assert form["source"] == "main_web"
                        new_exp = int(time.time()) + 180 * 86400
                        self.jar.set_cookie(_make_cookie("SESSDATA", "NEW_SESS", new_exp))
                        self.jar.set_cookie(_make_cookie("bili_jct", "NEW_CSRF", new_exp))
                        payload = {"code": 0, "data": {"status": 0, "refresh_token": "NEW_RT"}}
                        return _FakeResp(json.dumps(payload).encode("utf-8"))
                    if "/confirm/refresh" in url:
                        assert form["csrf"] == "NEW_CSRF"
                        assert form["refresh_token"] == "OLD_RT"
                        return _FakeResp(json.dumps({"code": 0, "message": "0"}).encode("utf-8"))
                    raise AssertionError(f"Unexpected URL: {url}")

            res = bql.ensure_fresh_cookies(cookie_path, opener_factory=FakeOpener)
            self.assertTrue(res["active"])
            self.assertTrue(res["refreshed"])
            self.assertTrue(res["confirm_ok"])
            self.assertEqual(res["refresh_count"], 1)
            self.assertEqual(len(calls), 4)

            reloaded = http.cookiejar.MozillaCookieJar(str(cookie_path))
            reloaded.load(ignore_discard=True, ignore_expires=True)
            self.assertEqual(bql._get_cookie(reloaded, "SESSDATA"), "NEW_SESS")
            self.assertEqual(bql._get_cookie(reloaded, "bili_jct"), "NEW_CSRF")
            meta = json.loads(bql.session_meta_path(cookie_path).read_text(encoding="utf-8"))
            self.assertEqual(meta["refresh_token"], "NEW_RT")
            self.assertEqual(meta["last_confirm_code"], 0)

    def test_missing_refresh_token_keeps_active_session_usable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cookie_path = Path(tmpdir) / ".bili_cookies.txt"
            jar = http.cookiejar.MozillaCookieJar(str(cookie_path))
            exp = int(time.time()) + 3600
            jar.set_cookie(_make_cookie("SESSDATA", "OLD_SESS", exp))
            jar.set_cookie(_make_cookie("bili_jct", "OLD_CSRF", exp))
            jar.save(str(cookie_path), ignore_discard=True, ignore_expires=True)

            class FakeOpener:
                def __init__(self, j):
                    self.jar = j

                def open(self, req, timeout=15):
                    payload = {"code": 0, "data": {"refresh": True, "timestamp": 1797513156906}}
                    return _FakeResp(json.dumps(payload).encode("utf-8"))

            res = bql.ensure_fresh_cookies(cookie_path, opener_factory=FakeOpener)
            self.assertTrue(res["active"])
            self.assertFalse(res["refreshed"])
            self.assertFalse(res["has_refresh_token"])
            self.assertEqual(res["reason"], "missing_refresh_token")


if __name__ == "__main__":
    unittest.main()
