import io
import threading

import pytest
from PIL import Image

from i2bs import web
from i2bs.image_io import ImageTooLarge, open_image
from i2bs.limits import BusyLimiter, Limited, Rate, RateLimiter, ServerBusy, client_key


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "WORK_DIR", tmp_path / "work")
    (tmp_path / "work").mkdir()
    web._sessions.clear()
    web.rate_limiter.reset()
    web.app.config["TESTING"] = False
    return web.app.test_client()


def _png(w=60, h=40):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 80, 40)).save(buf, format="PNG")
    buf.seek(0)
    return buf


def _upload(client, **kw):
    return client.post("/api/upload", data={"image": (_png(), "x.png")}, **kw)


# ---- the limiters on their own ----

def test_client_key_groups_ipv6_by_64():
    assert client_key("203.0.113.7") == "203.0.113.7"
    assert client_key("2001:db8:1:2:aaaa::1") == client_key("2001:db8:1:2:bbbb::9") == "2001:db8:1:2::/64"
    assert client_key("::ffff:203.0.113.7") == "203.0.113.7"
    assert client_key(None) == "unknown"


def test_rate_limiter_allows_a_burst_then_refills(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("i2bs.limits.time.monotonic", lambda: now[0])
    rl, rate = RateLimiter(), Rate(3, 1.0)
    assert [rl.hit("a", "x", rate) for _ in range(3)] == [0, 0, 0]
    assert rl.hit("a", "x", rate) == pytest.approx(1.0)
    assert rl.hit("b", "x", rate) == 0  # another client has its own bucket
    assert rl.hit("a", "y", rate) == 0  # and so does another kind of request
    now[0] += 1.0
    assert rl.hit("a", "x", rate) == 0
    with pytest.raises(Limited) as exc:
        rl.check("a", "x", rate, "slow down")
    assert exc.value.retry_after >= 1 and exc.value.status == 429


def test_rate_limiter_forgets_full_buckets(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("i2bs.limits.time.monotonic", lambda: now[0])
    rl, rate = RateLimiter(), Rate(2, 1.0)
    rl.hit("a", "x", rate)
    now[0] += RateLimiter.PRUNE_EVERY
    rl.hit("b", "x", rate)
    assert list(rl._buckets) == [("b", "x")]


def test_busy_limiter_caps_per_client_and_overall():
    busy = BusyLimiter(slots=1, per_client=1, wait=0.05)
    with busy.slot("a"):
        with pytest.raises(Limited) as exc:  # a's second job at once
            with busy.slot("a"):
                pass
        assert exc.value.status == 429
        with pytest.raises(ServerBusy):  # the one slot is taken
            with busy.slot("b"):
                pass
    with busy.slot("b"):  # all released
        pass
    assert busy._active == {}


def test_busy_limiter_waits_for_a_slot():
    busy = BusyLimiter(slots=1, per_client=2, wait=5)
    started, release = threading.Event(), threading.Event()

    def hold():
        with busy.slot("a"):
            started.set()
            release.wait()

    t = threading.Thread(target=hold)
    t.start()
    started.wait()
    threading.Timer(0.05, release.set).start()
    with busy.slot("b"):
        pass
    t.join()


# ---- through the app ----

def test_uploads_are_rate_limited(client, monkeypatch):
    monkeypatch.setitem(web.RATES, "upload", Rate(2, 0.001))
    assert _upload(client).status_code == 200
    assert _upload(client).status_code == 200
    res = _upload(client)
    assert res.status_code == 429
    assert "uploads" in res.get_json()["error"]
    assert int(res.headers["Retry-After"]) >= 1


def test_rate_limits_can_be_turned_off(client, monkeypatch):
    monkeypatch.setitem(web.RATES, "upload", Rate(1, 0.001))
    monkeypatch.setattr(web, "RATE_LIMITS_ON", False)
    for _ in range(3):
        assert _upload(client).status_code == 200


def test_client_ip_header_separates_visitors(client, monkeypatch):
    monkeypatch.setitem(web.RATES, "upload", Rate(1, 0.001))
    monkeypatch.setattr(web, "CLIENT_IP_HEADER", "CF-Connecting-IP")
    assert _upload(client, headers={"CF-Connecting-IP": "198.51.100.1"}).status_code == 200
    assert _upload(client, headers={"CF-Connecting-IP": "198.51.100.1"}).status_code == 429
    assert _upload(client, headers={"CF-Connecting-IP": "198.51.100.2"}).status_code == 200


def test_x_forwarded_for_uses_the_address_the_proxy_added(client, monkeypatch):
    monkeypatch.setitem(web.RATES, "upload", Rate(1, 0.001))
    monkeypatch.setattr(web, "CLIENT_IP_HEADER", "X-Forwarded-For")
    # The visitor can put anything in front; the proxy appends the real address last.
    assert _upload(client, headers={"X-Forwarded-For": "1.1.1.1, 198.51.100.1"}).status_code == 200
    assert _upload(client, headers={"X-Forwarded-For": "2.2.2.2, 198.51.100.1"}).status_code == 429


def test_without_the_header_setting_it_is_ignored(client, monkeypatch):
    monkeypatch.setitem(web.RATES, "upload", Rate(1, 0.001))
    assert _upload(client, headers={"CF-Connecting-IP": "198.51.100.1"}).status_code == 200
    assert _upload(client, headers={"CF-Connecting-IP": "198.51.100.2"}).status_code == 429


def test_rate_limiter_charges_debt_for_time_spent(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("i2bs.limits.time.monotonic", lambda: now[0])
    rl, rate = RateLimiter(), Rate(10, 1.0)
    assert rl.hit("a", "work", rate, cost=0) == 0
    rl.charge("a", "work", rate, 25)  # a long job: 15 seconds in debt
    assert rl.hit("a", "work", rate, cost=0) == pytest.approx(15)
    now[0] += 15
    assert rl.hit("a", "work", rate, cost=0) == 0


def test_heavy_work_uses_up_a_time_budget(client, monkeypatch):
    monkeypatch.setitem(web.RATES, "work", Rate(100, 0.001))
    assert _upload(client).status_code == 200
    [(key, (tokens, _, _))] = [(k, v) for k, v in web.rate_limiter._buckets.items() if k[1] == "work"]
    assert 0 < tokens < 100  # charged for the time the upload took
    web.rate_limiter.charge(key[0], "work", web.RATES["work"], 200)  # as if after a long job
    res = _upload(client)
    assert res.status_code == 429
    assert "processing time" in res.get_json()["error"]


def test_busy_server_is_a_json_503(client, monkeypatch):
    monkeypatch.setattr(web, "busy", BusyLimiter(slots=1, per_client=5, wait=0.01))
    with web.busy.slot("someone else"):
        res = _upload(client)
    assert res.status_code == 503
    assert "busy" in res.get_json()["error"]
    assert "Retry-After" in res.headers


def test_cross_site_posts_are_refused(client):
    assert _upload(client, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert _upload(client, headers={"Sec-Fetch-Site": "same-site"}).status_code == 403
    assert _upload(client, headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert _upload(client).status_code == 200  # older browsers don't send it


def test_page_csp_allows_only_its_own_script(client):
    res = client.get("/")
    csp = res.headers["Content-Security-Policy"]
    nonce = csp.split("'nonce-")[1].split("'")[0]
    page = res.get_data(as_text=True) if res.headers.get("Content-Encoding") != "gzip" else ""
    assert f'<script nonce="{nonce}">' in page
    assert "unsafe-eval'" not in csp.replace("wasm-unsafe-eval", "")
    assert "frame-ancestors 'none'" in csp
    assert client.get("/").headers["Content-Security-Policy"] != csp  # a fresh nonce each time
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["Cache-Control"] == "no-store"


def test_api_responses_have_strict_headers(client):
    res = client.get("/api/status")
    assert res.headers["Content-Security-Policy"].startswith("default-src 'none'")
    assert res.headers["X-Frame-Options"] == "DENY"
    assert res.headers["Cache-Control"] == "no-store"


def test_too_many_pixels_is_refused_before_decoding(client, monkeypatch):
    monkeypatch.setattr(web, "MAX_IMAGE_PIXELS", 1000)
    res = _upload(client)  # 60x40 = 2400 pixels
    assert res.status_code == 400
    assert "megapixels" in res.get_json()["error"]
    with pytest.raises(ImageTooLarge):
        open_image(_png(), max_pixels=1000)


def test_old_uploads_are_dropped_past_the_memory_budget(client, monkeypatch):
    monkeypatch.setattr(web, "SESSION_MEMORY_BYTES", 60 * 40 * 3 * 2)  # room for two
    tokens = [_upload(client).get_json()["token"] for _ in range(3)]
    assert set(web._sessions) == set(tokens[1:])
    res = client.get("/api/preview", query_string={"token": tokens[0], "mode": "plain"})
    assert res.status_code == 404


def test_generate_tolerates_junk_json(client):
    for body in ([1, 2], {"token": ["x"]}, {"token": 5, "formats": 3}):
        res = client.post("/api/generate", json=body)
        assert res.status_code == 404 and "error" in res.get_json()
    token = _upload(client).get_json()["token"]
    res = client.post("/api/generate", json={"token": token, "mode": "plain", "height": 2, "formats": "nbt"})
    assert res.status_code == 200
    assert [f["format"] for f in res.get_json()["files"]] == ["litematic"]
