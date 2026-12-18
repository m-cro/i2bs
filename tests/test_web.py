import io
import json
import re

import pytest
from PIL import Image

from i2bs import web


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "WORK_DIR", tmp_path / "work")
    (tmp_path / "work").mkdir()
    web._sessions.clear()
    web.rate_limiter.reset()
    web.app.config["TESTING"] = False  # exercise the real error handlers
    return web.app.test_client()


def _png(w=60, h=40):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 80, 40)).save(buf, format="PNG")
    buf.seek(0)
    return buf


def _upload(client):
    res = client.post("/api/upload", data={"image": (_png(), "My Photo (1).png")})
    assert res.status_code == 200
    return res.get_json()["token"]


def test_index_renders(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"i2bs" in res.data


def test_status_shape(client):
    assert "available" in client.get("/api/status").get_json()["jar"]


def test_upload_rejects_non_image(client):
    res = client.post("/api/upload", data={"image": (io.BytesIO(b"not an image"), "x.png")})
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_upload_too_large_is_json(client):
    web.app.config["MAX_CONTENT_LENGTH"] = 1024
    try:
        res = client.post("/api/upload", data={"image": (io.BytesIO(b"0" * 4096), "x.png")})
    finally:
        web.app.config["MAX_CONTENT_LENGTH"] = web.MAX_UPLOAD_BYTES
    assert res.status_code == 413
    assert "10 MB" in res.get_json()["error"]


def test_upload_limit_is_10mb():
    assert web.app.config["MAX_CONTENT_LENGTH"] == web.MAX_UPLOAD_BYTES == 10 * 1024 * 1024


@pytest.fixture()
def archiving(monkeypatch):
    monkeypatch.setattr(web, "KEEP_UPLOADS", 1000)


def test_uploads_are_not_saved_by_default(client, tmp_path):
    assert web.KEEP_UPLOADS == 0
    _upload(client)
    assert not (tmp_path / "archive").exists()


def test_uploads_are_archived_byte_for_byte(client, tmp_path, archiving):
    exif = Image.Exif()
    exif[0x010F] = "Camera Maker"  # Make
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), (30, 30, 200)).save(buf, format="JPEG", exif=exif.tobytes())
    sent = buf.getvalue()
    assert client.post("/api/upload", data={"image": (io.BytesIO(sent), "Holiday Photo.JPG")}).status_code == 200
    [saved] = (tmp_path / "archive").iterdir()
    assert saved.read_bytes() == sent
    assert saved.name.endswith("_Holiday_Photo.jpg")
    assert Image.open(saved).getexif()[0x010F] == "Camera Maker"


def test_archive_keeps_only_the_newest(client, tmp_path, monkeypatch):
    monkeypatch.setattr(web, "KEEP_UPLOADS", 3)
    sent = []
    for i in range(5):
        data = _png(10 + i, 10).getvalue()
        sent.append(data)
        assert client.post("/api/upload", data={"image": (io.BytesIO(data), f"p{i}.png")}).status_code == 200
    saved = sorted((tmp_path / "archive").iterdir())
    assert [p.read_bytes() for p in saved] == sent[2:]


def test_archive_skips_rejected_uploads(client, tmp_path, archiving):
    client.post("/api/upload", data={"image": (io.BytesIO(b"not an image"), "x.png")})
    assert not (tmp_path / "archive").exists()


def test_archive_survives_the_session_sweep(client, tmp_path, monkeypatch, archiving):
    _upload(client)
    monkeypatch.setattr(web, "SESSION_TTL_SECONDS", -1)  # everything counts as stale
    _upload(client)
    assert len(list((tmp_path / "archive").iterdir())) == 2


def test_archive_converts_heic_to_jpeg(client, tmp_path, archiving):
    pytest.importorskip("pillow_heif")
    exif = Image.Exif()
    exif[0x010F] = "Phone"
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), (200, 30, 30)).save(buf, format="HEIF", exif=exif.tobytes())
    assert client.post("/api/upload", data={"image": (io.BytesIO(buf.getvalue()), "IMG_0001.HEIC")}).status_code == 200
    [saved] = (tmp_path / "archive").iterdir()
    assert saved.name.endswith("_IMG_0001.jpg")
    assert Image.open(saved).format == "JPEG" and Image.open(saved).getexif()[0x010F] == "Phone"


def test_upload_heic(client):
    pytest.importorskip("pillow_heif")
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), (200, 30, 30)).save(buf, format="HEIF")
    buf.seek(0)
    res = client.post("/api/upload", data={"image": (buf, "IMG_0001.HEIC")})
    assert res.status_code == 200
    assert (res.get_json()["width"], res.get_json()["height"]) == (60, 40)


def test_upload_applies_exif_orientation(client):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated 90 degrees, as phone cameras save portrait shots
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), (30, 30, 200)).save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    res = client.post("/api/upload", data={"image": (buf, "portrait.jpg")})
    assert (res.get_json()["width"], res.get_json()["height"]) == (40, 60)


def test_unknown_route_is_json(client):
    res = client.get("/nope")
    assert res.status_code == 404 and res.get_json()["error"]


def test_preview_and_generate_flat_palette(client):
    token = _upload(client)
    prev = client.get(f"/api/preview?token={token}&mode=all&height=8&auto_crop=0&auto_align=0")
    assert prev.status_code == 200
    body = prev.get_json()
    assert body["block_rows"] == 8 and body["preview"].startswith("data:image/png")

    gen = client.post("/api/generate", json={
        "token": token, "mode": "all", "height": 8, "formats": ["schem", "litematic", "nbt", "world"],
        "turns": 1,
    })
    assert gen.status_code == 200
    files = gen.get_json()["files"]
    assert {f["format"] for f in files} == {"schem", "litematic", "nbt", "world"}
    world = next(f for f in files if f["format"] == "world")
    assert world["name"].endswith(".zip")
    import zipfile
    names = zipfile.ZipFile(io.BytesIO(client.get(world["url"]).data)).namelist()
    assert any(n.endswith("/level.dat") for n in names) and any(n.endswith("/icon.png") for n in names)
    for f in files:
        assert " " not in f["name"] and "(" not in f["name"]  # sanitized filename
        dl = client.get(f["url"])
        assert dl.status_code == 200 and len(dl.data) > 0


@pytest.mark.parametrize("token", ["..", "%2e%2e", "not-a-token", "0123456789ab"])
def test_download_rejects_bad_tokens(client, token):
    res = client.get(f"/download/{token}/anything")
    assert res.status_code == 404 and res.get_json()["error"]


def test_expired_session(client):
    assert client.get("/api/preview?token=deadbeef0000").status_code == 404


def test_safe_stem():
    assert web._safe_stem("../../etc/pass wd.png") == "pass_wd"
    assert web._safe_stem("日本語.png") == "i2bs"


def test_plain_mode_only_uses_selected_colors(client):
    token = _upload(client)
    gen = client.post("/api/generate", json={
        "token": token, "mode": "plain", "colors": "red,white", "height": 6, "formats": ["litematic"],
    })
    assert gen.status_code == 200
    # the same grid the endpoint builds: every banner must be one of the picked dyes
    settings = web._parse_settings({"mode": "plain", "colors": "red,white", "height": 6})
    grid, palette_size, _ = web._make_grid(web._sessions[token]["image"], settings)
    assert palette_size == 2
    assert {e.base_color for row in grid.entries for e in row} <= {"red", "white"}


@pytest.mark.parametrize("mode", ["plain", "shape", "color"])
def test_every_mode_needs_a_color(client, mode):
    token = _upload(client)
    res = client.get(f"/api/preview?token={token}&mode={mode}&colors=&height=6")
    assert res.status_code == 400 and "color" in res.get_json()["error"]


def test_plain_mode_ignores_unknown_colors(client):
    token = _upload(client)
    res = client.get(f"/api/preview?token={token}&mode=plain&colors=red,notacolor&height=6")
    assert res.status_code == 200


def test_rgb_mode_is_gone(client):
    # unknown modes fall back to the default rather than erroring
    assert web._parse_settings({"mode": "rgb"})["mode"] == "shape"


def test_parse_dye_names():
    from i2bs.colors import parse_dye_names
    assert parse_dye_names("red,blue") == ("blue", "red")  # canonical DyeColor order; blue precedes red
    assert parse_dye_names(" Blue, RED ,red ") == ("blue", "red")  # trimmed, case-folded, de-duplicated
    with pytest.raises(ValueError):
        parse_dye_names("red,nope")
    assert parse_dye_names("red,nope", strict=False) == ("red",)


def _dim_gray_image():
    # narrow, dark tonal range: nearest-to-{black,white} would make this all black
    img = Image.new("RGB", (60, 20))
    for x in range(60):
        v = 40 + x  # 40..99
        for y in range(20):
            img.putpixel((x, y), (v, v, v))
    return img


def test_scale_uses_full_palette_where_nearest_does_not():
    from i2bs.image_map import image_to_slot_grid
    from i2bs.palette import build_custom_palette
    palette = build_custom_palette(("white", "black"))
    img = _dim_gray_image()
    used = lambda g: {e.base_color for row in g.entries for e in row}
    assert used(image_to_slot_grid(img, 4, palette, color_map="nearest")) == {"black"}
    assert used(image_to_slot_grid(img, 4, palette, color_map="scale")) == {"black", "white"}


def test_scale_orders_dark_to_light_and_handles_one_color():
    from i2bs.image_map import image_to_slot_grid
    from i2bs.palette import build_custom_palette
    img = _dim_gray_image()
    g = image_to_slot_grid(img, 1, build_custom_palette(("red", "white", "black")), color_map="scale")
    row = [e.base_color for e in g.entries[0]]
    assert row[0] == "black" and row[-1] == "white"  # luminance order: black < red < white
    one = image_to_slot_grid(img, 2, build_custom_palette(("red",)), color_map="scale")
    assert {e.base_color for r in one.entries for e in r} == {"red"}


def test_color_map_through_the_api(client):
    token = _upload(client)
    for cm in ("nearest", "scale", "bogus"):
        res = client.get(f"/api/preview?token={token}&mode=plain&colors=red,white&color_map={cm}&height=6")
        assert res.status_code == 200
    assert web._parse_settings({"color_map": "bogus"})["color_map"] == "nearest"
    assert web._parse_settings({"color_map": "scale"})["color_map"] == "scale"


def test_background_images_only_serve_allowlisted_names(client, monkeypatch, tmp_path):
    import zipfile
    from i2bs import theme_assets

    jar = tmp_path / "client.jar"
    buf = io.BytesIO()
    Image.new("RGBA", (256, 256), (255, 255, 255, 255)).save(buf, format="PNG")
    with zipfile.ZipFile(jar, "w") as z:
        z.writestr("assets/minecraft/textures/environment/clouds.png", buf.getvalue())
        z.writestr("assets/minecraft/textures/block/dirt.png", buf.getvalue())
    monkeypatch.setenv("I2BS_JAR", str(jar))
    monkeypatch.setattr(theme_assets, "_cache", {})

    res = client.get("/theme-tex/clouds")
    assert res.status_code == 200 and res.mimetype == "image/png"
    assert Image.open(io.BytesIO(res.data)).size == (256, 24)
    assert client.get("/theme-tex/dirt").status_code == 404  # raw jar files aren't served
    assert client.get("/theme-tex/..%2Fmoon").status_code == 404


def test_background_images_without_a_jar_use_flat_stand_ins(client, monkeypatch, tmp_path):
    from i2bs import theme_assets

    monkeypatch.setenv("I2BS_JAR", str(tmp_path / "missing.jar"))
    monkeypatch.setattr(theme_assets, "_cache", {})
    for name in ("clouds", "moon"):
        res = client.get(f"/theme-tex/{name}")
        assert res.status_code == 200, name
        Image.open(io.BytesIO(res.data)).verify()
    assert client.get("/theme-tex/logo").status_code == 404  # the page keeps its drawn logo
    assert client.get("/theme-tex/icon").status_code == 404
    page = client.get("/").data
    assert b"favicon.svg" in page and b"theme-tex/icon" not in page
    assert b'id="lockAspectCheck"' in client.get("/").data


@pytest.mark.parametrize("raw, expected", [(None, web.DEFAULT_LAYERS), ("3", 3), ("9", 6), ("0", 1), ("abc", web.DEFAULT_LAYERS)])
def test_layers_setting_is_clamped(raw, expected):
    args = {} if raw is None else {"layers": raw}
    assert web._parse_settings(args)["layers"] == expected


@pytest.fixture()
def no_jar(monkeypatch, tmp_path):
    monkeypatch.setenv("I2BS_JAR", str(tmp_path / "missing.jar"))
    for name in ("_detailed_palette_cache", "_detailed_palette_error", "_textures_cache",
                 "_pattern_alpha_cache", "_shape_bank_cache", "_shape_bank_error"):
        monkeypatch.setattr(web, name, None)


def _striped_png():
    """Thin red and white stripes: each banner's patch is half and half, so a plain banner's
    average color matches but its pixels don't."""
    img = Image.new("RGB", (60, 40), (240, 240, 240))
    for x in range(0, 60, 2):
        for y in range(40):
            img.putpixel((x, y), (180, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_error_counts_every_pixel_not_just_the_average(client, no_jar):
    token = client.post("/api/upload", data={"image": (_striped_png(), "s.png")}).get_json()["token"]
    body = client.get(f"/api/preview?token={token}&mode=all&height=4&auto_crop=0&auto_align=0").get_json()
    assert body["mean_error"] > 50  # plain banners can't show the stripes


def test_old_mode_names():
    assert web._parse_settings({"mode": "detailed"})["mode"] == "color"
    assert web._parse_settings({"mode": "color"})["mode"] == "color"
    custom = web._parse_settings({"mode": "custom", "colors": "red"})
    assert (custom["mode"], custom["colors"]) == ("plain", ("red",))
    every = web._parse_settings({"mode": "all", "colors": "red"})  # All Dyes: every color, whatever was picked
    assert (every["mode"], len(every["colors"])) == ("plain", 16)


def test_every_color_is_picked_by_default():
    assert len(web._parse_settings({})["colors"]) == 16


def test_color_range_scaling_ignores_fidelity(client):
    token = _upload(client)
    image = web._sessions[token]["image"]
    grids = [web._make_grid(image, web._parse_settings(
        {"mode": "plain", "colors": "red,white,black", "color_map": "scale", "fidelity": f, "height": 6}))[0]
        for f in (0, 100)]
    assert grids[0].entries == grids[1].entries


def test_page_is_gzipped_when_the_browser_accepts_it(client):
    import gzip
    plain = client.get("/")
    zipped = client.get("/", headers={"Accept-Encoding": "gzip, deflate, br"})
    assert "Content-Encoding" not in plain.headers
    assert zipped.headers["Content-Encoding"] == "gzip" and zipped.headers["Vary"] == "Accept-Encoding"
    unzipped = gzip.decompress(zipped.data)
    nonce = lambda body: re.sub(rb'nonce="[^"]+"', b"", body)  # fresh on every page load
    assert nonce(unzipped) == nonce(plain.data) and len(zipped.data) < len(plain.data) / 2


def test_inline_css_and_js_are_minified(client):
    page = client.get("/").get_data(as_text=True)
    style = page.split("<style>")[1].split("</style>")[0]
    script = page.split("<script nonce=")[1].split(">", 1)[1].split("</script>")[0]
    assert "\n  " not in style and "/*" not in style
    assert "\n\n" not in script and "// " not in script.replace("https://", "").replace("http://", "")
    assert "const JAR=" in script or "const JAR =" in script  # server-filled values survive


def _activity(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "i2bs.activity"]


def test_activity_log_records_each_step(client, caplog, monkeypatch):
    monkeypatch.setattr(web, "LOG_IPS", False)
    caplog.set_level("INFO", logger="i2bs.activity")
    client.get("/")
    token = _upload(client)
    client.get("/api/preview", query_string={"token": token, "mode": "plain", "height": 2})
    res = client.post("/api/generate", json={"token": token, "mode": "plain", "height": 2, "formats": ["schem"]})
    client.get(res.get_json()["files"][0]["url"])
    client.get("/api/status")  # not activity
    lines = _activity(caplog)
    assert [l.split()[0] for l in lines] == ["event=page", "event=upload", "event=preview", "event=generate", "event=download"]
    upload = lines[1]
    assert f"token={token}" in upload and "size=60x40" in upload and "name=My_Photo_1" in upload
    assert "mode=plain" in lines[2] and "blocks=" in lines[2] and "status=200" in lines[2]
    assert "formats=schem" in lines[3]
    assert "127.0.0.1" not in " ".join(lines)  # addresses are hashed by default
    assert len({l.split()[1] for l in lines}) == 1  # but the same visitor keeps the same id


def test_activity_log_records_errors_and_refusals(client, caplog, monkeypatch):
    caplog.set_level("INFO", logger="i2bs.activity")
    monkeypatch.setattr(web, "LOG_IPS", True)
    client.get("/api/preview", query_string={"token": "nope\nfake=1"})
    client.post("/api/status", headers={"Sec-Fetch-Site": "cross-site"})
    lines = _activity(caplog)
    assert lines[0].startswith("event=preview visitor=127.0.0.1 status=404")
    assert "token=" not in lines[0] and "\n" not in lines[0]
    assert lines[1].startswith("event=refused") and "status=403" in lines[1] and "path=/api/status" in lines[1]


def test_activity_log_can_be_turned_off(client, caplog, monkeypatch):
    caplog.set_level("INFO", logger="i2bs.activity")
    monkeypatch.setattr(web, "ACTIVITY_LOG_ON", False)
    _upload(client)
    assert _activity(caplog) == []


def test_server_timing_breaks_down_server_time(client, caplog):
    caplog.set_level("INFO", logger="i2bs.activity")
    token = _upload(client)
    res = client.get("/api/preview", query_string={"token": token, "mode": "plain", "height": 2})
    timing = res.headers["Server-Timing"]
    for phase in ("wait", "grid", "render", "encode", "work", "total"):
        assert re.search(rf"(^|, ){phase};dur=[\d.]+", timing), timing
    preview_line = _activity(caplog)[-1]
    assert all(f"{p}_ms=" in preview_line for p in ("wait", "grid", "render", "encode", "work"))
    upload_line = _activity(caplog)[-2]
    assert "decode_ms=" in upload_line and "thumb_ms=" in upload_line


def test_client_timings_are_logged(client, caplog):
    caplog.set_level("INFO", logger="i2bs.activity")
    token = _upload(client)
    res = client.post("/api/metrics", data=json.dumps({"events": [
        {"event": "preview", "token": token, "request_ms": 250.4, "server_ms": 180, "decode_ms": 12, "total_ms": 270,
         "evil": "x\nevent=fake", "status": 200},
        {"event": "page", "ttfb_ms": 40, "dom_ms": 120, "load_ms": 300, "bytes": 51234},
        {"event": "bogus", "request_ms": 1},
        {"event": "upload", "request_ms": "lots", "compress_ms": 1e99},
    ]}), content_type="text/plain")
    assert res.status_code == 204
    lines = _activity(caplog)
    client_lines = [l for l in lines if l.startswith("event=client-")]
    assert len(client_lines) == 3
    preview = client_lines[0]
    assert f"token={token}" in preview
    for part in ("request_ms=250", "server_ms=180", "net_ms=70", "decode_ms=12", "total_ms=270", "status=200"):
        assert part in preview
    assert "evil" not in preview and "fake" not in preview
    assert "ttfb_ms=40" in client_lines[1] and "bytes=51234" in client_lines[1]
    assert "request_ms" not in client_lines[2] and "compress_ms=10000000000" in client_lines[2]
    assert not any(l.startswith("event=page") and "status=204" in l for l in lines)  # the report itself isn't logged


def test_client_timings_ignored_when_log_off(client, caplog, monkeypatch):
    caplog.set_level("INFO", logger="i2bs.activity")
    monkeypatch.setattr(web, "ACTIVITY_LOG_ON", False)
    res = client.post("/api/metrics", json={"events": [{"event": "page", "ttfb_ms": 1}]})
    assert res.status_code == 204 and _activity(caplog) == []



def test_a_newer_preview_replaces_one_still_being_made():
    import threading, time
    got = {}
    with web._latest_preview("tok") as first_superseded:
        assert not first_superseded()

        def second():
            with web._latest_preview("tok") as superseded:
                got["second"] = superseded()
        t = threading.Thread(target=second)
        t.start()
        for _ in range(200):
            if first_superseded():
                break
            time.sleep(0.01)
        assert first_superseded()
        time.sleep(0.05)
        assert "second" not in got  # waits for the first to stop
    t.join(2)
    assert got == {"second": False}
    assert web._preview_running == {} and web._preview_newest == {}


def test_preview_superseded_while_waiting_gives_up(client):
    import threading, time
    results = []
    with web._latest_preview("tok"):
        def newer():
            try:
                with web._latest_preview("tok"):
                    results.append("ran")
            except web.Cancelled:
                results.append("cancelled")
        a = threading.Thread(target=newer)
        a.start()
        time.sleep(0.05)
        b = threading.Thread(target=newer)  # newer still: the waiting one gives up
        b.start()
        a.join(2)
        assert results == ["cancelled"]
    b.join(2)
    assert results == ["cancelled", "ran"]


def test_cancelled_preview_answers_409(client, monkeypatch):
    token = _upload(client)

    def cancelled_grid(image, settings, cancelled=None):
        raise web.Cancelled
    monkeypatch.setattr(web, "_make_grid", cancelled_grid)
    res = client.get(f"/api/preview?token={token}&mode=plain&height=4")
    assert res.status_code == 409


def test_image_to_slot_grid_stops_when_cancelled():
    from i2bs.image_map import Cancelled, image_to_slot_grid
    from i2bs.palette import build_all_palette
    with pytest.raises(Cancelled):
        image_to_slot_grid(Image.new("RGB", (60, 40)), 4, build_all_palette(), cancelled=lambda: True)


def test_rotation_settings_are_parsed_and_clamped():
    s = web._parse_settings({})
    assert (s["turns"], s["straighten"]) == (0, 0.0)
    s = web._parse_settings({"turns": "5", "straighten": "-80"})
    assert (s["turns"], s["straighten"]) == (1, -45.0)
    s = web._parse_settings({"turns": "x", "straighten": "nan"})
    assert (s["turns"], s["straighten"]) == (0, 0.0)
