import io

import pytest
from PIL import Image

from i2bs import web


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "WORK_DIR", tmp_path)
    web._sessions.clear()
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
        web.app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
    assert res.status_code == 413
    assert res.get_json()["error"]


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
        "token": token, "mode": "all", "height": 8, "formats": ["schem", "litematic", "nbt"],
    })
    assert gen.status_code == 200
    files = gen.get_json()["files"]
    assert {f["format"] for f in files} == {"schem", "litematic", "nbt"}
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


def test_custom_mode_only_uses_selected_colors(client):
    token = _upload(client)
    gen = client.post("/api/generate", json={
        "token": token, "mode": "custom", "colors": "red,white", "height": 6, "formats": ["litematic"],
    })
    assert gen.status_code == 200
    # the same grid the endpoint builds: every banner must be one of the picked dyes
    settings = web._parse_settings({"mode": "custom", "colors": "red,white", "height": 6})
    grid, palette_size, _ = web._make_grid(web._sessions[token]["image"], settings)
    assert palette_size == 2
    assert {e.base_color for row in grid.entries for e in row} <= {"red", "white"}


def test_custom_mode_needs_a_color(client):
    token = _upload(client)
    res = client.get(f"/api/preview?token={token}&mode=custom&colors=&height=6")
    assert res.status_code == 400 and "color" in res.get_json()["error"]


def test_custom_mode_ignores_unknown_colors(client):
    token = _upload(client)
    res = client.get(f"/api/preview?token={token}&mode=custom&colors=red,notacolor&height=6")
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
        res = client.get(f"/api/preview?token={token}&mode=custom&colors=red,white&color_map={cm}&height=6")
        assert res.status_code == 200
    assert web._parse_settings({"color_map": "bogus"})["color_map"] == "nearest"
    assert web._parse_settings({"color_map": "scale"})["color_map"] == "scale"
