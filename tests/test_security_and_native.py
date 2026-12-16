import io

import numpy as np
import pytest
from PIL import Image

from i2bs import web
from i2bs.image_map import _AverageLayers, _dither_indices, _nearest_k, _stack_layers
from i2bs.palette import PaletteEntry, build_all_palette

try:
    from i2bs import _native
except ImportError:  # extension not built; the package falls back to pure Python
    _native = None

needs_native = pytest.mark.skipif(_native is None, reason="i2bs._native C extension not built")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "WORK_DIR", tmp_path / "work")
    (tmp_path / "work").mkdir()
    web._sessions.clear()
    web.rate_limiter.reset()
    web.app.config["TESTING"] = False
    return web.app.test_client()


def test_wide_aspect_ratio_does_not_bypass_max_width(client):
    buf = io.BytesIO()
    Image.new("RGB", (2000, 10), (120, 40, 200)).save(buf, format="PNG")
    buf.seek(0)
    up = client.post("/api/upload", data={"image": (buf, "wide.png")})
    assert up.status_code == 200
    token = up.get_json()["token"]

    # 200:1 aspect * height=10 -> 2000 blocks wide > MAX_WIDTH_BLOCKS (300)
    res = client.get(f"/api/preview?token={token}&mode=plain&height=10&lock_aspect=1")
    assert res.status_code == 400
    assert "wide" in res.get_json()["error"].lower()


def test_nan_and_inf_settings_are_sanitized():
    s = web._parse_settings({
        "edge_priority": "nan",
        "fidelity": "inf",
        "crop_l": "nan",
        "crop_t": "0",
        "crop_r": "1",
        "crop_b": "1",
        "crop_x": "-inf",
        "crop_y": "nan",
    })
    assert s["edge_amount"] == 0.0
    assert s["dither_strength"] == 0.0
    assert s["crop_rect"] is None
    assert s["crop_offset"] == (0.5, 0.5)


def test_cross_site_post_blocked(client):
    res = client.post(
        "/api/generate",
        json={"token": "deadbeef0000"},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert res.status_code == 403


def test_security_headers_present(client):
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["X-Frame-Options"] == "DENY"
    assert res.headers["Referrer-Policy"] == "no-referrer"
    assert res.headers["Cross-Origin-Opener-Policy"] == "same-origin"
    assert res.headers["Cross-Origin-Resource-Policy"] == "same-origin"
    assert res.headers["X-Permitted-Cross-Domain-Policies"] == "none"
    assert "frame-ancestors 'none'" in res.headers["Content-Security-Policy"]


@needs_native
def test_native_dither_matches_python(monkeypatch):
    rng = np.random.default_rng(7)
    pixels = rng.uniform(0, 255, (12 * 9, 3))
    pal = np.array([e.rgb for e in build_all_palette()], dtype=np.float64)

    native_out = _dither_indices(pixels, 12, 9, pal, strength=0.75)

    import i2bs.image_map as im
    monkeypatch.setattr(im, "_native", None)
    py_out = _dither_indices(pixels, 12, 9, pal, strength=0.75)

    assert np.array_equal(native_out, py_out)


@needs_native
def test_native_top_k_matches_numpy():
    rng = np.random.default_rng(11)
    mat_f32 = rng.uniform(-1000, 1000, (20, 150)).astype(np.float32)
    out_idx = np.empty((20, 6), dtype=np.int64)
    best_idx = np.empty(20, dtype=np.int64)
    best_val = np.empty(20, dtype=np.float64)
    _native.top_k_min_f32(mat_f32, 20, 150, 6, out_idx, best_idx, best_val)

    assert np.array_equal(best_idx, mat_f32.argmin(axis=1))
    for r in range(20):
        expected_top6 = set(np.argsort(mat_f32[r])[:6].tolist())
        assert set(out_idx[r].tolist()) == expected_top6
