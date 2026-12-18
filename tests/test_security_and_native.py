import io

import numpy as np
import pytest
from PIL import Image

from i2bs import web
from i2bs.image_map import _AverageLayers, _dither_indices, _nearest_k, _stack_layers
from i2bs.colors import DYE_COLORS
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


def _fake_bank(n=300, seed=0):
    """Banner-like patches: a base color, some with a second color over part of the patch,
    and a few exact duplicates (ties)."""
    from i2bs.palette import PATCH_H, PATCH_W, ShapeBank
    rng = np.random.default_rng(seed)
    px = PATCH_H * PATCH_W
    base = rng.integers(0, 256, (n, 1, 3)).astype(np.float32)
    patches = np.repeat(base, px, axis=1)
    masks = rng.random((n, px)) < rng.random((n, 1))
    patches[masks] = rng.integers(0, 256, (int(masks.sum()), 3)).astype(np.float32)
    patches[n - 5:] = patches[:5]  # duplicates: ties go to the lower index
    patches = patches.reshape(n, -1)
    entries = [PaletteEntry(rgb=(0, 0, 0), base_color="white") for _ in range(n)]
    return ShapeBank(entries=entries, patches=np.ascontiguousarray(patches), tiles=np.zeros((n, PATCH_H, PATCH_W, 3), np.uint8))


@needs_native
@pytest.mark.parametrize("m", [1, 6])
def test_pruned_banner_search_is_exact(m):
    from i2bs.image_map import _bank_index, _nearest_banners
    bank = _fake_bank()
    rng = np.random.default_rng(1)
    src = np.concatenate([
        bank.patches[rng.integers(0, len(bank.patches), 50)] + rng.normal(0, 12, (50, bank.patches.shape[1])),
        rng.integers(0, 256, (50, bank.patches.shape[1])),
        bank.patches[:5],  # exact hits on the duplicated patches
    ]).astype(np.float32)
    idx, val = _nearest_banners(_bank_index(bank), src, m)
    d = ((src[:, None, :].astype(np.float64) - bank.patches[None].astype(np.float64)) ** 2).sum(axis=2)
    order = np.lexsort((np.broadcast_to(np.arange(d.shape[1]), d.shape), d), axis=1)[:, :m]
    np.testing.assert_allclose(val, np.take_along_axis(d, order, axis=1), rtol=1e-4, atol=1.0)
    # same banners, except where two are equally far (float rounding may order those either way)
    same = idx == order
    tied = np.isclose(np.take_along_axis(d, idx, axis=1), np.take_along_axis(d, order, axis=1), rtol=1e-5)
    assert (same | tied).all()
    assert (idx[-5:, 0] == np.arange(5)).all()  # a duplicate's lower index wins


@needs_native
def test_native_best_stacks_matches_python(monkeypatch):
    import i2bs.image_map as im
    from i2bs.palette import PATCH_H, PATCH_W
    rng = np.random.default_rng(2)
    bank = _fake_bank(120, seed=3)
    K, px = 7, PATCH_H * PATCH_W
    alphas = (rng.random((K, px)) < 0.4).astype(np.float64)
    starts = np.ascontiguousarray(rng.integers(0, 120, (40, 4)))
    src = np.ascontiguousarray(rng.integers(0, 256, (40, px * 3)).astype(np.float32))
    start_layers = rng.integers(0, 3, 120).astype(np.int64)
    start_used = rng.random((120, K)) < 0.2
    allowed = np.ones(16, dtype=bool)
    allowed[3] = False
    args = (src, bank.patches, starts, start_layers, start_used, alphas, 4, allowed)
    pick_c, added_c = im._best_stacks(*args)
    monkeypatch.setattr(im, "_native", None)
    pick_p, added_p = im._best_stacks(*args)

    def final_err(pick, added):
        out = []
        for i in range(len(src)):
            c = bank.patches[starts[i, pick[i]]].reshape(px, 3).astype(np.float64)
            for k, col in added[i]:
                a = alphas[k][:, None]
                c = c * (1 - a) + np.array(list(DYE_COLORS.values())[col]) * a
            out.append(((src[i].reshape(px, 3) - c) ** 2).sum())
        return np.array(out)
    np.testing.assert_allclose(final_err(pick_c, added_c), final_err(pick_p, added_p), rtol=1e-4)
    assert sum(map(len, added_c)) > 0
    assert all(c != 3 for a in added_c for _, c in a)
