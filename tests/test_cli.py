"""CLI behaviour that doesn't need a Minecraft install (flat-palette modes)."""

import nbtlib
import pytest
from PIL import Image

from i2bs import cli


@pytest.fixture()
def image_path(tmp_path):
    path = tmp_path / "in.png"
    Image.new("RGB", (90, 30), (200, 80, 40)).save(path)
    return path


@pytest.fixture()
def no_jar(monkeypatch, tmp_path):
    """Make sure no real Minecraft install gets picked up."""
    monkeypatch.delenv("I2BS_JAR", raising=False)
    monkeypatch.setattr(cli, "find_client_jar", _raise_no_jar)


def _raise_no_jar(*_args, **_kwargs):
    raise FileNotFoundError("no jar here")


def test_plain_mode_writes_every_format(image_path, tmp_path, no_jar):
    out = tmp_path / "nested" / "art"
    assert cli.main([str(image_path), str(out), "--height", "3", "--mode", "plain", "--preview"]) == 0
    for ext in (".schem", ".litematic", ".nbt", ".preview.png"):
        assert out.with_suffix(ext).is_file(), ext
    s = nbtlib.load(out.with_suffix(".schem"))["Schematic"]
    assert (int(s["Width"]), int(s["Height"])) == (9, 3)  # 3:1 image -> 9 blocks wide at height 3


@pytest.mark.parametrize("mode", ["plain", "custom", "all"])  # custom and all: the old names for plain
def test_plain_mode_single_format(image_path, tmp_path, no_jar, mode):
    out = tmp_path / "art"
    assert cli.main([str(image_path), str(out), "--height", "2", "--mode", mode,
                     "--colors", "red,white", "--format", "litematic"]) == 0
    assert out.with_suffix(".litematic").is_file()
    assert not out.with_suffix(".schem").exists()


def test_shape_mode_without_jar_is_a_clean_error(image_path, tmp_path, no_jar, capsys):
    assert cli.main([str(image_path), str(tmp_path / "art"), "--height", "2"]) == 1
    err = capsys.readouterr().err
    assert "no jar here" in err and "Traceback" not in err


def test_missing_image(tmp_path, capsys):
    assert cli.main([str(tmp_path / "missing.png"), str(tmp_path / "art"), "--height", "2", "--mode", "plain"]) == 1
    assert "image not found" in capsys.readouterr().err


def test_non_image(tmp_path, capsys):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"definitely not a png")
    assert cli.main([str(bad), str(tmp_path / "art"), "--height", "2", "--mode", "plain"]) == 1
    assert "couldn't read" in capsys.readouterr().err


@pytest.mark.parametrize("args", [
    ["--height", "0"],
    ["--height", "2", "--width", "0"],
    ["--height", "2", "--color-fidelity", "150"],
    ["--height", "2", "--edge-priority", "-1"],
    ["--height", "2", "--mode", "plain", "--colors", "red,notacolor"],
    ["--height", "2", "--colors", ""],
])
def test_bad_arguments_exit_with_usage_error(image_path, tmp_path, args):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(image_path), str(tmp_path / "art"), *args])
    assert exc.value.code == 2
