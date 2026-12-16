import pytest

from i2bs import web


@pytest.fixture(autouse=True)
def _archive_in_tmp(tmp_path, monkeypatch):
    """Never let a test save uploads into the real archive directory."""
    monkeypatch.setattr(web, "ARCHIVE_DIR", tmp_path / "archive")
