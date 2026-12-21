from pathlib import Path

import pytest

import qtts_config


@pytest.fixture(autouse=True)
def _no_user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point every test at a missing config, so the user's own config never applies."""
    monkeypatch.setattr(qtts_config, "CONFIG_PATH", tmp_path / "no-config.toml")
    monkeypatch.delenv(qtts_config.SECTION_ENV, raising=False)
