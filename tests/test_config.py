from pathlib import Path
from typing import Any

import pytest

import qtts_client
import qtts_config

CONFIG = """
[qtts]
voice = "~/voices/a.wav"
transcript = "~/voices/a.txt"
temperature = 0.7
top_k = 10
verbose = true

[qtts-prose]
precision = "bf16"
temperature = 0.9
"""


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "config.toml"
    monkeypatch.setattr(qtts_config, "CONFIG_PATH", path)
    return path


def _parse(monkeypatch: pytest.MonkeyPatch, *argv: str) -> dict[str, Any]:
    """Run the client's argument parsing up to the first request and return its args."""
    captured: dict[str, Any] = {}

    def fake_speak(
        request: dict[str, object], *_args: object, **kwargs: object
    ) -> None:
        captured["request"] = request
        captured["kwargs"] = kwargs

    monkeypatch.setattr(qtts_client, "speak", fake_speak)
    monkeypatch.setattr("sys.argv", ["qtts", "--clipboard", *argv])
    monkeypatch.setattr(qtts_client, "read_clipboard", lambda: "Hello.")
    qtts_client.main()
    return captured


def test_missing_config_changes_nothing() -> None:
    assert qtts_config.load_options("qtts", set()) == {}


def test_qtts_table_applies_to_qtts_and_qtts_prose_overrides_it(
    config_file: Path,
) -> None:
    config_file.write_text(CONFIG)
    qtts_options = qtts_config.load_options("qtts", set())
    assert qtts_options["temperature"] == 0.7
    assert "precision" not in qtts_options
    prose_options = qtts_config.load_options("qtts-prose", set())
    assert prose_options["temperature"] == 0.9
    assert prose_options["top_k"] == 10


def test_prose_defaults_to_full_precision_and_verify_unless_configured(
    config_file: Path,
) -> None:
    assert qtts_config.load_options("qtts-prose", set()) == {
        "precision": "bf16",
        "verify": True,
    }
    config_file.write_text('[qtts]\nprecision = "8"\nverify = false\n')
    assert qtts_config.load_options("qtts-prose", set()) == {
        "precision": "8",
        "verify": False,
    }


def test_voice_design_replaces_the_voice_of_a_lower_layer(config_file: Path) -> None:
    config_file.write_text(
        '[qtts]\nvoice = "a.wav"\ntranscript = "a.txt"\n[qtts-prose]\nvoice_design = "calm"\n'
    )
    assert qtts_config.load_options("qtts", set()) == {
        "voice": "a.wav",
        "transcript": "a.txt",
    }
    assert qtts_config.load_options("qtts-prose", set()) == {
        "precision": "bf16",
        "verify": True,
        "voice_design": "calm",
    }


@pytest.mark.parametrize(
    ("cli_given", "expected"),
    [
        ({"voice_design"}, {"temperature": 0.7}),
        ({"voice"}, {"voice": "a.wav", "temperature": 0.7}),
        (
            {"voice", "transcript"},
            {"voice": "a.wav", "transcript": "a.txt", "temperature": 0.7},
        ),
    ],
)
def test_cli_voice_options_replace_what_clashes_in_the_config(
    config_file: Path,
    cli_given: set[str],
    expected: dict[str, object],
) -> None:
    config_file.write_text(
        '[qtts]\nvoice = "a.wav"\ntranscript = "a.txt"\ntemperature = 0.7\n'
    )
    assert qtts_config.load_options("qtts", cli_given) == expected


def test_unknown_key_and_unknown_table_are_errors(config_file: Path) -> None:
    config_file.write_text("colour = 1\n")
    with pytest.raises(SystemExit, match="unknown key colour in the top level"):
        qtts_config.load_options("qtts", set())
    config_file.write_text("[qtts-prose]\nmodel_name = 1\n")
    with pytest.raises(SystemExit, match=r"unknown key model_name in \[qtts-prose\]"):
        qtts_config.load_options("qtts", set())
    config_file.write_text("[other]\na = 1\n")
    with pytest.raises(SystemExit, match="unknown key other"):
        qtts_config.load_options("qtts", set())


def test_to_argv_turns_options_into_flags() -> None:
    options = {"top_k": 10, "verbose": True, "read_aloud": False, "voice": "~/a.wav"}
    assert qtts_config.to_argv(options) == [
        "--top-k",
        "10",
        "--verbose",
        "--voice",
        "~/a.wav",
    ]
    with pytest.raises(SystemExit, match="verbose must be true or false"):
        qtts_config.to_argv({"verbose": "yes"})


def test_to_argv_gives_verify_a_true_or_false_value() -> None:
    assert qtts_config.to_argv({"verify": False}) == ["--verify", "false"]
    assert qtts_config.to_argv({"verify": True}) == ["--verify", "true"]
    with pytest.raises(SystemExit, match="verify must be true or false"):
        qtts_config.to_argv({"verify": "yes"})


def test_client_uses_the_config_and_the_cli_overrides_it(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_file.write_text(
        '[qtts]\ntemperature = 0.7\ntop_k = 10\nmodel_size = "0.6B"\n'
    )
    request = _parse(monkeypatch, "--top-k", "20")["request"]
    assert request["sampling"]["temperature"] == 0.7
    assert request["sampling"]["top_k"] == 20
    assert "0.6B" in request["model"]


def test_client_reads_the_prose_section_from_the_environment(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_file.write_text(
        "[qtts]\ntemperature = 0.7\n[qtts-prose]\ntemperature = 0.9\n"
    )
    monkeypatch.setenv(qtts_config.SECTION_ENV, "qtts-prose")
    request = _parse(monkeypatch)["request"]
    assert request["sampling"]["temperature"] == 0.9
    assert request["model"].endswith("-bf16")
    assert request["verify"] is True


def test_verify_is_off_by_default_and_the_cli_sets_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _parse(monkeypatch)["request"]["verify"] is False
    request = _parse(monkeypatch, "--verify", "True")["request"]
    assert request["verify"] is True


def test_verify_false_on_the_cli_beats_the_prose_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(qtts_config.SECTION_ENV, "qtts-prose")
    request = _parse(monkeypatch, "--verify", "false")["request"]
    assert request["verify"] is False


def test_verify_false_in_the_prose_table_beats_the_prose_default(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_file.write_text("[qtts-prose]\nverify = false\n")
    monkeypatch.setenv(qtts_config.SECTION_ENV, "qtts-prose")
    assert _parse(monkeypatch)["request"]["verify"] is False


def test_verify_false_on_the_cli_beats_a_true_in_the_config(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_file.write_text("[qtts]\nverify = true\n")
    assert _parse(monkeypatch)["request"]["verify"] is True
    request = _parse(monkeypatch, "--verify", "false")["request"]
    assert request["verify"] is False


def test_verify_rejects_other_values(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        _parse(monkeypatch, "--verify", "maybe")
    assert exit_info.value.code == 2
    assert "use true or false" in capsys.readouterr().err


def test_client_rejects_an_invalid_config_value(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_file.write_text('[qtts]\nprecision = "7"\n')
    with pytest.raises(SystemExit) as exit_info:
        _parse(monkeypatch)
    assert exit_info.value.code == 2
    assert "--precision" in capsys.readouterr().err


def test_a_voice_design_on_the_cli_beats_the_config_voice(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_file.write_text('[qtts]\nvoice = "a.wav"\n')
    request = _parse(monkeypatch, "--voice-design", "calm")["request"]
    assert request["instruct"] == "calm"
    assert request["ref_audio"] is None
