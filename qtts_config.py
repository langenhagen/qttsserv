"""Defaults for qtts and qtts-prose from ~/.config/qttsserv/config.toml.

A missing file means no defaults. The `[qtts]` table sets qtts options; each
key is a CLI flag with dashes as underscores, e.g. `top_k` for `--top-k`. The
`[qtts-prose]` table sets the same keys for qtts-prose, which inherits `[qtts]`
and overrides it. See config.sample.toml.

Precedence, highest first: CLI argument, `[qtts-prose]` (qtts-prose only),
`[qtts]`, built-in default. Unknown keys and tables are errors. qtts-prose
has its own built-in defaults, PROSE_DEFAULTS.

The client turns the options into CLI flags and parses them before the real
arguments, so argparse validates the values and the CLI wins. A `voice` or
`transcript` from a lower layer is dropped when a higher layer sets
`voice_design`, and the other way round, because they cannot be combined.
"""

import tomllib
from collections.abc import Collection
from pathlib import Path
from typing import Any

CONFIG_PATH = Path.home() / ".config" / "qttsserv" / "config.toml"

# Environment variable that makes the client read a config section.
SECTION_ENV = "QTTS_CONFIG_SECTION"
QTTS_SECTION = "qtts"
PROSE_SECTION = "qtts-prose"

# Options of the qtts client that a config may set: its CLI flags minus the
# input, the output, and the one-off actions.
QTTS_KEYS = (
    "voice",
    "voice_design",
    "transcript",
    "language",
    "temperature",
    "top_k",
    "top_p",
    "repetition_penalty",
    "max_tokens",
    "max_chars",
    "seed",
    "model_size",
    "precision",
    "prebuffer",
    "verbose",
    "read_aloud",
    "verify",
)
BOOLEAN_KEYS = ("verbose", "read_aloud")
# Booleans that take "true" or "false" on the CLI, so that the CLI can override
# a config value either way.
TRUE_FALSE_KEYS = ("verify",)

# qtts-prose uses the full-precision model and verifies its chunks unless a
# config says otherwise.
PROSE_DEFAULTS: dict[str, Any] = {"precision": "bf16", "verify": True}

# Options that cannot be combined, so a higher layer replaces a lower one.
_VOICE_KEYS = {"voice", "transcript"}
_DESIGN_KEY = "voice_design"


def _read_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {}
    try:
        with CONFIG_PATH.open("rb") as config_file:
            return tomllib.load(config_file)
    except tomllib.TOMLDecodeError as error:
        raise SystemExit(f"qtts: {CONFIG_PATH}: {error}") from error


def _check_keys(table: dict[str, Any], allowed: Collection[str], where: str) -> None:
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise SystemExit(
            f"qtts: {CONFIG_PATH}: unknown key {', '.join(unknown)} in {where}",
        )


def _drop_overridden(options: dict[str, Any], given: Collection[str]) -> dict[str, Any]:
    """Return options without what the given keys replace.

    A given voice_design replaces voice and transcript; a given voice or
    transcript replaces voice_design; a given voice replaces the transcript of
    the old voice unless a transcript is given too.
    """
    dropped: set[str] = set()
    if _DESIGN_KEY in given:
        dropped |= _VOICE_KEYS
    if _VOICE_KEYS & set(given):
        dropped.add(_DESIGN_KEY)
    if "voice" in given and "transcript" not in given:
        dropped.add("transcript")
    return {key: value for key, value in options.items() if key not in dropped}


def load_options(section: str, cli_given: Collection[str]) -> dict[str, Any]:
    """Return the qtts options the config sets for section, minus what the CLI gives.

    Sections are "qtts" or "qtts-prose". cli_given names the options of the
    voice group (voice, transcript, voice_design) that the CLI sets, so that
    they replace the config's instead of clashing with them.
    """
    if section not in (QTTS_SECTION, PROSE_SECTION):
        raise SystemExit(f"qtts: unknown config section {section!r}")
    config = _read_config()
    _check_keys(config, (QTTS_SECTION, PROSE_SECTION), "the top level")
    qtts = config.get(QTTS_SECTION, {})
    prose = config.get(PROSE_SECTION, {})
    _check_keys(qtts, QTTS_KEYS, f"[{QTTS_SECTION}]")
    _check_keys(prose, QTTS_KEYS, f"[{PROSE_SECTION}]")

    layers = [qtts]
    if section == PROSE_SECTION:
        layers = [PROSE_DEFAULTS, qtts, prose]
    options: dict[str, Any] = {}
    for layer in layers:
        options = {**_drop_overridden(options, layer), **layer}
    return _drop_overridden(options, cli_given)


def to_argv(options: dict[str, Any]) -> list[str]:
    """Return options as qtts CLI flags."""
    argv: list[str] = []
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if key in BOOLEAN_KEYS or key in TRUE_FALSE_KEYS:
            if not isinstance(value, bool):
                raise SystemExit(f"qtts: {CONFIG_PATH}: {key} must be true or false")
            if key in TRUE_FALSE_KEYS:
                argv += [flag, "true" if value else "false"]
            elif value:
                argv.append(flag)
        else:
            argv += [flag, str(value)]
    return argv
