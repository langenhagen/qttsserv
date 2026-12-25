# CLAUDE.md

Qwen3-TTS server plus CLI client for macOS (Apple Silicon only, MLX).
The README has usage and design prose; this file is the map.

## Layout

- `qtts_protocol.py`: socket/log/lock paths and the frame format. The module
  docstring is the protocol spec; update it with any message change.
- `qtts_server.py`: asyncio server (`QttsServer`), one loaded model, one
  generation at a time, swaps models on request. Single-instance lock file.
- `qtts_client.py`: argparse CLI. Reads file/clipboard/stdin, starts the
  server if absent, plays audio (`_Player`) or writes a file (`_consume`).
  `speak()` is the main flow; `main()` parses arguments.
- `qtts_config.py`: optional `~/.config/qttsserv/config.toml`; see its docstring.
- `qtts_verify.py`: runaway check for `--verify`; tuning constants on top.
- `chunking.py`: text splitting (`split_chunks`, `IncrementalChunks` for
  piped stdin). Copied from an external repo; keep it self-contained.
- `qtts.sh`: wrapper that runs the client in `.venv` (also pauses a GPU-heavy
  process while it runs). `qtts-prose.sh`: asks Claude for a speech-friendly
  rewrite, then calls `qtts`.

Runtime state lives in `~/.cache/qttsserv/` (socket, lock, `qttsserv.log`).
`tests/`: pytest unit and end-to-end tests (real client and server, fake
model, no GPU or audio); run `uv run pytest`. No CI.

## Commands

- Setup: `uv sync` (Python >= 3.14).
- Run the client: `.venv/bin/python qtts_client.py --help` or `./qtts.sh ...`.
- Server log: `tail -f ~/.cache/qttsserv/qttsserv.log`;
  `./qtts.sh --status`, `--stop-server`, `--stop-all-playback`.
- Restart the server after editing `qtts_server.py` or `qtts_protocol.py`:
  `./qtts.sh --stop-server`; the next call starts the new code.
- Types: `uv run mypy <file>`. Ruff settings are in `pyproject.toml`.
- Shell scripts: follow the Shell Script Changes playbook in the global
  instructions (shellcheck, shfmt).

## Conventions

- Ruff config is in `pyproject.toml`; `T201` (print) is allowed only in
  `qtts_client.py`.
- Client and server must agree on the protocol; change both sides plus the
  `qtts_protocol.py` docstring in one change.
- Changing a CLI flag: update argparse help, README, `qtts-prose.sh` (if
  forwarded), `QTTS_KEYS` and `config.sample.toml` (if configurable).
- Generation is slow and uses GPU memory. Verify with short texts
  (`printf 'Hello.' | ./qtts.sh --out-file "$PWD/.tmp/t.wav"`) and delete
  `.tmp/` afterwards. Do not load a second model size unless needed.
- Keep this file under 50 lines.
