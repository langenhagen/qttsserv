"""End-to-end tests: the real client against the real server, with a fake model.

The server listens on a socket in a temporary directory and runs in a thread.
The fake model yields constant audio, so no MLX model is loaded and no sound
is played; the client writes WAV files.
"""

import asyncio
import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

import qtts_client
import qtts_server

SAMPLE_RATE = 24000
PIECE_SAMPLES = 2400
PIECES_PER_CHUNK = 2


class _FakeModel:
    """Stand in for an mlx-audio model: each chunk yields two pieces of audio."""

    sample_rate = SAMPLE_RATE
    config = SimpleNamespace(tts_model_type="base")

    def __init__(self, piece_delay_s: float = 0.0) -> None:
        self.piece_delay_s = piece_delay_s
        self.chunks_started = 0

    def generate(self, **_kwargs: Any) -> Iterator[SimpleNamespace]:
        self.chunks_started += 1
        for _ in range(PIECES_PER_CHUNK):
            time.sleep(self.piece_delay_s)
            yield SimpleNamespace(audio=np.full(PIECE_SAMPLES, 0.1, dtype=np.float32))


class _RunningServer:
    """The server in a background thread, with the client pointed at its socket."""

    async def _serve(self) -> None:
        stop_requested = asyncio.Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            self.server = qtts_server.QttsServer(
                "fake/model",
                self.model,
                executor,
                stop_requested,
                time.monotonic(),
            )
            unix_server = await asyncio.start_unix_server(
                self.server.handle_client,
                path=str(self.socket_path),
            )
            self.ready.set()
            await stop_requested.wait()
            unix_server.close()
            unix_server.close_clients()
            await unix_server.wait_closed()
            # Let the handlers of closed clients finish before the executor shuts down.
            handlers = asyncio.all_tasks() - {asyncio.current_task()}
            await asyncio.gather(*handlers, return_exceptions=True)

    def _run(self) -> None:
        self.loop.run_until_complete(self._serve())

    def __init__(self, socket_path: Path, model: _FakeModel) -> None:
        self.socket_path = socket_path
        self.model = model
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.server: qtts_server.QttsServer | None = None

    def stop(self) -> None:
        if self.server is not None:
            self.loop.call_soon_threadsafe(self.server.stop_requested.set)
        self.thread.join(timeout=10)
        self.loop.close()


@pytest.fixture(name="server")
def _server(monkeypatch: pytest.MonkeyPatch) -> Iterator[_RunningServer]:
    # The socket path must stay short; pytest's tmp_path can exceed the limit.
    with tempfile.TemporaryDirectory(prefix="qt") as directory:
        socket_path = Path(directory) / "s.sock"
        monkeypatch.setattr(qtts_client, "SOCKET_PATH", socket_path)
        # mlx.core would clear the real GPU cache; the fake model has none.
        monkeypatch.setattr(qtts_server, "_release_cached_memory", lambda: None)
        running = _RunningServer(socket_path, _FakeModel())
        running.thread.start()
        assert running.ready.wait(timeout=5)
        yield running
        running.stop()


def _request(text_model: str = "fake/model", max_chars: int = 300) -> dict[str, Any]:
    return {
        "command": "speak",
        "model": text_model,
        "language": "auto",
        "ref_audio": None,
        "ref_text": None,
        "instruct": None,
        "sampling": {
            "temperature": 1.3,
            "top_k": 50,
            "top_p": 1.0,
            "repetition_penalty": 1.5,
            "max_tokens": 900,
        },
        "max_chars": max_chars,
        "seed": 0,
    }


def _speak_to_file(text: str, out_file: Path, **request_options: Any) -> None:
    qtts_client.speak(
        _request(**request_options),
        iter([text]),
        0.0,
        "",
        verbose=False,
        out_file=out_file,
    )


@pytest.mark.usefixtures("server")
def test_speak_writes_all_chunks_to_the_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_file = tmp_path / "out.wav"
    _speak_to_file("One sentence. Another sentence.", out_file, max_chars=20)
    samples, sample_rate = sf.read(out_file, dtype="float32")
    assert sample_rate == SAMPLE_RATE
    assert len(samples) == 2 * PIECES_PER_CHUNK * PIECE_SAMPLES
    assert np.allclose(samples, 0.1, atol=1e-4)
    assert capsys.readouterr().out.splitlines() == [
        "One sentence.",
        "Another sentence.",
    ]


@pytest.mark.usefixtures("server")
def test_piped_text_in_pieces_is_chunked_like_one_text(
    tmp_path: Path,
) -> None:
    out_file = tmp_path / "out.wav"
    qtts_client.speak(
        _request(max_chars=20),
        iter(["One sent", "ence. Anoth", "er sentence."]),
        0.0,
        "",
        verbose=False,
        out_file=out_file,
    )
    samples, _ = sf.read(out_file, dtype="float32")
    assert len(samples) == 2 * PIECES_PER_CHUNK * PIECE_SAMPLES


@pytest.mark.usefixtures("server")
def test_status_shows_the_model_and_idle_counts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    qtts_client.status()
    out = capsys.readouterr().out
    assert "model: fake/model" in out
    for counter in ("queued", "generating", "rendered", "playing"):
        assert f"{counter}: 0" in out


def test_other_model_id_swaps_the_model_and_tells_the_client(
    server: _RunningServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(qtts_server, "_load_model", lambda _model_id: _FakeModel())
    _speak_to_file("Hello.", tmp_path / "out.wav", text_model="fake/other")
    assert "qtts: loading model fake/other" in capsys.readouterr().err
    assert server.server is not None
    assert server.server.model_id == "fake/other"


@pytest.mark.usefixtures("server")
def test_model_load_error_reaches_the_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_load(_model_id: str) -> None:
        msg = "no such model"
        raise OSError(msg)

    monkeypatch.setattr(qtts_server, "_load_model", failing_load)
    with pytest.raises(SystemExit, match="server error: no such model"):
        _speak_to_file("Hello.", tmp_path / "out.wav", text_model="fake/missing")


def test_stop_all_playback_ends_a_running_request(
    server: _RunningServer,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server.model.piece_delay_s = 0.2
    text = " ".join(f"Sentence number {number}." for number in range(10))
    thread = threading.Thread(
        target=_speak_to_file,
        args=(text, tmp_path / "out.wav"),
        kwargs={"max_chars": 20},
    )
    thread.start()
    time.sleep(0.6)
    qtts_client.stop_all_playback()
    thread.join(timeout=5)
    assert not thread.is_alive()
    captured = capsys.readouterr()
    assert "qtts: stopped" in captured.err
    assert captured.out.count("Sentence number") < 10
    # The server stopped generating too, not only the client listening.
    chunks_at_stop = server.model.chunks_started
    time.sleep(0.6)
    assert server.model.chunks_started == chunks_at_stop < 10
    qtts_client.status()
    assert "generating: 0" in capsys.readouterr().out


def test_stop_server_ends_the_server(server: _RunningServer) -> None:
    qtts_client.stop_server()
    server.thread.join(timeout=5)
    assert not server.thread.is_alive()
