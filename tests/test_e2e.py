"""End-to-end tests: the real client against the real server, with a fake model.

The server listens on a socket in a temporary directory and runs in a thread.
The fake model yields constant audio, so no MLX model is loaded and no sound
is played; the client writes WAV files. Tests of "verify" replace Parakeet with
scripted transcripts.
"""

import asyncio
import logging
import socket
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
import qtts_verify
from qtts_protocol import send_frame

SAMPLE_RATE = 24000
PIECE_SAMPLES = 2400
PIECES_PER_CHUNK = 2


class _FakeModel:
    """Stand in for an mlx-audio model: each chunk yields two pieces of audio.

    The audio of the n-th generated chunk has the constant value 0.1 * n, so a
    test can tell attempts apart. pieces_per_call overrides the number of
    pieces of the next calls, one entry per call.
    """

    sample_rate = SAMPLE_RATE
    config = SimpleNamespace(tts_model_type="base")

    def __init__(self, piece_delay_s: float = 0.0) -> None:
        self.piece_delay_s = piece_delay_s
        self.chunks_started = 0
        self.pieces_yielded = 0
        self.pieces_per_call: list[int] = []

    def generate(self, **_kwargs: Any) -> Iterator[SimpleNamespace]:
        self.chunks_started += 1
        value = 0.1 * self.chunks_started
        pieces = (
            self.pieces_per_call.pop(0) if self.pieces_per_call else PIECES_PER_CHUNK
        )
        for _ in range(pieces):
            time.sleep(self.piece_delay_s)
            self.pieces_yielded += 1
            yield SimpleNamespace(
                audio=np.full(PIECE_SAMPLES, value, dtype=np.float32),
            )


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
        # The server's idle timer must not outlive a test; teardown waits for it.
        monkeypatch.setattr(qtts_verify, "STT_IDLE_UNLOAD_S", 0.1)
        running = _RunningServer(socket_path, _FakeModel())
        running.thread.start()
        assert running.ready.wait(timeout=5)
        yield running
        running.stop()


def _request(
    text_model: str = "fake/model",
    max_chars: int = 300,
    *,
    verify: bool = False,
) -> dict[str, Any]:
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
        "verify": verify,
    }


def _speak_to_file(
    text: str,
    out_file: Path,
    *,
    verbose: bool = False,
    **request_options: Any,
) -> None:
    qtts_client.speak(
        _request(**request_options),
        iter([text]),
        0.0,
        "",
        verbose=verbose,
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
    chunk_samples = PIECES_PER_CHUNK * PIECE_SAMPLES
    assert len(samples) == 2 * chunk_samples
    assert np.allclose(samples[:chunk_samples], 0.1, atol=1e-4)
    assert np.allclose(samples[chunk_samples:], 0.2, atol=1e-4)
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


@pytest.fixture(name="heard")
def _heard(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace Parakeet: each transcription returns the next scripted text."""
    transcripts: list[str] = []
    monkeypatch.setattr(qtts_verify, "load_stt", object)

    def fake_transcribe(_stt: object, _audio: bytes, _sample_rate: int) -> str:
        return transcripts.pop(0)

    monkeypatch.setattr(qtts_verify, "transcribe", fake_transcribe)
    return transcripts


def test_verify_regenerates_a_chunk_that_sounds_wrong(
    server: _RunningServer,
    heard: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    heard += ["blah blah blah", "Hello there."]
    out_file = tmp_path / "out.wav"
    _speak_to_file("Hello there.", out_file, verify=True, verbose=True)
    samples, _ = sf.read(out_file, dtype="float32")
    assert len(samples) == PIECES_PER_CHUNK * PIECE_SAMPLES
    assert np.allclose(samples, 0.2, atol=1e-4)
    assert server.model.chunks_started == 2
    assert "chunk 0 attempt 1 failed (error rate" in capsys.readouterr().err


def test_verify_retry_is_silent_without_verbose(
    server: _RunningServer,
    heard: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    heard += ["blah blah blah", "Hello there."]
    _speak_to_file("Hello there.", tmp_path / "out.wav", verify=True)
    assert server.model.chunks_started == 2
    assert capsys.readouterr().err == ""


def test_verify_accepts_the_last_attempt_unchecked(
    server: _RunningServer,
    heard: list[str],
    tmp_path: Path,
) -> None:
    heard += ["wrong", "still wrong"]
    out_file = tmp_path / "out.wav"
    _speak_to_file("Hello there.", out_file, verify=True)
    samples, _ = sf.read(out_file, dtype="float32")
    assert np.allclose(samples, 0.1 * qtts_verify.MAX_ATTEMPTS, atol=1e-4)
    assert server.model.chunks_started == qtts_verify.MAX_ATTEMPTS
    assert heard == []


def test_verify_aborts_a_runaway_chunk_early(
    server: _RunningServer,
    heard: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 100 pieces are 10 s of audio, far over the limit of "Hi.".
    server.model.pieces_per_call = [100]
    heard.append("Hi.")
    out_file = tmp_path / "out.wav"
    _speak_to_file("Hi.", out_file, verify=True, verbose=True)
    samples, _ = sf.read(out_file, dtype="float32")
    assert np.allclose(samples, 0.2, atol=1e-4)
    assert server.model.pieces_yielded < 100
    assert heard == []
    limit = qtts_verify.max_duration_s("Hi.")
    assert f"failed (audio longer than {limit:.1f} s)" in capsys.readouterr().err


def test_verify_unloads_parakeet_when_idle(
    server: _RunningServer,
    heard: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A long idle time, so that the check right after the call cannot race the unload.
    monkeypatch.setattr(qtts_verify, "STT_IDLE_UNLOAD_S", 1.0)
    heard.append("Hello there.")
    _speak_to_file("Hello there.", tmp_path / "out.wav", verify=True)
    assert server.server is not None
    assert server.server.stt_model is not None
    deadline = time.monotonic() + 5
    while server.server.stt_model is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.server.stt_model is None


def test_verify_aborts_generation_when_the_client_hangs_up(
    server: _RunningServer,
    heard: list[str],
) -> None:
    # 30 pieces are 3 s of audio, under the 4.4 s limit of "Hello there.".
    server.model.piece_delay_s = 0.1
    server.model.pieces_per_call = [30]
    heard.append("Hello there.")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(str(server.socket_path))
    send_frame(sock, _request(verify=True))
    send_frame(sock, {"command": "text", "text": "Hello there."})
    send_frame(sock, {"command": "finish"})
    time.sleep(0.5)
    sock.close()
    time.sleep(0.5)
    yielded = server.model.pieces_yielded
    time.sleep(0.6)
    assert server.model.pieces_yielded == yielded < 30
    assert heard == ["Hello there."]


@pytest.mark.usefixtures("server")
def test_verify_reports_a_parakeet_failure_to_the_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def failing_load() -> None:
        msg = "no speech model"
        raise OSError(msg)

    monkeypatch.setattr(qtts_verify, "load_stt", failing_load)
    caplog.set_level(logging.INFO, logger="qttsserv")
    with pytest.raises(SystemExit, match="server error: no speech model"):
        _speak_to_file("Hello there.", tmp_path / "out.wav", verify=True)
    # The client hangs up after the error; that is not an abort of the generation.
    time.sleep(0.3)
    assert "aborting generation" not in caplog.text


def test_verify_keeps_parakeet_loaded_for_a_second_request_in_the_idle_window(
    server: _RunningServer,
    heard: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qtts_verify, "STT_IDLE_UNLOAD_S", 1.5)
    heard += ["Hello there.", "Hello there."]
    _speak_to_file("Hello there.", tmp_path / "one.wav", verify=True)
    assert server.server is not None
    first_timer = server.server.stt_unload_task
    assert first_timer is not None
    _speak_to_file("Hello there.", tmp_path / "two.wav", verify=True)
    # The second request cancelled the first request's timer, so that it
    # cannot unload Parakeet while the second request runs.
    assert first_timer.cancelled()
    assert server.server.stt_model is not None
