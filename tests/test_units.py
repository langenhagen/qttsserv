"""Unit tests for the frame format, the text chunking, and the client helpers."""

import io
import queue
import socket
from pathlib import Path
from typing import Any

import pytest

import chunking
import qtts_client
import qtts_verify
from qtts_protocol import encode_frame, model_id, read_frame

HELLO_FRAME: dict[str, Any] = {
    "type": "started_generating",
    "model": "m",
    "sample_rate": 24000,
}


def test_frame_roundtrip_with_and_without_audio() -> None:
    stream = io.BytesIO(
        encode_frame({"type": "a"}) + encode_frame({"type": "b"}, b"xyz"),
    )
    assert read_frame(stream) == ({"type": "a"}, b"")
    frame = read_frame(stream)
    assert frame is not None
    assert (frame[0]["type"], frame[1]) == ("b", b"xyz")
    assert read_frame(stream) is None


def test_frame_cut_off_mid_frame_raises() -> None:
    with pytest.raises(ConnectionError):
        read_frame(io.BytesIO(encode_frame({"type": "a"}, b"xyz")[:-1]))


def test_model_id() -> None:
    assert model_id("1.7B", "4") == "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-4bit"
    assert model_id("0.6B", "bf16", kind="VoiceDesign").endswith(
        "0.6B-VoiceDesign-bf16",
    )


def test_split_chunks_keeps_paragraphs_and_sentences_apart() -> None:
    text = "One. Two. Three.\n\nFour is a longer sentence. Five."
    assert chunking.split_chunks(text, 20) == [
        "One. Two. Three.",
        "Four is a longer",
        "sentence. Five.",
    ]


def test_incremental_chunks_match_split_chunks() -> None:
    text = "First sentence here. Second, with a comma. Third.\n\nNew paragraph."
    incremental = chunking.IncrementalChunks(25)
    chunks = []
    for piece in (text[i:][:7] for i in range(0, len(text), 7)):
        chunks += incremental.feed(piece)
    chunks += incremental.flush()
    assert chunks == chunking.split_chunks(text, 25)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "0s"), (59, "59s"), (61, "1m 1s"), (3600, "1h"), (90061, "1d 1h 1m 1s")],
)
def test_format_uptime(seconds: int, expected: str) -> None:
    assert qtts_client._format_uptime(seconds) == expected


def test_transcript_path_prefers_the_given_one_then_the_one_beside_the_voice(
    tmp_path: Path,
) -> None:
    voice = tmp_path / "me.wav"
    given = tmp_path / "given.txt"
    assert qtts_client._transcript_path(voice, given) == given
    assert qtts_client._transcript_path(voice, None) is None
    beside = tmp_path / "transcript.txt"
    beside.write_text("words")
    assert qtts_client._transcript_path(voice, None) == beside
    assert qtts_client._transcript_path(None, None) is None


class _FakePlayer:
    """Record the calls _consume makes."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def add(self, audio: bytes) -> None:
        self.calls.append(f"add {audio.decode()}")

    def release(self) -> None:
        self.calls.append("release")

    def finish(self) -> None:
        self.calls.append("finish")

    def abort(self) -> None:
        self.calls.append("abort")


class _FakeOutfile:
    """Record the audio _consume writes."""

    def __init__(self) -> None:
        self.written: list[bytes] = []

    def buffer_write(self, audio: bytes, dtype: str) -> None:
        assert dtype == "float32"
        self.written.append(audio)


def _events(*frames: Any) -> queue.Queue[Any]:
    events: queue.Queue[Any] = queue.Queue()
    for frame in frames:
        events.put(frame)
    return events


def test_consume_plays_until_playback_ends(capsys: pytest.CaptureFixture[str]) -> None:
    player = _FakePlayer()
    events = _events(
        ({"type": "chunk", "index": 0, "text": "Hello."}, b""),
        ({"type": "audio"}, b"a"),
        ({"type": "play_now"}, b""),
        ({"type": "finished_generating"}, b""),
        None,
    )
    qtts_client._consume(events, player, None, verbose=True)  # type: ignore[arg-type]
    assert player.calls == ["add a", "release", "finish"]
    assert capsys.readouterr().out == "0\nHello.\n"


def test_consume_file_only_ends_when_generation_finished() -> None:
    outfile = _FakeOutfile()
    events = _events(
        ({"type": "audio"}, b"a"),
        ({"type": "audio"}, b"b"),
        ({"type": "finished_generating"}, b""),
        ({"type": "audio"}, b"never read"),
    )
    qtts_client._consume(events, None, outfile, verbose=False)  # type: ignore[arg-type]
    assert outfile.written == [b"a", b"b"]
    assert events.qsize() == 1


def test_consume_stopped_request_aborts_the_player(
    capsys: pytest.CaptureFixture[str],
) -> None:
    player = _FakePlayer()
    qtts_client._consume(
        _events(({"type": "stopped_request"}, b"")),
        player,  # type: ignore[arg-type]
        None,
        verbose=False,
    )
    assert player.calls == ["abort"]
    assert "stopped" in capsys.readouterr().err


def test_consume_raises_the_readers_exit() -> None:
    with pytest.raises(SystemExit, match="boom"):
        qtts_client._consume(_events(SystemExit("boom")), None, None, verbose=False)


@pytest.mark.parametrize(
    ("frames", "message"),
    [
        ([], "no reply from the server in 0.2 s"),
        ([{"type": "queued"}], "0.3 s after queuing"),
        (
            [{"type": "queued"}, {"type": "loading_model", "model": "m/x"}],
            "0.4 s while loading the model",
        ),
        ([{"type": "error", "message": "boom"}], "server error: boom"),
    ],
)
def test_wait_for_started_generating_failures(
    monkeypatch: pytest.MonkeyPatch,
    frames: list[dict[str, Any]],
    message: str,
) -> None:
    monkeypatch.setattr(qtts_client, "ENQUEUE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(qtts_client, "GENERATION_START_TIMEOUT_S", 0.3)
    monkeypatch.setattr(qtts_client, "MODEL_LOAD_TIMEOUT_S", 0.4)
    client, server = socket.socketpair()
    for frame in frames:
        server.sendall(encode_frame(frame))
    with (
        client,
        server,
        client.makefile("rb") as rfile,
        pytest.raises(SystemExit) as exit_info,
    ):
        qtts_client._wait_for_started_generating(client, rfile)
    assert message in str(exit_info.value)


def test_wait_for_started_generating_results() -> None:
    client, server = socket.socketpair()
    with client, server, client.makefile("rb") as rfile:
        server.sendall(encode_frame({"type": "queued"}) + encode_frame(HELLO_FRAME))
        assert qtts_client._wait_for_started_generating(client, rfile) == HELLO_FRAME
        server.sendall(encode_frame({"type": "stopped_request"}))
        assert qtts_client._wait_for_started_generating(client, rfile) is None


def test_main_refuses_an_existing_out_file_without_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_file = tmp_path / "out.wav"
    out_file.write_bytes(b"old")
    monkeypatch.setattr("sys.argv", ["qtts", "--out-file", str(out_file)])
    with pytest.raises(SystemExit) as exit_info:
        qtts_client.main()
    assert exit_info.value.code == 2
    assert "pass --overwrite to replace" in capsys.readouterr().err
    assert out_file.read_bytes() == b"old"


def test_normalize_keeps_only_lowercase_letters_and_digits() -> None:
    assert qtts_verify.normalize("Die A P I, z. B. 3 Mal!") == "dieapizb3mal"
    # casefold() spells ß as ss, so "Straße" and "Strasse" match.
    assert qtts_verify.normalize("Straße") == qtts_verify.normalize("Strasse")


def test_error_rate_ignores_punctuation_and_spacing() -> None:
    assert qtts_verify.error_rate("Hello, A P I.", "hello API") == 0.0


def test_error_rate_counts_missing_and_repeated_speech() -> None:
    assert qtts_verify.error_rate("abcd", "abxd") == 0.25
    assert qtts_verify.error_rate("abcd", "") == 1.0
    assert qtts_verify.error_rate("abcd", "abcdabcdabcd") == 2.0


def test_error_rate_passes_text_without_letters() -> None:
    assert qtts_verify.error_rate("...", "uh") == 0.0


def test_max_duration_grows_with_the_text() -> None:
    assert qtts_verify.max_duration_s("") == qtts_verify.DURATION_ALLOWANCE_S
    assert qtts_verify.max_duration_s("x" * 100) == (
        qtts_verify.DURATION_ALLOWANCE_S + 100 * qtts_verify.MAX_SECONDS_PER_CHAR
    )
