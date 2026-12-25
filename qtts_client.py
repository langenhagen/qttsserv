#!/usr/bin/env python3
"""Qwen3-TTS client that talks to a running qtts_server.py instead of loading
the model itself.

Reads text from a file, a pipe, or the clipboard, sends it to the server, and
plays the speech while the server is still generating it. With --out-file, the
generated speech is written to FILE instead of being played. An .mp3 suffix
writes high-quality variable-bitrate MP3; other suffixes use WAV. Piped text
is sent as it arrives, so speaking can start before the producer exits.
Starts the server in the background if it is not running; the server then keeps
running after this client exits. The server is never restarted automatically
after a failure.

With --voice, the voice is cloned from that reference recording; the optional
--transcript holds the exact words spoken in it, so the model copies rhythm and
accent as well as the timbre. If no --transcript is given, a transcript.txt next
to the voice recording is used when present. Without --voice, the model speaks
in a random voice. With --voice-design, the VoiceDesign model instead speaks in
the voice described in words; it has no 0.6B variant and cannot be combined with
--voice.

Defaults for the options below can be set in ~/.config/qttsserv/config.toml (see
qtts_config.py and config.sample.toml); a CLI argument overrides the config file.

Each qtts call waits for its turn. --stop-all-playback stops every client at once.
Each client stays connected until its playback ends, so that a stop can still
reach it.

Usage:

    qtts_client.py FILE
        speak the text file in a random voice
    qtts_client.py FILE --voice-design "A deep, calm male voice"
        speak the text file in the described voice with the VoiceDesign model
    qtts_client.py FILE --voice me.wav
        speak the text file in the voice of the recording me.wav
    qtts_client.py FILE --voice me.wav -o out.wav
        write the synthesized speech to out.wav instead of playing it
    qtts_client.py FILE --voice me.wav -o out.mp3
        write high-quality variable-bitrate MP3 to out.mp3 instead of playing it
    qtts_client.py FILE --voice me.wav -o out.mp3 --overwrite
        overwrite out.mp3 if it exists (otherwise an existing file is an error)
    qtts_client.py FILE --voice me.wav -o out.mp3 --read-aloud
        write the speech to out.mp3 and play it as well
    qtts_client.py --clipboard --voice me.wav
        speak the text from the clipboard
    echo "hi" | qtts_client.py --voice me.wav
        speak text piped to stdin as it arrives
    qtts_client.py FILE --voice me.wav --transcript me.txt
        clone the voice more closely with the words spoken in me.wav
    qtts_client.py FILE --voice me.wav --language german
        speak the text file as German instead of detecting the language
    qtts_client.py FILE --voice me.wav --temperature 0.7
        speak the text file steadier than the default 1.3; higher values sound livelier
    qtts_client.py FILE --voice me.wav --seed 42
        speak the text file the same way every time
    qtts_client.py FILE --voice me.wav --precision bf16
        speak with full-precision weights instead of the default 4 bits;
        the server swaps out its loaded model
    qtts_client.py FILE --voice me.wav --prebuffer 2.3
        start playing after 2.3 s of audio are ready instead of at once (the
        default); potentially avoids short pauses on slow machines
    qtts_client.py FILE --voice me.wav -o out.mp3 --verify true
        regenerate chunks whose speech runs away from the text; each chunk
        plays only after its check
    qtts_client.py FILE --voice me.wav --verbose
        also show the model, the CLI settings, the chunk numbers, and failed
        --verify attempts; the chunk text is shown even without --verbose
    qtts_client.py --status
        show details about the running server
    qtts_client.py --stop-playback
        stop the current call; queued ones continue
    qtts_client.py --stop-all-playback
        stop all qtts calls, including queued ones; the server keeps running
    qtts_client.py --stop-server
        stop the running server, freeing its memory

    qtts_client.py --help
        show help
"""

import argparse
import codecs
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import qtts_config
from qtts_protocol import (
    DEFAULT_MODEL_SIZE,
    DEFAULT_PRECISION,
    LANGUAGES,
    LOG_PATH,
    MODEL_SIZES,
    PRECISIONS,
    SOCKET_PATH,
    ensure_state_dir,
    model_id,
    read_frame,
    send_frame,
)

if TYPE_CHECKING:
    import io
    from collections.abc import Callable, Iterator

    import soundfile as sf

# What the reader thread hands the main thread: a frame, the reader's exit on
# an error, or None once playback has ended.
type _Event = tuple[dict[str, Any], bytes] | SystemExit | None

SERVER_SCRIPT = Path(__file__).resolve().parent / "qtts_server.py"

STARTUP_POLL_INTERVAL_S = 0.1

# First start downloads the model if it is not cached yet.
STATUS_REPLY_TIMEOUT_S = 2  # wait for the status query's reply
MODEL_LOAD_TIMEOUT_S = 300  # wait for the model swap
SERVER_START_TIMEOUT_S = MODEL_LOAD_TIMEOUT_S  # startup: wait for the initial model
ENQUEUE_TIMEOUT_S = 2  # wait for the server to accept ("queued")
GENERATION_START_TIMEOUT_S = 30  # wait for generation to start

TRAILING_SILENCE_S = 0.3
FLOAT32_BYTES = 4
# Seconds of audio to collect before playback starts; see --prebuffer.
DEFAULT_PREBUFFER_S = 0.0
# libsndfile calls 0.0 the minimum compression level, which gives MP3 its
# highest quality and bitrate. VARIABLE lets the encoder spend bits as needed.
MP3_WRITE_OPTIONS: dict[str, Any] = {
    "subtype": "MPEG_LAYER_III",
    "bitrate_mode": "VARIABLE",
    "compression_level": 0.0,
}


def _soundfile_write_options(out_file: Path) -> dict[str, Any]:
    """Return the encoder options for an output file's format."""
    if out_file.suffix.lower() == ".mp3":
        return MP3_WRITE_OPTIONS.copy()
    return {}


def _clipboard_read_command() -> list[str]:
    """Return the OS-appropriate command that prints the clipboard to stdout."""
    if sys.platform == "darwin":
        return ["pbpaste"]
    if shutil.which("wl-paste"):
        return ["wl-paste", "--no-newline"]
    if shutil.which("xclip"):
        return ["xclip", "-selection", "clipboard", "-o"]
    if shutil.which("xsel"):
        return ["xsel", "--clipboard", "--output"]
    msg = "No clipboard utility found (need pbpaste, wl-paste, xclip, or xsel)"
    raise RuntimeError(msg)


def read_clipboard() -> str:
    """Return the text currently stored in the clipboard."""
    # Ruff S603 subprocess-without-shell-equals-true: validate subprocess input.
    # Bandit B603 subprocess_without_shell_equals_true: untrusted input risk.
    return subprocess.check_output(  # noqa: S603  # nosec B603
        _clipboard_read_command(),
        text=True,
    )


def _stdin_pieces() -> Iterator[str]:
    """Yield text as soon as a read from the pipe returns, decoding across reads."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    stdin_fd = sys.stdin.fileno()
    while data := os.read(stdin_fd, 4096):
        if text := decoder.decode(data):
            yield text
    if text := decoder.decode(b"", final=True):
        yield text


def _send_text(sock: socket.socket, pieces: Iterator[str]) -> None:
    """Send the text pieces and then finish; a stopped call closes the socket."""
    with suppress(OSError):
        for text in pieces:
            send_frame(sock, {"command": "text", "text": text})
        send_frame(sock, {"command": "finish"})


def _connect() -> socket.socket:
    """Connect to the server socket; raise OSError if no server listens."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(str(SOCKET_PATH))
    except OSError:
        sock.close()
        raise
    return sock


def _start_server(model: str) -> subprocess.Popen[bytes]:
    """Start the server with model detached from this terminal, logging to LOG_PATH."""
    ensure_state_dir()
    print(f"qtts: starting server, log: {LOG_PATH}", file=sys.stderr)
    with LOG_PATH.open("ab") as log_file:
        # Ruff S603 subprocess-without-shell-equals-true: validate subprocess input.
        # Bandit B603 subprocess_without_shell_equals_true: untrusted input risk.
        return subprocess.Popen(  # noqa: S603  # nosec B603
            [sys.executable, str(SERVER_SCRIPT), "--model", model],
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,  # Ctrl-C in this terminal must not reach the server
        )


def connect_or_start_server(model: str) -> socket.socket:
    """Connect to the running server, starting it with model first if necessary."""
    with suppress(FileNotFoundError, ConnectionRefusedError):
        return _connect()

    server_process = _start_server(model)
    deadline = time.monotonic() + SERVER_START_TIMEOUT_S
    while True:
        with suppress(FileNotFoundError, ConnectionRefusedError):
            return _connect()
        # Exit code 0 means another server won the start race; keep waiting for it.
        returncode = server_process.poll()
        if returncode not in {None, 0}:
            sys.exit(f"qtts: server exited with code {returncode}, see {LOG_PATH}")
        if time.monotonic() > deadline:
            sys.exit(
                f"qtts: server not ready in {SERVER_START_TIMEOUT_S} s, see {LOG_PATH}",
            )
        time.sleep(STARTUP_POLL_INTERVAL_S)


def _send_command(command: str) -> bool:
    """Send one control command to the running server.

    Return False, without starting a server, if none is running. Control
    commands get no reply, so the client closes once the frame is sent.
    """
    try:
        sock = _connect()
    except FileNotFoundError, ConnectionRefusedError:
        print("qtts: server is not running", file=sys.stderr)
        return False
    with sock:
        send_frame(sock, {"command": command})
    return True


def stop_server() -> None:
    """Ask the running server to exit; do nothing if none is running."""
    if _send_command("stop_server"):
        print("qtts: server stop request sent", file=sys.stderr)


def stop_playback() -> None:
    """Stop the current qtts call, if any; the server keeps running."""
    if _send_command("stop_playback"):
        print("qtts: current playback stop request sent", file=sys.stderr)


def stop_all_playback() -> None:
    """Stop every running qtts call, if any; the server keeps running."""
    if _send_command("stop_all_playback"):
        print("qtts: playback stop request sent", file=sys.stderr)


def _format_uptime(seconds: int) -> str:
    """Return an uptime in seconds as days, hours, minutes, and seconds."""
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if sec or not parts:
        parts.append(f"{sec}s")
    return " ".join(parts)


def _fail_status(message: str) -> NoReturn:
    """Print a status error and exit with code 1."""
    print(message, file=sys.stderr)
    raise SystemExit(1)


def status() -> None:
    """Print the running server's state; exit 1 if it cannot be queried."""
    try:
        sock = _connect()
    except FileNotFoundError, ConnectionRefusedError:
        _fail_status("qtts: server is not running")

    with sock, sock.makefile("rb") as rfile:
        sock.settimeout(STATUS_REPLY_TIMEOUT_S)
        try:
            send_frame(sock, {"command": "status"})
            frame = read_frame(rfile)
        except TimeoutError:
            _fail_status(
                f"qtts: no status reply from the server in "
                f"{STATUS_REPLY_TIMEOUT_S:g} s, see {LOG_PATH}",
            )
        except (OSError, ValueError) as error:
            _fail_status(f"qtts: bad status reply from the server: {error}")
        if frame is None:
            _fail_status(
                f"qtts: server hung up before its status reply, see {LOG_PATH}",
            )
        header = frame[0]
        if header["type"] == "error":
            _fail_status(f"qtts: server error: {header['message']}")
        if header["type"] != "status":
            _fail_status(f"qtts: unexpected status reply: {header['type']}")
        print(f"server: running (pid {header['pid']})")
        print(f"model: {header['model']}")
        print(f"queued: {header['queued']}")
        print(f"generating: {header['generating']}")
        print(f"rendered: {header['rendered']}")
        print(f"playing: {header['playing']}")
        print(f"uptime: {_format_uptime(header['uptime_s'])}")
        print(f"log: {header['log']}")


def _next_frame(rfile: io.BufferedIOBase) -> tuple[dict[str, Any], bytes]:
    """Return the next frame from the server; exit on an error or a hang-up."""
    frame = read_frame(rfile)
    if frame is None:
        sys.exit(f"qtts: server hung up mid-request, see {LOG_PATH}")
    if frame[0]["type"] == "error":
        sys.exit(f"qtts: server error: {frame[0]['message']}")
    return frame


def _read_frames(rfile: io.BufferedReader, events: queue.Queue[_Event]) -> None:
    """Move the server's frames into the queue until "stopped_request" or the end.

    After "finished_generating" the connection stays open while the audio still
    plays, so that the server can still send "stopped_request"; the connection
    ending after "finished_generating" is the normal end, not an error.
    """
    done = False
    try:
        while True:
            if done and not rfile.peek(1):
                return
            frame = _next_frame(rfile)
            events.put(frame)
            if frame[0]["type"] == "finished_generating":
                done = True
            elif frame[0]["type"] == "stopped_request":
                return
    except SystemExit as exit_request:  # _next_frame exits on an error or a hang-up
        events.put(exit_request)


class _Player:
    """Play mono float32 PCM pieces as they arrive, from a PortAudio callback.

    The callback runs on PortAudio's own thread, so the main thread stays free
    to take in frames and can stop playback at any moment with abort().
    Playback starts once release() has been called and prebuffer_s seconds of
    audio are buffered, or at finish() if that comes later. Until release(),
    audio only piles up, so that an earlier request can finish playing first.
    While the server falls behind, the callback plays silence.
    """

    # Any: sounddevice's cffi buffer and structs.
    # ANN401 Dynamically typed expressions (typing.Any) are disallowed.
    def _callback(
        self,
        outdata: Any,  # noqa: ANN401
        _frames: int,
        _time: Any,  # noqa: ANN401
        _status: Any,  # noqa: ANN401
    ) -> None:
        """Fill outdata from the buffer, with silence for what is missing."""
        with self._lock:
            size = min(len(outdata), len(self._buffer))
            outdata[:size] = self._buffer[:size]
            del self._buffer[:size]
            drained = self._finishing and not self._buffer
        outdata[size:] = bytes(len(outdata) - size)
        if drained:
            raise self._callback_stop

    def __init__(
        self,
        sample_rate: int,
        prebuffer_s: float,
        on_finished: Callable[[], None],
    ) -> None:
        """Open the output stream; on_finished runs once playback has ended."""
        # PLC0415 import should be at the top-level of a file.
        import sounddevice as sd  # noqa: PLC0415 - lazy: loads PortAudio

        self._callback_stop = sd.CallbackStop
        self._sample_rate = sample_rate
        self._prebuffer_bytes = int(sample_rate * prebuffer_s) * FLOAT32_BYTES
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._finishing = False
        self._released = False
        self._started = False
        self._stream = sd.RawOutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            callback=self._callback,
            finished_callback=on_finished,
        )

    def _start_once(self) -> None:
        """Start the stream unless it has started already."""
        if not self._started:
            self._started = True
            self._stream.start()

    def add(self, audio: bytes) -> None:
        """Buffer an audio piece; start playing once released and buffered enough."""
        with self._lock:
            self._buffer += audio
            ready = self._released and len(self._buffer) >= self._prebuffer_bytes
        if ready:
            self._start_once()

    def release(self) -> None:
        """Allow playback; start at once if enough audio is buffered already."""
        with self._lock:
            self._released = True
            ready = self._finishing or len(self._buffer) >= self._prebuffer_bytes
        if ready:
            self._start_once()

    def finish(self) -> None:
        """Play what is buffered, then stop; on_finished runs after that."""
        with self._lock:
            # Without trailing silence, the last word ends abruptly.
            silence_frames = int(self._sample_rate * TRAILING_SILENCE_S)
            self._buffer += bytes(silence_frames * FLOAT32_BYTES)
            self._finishing = True
            released = self._released
        if released:
            self._start_once()

    def abort(self) -> None:
        """Stop playing at once, dropping what is still buffered."""
        self._stream.abort()

    def close(self) -> None:
        """Close the output stream, aborting it if it still plays."""
        self._stream.close()


def _print_chunk(header: dict[str, Any], *, verbose: bool) -> None:
    """Print a chunk's text, preceded by its index with verbose."""
    if verbose:
        print(header["index"])
    print(header["text"])


def _consume(
    events: queue.Queue[_Event],
    player: _Player | None,
    outfile: sf.SoundFile | None,
    *,
    verbose: bool,
) -> None:
    """Print the chunk text; write the audio to outfile and play it with player.

    With a player, the loop runs until playback has ended or the server stops
    it. Without one, it ends once the server has finished generating.
    """
    while True:
        event = events.get()
        if event is None:
            return
        if isinstance(event, SystemExit):
            raise event
        header, audio = event
        if header["type"] == "chunk":
            _print_chunk(header, verbose=verbose)
        elif header["type"] == "audio":
            if outfile is not None:
                outfile.buffer_write(audio, "float32")
            if player is not None:
                player.add(audio)
        elif header["type"] == "chunk_retry" and verbose:
            print(
                f"qtts: chunk {header['index']} attempt {header['attempt']} "
                f"failed ({header['reason']}), regenerating",
                file=sys.stderr,
            )
        elif header["type"] == "play_now" and player is not None:
            player.release()
        elif header["type"] == "finished_generating":
            if player is None:
                return
            player.finish()
        elif header["type"] == "stopped_request":
            if player is not None:
                player.abort()
            print("qtts: stopped", file=sys.stderr)
            return


def _transcript_path(voice: Path | None, transcript: Path | None) -> Path | None:
    """Return the given transcript, or a transcript.txt beside the voice file."""
    if transcript is not None:
        return transcript
    if voice is not None:
        beside_voice = voice.expanduser().parent / "transcript.txt"
        if beside_voice.is_file():
            return beside_voice
    return None


def _true_or_false(value: str) -> bool:
    """Parse "true" or "false" (any case) for argparse."""
    if value.lower() not in {"true", "false"}:
        msg = f"invalid value {value!r}, use true or false"
        raise argparse.ArgumentTypeError(msg)
    return value.lower() == "true"


def _config_argv(cli_args: argparse.Namespace) -> list[str]:
    """Return the config file's defaults as CLI flags, for the section in the environment."""
    voice_group = {"voice", "voice_design", "transcript"}
    cli_given = {key for key in voice_group if getattr(cli_args, key) is not None}
    options = qtts_config.load_options(
        os.environ.get(qtts_config.SECTION_ENV, qtts_config.QTTS_SECTION), cli_given
    )
    return qtts_config.to_argv(options)


def _format_settings(args: argparse.Namespace) -> str:
    """Return the speech settings of args as long-form CLI flags, defaults included."""
    # The input file and the action flags are no speech settings.
    not_settings = {
        "file",
        "clipboard",
        "verbose",
        "status",
        "stop_playback",
        "stop_all_playback",
        "stop_server",
        "out_file",
        "read_aloud",
    }
    return "\n".join(
        f"{name.replace('_', '-')}={value}"
        for name, value in vars(args).items()
        if name not in not_settings
    )


def _wait_for_started_generating(
    sock: socket.socket,
    rfile: io.BufferedIOBase,
) -> dict[str, Any] | None:
    """Wait for "started_generating"; return None if the request was stopped."""
    sock.settimeout(ENQUEUE_TIMEOUT_S)
    timeout_message = (
        f"qtts: no reply from the server in {ENQUEUE_TIMEOUT_S:g} s, see {LOG_PATH}"
    )
    try:
        while True:
            header = _next_frame(rfile)[0]
            if header["type"] == "queued":
                sock.settimeout(GENERATION_START_TIMEOUT_S)
                timeout_message = (
                    "qtts: no started_generating from the server in "
                    f"{GENERATION_START_TIMEOUT_S:g} s after queuing, see {LOG_PATH}"
                )
                continue
            if header["type"] == "loading_model":
                print(f"qtts: loading model {header['model']}", file=sys.stderr)
                sock.settimeout(MODEL_LOAD_TIMEOUT_S)
                timeout_message = (
                    "qtts: no started_generating from the server in "
                    f"{MODEL_LOAD_TIMEOUT_S} s while loading the model, see {LOG_PATH}"
                )
                continue
            if header["type"] == "stopped_request":
                print("qtts: stopped", file=sys.stderr)
                return None
            return header
    except TimeoutError:
        sys.exit(timeout_message)
    finally:
        # The frames that follow can take minutes of generation.
        sock.settimeout(None)


def speak(
    request: dict[str, Any],
    pieces: Iterator[str],
    prebuffer_s: float,
    settings: str,
    *,
    characters: int | None = None,
    verbose: bool,
    out_file: Path | None = None,
    read_aloud: bool = False,
) -> None:
    """Send the request and its text, then play it or write it to a file.

    Playing is the default. With out_file, the speech is written to the file
    instead; read_aloud, which only matters with out_file, plays it as well.

    With verbose, the model, the number of characters (when known up front,
    so not for piped text) and the settings are printed before the chunks;
    settings start on the line after "settings:", and each chunk's index is
    printed before its text.

    A reader thread takes the frames off the socket into a queue, and a sender
    thread sends the text as the input produces it, so the server can start a
    chunk before all the text has arrived. The main thread hands the frames to a
    _Player, or writes them to out_file with soundfile instead of playing them
    (unless read_aloud is set). The first prebuffer_s seconds of audio are held
    back before playback starts, to bridge the pauses in which the server
    generates slower than the speakers play. The connection stays open until
    playback ends, so that --stop-all-playback can still send "stopped_request" to
    this client.
    """
    with (
        connect_or_start_server(request["model"]) as sock,
        sock.makefile("rb") as rfile,
    ):
        send_frame(sock, request)
        started_generating = _wait_for_started_generating(sock, rfile)
        if started_generating is None:
            return
        if verbose:
            print(f"model: {started_generating['model']}")
            if characters is not None:
                print(f"characters: {characters}")
            print("settings:")
            print(settings)
        events: queue.Queue[_Event] = queue.Queue()
        reader = threading.Thread(
            target=_read_frames,
            args=(rfile, events),
            daemon=True,
        )
        reader.start()
        sender = threading.Thread(
            target=_send_text,
            args=(sock, pieces),
            daemon=True,
        )
        sender.start()
        player: _Player | None = None
        try:
            if out_file is None or read_aloud:
                player = _Player(
                    started_generating["sample_rate"],
                    prebuffer_s,
                    lambda: events.put(None),
                )
            if out_file is None:
                _consume(events, player, None, verbose=verbose)
            else:
                # PLC0415 import should be at the top-level of a file.
                import soundfile as sf  # noqa: PLC0415 - lazy: only --out-file needs it

                with sf.SoundFile(
                    out_file,
                    "w",
                    channels=1,
                    samplerate=started_generating["sample_rate"],
                    **_soundfile_write_options(out_file),
                ) as outfile:
                    _consume(events, player, outfile, verbose=verbose)
        finally:
            if player is not None:
                player.close()
            # Hanging up ends the reader thread's read and tells the server that
            # this request is through; the server may have hung up already.
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            reader.join()


def _run_action(args: argparse.Namespace) -> bool:
    """Handle status and stop flags; return True if an action ran."""
    if args.status:
        status()
        return True
    if args.stop_server:
        stop_server()
        return True
    if args.stop_playback:
        stop_playback()
        return True
    if args.stop_all_playback:
        stop_all_playback()
        return True
    return False


def main() -> None:
    """Send text from a file, clipboard, or stdin pipe to the server and play or
    save it.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("file", nargs="?", help="text file to speak")
    parser.add_argument(
        "--clipboard",
        "-c",
        action="store_true",
        help="speak text from the clipboard",
    )
    parser.add_argument(
        "--out-file",
        "--output",
        "--out",
        "-o",
        dest="out_file",
        type=Path,
        metavar="FILE",
        help="write the generated audio to FILE instead of playing it",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="with --out-file, overwrite FILE if it exists; "
        "without --overwrite an existing FILE is an error",
    )
    parser.add_argument(
        "--read-aloud",
        action="store_true",
        help="with --out-file, also play the audio while writing it; "
        "ignored without --out-file",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="show the model, the CLI settings, the chunk numbers, and failed "
        "--verify attempts; chunk text is always shown",
    )
    parser.add_argument(
        "--voice",
        type=Path,
        metavar="AUDIO_FILE",
        help="reference recording of the voice to clone; omit for a random voice",
    )
    parser.add_argument(
        "--voice-design",
        metavar="DESCRIPTION",
        help="describe a new voice in words, e.g. 'A deep, calm male voice'; "
        "uses the VoiceDesign model (1.7B only) instead of cloning",
    )
    parser.add_argument(
        "--transcript",
        "-t",
        type=Path,
        metavar="TEXT_FILE",
        help="exact words spoken in the --voice recording; defaults to a "
        "transcript.txt beside the voice file when present",
    )
    parser.add_argument(
        "--language",
        "-l",
        default="auto",
        choices=LANGUAGES,
        help="language of the text; auto detects it (default: %(default)s)",
    )
    parser.add_argument(
        "--temperature",
        "--temp",
        type=float,
        default=1.3,
        help="randomness of the delivery: lower is steadier, higher livelier "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="candidate sounds per step (default: %(default)s)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="share of likely sounds to pick from (default: %(default)s)",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.5,
        help="discourages repeated sounds; mlx-audio raises it to at least 1.5 "
        "with --transcript (default: %(default)s)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=900,
        help="max tokens per chunk; 12.5 tokens are 1 s of audio "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=300,
        help="max characters per chunk (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for reproducible speech; 0 for random (default: %(default)s)",
    )
    parser.add_argument(
        "--model-size",
        choices=MODEL_SIZES,
        default=DEFAULT_MODEL_SIZE,
        help="model size; 0.6B is smaller and faster, 1.7B is more faithful and "
        "the only size with voice design (default: %(default)s)",
    )
    parser.add_argument(
        "--precision",
        choices=PRECISIONS,
        default=DEFAULT_PRECISION,
        help="bits of the model weights, fewer is smaller and faster; bf16 is "
        "full precision (default: %(default)s)",
    )
    parser.add_argument(
        "--prebuffer",
        type=float,
        default=DEFAULT_PREBUFFER_S,
        metavar="SECONDS",
        help="seconds of audio to collect before playback starts; more hides "
        "the pauses of a server slower than real time, 0 starts at once "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--verify",
        type=_true_or_false,
        default=False,
        metavar="true|false",
        help="check each chunk for runaway speech by its length and with "
        "Parakeet speech recognition, and regenerate a failed chunk; each chunk "
        "plays only after its check (default: off; on in qtts-prose)",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="show server info, then exit",
    )
    parser.add_argument(
        "--stop-playback",
        action="store_true",
        help="stop the current call and exit; queued ones continue",
    )
    parser.add_argument(
        "--stop-all-playback",
        action="store_true",
        help="stop all qtts calls and exit; the server keeps running",
    )
    parser.add_argument(
        "--stop-server",
        action="store_true",
        help="stop the running qtts server and exit",
    )
    args = parser.parse_args()

    if _run_action(args):
        return
    # The config's flags come first, so the real arguments override them.
    args = parser.parse_args([*_config_argv(args), *sys.argv[1:]])

    if args.out_file and args.out_file.exists() and not args.overwrite:
        parser.error(f"{args.out_file} exists; pass --overwrite to replace it")

    voice_design = args.voice_design.strip() if args.voice_design else None
    if args.voice_design is not None:
        if not voice_design:
            parser.error("--voice-design must describe a voice")
        if args.voice or args.transcript:
            parser.error(
                "--voice-design cannot be combined with --voice or --transcript",
            )
        if args.model_size == "0.6B":
            parser.error("--voice-design has no 0.6B model; use --model-size 1.7B")

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
        pieces = iter([text])
    elif args.clipboard:
        text = read_clipboard()
        pieces = iter([text])
    elif not sys.stdin.isatty():
        text = None
        pieces = _stdin_pieces()
    else:
        parser.print_usage()
        sys.exit(2)
    args.transcript = _transcript_path(args.voice, args.transcript)
    ref_text = args.transcript.read_text().strip() if args.transcript else None

    speak(
        {
            "command": "speak",
            "model": model_id(
                args.model_size,
                args.precision,
                kind="VoiceDesign" if voice_design else "Base",
            ),
            "language": args.language,
            # Absolute, because the server runs in another working directory.
            "ref_audio": (
                str(args.voice.expanduser().resolve(strict=True))
                if args.voice
                else None
            ),
            "ref_text": ref_text,
            "instruct": voice_design,
            "sampling": {
                "temperature": args.temperature,
                "top_k": args.top_k,
                "top_p": args.top_p,
                "repetition_penalty": args.repetition_penalty,
                "max_tokens": args.max_tokens,
            },
            "max_chars": args.max_chars,
            "seed": args.seed,
            "verify": args.verify,
        },
        pieces,
        args.prebuffer,
        _format_settings(args),
        characters=None if text is None else len(text),
        verbose=args.verbose,
        out_file=args.out_file,
        read_aloud=args.read_aloud,
    )


if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        main()
