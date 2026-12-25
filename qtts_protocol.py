"""Shared file locations and message framing for the Qwen3-TTS server and client.

The server listens on a Unix domain socket. Every message in both directions
is one frame:

    4 bytes     big-endian length of the JSON header
    N bytes     JSON header (UTF-8)
    M bytes     raw payload; M is the header's "audio_bytes" value (default 0)

Any number of clients can be connected at once. Requests (client -> server):

    {"command": "speak",
     "model": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-4bit", "language": "auto",
     "ref_audio": "/abs/path.wav" or null, "ref_text": "..." or null,
     "instruct": null,
     "sampling": {"temperature": 1.3, "top_k": 50, "top_p": 1.0,
                  "repetition_penalty": 1.5, "max_tokens": 900},
     "max_chars": 300, "seed": 0, "verify": false}
    {"command": "text", "text": "..."}  zero or more, after "speak"
    {"command": "finish"}              once, after the last "text"
    {"command": "stop_playback"}       stops the current request only
    {"command": "stop_all_playback"}
    {"command": "stop_server"}
    {"command": "status"}

Control commands send no reply; the client closes after sending one. A status
query is not a control command: it gets exactly one reply and starts no
generation.

A null ref_audio speaks in a random voice; no voice is cloned. A non-null
instruct instead describes a new voice for the VoiceDesign model to speak in;
that model has no 0.6B variant and ignores ref_audio.

With "verify" true, the server checks each chunk for runaway speech (see
qtts_verify.py) before it sends the chunk's audio, and generates a failed
chunk again. The chunk's audio then arrives in one "audio" frame.

A "speak" request may stream its text: the client sends "text" frames as text
arrives, then "finish" at the end. The server speaks every chunk as soon as the
text received so far determines it, and sends "finished_generating" after
"finish". A client that already has all its text sends "text" once and
"finish" right away.

Responses (server -> client) to "speak":

    {"type": "queued"}                  accepted, waiting for its turn
    {"type": "loading_model", "model": "..."}  a different model is loaded first
    {"type": "started_generating", "model": "mlx-community/...",
     "sample_rate": 24000}
    {"type": "play_now"}                all earlier requests have finished playing
    {"type": "chunk", "index": 0, "text": "..."}     a text chunk starts
    {"type": "chunk_retry", "index": 0, "attempt": 1, "reason": "..."}
                                        with "verify": the attempt failed the
                                        check; the chunk is generated again
    {"type": "audio", "audio_bytes": M} followed by M bytes of mono float32 PCM
    ... more audio frames, then more chunks ...
    {"type": "finished_generating"}

or {"type": "error", "message": "..."} instead of the next frame, e.g. if the
model fails to load, or, with "verify", if speech recognition fails after some
chunks have been sent.

A "status" query gets one reply without starting a request:

    {"type": "status", "pid": 84213, "model": "mlx-community/...",
     "queued": 0, "generating": 1, "rendered": 0, "playing": 0,
     "uptime_s": 11520,
     "log": "/Users/.../.cache/qttsserv/qttsserv.log"}

The model is "none" while the server swaps models. Counts cover only requests
that have not been stopped: queued before "started_generating", generating
before "finished_generating", then rendered until "play_now", and playing after
"play_now" while the client is still connected.

The client gives up if "queued" does not arrive promptly. After "queued" it
waits a limited time for "started_generating" while earlier requests generate.
A "loading_model" frame means the server is loading a different model; the
client then waits longer. The limits are the *_TIMEOUT_S constants in
qtts_client.py. After "finished_generating" the client keeps the connection open
until its playback ends. Each "speak" request waits for its turn to generate,
but not for earlier playback: the server sends "play_now" once the previous
request's client has hung up, and the client holds back its audio until then
(a client that only writes a file ignores it). A "stop_all_playback" request
sends {"type": "stopped_request"} to every open "speak" connection, at any
point of the sequence above, even after "finished_generating", and those
clients stop at once. "stop_playback" does the
same for the one request that received "play_now" and has not ended, and does
nothing if there is none.
"""

import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import io
    import socket

# Qwen3-TTS model sizes and precisions available as mlx-community repos;
# smaller and fewer bits are faster and use less RAM, at some cost to quality.
# VoiceDesign has only the 1.7B size.
MODEL_SIZES = ["0.6B", "1.7B"]
PRECISIONS = ["4", "5", "6", "8", "bf16"]
DEFAULT_MODEL_SIZE = "1.7B"
DEFAULT_PRECISION = "4"


def model_id(model_size: str, precision: str, kind: str = "Base") -> str:
    """Return the repo ID of model kind in this size and precision.

    Kind is "Base" for a cloned or random voice, or "VoiceDesign" for a voice
    described in words.
    """
    bits = precision if precision == "bf16" else f"{precision}bit"
    return f"mlx-community/Qwen3-TTS-12Hz-{model_size}-{kind}-{bits}"


DEFAULT_MODEL = model_id(DEFAULT_MODEL_SIZE, DEFAULT_PRECISION)

# Languages of Qwen3-TTS; "auto" detects the language from the text.
LANGUAGES = [
    "auto",
    "english",
    "german",
    "chinese",
    "french",
    "italian",
    "japanese",
    "korean",
    "portuguese",
    "russian",
    "spanish",
]

STATE_DIR = Path.home() / ".cache" / "qttsserv"
SOCKET_PATH = STATE_DIR / "qttsserv.sock"
LOCK_PATH = STATE_DIR / "qttsserv.lock"
LOG_PATH = STATE_DIR / "qttsserv.log"

HEADER_LENGTH = struct.Struct(">I")


def ensure_state_dir() -> None:
    """Create the state directory, readable by the current user only."""
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)


def encode_frame(header: dict[str, Any], audio: bytes = b"") -> bytes:
    """Return one frame with the given JSON header and optional audio payload."""
    if audio:
        header = header | {"audio_bytes": len(audio)}
    header_bytes = json.dumps(header).encode()
    return HEADER_LENGTH.pack(len(header_bytes)) + header_bytes + audio


def send_frame(sock: socket.socket, header: dict[str, Any], audio: bytes = b"") -> None:
    """Send one frame with the given JSON header and optional audio payload."""
    sock.sendall(encode_frame(header, audio))


def _exactly(data: bytes, expected_length: int) -> bytes:
    """Return data, or raise if the connection ended in the middle of a frame."""
    if len(data) != expected_length:
        msg = f"connection closed mid-frame ({len(data)} of {expected_length} bytes)"
        raise ConnectionError(msg)
    return data


def read_frame(rfile: io.BufferedIOBase) -> tuple[dict[str, Any], bytes] | None:
    """Read one frame; return (header, audio), or None if the peer closed the
    connection cleanly before the frame started.
    """
    length_bytes = rfile.read(HEADER_LENGTH.size)
    if not length_bytes:
        return None
    (header_length,) = HEADER_LENGTH.unpack(_exactly(length_bytes, HEADER_LENGTH.size))
    header = json.loads(_exactly(rfile.read(header_length), header_length))
    audio_length = header.get("audio_bytes", 0)
    audio = _exactly(rfile.read(audio_length), audio_length) if audio_length else b""
    return header, audio
