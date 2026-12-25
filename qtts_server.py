#!/usr/bin/env python3
"""Keep a Qwen3-TTS model loaded and stream speech to qtts_client.py.

Loads one model with mlx-audio on the Apple Silicon GPU, then serves requests
on a Unix domain socket with asyncio, so any number of clients can be connected
at once. A request with a reference recording clones that voice, optionally
using the recording's transcript; without one, the Base model speaks in a
random voice. A request with an instruction uses the VoiceDesign model to
speak in the voice described in words. See qtts_protocol.py for the socket
location and the message format.

Each "speak" request waits for its turn to generate, one request at a time.
Generation does not wait for earlier playback: the next request renders while
the previous one is still playing. The server replies "queued" at once, so the
client knows its request was accepted, and sends "started_generating" when
generation starts. It sends "play_now" once all earlier requests have finished
playing, so the clients play in the order of their requests; a client buffers
the audio that arrives before. A "stop_all_playback" request stops every
"speak" request by sending {"type": "stopped_request"} to its client; a request
still waiting for its turn leaves the queue without generating. A
"stop_playback" request stops only the current request, the one that has
received "play_now" and not finished playing; later requests keep their place.
A request stopped while generating ends at its next audio piece.
Clients keep their connection open until their own playback ends, so that a
stop can still reach them and the next request can start playing. A "status"
query reports server info without starting a request or loading a model.

All MLX work, i.e. loading, generating, and freeing memory, runs on one worker
thread. So the GPU work never blocks the event loop, and only one request
generates at a time.

Each request names its model. If that differs from the loaded one, the server
drops the loaded model from memory first and then loads the requested one, so
only one model is ever in memory.

The client may send a request's text in pieces. The server splits the text it
has into chunks (see chunking.py) and generates each chunk as soon as its
boundaries are final, in streaming mode: mlx-audio yields about every 2 s of
audio while it is still generating the rest of the chunk, and the server sends
each piece on right away.

A request with "verify" instead holds back each chunk's audio until the chunk
passes the runaway checks of qtts_verify.py, and generates a failed chunk again;
the client gets a "chunk_retry" frame for each failed attempt. The Parakeet
speech recognition model for this check loads on the first such request and
stays loaded beside the TTS model until no "verify" request has generated for
qtts_verify.STT_IDLE_UNLOAD_S seconds.

A lock file ensures that at most one server per user runs. A second server
exits with code 0 right away, without loading a model.

Usage:

    qtts_server.py                  load the default model, then serve until stopped
    qtts_server.py --model ID       load the model ID (Hugging Face repo or local path)

Stop the server with `qtts_client.py --stop-server`, SIGTERM, or Ctrl-C.
"""

import argparse
import asyncio
import fcntl
import gc
import json
import logging
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from typing import IO, TYPE_CHECKING, Any

import chunking
import qtts_verify
from qtts_protocol import (
    DEFAULT_MODEL,
    HEADER_LENGTH,
    LOCK_PATH,
    LOG_PATH,
    SOCKET_PATH,
    encode_frame,
    ensure_state_dir,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator

logger = logging.getLogger("qttsserv")
FLOAT32_BYTES = 4
LOG_MAX_BYTES = 1_000_000
LOG_BACKUPS = 2


def _configure_logging() -> None:
    """Log to a rotating file, plus the console when one is attached."""
    ensure_state_dir()
    handlers: list[logging.Handler] = [
        RotatingFileHandler(
            LOG_PATH,
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUPS,
            encoding="utf-8",
        ),
    ]
    if sys.stderr.isatty():
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )


def _release_cached_memory() -> None:
    """Return MLX's buffer cache to the system.

    On Apple Silicon the GPU shares the system RAM, so an idle server should not
    hold on to buffers from the last long text.
    """
    import mlx.core as mx  # noqa: PLC0415 - loaded by _load_model() already

    mx.clear_cache()
    logger.info("MLX memory in use: %.2f GB", mx.get_active_memory() / 1e9)


# Any: an mlx-audio model, whose class depends on the model ID.
# ANN401 Dynamically typed expressions (typing.Any) are disallowed.
def _load_model(model_id: str) -> Any:  # noqa: ANN401 - see above
    """Load a Qwen3-TTS model with mlx-audio and warm it up."""
    # Importing MLX and mlx-audio takes seconds.
    # PLC0415 import should be at the top-level of a file.
    from mlx_audio.tts.utils import load  # noqa: PLC0415 - see comment above

    logger.info("loading model %s", model_id)
    model = load(model_id)
    # Compile the GPU kernels once, so that the first real request is as fast
    # as all later ones. VoiceDesign refuses to generate without a description.
    warmup: dict[str, Any] = {}
    if getattr(model.config, "tts_model_type", "base") == "voice_design":
        warmup["instruct"] = "A clear, neutral voice"
    for _ in model.generate(text="Hello.", split_pattern="", **warmup):
        pass
    _release_cached_memory()
    logger.info("loaded model %s", model_id)
    return model


def _seed(seed: int) -> None:
    """Make the next generations reproducible."""
    # PLC0415 import should be at the top-level of a file.
    import mlx.core as mx  # noqa: PLC0415 - loaded by _load_model() already

    mx.random.seed(seed)


# Any: see _load_model.
def _start_chunk(
    # ANN401 Dynamically typed expressions (typing.Any) are disallowed.
    model: Any,  # noqa: ANN401
    chunk: str,
    request: dict[str, Any],
) -> Iterator[Any]:
    """Start generating one chunk in streaming mode; return its result iterator."""
    # split_pattern="" because chunking.py split the text already.
    return model.generate(
        text=chunk,
        lang_code=request["language"],
        ref_audio=request["ref_audio"],
        ref_text=request["ref_text"],
        instruct=request["instruct"],
        split_pattern="",
        stream=True,
        **request["sampling"],
    )


def _next_audio(results: Iterator[Any]) -> bytes | None:
    """Generate the next audio piece as mono float32 PCM; None after the last one."""
    # PLC0415 import should be at the top-level of a file.
    import numpy as np  # noqa: PLC0415 - loaded with mlx-audio already

    result = next(results, None)
    if result is None:
        return None
    return np.array(result.audio, dtype=np.float32).tobytes()


async def _text_chunks(
    text_queue: asyncio.Queue[str | None],
    max_chars: int,
) -> AsyncIterator[str]:
    """Yield the chunks of the queued text pieces until the None sentinel."""
    chunker = chunking.IncrementalChunks(max_chars)
    while (piece := await text_queue.get()) is not None:
        for chunk in chunker.feed(piece):
            yield chunk
    for chunk in chunker.flush():
        yield chunk


async def _read_request(reader: asyncio.StreamReader) -> dict[str, Any] | None:
    """Read the client's one request frame; None if it hung up before sending it."""
    try:
        length_bytes = await reader.readexactly(HEADER_LENGTH.size)
    except asyncio.IncompleteReadError as error:
        if error.partial:
            raise
        return None
    (header_length,) = HEADER_LENGTH.unpack(length_bytes)
    return json.loads(await reader.readexactly(header_length))


@dataclass(eq=False)
class _Session:
    """One connected "speak" request; stopped by "stop_all_playback".

    started and done describe its progress for status queries. finished is set
    once generation has ended, also after an error. The played event is set when
    the request ends, which lets the next request play.
    """

    writer: asyncio.StreamWriter
    stopped: bool = False
    text_queue: asyncio.Queue[str | None] = field(default_factory=asyncio.Queue)
    started: bool = False
    done: bool = False
    finished: bool = False
    played: asyncio.Event = field(default_factory=asyncio.Event)
    play_task: asyncio.Task[None] | None = None


class QttsServer:
    """Holds the one loaded Qwen3-TTS model and the connected "speak" requests."""

    # Any: see _load_model.
    def __init__(
        self,
        model_id: str,
        # ANN401 Dynamically typed expressions (typing.Any) are disallowed.
        model: Any,  # noqa: ANN401
        executor: ThreadPoolExecutor,
        stop_requested: asyncio.Event,
        started_at: float,
    ) -> None:
        """Keep the model, the MLX worker thread, the stop signal, and start time."""
        self.model_id: str | None = model_id
        self.model = model
        # Parakeet for "verify" requests; loaded on first use, dropped when idle.
        self.stt_model: Any = None
        self.stt_unload_task: asyncio.Task[None] | None = None
        self.executor = executor
        self.stop_requested = stop_requested
        self.started_at = started_at
        # One model on one GPU: one request generates at a time.
        self.generation_lock = asyncio.Lock()
        self.sessions: set[_Session] = set()
        # The played event of the request that generated last; the next one
        # plays after it. Starts out set, so the first request plays at once.
        self.last_played = asyncio.Event()
        self.last_played.set()
        # The request that has received "play_now" and not yet ended.
        self.current_session: _Session | None = None

    # Any: whatever function returns.
    # ANN401 Dynamically typed expressions (typing.Any) are disallowed.
    async def run_mlx(
        self,
        function: Callable[..., Any],
        *args: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Run function(*args) on the MLX worker thread and return its result."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, function, *args)

    # ANN401 Dynamically typed expressions (typing.Any) are disallowed.
    def model_for(self, model_id: str) -> Any:  # noqa: ANN401 - see __init__
        """Return the model model_id, replacing the loaded model if it differs.

        Runs on the MLX worker thread.
        """
        if model_id != self.model_id:
            logger.info("dropping model %s", self.model_id)
            # Drop the only reference before loading, so that the two models
            # are never in memory at the same time. Reset model_id first, so
            # that a failed load is retried on the next request.
            self.model_id = None
            self.model = None
            gc.collect()
            _release_cached_memory()
            self.model = _load_model(model_id)
            self.model_id = model_id
        return self.model

    def transcribe(self, audio: bytes, sample_rate: int) -> str:
        """Return what Parakeet hears in audio, loading it on first use.

        Runs on the MLX worker thread.
        """
        if self.stt_model is None:
            logger.info("loading speech recognition model %s", qtts_verify.STT_MODEL)
            self.stt_model = qtts_verify.load_stt()
        return qtts_verify.transcribe(self.stt_model, audio, sample_rate)

    def _unload_stt(self) -> None:
        """Drop Parakeet from memory. Runs on the MLX worker thread."""
        if self.stt_model is None:
            return
        logger.info("unloading speech recognition model %s", qtts_verify.STT_MODEL)
        self.stt_model = None
        gc.collect()
        _release_cached_memory()

    async def _unload_stt_when_idle(self) -> None:
        """Drop Parakeet once no "verify" request has generated for a while."""
        await asyncio.sleep(qtts_verify.STT_IDLE_UNLOAD_S)
        await self.run_mlx(self._unload_stt)

    def _cancel_stt_unload(self) -> None:
        """Keep Parakeet loaded: a "verify" request generates now."""
        if self.stt_unload_task is not None:
            self.stt_unload_task.cancel()
            self.stt_unload_task = None

    def _status_reply(self) -> dict[str, Any]:
        """Return a status snapshot for one status query."""
        sessions = [session for session in self.sessions if not session.stopped]
        return {
            "type": "status",
            "pid": os.getpid(),
            "model": self.model_id or "none",
            "queued": sum(not session.started for session in sessions),
            "generating": sum(
                session.started and not session.done for session in sessions
            ),
            "rendered": sum(
                session.done and session is not self.current_session
                for session in sessions
            ),
            "playing": sum(
                session.done and session is self.current_session for session in sessions
            ),
            "uptime_s": int(time.monotonic() - self.started_at),
            "log": str(LOG_PATH),
        }

    def _stop(self, session: _Session) -> None:
        """Stop one request and tell its client to stop playing."""
        if session.stopped:
            return
        session.stopped = True
        # Unblock a generator still waiting for the next piece of text.
        session.text_queue.put_nowait(None)
        if not session.writer.is_closing():
            logger.info("stopping the running request")
            session.writer.write(encode_frame({"type": "stopped_request"}))

    def _stop_all(self) -> None:
        """Stop every request, also those still waiting for their turn.

        A request still waiting for its turn leaves the queue without generating.
        """
        for session in self.sessions:
            self._stop(session)

    def _stop_current(self) -> None:
        """Stop the request that plays now; do nothing if there is none."""
        if self.current_session is not None:
            self._stop(self.current_session)

    async def _collect_text(
        self,
        reader: asyncio.StreamReader,
        session: _Session,
    ) -> None:
        """Queue the request's text frames, then wait for the client to hang up.

        A None sentinel ends the text. After that the client keeps the
        connection open while its audio plays, so that "stop_all_playback" can
        still reach it; further frames from this client are ignored. A client
        that hangs up before the server finished generating stops the request,
        so that generation does not go on for nobody.
        """
        text_queue = session.text_queue
        text_ended = False
        hung_up = False
        try:
            while (frame := await _read_request(reader)) is not None:
                if text_ended:
                    continue
                if frame.get("command") == "text":
                    await text_queue.put(frame["text"])
                elif frame.get("command") == "finish":
                    text_ended = True
                    await text_queue.put(None)
            hung_up = True
        except asyncio.IncompleteReadError:
            hung_up = True
        finally:
            if not text_ended:
                await text_queue.put(None)
        if hung_up and not session.finished and not session.stopped:
            logger.info("client hung up before the end, aborting generation")
            session.stopped = True

    async def _send(
        self,
        session: _Session,
        header: dict[str, Any],
        audio: bytes = b"",
    ) -> None:
        """Send one frame to the session's client; raise if it hung up."""
        session.writer.write(encode_frame(header, audio))
        await session.writer.drain()

    async def _emit_chunk(
        self,
        session: _Session,
        # ANN401 Dynamically typed expressions (typing.Any) are disallowed.
        model: Any,  # noqa: ANN401 - see _load_model
        request: dict[str, Any],
        index: int,
        chunk: str,
    ) -> bool:
        """Stream one chunk's audio; return False if the session was stopped."""
        if session.stopped:
            logger.info("speak: stopped")
            return False
        await self._send(session, {"type": "chunk", "index": index, "text": chunk})
        if request["verify"]:
            try:
                audio = await self._verified_audio(
                    session,
                    model,
                    request,
                    index,
                    chunk,
                )
            except ConnectionError:
                raise
            # Report any speech recognition error, e.g. a failed Parakeet
            # download, to the client like a failed TTS model load.
            # broad-exception-caught: report the failure to the client.
            except Exception as error:  # pylint: disable=broad-exception-caught
                logger.exception("verifying chunk %d failed", index)
                await self._send(session, {"type": "error", "message": str(error)})
                return False
            if audio is None:
                logger.info("speak: stopped")
                return False
            await self._send(session, {"type": "audio"}, audio)
            return True
        results = await self.run_mlx(_start_chunk, model, chunk, request)
        try:
            while (audio := await self.run_mlx(_next_audio, results)) is not None:
                if session.stopped:
                    logger.info("speak: stopped")
                    return False
                await self._send(session, {"type": "audio"}, audio)
        finally:
            await self.run_mlx(results.close)
        return True

    async def _generate_attempt(
        self,
        session: _Session,
        # ANN401 Dynamically typed expressions (typing.Any) are disallowed.
        model: Any,  # noqa: ANN401 - see _load_model
        request: dict[str, Any],
        chunk: str,
        max_duration_s: float | None,
    ) -> tuple[bytes, bool] | None:
        """Generate one chunk into memory; None if the session was stopped.

        Return the audio and whether it got longer than max_duration_s, in
        which case generation stopped there. None for max_duration_s
        generates without a limit.
        """
        pieces: list[bytes] = []
        size = 0
        max_size = (
            None
            if max_duration_s is None
            else int(max_duration_s * model.sample_rate) * FLOAT32_BYTES
        )
        results = await self.run_mlx(_start_chunk, model, chunk, request)
        try:
            while (audio := await self.run_mlx(_next_audio, results)) is not None:
                if session.stopped:
                    return None
                pieces.append(audio)
                size += len(audio)
                if max_size is not None and size > max_size:
                    return b"".join(pieces), True
        finally:
            await self.run_mlx(results.close)
        return b"".join(pieces), False

    async def _verified_audio(
        self,
        session: _Session,
        # ANN401 Dynamically typed expressions (typing.Any) are disallowed.
        model: Any,  # noqa: ANN401 - see _load_model
        request: dict[str, Any],
        index: int,
        chunk: str,
    ) -> bytes | None:
        """Generate a chunk until it passes the runaway checks; None if stopped.

        See qtts_verify.py. The last attempt is accepted unchecked.
        """
        max_duration_s = qtts_verify.max_duration_s(chunk)
        for attempt in range(1, qtts_verify.MAX_ATTEMPTS):
            generated = await self._generate_attempt(
                session,
                model,
                request,
                chunk,
                max_duration_s,
            )
            if generated is None:
                return None
            audio, too_long = generated
            if too_long:
                reason = f"audio longer than {max_duration_s:.1f} s"
            else:
                heard = await self.run_mlx(self.transcribe, audio, model.sample_rate)
                if session.stopped:
                    return None
                rate = qtts_verify.error_rate(chunk, heard)
                logger.info(
                    "verify chunk %d attempt %d: error rate %.0f%%\n"
                    "    expected: %r\n"
                    "    heard:    %r",
                    index,
                    attempt,
                    rate * 100,
                    chunk,
                    heard,
                )
                if rate <= qtts_verify.MAX_ERROR_RATE:
                    return audio
                reason = f"error rate {rate:.0%}"
            logger.info("verify chunk %d attempt %d failed: %s", index, attempt, reason)
            await self._send(
                session,
                {
                    "type": "chunk_retry",
                    "index": index,
                    "attempt": attempt,
                    "reason": reason,
                },
            )
        logger.info(
            "verify chunk %d: accepting attempt %d unchecked",
            index,
            qtts_verify.MAX_ATTEMPTS,
        )
        generated = await self._generate_attempt(session, model, request, chunk, None)
        return None if generated is None else generated[0]

    async def _grant_play(
        self,
        session: _Session,
        previous_played: asyncio.Event,
    ) -> None:
        """Send "play_now" once the previous request has ended."""
        await previous_played.wait()
        self.current_session = session
        # A client that hung up is noticed by the request's own sends and reads.
        with suppress(ConnectionError):
            await self._send(session, {"type": "play_now"})

    async def _generate(
        self,
        session: _Session,
        request: dict[str, Any],
        previous_played: asyncio.Event,
    ) -> None:
        """Generate the text chunk by chunk and send each audio piece once ready."""
        logger.info(
            "speak: model %s, language %s, voice %s, sampling %s, max chars %d, "
            "seed %d, verify %s",
            request["model"],
            request["language"],
            request["instruct"] or request["ref_audio"],
            request["sampling"],
            request["max_chars"],
            request["seed"],
            request["verify"],
        )
        if request["verify"]:
            self._cancel_stt_unload()
        try:
            if request["model"] != self.model_id:
                # The load below can take a while; tell the client first.
                await self._send(
                    session,
                    {"type": "loading_model", "model": request["model"]},
                )
            try:
                model = await self.run_mlx(self.model_for, request["model"])
            # Report any load error, e.g. a mistyped model ID, to the client.
            # broad-exception-caught: report the load failure to the client.
            except Exception as error:  # pylint: disable=broad-exception-caught
                logger.exception("loading model %s failed", request["model"])
                await self._send(session, {"type": "error", "message": str(error)})
                return
            if request["seed"] != 0:
                await self.run_mlx(_seed, request["seed"])
            started_generating = {"type": "started_generating", "model": self.model_id}
            await self._send(
                session,
                started_generating | {"sample_rate": model.sample_rate},
            )
            session.started = True
            session.play_task = asyncio.create_task(
                self._grant_play(session, previous_played),
            )
            index = 0
            async for chunk in _text_chunks(session.text_queue, request["max_chars"]):
                if not await self._emit_chunk(session, model, request, index, chunk):
                    return
                index += 1
            if session.stopped:
                return
            await self._send(session, {"type": "finished_generating"})
            session.done = True
            logger.info("speak: done (%d chunks)", index)
        finally:
            session.finished = True
            await self.run_mlx(_release_cached_memory)
            if request["verify"]:
                self.stt_unload_task = asyncio.create_task(
                    self._unload_stt_when_idle(),
                )

    async def _serve_speak(
        self,
        request: dict[str, Any],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Wait for this request's turn, generate it, and wait for its playback.

        The generation lock is free again once the audio is generated, so the
        next request renders while this one plays.
        """
        session = _Session(writer)
        self.sessions.add(session)
        collector = asyncio.create_task(self._collect_text(reader, session))
        previous_played: asyncio.Event | None = None
        try:
            await self._send(session, {"type": "queued"})
            if session.stopped:
                return
            async with self.generation_lock:
                # "stop_all_playback" may have arrived while this one waited.
                if session.stopped:
                    return
                previous_played, self.last_played = self.last_played, session.played
                await self._generate(session, request, previous_played)
            # The client hangs up when its playback ends. Until then, the next
            # request does not get "play_now", so spoken requests do not overlap.
            await collector
        finally:
            if self.current_session is session:
                self.current_session = None
            if session.play_task is not None:
                session.play_task.cancel()
            collector.cancel()
            with suppress(asyncio.CancelledError):
                await collector
            self.sessions.discard(session)
            # A client that only writes a file ends early but keeps its place in
            # the order, so the next spoken request still waits for earlier audio.
            if previous_played is not None:
                await previous_played.wait()
            session.played.set()

    async def handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Read the client's request and dispatch on its command."""
        try:
            request = await _read_request(reader)
            if request is None:
                return
            if request["command"] == "status":
                logger.info("status requested")
                writer.write(encode_frame(self._status_reply()))
                await writer.drain()
                return
            if request["command"] == "stop_server":
                logger.info("stop requested")
                self.stop_requested.set()
                return
            if request["command"] == "stop_playback":
                logger.info("stop current playback requested")
                self._stop_current()
                return
            if request["command"] == "stop_all_playback":
                logger.info("stop all playback requested")
                self._stop_all()
                return
            await self._serve_speak(request, reader, writer)
        except ConnectionError:
            logger.info("client disconnected, generation aborted")
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()


def _acquire_single_instance_lock() -> IO[str] | None:
    """Return the locked lock file, or None if another server holds the lock.

    The caller must keep the returned file object open for the server's lifetime.
    """
    lock_file = LOCK_PATH.open("w")  # stays open to hold the lock
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        return None
    return lock_file


async def _serve(model_id: str) -> None:
    """Load the model, then serve clients until a "stop_server" request, SIGTERM,
    or Ctrl-C.
    """
    loop = asyncio.get_running_loop()
    # Uptime includes the model load.
    started_at = time.monotonic()
    stop_requested = asyncio.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop_requested.set)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx") as executor:
        # Pass the model straight in: a local variable here would keep it in
        # memory after QttsServer.model_for() swapped it out.
        server = QttsServer(
            model_id,
            await loop.run_in_executor(executor, _load_model, model_id),
            executor,
            stop_requested,
            started_at,
        )
        unix_server = await asyncio.start_unix_server(
            server.handle_client,
            path=str(SOCKET_PATH),
        )
        logger.info("ready on %s", SOCKET_PATH)
        await stop_requested.wait()
        logger.info("stopping")
        unix_server.close()
        unix_server.close_clients()
        await unix_server.wait_closed()


def main() -> None:
    """Load the model once, then serve requests until stopped."""
    parser = argparse.ArgumentParser(description="Qwen3-TTS server for qtts_client.py")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="model to load first, Hugging Face repo or local path "
        "(default: %(default)s)",
    )
    args = parser.parse_args()

    _configure_logging()
    lock_file = _acquire_single_instance_lock()
    if lock_file is None:
        logger.info("another qttsserv server is already running; exiting")
        return

    logger.info("starting (log file for autostarted servers: %s)", LOG_PATH)
    # A socket file left over from a crashed server blocks bind(). Holding the
    # lock guarantees that no live server uses it.
    SOCKET_PATH.unlink(missing_ok=True)
    try:
        asyncio.run(_serve(args.model))
    finally:
        SOCKET_PATH.unlink(missing_ok=True)
        lock_file.close()
        logger.info("stopped")


if __name__ == "__main__":
    # Ctrl-C before the event loop installs its signal handlers.
    with suppress(KeyboardInterrupt):
        main()
