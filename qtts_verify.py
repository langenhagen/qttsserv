"""Detect runaway Qwen3-TTS chunks, so that the server can regenerate them.

Qwen3-TTS sometimes runs away on a chunk: it repeats words, babbles, or keeps
talking until max_tokens. With "verify", the server checks every chunk twice:

1. While generating: audio longer than max_duration_s(chunk) is a runaway.
   The server aborts that attempt at once, without waiting for max_tokens.
2. After generating: Parakeet speech recognition transcribes the audio, and
   error_rate() compares the transcript with the chunk text. A rate above
   MAX_ERROR_RATE fails the chunk.

A failed chunk is generated again, up to MAX_ATTEMPTS times in all. The last
attempt is accepted without a check. Tune the constants below by hand; the
server log shows every error rate next to the expected text and the transcript.
"""

import unicodedata
from typing import Any

import numpy as np

# A chunk fails if more than this share of its characters differs from the
# transcript; 0.25 accepts up to 25 % differences.
MAX_ERROR_RATE = 0.25
# Attempts per chunk, the first one included; the last one is always accepted.
MAX_ATTEMPTS = 3
# Normal speech takes about 0.07 s per character; this allows about 3 times
# that, so that slow voices pass and only runaways fail.
MAX_SECONDS_PER_CHAR = 0.2
# Extra seconds for short chunks, whose pauses outweigh their characters.
DURATION_ALLOWANCE_S = 2.0

STT_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"
# The server drops Parakeet from memory after this many seconds without a
# "verify" request generating; the next one loads it again in about 1.5 s.
STT_IDLE_UNLOAD_S = 300


def normalize(text: str) -> str:
    """Return text in lower case with only its letters and digits.

    Dropping spaces and punctuation makes "A P I" match "API" and ignores how
    the recognizer punctuates.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in folded if char.isalnum())


def _edit_distance(first: str, second: str) -> int:
    """Return the Levenshtein distance between two strings."""
    previous = list(range(len(second) + 1))
    for row, first_char in enumerate(first, start=1):
        current = [row]
        for column, second_char in enumerate(second, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (first_char != second_char),
                ),
            )
        previous = current
    return previous[-1]


def error_rate(expected: str, heard: str) -> float:
    """Return the character error rate of heard against expected.

    0.0 is a perfect match. Extra speech, e.g. repeated words, can push the
    rate above 1.0. A text without letters or digits always passes.
    """
    expected_chars = normalize(expected)
    if not expected_chars:
        return 0.0
    return _edit_distance(expected_chars, normalize(heard)) / len(expected_chars)


def max_duration_s(text: str) -> float:
    """Return the longest audio in seconds that text may take to speak."""
    return DURATION_ALLOWANCE_S + len(text) * MAX_SECONDS_PER_CHAR


# Any: an mlx-audio STT model.
# ANN401 Dynamically typed expressions (typing.Any) are disallowed.
def load_stt() -> Any:  # noqa: ANN401 - see above
    """Load the Parakeet speech recognition model."""
    # PLC0415 import should be at the top-level of a file; mlx-audio imports
    # take seconds and only "verify" requests need it.
    from mlx_audio.stt.utils import load  # noqa: PLC0415 - see comment above

    return load(STT_MODEL)


# ANN401 Dynamically typed expressions (typing.Any) are disallowed.
def transcribe(stt: Any, audio: bytes, sample_rate: int) -> str:  # noqa: ANN401
    """Return what stt hears in audio, mono float32 PCM at sample_rate."""
    # PLC0415 import should be at the top-level of a file; loaded by load_stt().
    import mlx.core as mx  # noqa: PLC0415 - see comment above
    from mlx_audio.utils import resample_audio  # noqa: PLC0415 - see above

    samples: np.ndarray = np.frombuffer(audio, dtype=np.float32)
    stt_rate = stt.preprocessor_config.sample_rate
    if sample_rate != stt_rate:
        samples = resample_audio(samples, sample_rate, stt_rate, axis=0)
    return str(stt.generate(mx.array(samples)).text)
