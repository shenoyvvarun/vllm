# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speech-aware Whisper windows with offsets on the original recording."""

from threading import local
from typing import NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vllm.exceptions import VLLMValidationError

# Silero's streaming state belongs to one preprocessing thread.
_vad = local()


class WhisperVadParameters(BaseModel):
    """Silero controls for speech detection and decoder padding."""

    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(default=0.5, ge=0, le=1)
    """Score at which Silero starts a speech region."""

    neg_threshold: float | None = Field(default=None, ge=0, le=1)
    """Score below which Silero can end speech. Defaults to Silero's threshold."""

    min_speech_duration_ms: int = Field(default=250, ge=0, lt=2**31)
    """Minimum duration in milliseconds for a detected speech region."""

    min_silence_duration_ms: int = Field(default=1000, ge=0, lt=2**31)
    """Minimum gap in milliseconds before splitting two speech regions."""

    speech_pad_ms: int = Field(default=400, ge=0, lt=2**31)
    """Maximum context in milliseconds added to each side of a speech region."""

    @model_validator(mode="after")
    def validate_thresholds(self) -> "WhisperVadParameters":
        if self.neg_threshold is not None and self.neg_threshold > self.threshold:
            raise ValueError("neg_threshold must be less than or equal to threshold")
        return self


class ChunkTiming(NamedTuple):
    # Start of the padded audio chunk on the original recording, in seconds.
    audio_offset: float
    # First detected speech on that same timeline. Legacy chunks leave this empty.
    speech_onset: float | None = None
    speech_end: float | None = None

    def segment_start(self, relative_start: float, absolute_end: float) -> float:
        # Convert Whisper's chunk-relative start into a recording timestamp.
        start = self.audio_offset + relative_start
        # Correct a start in the padding only when the segment spans the onset.
        if self.speech_onset is not None and start < self.speech_onset <= absolute_end:
            return self.speech_onset
        # Keep Whisper's time for the other segments and for legacy chunks.
        return start


def split_whisper_speech(
    audio: np.ndarray,
    sample_rate: int,
    max_clip_s: float,
    vad_parameters: WhisperVadParameters | None = None,
) -> list[tuple[np.ndarray, ChunkTiming]]:
    options = vad_parameters or WhisperVadParameters()
    padding_s = options.speech_pad_ms / 1000
    max_speech_s = max_clip_s - 2 * padding_s
    # Silero subtracts one 32 ms detection frame from the configured maximum.
    if max_speech_s <= options.min_speech_duration_ms / 1000 + 0.032:
        raise VLLMValidationError(
            "speech_pad_ms and min_speech_duration_ms must leave room for "
            "a Silero detection frame within the Whisper audio window",
            parameter="vad_parameters",
        )

    # Keep Silero optional by importing it only for speech-aware requests.
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:
        # Turn a missing optional dependency into an actionable request error.
        raise VLLMValidationError(
            "Speech-aware Whisper timestamps require silero-vad and onnxruntime"
        ) from exc

    # Load the model once per thread so concurrent calls have separate VAD state.
    if not hasattr(_vad, "model"):
        _vad.model = load_silero_vad(onnx=True)
    # Ask Silero for speech intervals as sample indices in the original audio.
    windows = get_speech_timestamps(
        audio,
        _vad.model,
        sampling_rate=sample_rate,
        threshold=options.threshold,
        neg_threshold=options.neg_threshold,
        min_speech_duration_ms=options.min_speech_duration_ms,
        min_silence_duration_ms=options.min_silence_duration_ms,
        # Preserve the raw onset. Padding is applied separately below.
        speech_pad_ms=0,
        # Reserve room for both pads within the model's maximum clip duration.
        max_speech_duration_s=max_speech_s,
    )
    # Convert seconds to a sample count so slicing stays on exact boundaries.
    padding = round(padding_s * sample_rate)
    # Keep each audio slice paired with its original timeline metadata.
    chunks = []
    for index, window in enumerate(windows):
        # These are the detected speech edges before adding context.
        onset, speech_end = window["start"], window["end"]
        # Clip the left and right padding to the recording boundaries.
        start = max(0, onset - padding)
        end = min(len(audio), speech_end + padding)
        # Share at most half of a short gap with the previous window.
        if index:
            start = max(start, (windows[index - 1]["end"] + onset) // 2)
        # Share the other side with the next window so context does not overlap.
        if index + 1 < len(windows):
            end = min(end, (speech_end + windows[index + 1]["start"]) // 2)
        timing = ChunkTiming(
            start / sample_rate, onset / sample_rate, speech_end / sample_rate
        )
        # Send the padded samples while retaining the detected speech bounds.
        chunks.append((audio[start:end], timing))
    # An empty list lets the caller fall back to ordinary audio chunking.
    return chunks
