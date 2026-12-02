# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speech-aware Whisper windows with offsets on the original recording."""

from threading import local
from typing import NamedTuple

import numpy as np

from vllm.exceptions import VLLMValidationError

_vad = local()
_PADDING_S = 0.4


class ChunkTiming(NamedTuple):
    audio_offset: float
    speech_onset: float | None = None

    def segment_start(self, relative_start: float, absolute_end: float) -> float:
        start = self.audio_offset + relative_start
        if self.speech_onset is not None and start < self.speech_onset <= absolute_end:
            return self.speech_onset
        return start


def split_whisper_speech(
    audio: np.ndarray, sample_rate: int, max_clip_s: float
) -> list[tuple[np.ndarray, ChunkTiming]]:
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:
        raise VLLMValidationError(
            "Speech-aware Whisper timestamps require silero-vad and onnxruntime"
        ) from exc

    if not hasattr(_vad, "model"):
        _vad.model = load_silero_vad(onnx=True)
    windows = get_speech_timestamps(
        audio,
        _vad.model,
        sampling_rate=sample_rate,
        min_silence_duration_ms=1000,
        speech_pad_ms=0,
        max_speech_duration_s=max_clip_s - 2 * _PADDING_S,
    )
    padding = round(_PADDING_S * sample_rate)
    chunks = []
    for index, window in enumerate(windows):
        onset, speech_end = window["start"], window["end"]
        start = max(0, onset - padding)
        end = min(len(audio), speech_end + padding)
        if index:
            start = max(start, (windows[index - 1]["end"] + onset) // 2)
        if index + 1 < len(windows):
            end = min(end, (speech_end + windows[index + 1]["start"]) // 2)
        timing = ChunkTiming(start / sample_rate, onset / sample_rate)
        chunks.append((audio[start:end], timing))
    return chunks
