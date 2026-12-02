# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.entrypoints.speech_to_text.base.whisper_chunks import ChunkTiming
from vllm.entrypoints.speech_to_text.base.whisper_timestamps import (
    apply_whisper_timestamp_rules,
)


def test_whisper_first_timestamp_uses_full_window():
    scores = torch.zeros(2, 1510)
    scores[0, 870] = 5
    scores[0, 3] = 10
    scores[0, 1507] = 20
    inactive = scores[1].clone()

    output = apply_whisper_timestamp_rules(
        scores,
        torch.tensor([[1, 4, 0], [1, 4, 0]]),
        torch.tensor([1, 1]),
        torch.tensor([4, 4]),
        torch.tensor([[2, 6, 2], [-1, 0, 0]]),
    )

    assert output[0].argmax() == 870
    assert output[0, 3].isneginf()
    assert output[0, 1507].isneginf()
    torch.testing.assert_close(output[1], inactive)


def test_whisper_timestamps_open_close_and_advance():
    scores = torch.zeros(3, 10)
    scores[:, 2] = 10
    output = apply_whisper_timestamp_rules(
        scores,
        torch.tensor([[1, 4, 7, 0], [1, 4, 7, 3], [1, 4, 7, 3]]),
        torch.tensor([2, 3, 4]),
        torch.tensor([7, 3, 8]),
        torch.tensor([[2, 6, 2], [2, 6, 2], [2, 6, 2]]),
    )

    assert output[0, 6:].isneginf().all()
    assert output[1, 7].isneginf()
    assert output[1, 8].isfinite()
    assert output[2, 0].isneginf()
    assert output[2, 2].isfinite()
    assert output[2, 8].isfinite()


def test_detected_onset_excludes_padding_from_first_segment():
    timing = ChunkTiming(audio_offset=230.608, speech_onset=231.008)

    assert timing.segment_start(0.0, 236.248) == 231.008
    assert timing.segment_start(1.0, 236.248) == pytest.approx(231.608)
    assert ChunkTiming(230.608).segment_start(0.0, 236.248) == 230.608
