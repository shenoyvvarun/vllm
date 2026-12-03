# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.entrypoints.speech_to_text.base.whisper_chunks import ChunkTiming
from vllm.model_executor.models.whisper_timestamp_logits_processor import (
    apply_whisper_timestamp_rules,
)


def test_whisper_first_timestamp_uses_full_window():
    # Put a timestamp request and an ordinary request in the same logits batch.
    scores = torch.zeros(2, 1510)
    # With timestamp ID 6 as zero, ID 870 represents 17.28 seconds.
    scores[0, 870] = 5
    # Give text a higher score to confirm it is blocked as an opening token.
    scores[0, 3] = 10
    # Assign the strongest score to an ID just past the final timestamp.
    scores[0, 1507] = 20
    # Save the ordinary row because the processor updates its input in place.
    inactive = scores[1].clone()

    output = apply_whisper_timestamp_rules(
        scores,
        # Each row has a two-token decoder prompt and an unused history slot.
        torch.tensor([[1, 4, 0], [1, 4, 0]]),
        # Both rows are still at their final prompt position.
        torch.tensor([1, 1]),
        # Token 4 is the prompt token being consumed at that position.
        torch.tensor([4, 4]),
        # The first row uses the rules. A negative prompt length disables row two.
        torch.tensor([[2, 6, 2], [-1, 0, 0]]),
    )

    # The later timestamp is allowed and wins among the remaining tokens.
    assert output[0].argmax() == 870
    # Neither the text ID nor the ID outside the timestamp range can win.
    assert output[0, 3].isneginf()
    assert output[0, 1507].isneginf()
    # Applying rules to one request must leave the ordinary request untouched.
    torch.testing.assert_close(output[1], inactive)


def test_whisper_timestamps_open_close_and_advance():
    # Model three stages of decoding in a single batch.
    scores = torch.zeros(3, 10)
    # Keep EOS competitive so the assertions can isolate the ordering masks.
    scores[:, 2] = 10
    output = apply_whisper_timestamp_rules(
        scores,
        # One row has just opened a segment. The other two have emitted text.
        torch.tensor([[1, 4, 7, 0], [1, 4, 7, 3], [1, 4, 7, 3]]),
        # Decoder positions advance from opening through text to the closing token.
        torch.tensor([2, 3, 4]),
        # Opening timestamp 7, a text token, then closing timestamp 8.
        torch.tensor([7, 3, 8]),
        # Each row has a two-token prompt, timestamp base 6 and EOS ID 2.
        torch.tensor([[2, 6, 2], [2, 6, 2], [2, 6, 2]]),
    )

    # An opening timestamp must be followed by text before another timestamp.
    assert output[0, 6:].isneginf().all()
    # A closing timestamp cannot equal the opening timestamp of the same segment.
    assert output[1, 7].isneginf()
    # The next timestamp is late enough to close the segment.
    assert output[1, 8].isfinite()
    # After closing, the decoder can end or open the next segment at the same time.
    assert output[2, 0].isneginf()
    assert output[2, 2].isfinite()
    assert output[2, 8].isfinite()


def test_detected_onset_excludes_padding_from_first_segment():
    # The audio slice includes 400 ms of context before the detected speech.
    timing = ChunkTiming(audio_offset=230.608, speech_onset=231.008)

    # A model start at zero falls in the padding and moves to the detected onset.
    assert timing.segment_start(0.0, 236.248) == 231.008
    # A model start after the onset only needs rebasing to the original recording.
    assert timing.segment_start(1.0, 236.248) == pytest.approx(231.608)
    # The original timing behavior applies when a chunk has no detected onset.
    assert ChunkTiming(230.608).segment_start(0.0, 236.248) == 230.608
