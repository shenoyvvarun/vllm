# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in Whisper timestamp decoding for Model Runner V2."""

# Defer evaluating annotations so the server can import this module without Torch.
from __future__ import annotations

from typing import TYPE_CHECKING

# Subclass the existing Model Runner V2 extension point.
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

# These imports give the type checker context without loading worker dependencies.
if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.logits_processor.interface import (
        LogitsContext,
        LogitsProcRequestState,
    )

# This shared key carries the parser's timestamp settings to the sampler.
WHISPER_TIMESTAMP_RULES_KEY = "_whisper_timestamp_rules"
# Whisper has one timestamp token per 20 ms, so 1,500 steps span 30 seconds.
WHISPER_TIMESTAMP_STEPS = 1500


def _request_rules(params: SamplingParams) -> tuple[int, int, int] | None:
    # The server adds this key only when a request uses the timestamp rules.
    rules = (params.extra_args or {}).get(WHISPER_TIMESTAMP_RULES_KEY)
    if rules is None:
        # The caller uses None to keep this batch slot inactive.
        return None
    if (
        # A list can arrive after serialization even when the server used a tuple.
        not isinstance(rules, (list, tuple))
        # The payload holds the prompt length, first timestamp ID and EOS token ID.
        or len(rules) != 3
        # Keep all values within the integer range used by the worker buffer.
        or any(type(value) is not int or not 0 <= value < 2**30 for value in rules)
        # Whisper puts its end-of-sequence token below the timestamp vocabulary.
        or not rules[1] > rules[2] > 0
    ):
        raise ValueError("Invalid Whisper timestamp rules")
    # Normalize either input container to the same three-value tuple.
    return rules[0], rules[1], rules[2]


def apply_whisper_timestamp_rules(
    # Each row scores the next token for one request in the batch.
    logits: torch.Tensor,
    # Committed decoder tokens, including the prompt and generated output so far.
    history: torch.Tensor,
    # The current decoder position for each logits row.
    positions: torch.Tensor,
    # The token being fed into the model at that position.
    input_ids: torch.Tensor,
    # The three request settings, already aligned to the logits rows.
    rules: torch.Tensor,
) -> torch.Tensor:
    """Mask invalid next tokens using each row's committed decoder history."""
    # Delay the Torch import until the sampler invokes the processor.
    import torch

    # Split the per-row settings into vectors so each request uses its own IDs.
    begin, first_timestamp, eos = rules.unbind(dim=1)
    # The worker stores a negative prompt length for requests without these rules.
    active = begin >= 0
    # The timestamp IDs form a contiguous range from 0.00 to 30.00 seconds.
    final_timestamp = first_timestamp + WHISPER_TIMESTAMP_STEPS

    # Broadcast a row of vocabulary IDs against every request's timestamp range.
    token_ids = torch.arange(logits.shape[1], device=logits.device)[None, :]
    is_timestamp = (token_ids >= first_timestamp[:, None]) & (
        token_ids <= final_timestamp[:, None]
    )
    # Label slots in the history buffer so the masks can exclude the prompt.
    position_ids = torch.arange(history.shape[1], device=history.device)[None, :]
    # Include generated tokens before the current one, which is in input_ids.
    generated = (position_ids >= begin[:, None]) & (position_ids < positions[:, None])
    timestamp_history = (
        # Restrict the search to the portion the decoder has already generated.
        generated
        # Keep only token IDs in the timestamp range for this request.
        & (history >= first_timestamp[:, None])
        & (history <= final_timestamp[:, None])
    )
    # Under the ordering rule, the largest earlier timestamp is the latest one.
    previous_timestamp = torch.where(timestamp_history, history, 0).amax(dim=1)

    # A row is at its first step until it has supplied a generated token as input.
    first_step = positions < begin
    # A prompt token is never treated as the segment's timestamp.
    last_is_timestamp = (
        ~first_step & (input_ids >= first_timestamp) & (input_ids <= final_timestamp)
    )
    # Clamp at zero so even the first position can be read safely.
    previous_position = (positions - 1).clamp_min(0).long()[:, None]
    # Gather one earlier token from each row without moving history to the CPU.
    previous_token = history.gather(1, previous_position)[:, 0]
    # With fewer than two generated tokens, treat a timestamp as an opening one.
    penultimate_is_timestamp = (positions <= begin) | (
        (previous_token >= first_timestamp) & (previous_token <= final_timestamp)
    )
    # A timestamp immediately following text closes that text segment.
    closing_timestamp = last_is_timestamp & ~penultimate_is_timestamp
    # Include the current input token in the lower bound when it is a timestamp.
    previous_timestamp = torch.maximum(
        previous_timestamp, torch.where(last_is_timestamp, input_ids, 0)
    )
    # A new segment may open exactly where the previous segment closed.
    minimum_timestamp = previous_timestamp + ~closing_timestamp

    invalid = (
        # The token just before the timestamp range disables timestamp generation.
        (token_ids == (first_timestamp - 1)[:, None])
        # The first generated token must open a segment with a timestamp.
        | (first_step[:, None] & ~is_timestamp)
        # Once a segment opens, it needs text before another timestamp.
        | ((last_is_timestamp & penultimate_is_timestamp)[:, None] & is_timestamp)
        # After a closing timestamp, mask ordinary text and retain EOS or a new time.
        | (closing_timestamp[:, None] & (token_ids < eos[:, None]))
        # Reject timestamps that move backward or repeat inside an open segment.
        | (is_timestamp & (token_ids < minimum_timestamp[:, None]))
    )
    # Negative infinity rules out those tokens during sampling for active rows only.
    logits.masked_fill_(active[:, None] & invalid, -torch.inf)

    # The softmax normalization term cancels when comparing these two scores.
    # Combine the scores of all remaining timestamp tokens in log space.
    timestamp_mass = logits.masked_fill(~is_timestamp, -torch.inf).logsumexp(dim=1)
    # Find the strongest individual non-timestamp candidate in each row.
    best_text = logits.masked_fill(is_timestamp, -torch.inf).amax(dim=1)
    # Prefer a timestamp when they collectively beat that single candidate.
    force_timestamp = active & (timestamp_mass > best_text)
    # Mask the remaining non-timestamp choices for the rows that need a timestamp.
    return logits.masked_fill_(force_timestamp[:, None] & ~is_timestamp, -torch.inf)


class WhisperTimestampLogitsProcessor(LogitsProcessor):
    """Enforce timestamp order and pairing on Whisper segment responses."""

    # vLLM calls this hook when admitting a request.
    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        # Validation raises for malformed settings before the worker sees them.
        _request_rules(sampling_params)

    def __init__(
        self, vllm_config: VllmConfig, req_states: LogitsProcRequestState
    ) -> None:
        # The worker needs Torch to allocate its per-request rules buffer.
        import torch

        # This buffer lets the CPU stage settings that the GPU can read.
        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

        # This implementation uses committed tokens from standard decoding.
        if vllm_config.speculative_config is not None:
            raise ValueError("Whisper timestamp decoding requires standard decoding")
        # Keep a reference to the worker's existing request history.
        self.req_states = req_states
        # Reserve three integer settings per persistent request slot.
        self.rules = UvaBackedTensor((req_states.max_num_reqs, 3), torch.int32)
        # Mark every slot inactive until a request enables the rules.
        self.rules.np[:, 0] = -1

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        # Retrieve the settings for the request entering this slot.
        rules = _request_rules(sampling_params)
        # Skip the rules when the model lacks the full expected timestamp range.
        if (
            rules is not None
            and rules[1] + WHISPER_TIMESTAMP_STEPS >= self.req_states.vocab_size
        ):
            rules = None
        # Overwrite recycled slots so they cannot inherit a prior request's rules.
        self.rules.np[req_idx] = rules if rules is not None else (-1, 0, 0)
        # Tell the sampler whether it needs to run scoring masks for this request.
        return rules is not None

    def apply_staged_writes(self) -> None:
        # Make the latest host-side settings visible to the GPU.
        self.rules.copy_to_uva()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        # Skip scoring work using the batch mapping that is already on the CPU.
        if not (self.rules.np[ctx.idx_mapping_np, 0] >= 0).any():
            return logits
        # Map each transient logits row to a persistent request slot.
        slots = ctx.expanded_idx_mapping.long()
        return apply_whisper_timestamp_rules(
            # Apply the rules to the existing logits buffer in place.
            logits,
            # Gather matching history and rule rows on the device.
            self.req_states.all_token_ids.gpu.index_select(0, slots),
            # Positions and input tokens describe the current decoding step.
            ctx.pos,
            ctx.input_ids,
            self.rules.gpu.index_select(0, slots),
        )
