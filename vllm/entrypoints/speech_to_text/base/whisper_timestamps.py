# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in Whisper timestamp decoding for Model Runner V2."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.logits_processor.interface import (
        LogitsContext,
        LogitsProcRequestState,
    )

WHISPER_TIMESTAMP_RULES_KEY = "_whisper_timestamp_rules"
WHISPER_TIMESTAMP_STEPS = 1500


def _request_rules(params: SamplingParams) -> tuple[int, int, int] | None:
    rules = (params.extra_args or {}).get(WHISPER_TIMESTAMP_RULES_KEY)
    if rules is None:
        return None
    if (
        not isinstance(rules, (list, tuple))
        or len(rules) != 3
        or any(type(value) is not int or not 0 <= value < 2**30 for value in rules)
        or not rules[1] > rules[2] > 0
    ):
        raise ValueError("Invalid Whisper timestamp rules")
    return rules[0], rules[1], rules[2]


def apply_whisper_timestamp_rules(
    logits: torch.Tensor,
    history: torch.Tensor,
    positions: torch.Tensor,
    input_ids: torch.Tensor,
    rules: torch.Tensor,
) -> torch.Tensor:
    """Mask invalid next tokens using each row's committed decoder history."""
    import torch

    begin, first_timestamp, eos = rules.unbind(dim=1)
    active = begin >= 0
    final_timestamp = first_timestamp + WHISPER_TIMESTAMP_STEPS

    token_ids = torch.arange(logits.shape[1], device=logits.device)[None, :]
    is_timestamp = (token_ids >= first_timestamp[:, None]) & (
        token_ids <= final_timestamp[:, None]
    )
    position_ids = torch.arange(history.shape[1], device=history.device)[None, :]
    generated = (position_ids >= begin[:, None]) & (position_ids < positions[:, None])
    timestamp_history = (
        generated
        & (history >= first_timestamp[:, None])
        & (history <= final_timestamp[:, None])
    )
    previous_timestamp = torch.where(timestamp_history, history, 0).amax(dim=1)

    first_step = positions < begin
    last_is_timestamp = (
        ~first_step & (input_ids >= first_timestamp) & (input_ids <= final_timestamp)
    )
    previous_position = (positions - 1).clamp_min(0).long()[:, None]
    previous_token = history.gather(1, previous_position)[:, 0]
    penultimate_is_timestamp = (positions <= begin) | (
        (previous_token >= first_timestamp) & (previous_token <= final_timestamp)
    )
    closing_timestamp = last_is_timestamp & ~penultimate_is_timestamp
    previous_timestamp = torch.maximum(
        previous_timestamp, torch.where(last_is_timestamp, input_ids, 0)
    )
    minimum_timestamp = previous_timestamp + ~closing_timestamp

    invalid = (
        (token_ids == (first_timestamp - 1)[:, None])
        | (first_step[:, None] & ~is_timestamp)
        | ((last_is_timestamp & penultimate_is_timestamp)[:, None] & is_timestamp)
        | (closing_timestamp[:, None] & (token_ids < eos[:, None]))
        | (is_timestamp & (token_ids < minimum_timestamp[:, None]))
    )
    logits.masked_fill_(active[:, None] & invalid, -torch.inf)

    # The softmax normalization term cancels when comparing these two scores.
    timestamp_mass = logits.masked_fill(~is_timestamp, -torch.inf).logsumexp(dim=1)
    best_text = logits.masked_fill(is_timestamp, -torch.inf).amax(dim=1)
    force_timestamp = active & (timestamp_mass > best_text)
    return logits.masked_fill_(force_timestamp[:, None] & ~is_timestamp, -torch.inf)


class WhisperTimestampLogitsProcessor(LogitsProcessor):
    """Enforce timestamp order and pairing on Whisper segment responses."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        _request_rules(sampling_params)

    def __init__(
        self, vllm_config: VllmConfig, req_states: LogitsProcRequestState
    ) -> None:
        import torch

        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

        if vllm_config.speculative_config is not None:
            raise ValueError("Whisper timestamp decoding requires standard decoding")
        self.req_states = req_states
        self.rules = UvaBackedTensor((req_states.max_num_reqs, 3), torch.int32)
        self.rules.np[:, 0] = -1

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        rules = _request_rules(sampling_params)
        if (
            rules is not None
            and rules[1] + WHISPER_TIMESTAMP_STEPS >= self.req_states.vocab_size
        ):
            rules = None
        self.rules.np[req_idx] = rules if rules is not None else (-1, 0, 0)
        return rules is not None

    def apply_staged_writes(self) -> None:
        self.rules.copy_to_uva()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if not (self.rules.np[ctx.idx_mapping_np, 0] >= 0).any():
            return logits
        slots = ctx.expanded_idx_mapping.long()
        return apply_whisper_timestamp_rules(
            logits,
            self.req_states.all_token_ids.gpu.index_select(0, slots),
            ctx.pos,
            ctx.input_ids,
            self.rules.gpu.index_select(0, slots),
        )
