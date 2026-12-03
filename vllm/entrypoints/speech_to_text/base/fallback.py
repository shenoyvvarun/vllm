# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-chunk temperature fallback for Whisper transcription."""

import zlib
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from typing import NamedTuple

from vllm.engine.protocol import EngineClient
from vllm.inputs import EngineInput
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.outputs import RequestOutput
from vllm.sampling_params import SamplingParams

TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
COMPRESSION_RATIO_THRESHOLD = 1.35
LOGPROB_THRESHOLD = -1.0

logger = init_logger(__name__)


class FallbackOutput(NamedTuple):
    output: RequestOutput
    temperature: float


def compression_ratio(token_ids: Sequence[int], vocab_size: int) -> float:
    width = (vocab_size.bit_length() + 7) // 8
    raw = b"".join(token.to_bytes(width, "little") for token in token_ids)
    return len(raw) / len(zlib.compress(raw))


async def generate_with_temperature_fallback(
    engine: EngineClient,
    prompt: EngineInput,
    attempts: Sequence[SamplingParams],
    request_id: str,
    vocab_size: int,
    compression_threshold: float,
    logprob_threshold: float,
    *,
    lora_request: LoRARequest | None = None,
    trace_headers: Mapping[str, str] | None = None,
    data_parallel_rank: int | None = None,
) -> AsyncGenerator[FallbackOutput, None]:
    """Retry a complete chunk and yield only its selected hypothesis."""
    for index, params in enumerate(attempts):
        attempt_id = request_id if index == 0 else f"{request_id}-fallback-{index}"
        async with aclosing(
            engine.generate(
                prompt,
                params,
                attempt_id,
                lora_request=lora_request,
                trace_headers=trace_headers,
                data_parallel_rank=data_parallel_rank,
            )
        ) as generator:
            # FINAL_ONLY returns one result. Drain the iterator before retrying.
            output = await anext(generator)
            async for _ in generator:
                pass

        completion = output.outputs[0]
        tokens = completion.token_ids
        ratio = compression_ratio(tokens, vocab_size)
        avg_logprob = None
        reason = None
        if not tokens:
            reason = "empty"
        else:
            cumulative_logprob = completion.cumulative_logprob
            if cumulative_logprob is None:
                raise RuntimeError("Whisper temperature fallback requires logprobs")
            avg_logprob = cumulative_logprob / len(tokens)
            if ratio > compression_threshold:
                reason = "compression_ratio"
            elif avg_logprob < logprob_threshold:
                reason = "avg_logprob"

        retry = reason is not None and index + 1 < len(attempts)
        action = "retry" if retry else "accepted" if reason is None else "exhausted"
        logger.debug(
            "Whisper fallback chunk=%s attempt=%d temperature=%g action=%s "
            "reason=%s compression_ratio=%.6f avg_logprob=%s",
            request_id,
            index + 1,
            params.temperature,
            action,
            reason or "clean",
            ratio,
            avg_logprob,
        )
        if not retry:
            yield FallbackOutput(output, params.temperature)
            return
