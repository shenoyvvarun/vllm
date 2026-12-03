# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import time
from http import HTTPStatus
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, TypeAlias

from fastapi import HTTPException, UploadFile
from pydantic import (
    Field,
    field_validator,
    model_validator,
)

import vllm.envs as envs
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.serve.engine.protocol import OpenAIBaseModel, UsageInfo
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import (
    BeamSearchParams,
    RequestOutputKind,
    SamplingParams,
)
from vllm.utils import random_uuid

from ..base.protocol import _LONG_INFO, TranscriptionResponseFormat
from ..base.whisper_chunks import WhisperVadParameters

if TYPE_CHECKING:
    import numpy as np

    from vllm.config import ModelConfig, SpeechToTextConfig


FallbackTemperatures = Annotated[
    list[Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]],
    Field(min_length=1, max_length=6),
]


class TranscriptionResponseStreamChoice(OpenAIBaseModel):
    delta: DeltaMessage
    finish_reason: str | None = None
    stop_reason: int | str | None = None


class TranscriptionStreamResponse(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"trsc-{random_uuid()}")
    object: Literal["transcription.chunk"] = "transcription.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[TranscriptionResponseStreamChoice]
    usage: UsageInfo | None = Field(default=None)


class TranscriptionRequest(OpenAIBaseModel):
    # Ordered by official OpenAI API documentation
    # https://platform.openai.com/docs/api-reference/audio/createTranscription

    file: UploadFile
    """
    The audio file object (not file name) to transcribe, in one of these
    formats: flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, or webm.
    """

    model: str | None = None
    """ID of the model to use.
    """

    language: str | None = None
    """The language of the input audio.

    Supplying the input language in
    [ISO-639-1](https://en.wikipedia.org/wiki/List_of_ISO_639-1_codes) format
    will improve accuracy and latency.
    """

    hotwords: str | None = None
    """
    hotwords refers to a list of important words or phrases that the model
    should pay extra attention to during transcription.
    """

    prompt: str = Field(default="")
    """An optional text to guide the model's style or continue a previous audio
    segment.

    The [prompt](https://platform.openai.com/docs/guides/speech-to-text#prompting)
    should match the audio language.
    """

    condition_on_previous_text: bool = False
    """Keep audio chunks independent of previously transcribed text."""

    response_format: TranscriptionResponseFormat = Field(default="json")
    """
    The format of the output, in one of these options: `json`, `text`, `srt`,
    `verbose_json`, or `vtt`.
    """

    ## TODO (varun) : Support if set to 0, certain thresholds are met !!

    timestamp_granularities: list[Literal["word", "segment"]] = Field(
        alias="timestamp_granularities[]", default=[]
    )
    """The timestamp granularities to populate for this transcription.

    `response_format` must be set `verbose_json` to use timestamp granularities.
    Either or both of these options are supported: `word`, or `segment`. Note:
    There is no additional latency for segment timestamps, but generating word
    timestamps incurs additional latency.
    """

    word_timestamps: bool = False
    """Request word timestamps in verbose JSON."""

    hallucination_silence_threshold: float | None = Field(
        default=None, ge=0.0, allow_inf_nan=False
    )
    """Silence duration in seconds around suspected Whisper hallucinations."""

    no_speech_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    """Skip all-zero audio and Whisper chunks above this no-speech probability."""

    vad_filter: bool | None = None
    """Enable or disable Silero speech windows for Whisper transcription."""

    vad_parameters: WhisperVadParameters | None = None
    """Silero settings supplied as a JSON object in multipart form requests."""

    stream: bool | None = False
    """When set, it will enable output to be streamed in a similar fashion
    as the Chat Completion endpoint.
    """
    # --8<-- [start:transcription-extra-params]
    # Flattened stream option to simplify form data.
    stream_include_usage: bool | None = False
    stream_continuous_usage_stats: bool | None = False

    vllm_xargs: dict[str, str | int | float | list[str | int | float]] | None = Field(
        default=None,
        description=(
            "Additional request parameters with (list of) string or "
            "numeric values, used by custom extensions."
        ),
    )
    # --8<-- [end:transcription-extra-params]

    to_language: str | None = None
    """The language of the output audio we transcribe to.

    Please note that this is not currently used by supported models at this
    time, but it is a placeholder for future use, matching translation api.
    """

    # --8<-- [start:transcription-sampling-params]
    use_beam_search: bool = False
    """Whether or not beam search should be used."""

    n: int = 1
    """The number of beams to be used in beam search."""

    best_of: int | None = Field(default=None, ge=1, le=envs.VLLM_MAX_N_SEQUENCES)
    """Number of candidates to sample per Whisper chunk at positive temperatures."""

    length_penalty: float = 1.0
    """Length penalty to be used for beam search."""

    include_stop_str_in_output: bool = False
    """Whether to include the stop strings in output text."""

    temperature: float | FallbackTemperatures = 0.0
    """A sampling temperature or an increasing ladder for Whisper fallback."""

    compression_ratio_threshold: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    """Retry Whisper output when its token compression ratio exceeds this value."""

    log_prob_threshold: float | None = Field(default=None, le=0, allow_inf_nan=False)
    """Retry Whisper output when its mean token log probability is below this value."""

    watermarking: bool | None = None
    """Whether to apply the engine's configured watermark to this request."""

    top_p: float | None = None
    """Enables nucleus (top-p) sampling, where tokens are selected from the
    smallest possible set whose cumulative probability exceeds `p`.
    """

    top_k: int | None = Field(None, le=_LONG_INFO.max)
    """Limits sampling to the `k` most probable tokens at each step."""

    min_p: float | None = None
    """Filters out tokens with a probability lower than `min_p`, ensuring a
    minimum likelihood threshold during sampling.
    """

    seed: int | None = Field(None, ge=_LONG_INFO.min, le=_LONG_INFO.max)
    """The seed to use for sampling."""

    frequency_penalty: float | None = 0.0
    """The frequency penalty to use for sampling."""

    no_repeat_ngram_size: int | None = Field(default=None, ge=0, lt=2**31)
    """Block repeated token n-grams during decoding. Zero disables blocking."""

    repetition_penalty: float | None = None
    """The repetition penalty to use for sampling."""

    presence_penalty: float | None = 0.0
    """The presence penalty to use for sampling."""

    max_completion_tokens: int | None = None
    """The maximum number of tokens to generate."""
    # --8<-- [end:transcription-sampling-params]

    # Default sampling parameters for transcription requests.
    _DEFAULT_SAMPLING_PARAMS: ClassVar[dict] = {
        "repetition_penalty": 1.0,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
    }

    def build_stt_params(
        self,
        audio: "np.ndarray",
        stt_config: "SpeechToTextConfig",
        model_config: "ModelConfig",
        task_type: str,
    ) -> SpeechToTextParams:
        return SpeechToTextParams(
            audio=audio,
            stt_config=stt_config,
            model_config=model_config,
            language=self.language,
            task_type=task_type,
            request_prompt=self.prompt,
            to_language=self.to_language,
            hotwords=self.hotwords,
            extra_args=self.vllm_xargs,
        )

    def to_beam_search_params(
        self,
        default_max_tokens: int,
        default_sampling_params: dict | None = None,
    ) -> BeamSearchParams:
        if default_sampling_params is None:
            default_sampling_params = {}

        max_tokens = default_max_tokens
        n = self.n if self.n is not None else 1

        # NOTE: Temp 0 is a different fallback than completions
        if (temperature := self.initial_temperature) is None:
            temperature = default_sampling_params.get("temperature", 0)

        return BeamSearchParams(
            beam_width=n,
            max_tokens=max_tokens,
            temperature=temperature,
            watermarking=self.watermarking,
            length_penalty=self.length_penalty,
            include_stop_str_in_output=self.include_stop_str_in_output,
        )

    def to_sampling_params(
        self,
        default_max_tokens: int,
        default_sampling_params: dict | None = None,
        *,
        temperature: float | None = None,
    ) -> SamplingParams:
        max_tokens = default_max_tokens

        if default_sampling_params is None:
            default_sampling_params = {}

        # Default parameters
        if temperature is None:
            temperature = self.initial_temperature
        if temperature is None:
            temperature = default_sampling_params.get(
                "temperature", self._DEFAULT_SAMPLING_PARAMS["temperature"]
            )
        if (top_p := self.top_p) is None:
            top_p = default_sampling_params.get(
                "top_p", self._DEFAULT_SAMPLING_PARAMS["top_p"]
            )
        if (top_k := self.top_k) is None:
            top_k = default_sampling_params.get(
                "top_k", self._DEFAULT_SAMPLING_PARAMS["top_k"]
            )
        if (min_p := self.min_p) is None:
            min_p = default_sampling_params.get(
                "min_p", self._DEFAULT_SAMPLING_PARAMS["min_p"]
            )

        if (repetition_penalty := self.repetition_penalty) is None:
            repetition_penalty = default_sampling_params.get(
                "repetition_penalty",
                self._DEFAULT_SAMPLING_PARAMS["repetition_penalty"],
            )

        extra_args = self.vllm_xargs
        if self.no_repeat_ngram_size is not None:
            extra_args = (extra_args or {}) | {
                "no_repeat_ngram_size": self.no_repeat_ngram_size
            }

        return SamplingParams.from_optional(
            n=(self.best_of or 1) if temperature > 0 else 1,
            logprobs=0 if self.best_of is not None else None,
            temperature=temperature,
            watermarking=self.watermarking,
            max_tokens=max_tokens,
            seed=self.seed,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            frequency_penalty=self.frequency_penalty,
            repetition_penalty=repetition_penalty,
            presence_penalty=self.presence_penalty,
            output_kind=RequestOutputKind.DELTA
            if self.stream
            else RequestOutputKind.FINAL_ONLY,
            extra_args=extra_args,
            skip_clone=True,  # Created fresh per request, safe to skip clone
        )

    @property
    def initial_temperature(self) -> float:
        if isinstance(self.temperature, list):
            return self.temperature[0]
        return self.temperature

    @field_validator("condition_on_previous_text")
    @classmethod
    def validate_condition_on_previous_text(cls, value: bool) -> bool:
        if value:
            raise VLLMValidationError(
                "condition_on_previous_text=true is unsupported. "
                "Use false to transcribe chunks independently.",
                parameter="condition_on_previous_text",
            )
        return value

    @model_validator(mode="after")
    def validate_best_of_seed(self) -> "TranscriptionRequest":
        if (
            self.best_of is not None
            and self.seed is not None
            and self.seed > _LONG_INFO.max - (self.best_of - 1)
        ):
            raise VLLMValidationError(
                "seed plus best_of - 1 must fit in a signed 64-bit integer",
                parameter="seed",
            )
        return self

    @field_validator("temperature", mode="before")
    @classmethod
    def parse_temperature(cls, value):
        if isinstance(value, str) and value.lstrip().startswith("["):
            return json.loads(value)
        return value

    @field_validator("temperature")
    @classmethod
    def validate_temperature_ladder(cls, value):
        if isinstance(value, list) and any(
            left >= right for left, right in zip(value, value[1:])
        ):
            raise ValueError("temperature ladder must be strictly increasing")
        return value

    @field_validator("vad_parameters", mode="before")
    @classmethod
    def parse_vad_parameters(cls, value):
        return json.loads(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_vad_filter(self) -> "TranscriptionRequest":
        if self.vad_filter is False and self.vad_parameters is not None:
            raise VLLMValidationError(
                "vad_parameters require vad_filter to be enabled",
                parameter="vad_parameters",
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def validate_transcription_request(cls, data):
        if not isinstance(data, dict):
            return data
        if isinstance(data.get("file"), str):
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail="Expected 'file' to be a file-like object, not 'str'.",
            )

        stream_opts = ["stream_include_usage", "stream_continuous_usage_stats"]
        stream = data.get("stream", False)
        if any(bool(data.get(so, False)) for so in stream_opts) and not stream:
            # Find which specific stream option was set
            invalid_param = next(
                (so for so in stream_opts if data.get(so, False)),
                "stream_include_usage",
            )
            raise VLLMValidationError(
                "Stream options can only be defined when `stream=True`.",
                parameter=invalid_param,
            )

        # Parse vllm_xargs from JSON string (form data sends it as a string)
        xargs = data.get("vllm_xargs")
        if isinstance(xargs, str):
            try:
                data["vllm_xargs"] = json.loads(xargs)
            except json.JSONDecodeError as e:
                raise VLLMValidationError(
                    f"Failed to parse vllm_xargs. Must be valid JSON: {e}",
                    parameter="vllm_xargs",
                ) from e

        return data


# Transcription response objects
class TranscriptionUsageAudio(OpenAIBaseModel):
    type: Literal["duration"] = "duration"
    seconds: int


class TranscriptionResponse(OpenAIBaseModel):
    text: str
    """The transcribed text."""
    usage: TranscriptionUsageAudio


class TranscriptionWord(OpenAIBaseModel):
    end: float
    """End time of the word in seconds."""

    start: float
    """Start time of the word in seconds."""

    word: str
    """The text content of the word."""


class TranscriptionSegment(OpenAIBaseModel):
    id: int
    """Unique identifier of the segment."""

    avg_logprob: float
    """Average logprob of the segment.

    If the value is lower than -1, consider the logprobs failed.
    """

    compression_ratio: float
    """Compression ratio of the segment.

    If the value is greater than 2.4, consider the compression failed.
    """

    end: float
    """End time of the segment in seconds."""

    no_speech_prob: float | None = None
    """Whisper's no-speech probability for the audio chunk containing this segment."""

    seek: int
    """Seek offset of the segment."""

    start: float
    """Start time of the segment in seconds."""

    temperature: float
    """Temperature parameter used for generating the segment."""

    text: str
    """Text content of the segment."""

    tokens: list[int]
    """Array of token IDs for the text content."""


class TranscriptionResponseVerbose(OpenAIBaseModel):
    duration: float
    """The duration of the input audio."""

    language: str
    """The language of the input audio."""

    text: str
    """The transcribed text."""

    segments: list[TranscriptionSegment] | None = None
    """Segments of the transcribed text and their corresponding details."""

    words: list[TranscriptionWord] | None = None
    """Extracted words and their corresponding timestamps."""


class TranscriptionDiarizedSegment(OpenAIBaseModel):
    """A speaker-attributed transcription segment."""

    type: Literal["transcript.text.segment"] = "transcript.text.segment"
    id: str
    start: float
    end: float
    text: str
    speaker: str


class TranscriptionResponseDiarized(OpenAIBaseModel):
    """OpenAI-compatible diarized transcription response."""

    task: Literal["transcribe"] = "transcribe"
    duration: float
    text: str
    segments: list[TranscriptionDiarizedSegment]
    usage: TranscriptionUsageAudio


class TranscriptionUsageTokens(OpenAIBaseModel):
    type: Literal["tokens"] = "tokens"
    input_tokens: int
    output_tokens: int
    total_tokens: int


class TranscriptionTextDeltaEvent(OpenAIBaseModel):
    """Text added to a streamed diarized transcription."""

    type: Literal["transcript.text.delta"] = "transcript.text.delta"
    delta: str
    segment_id: str


class TranscriptionTextDoneEvent(OpenAIBaseModel):
    """Last event of a streamed `diarized_json` transcription."""

    type: Literal["transcript.text.done"] = "transcript.text.done"
    text: str
    usage: TranscriptionUsageTokens


TranscriptionResponseVariant: TypeAlias = (
    TranscriptionResponse | TranscriptionResponseVerbose | TranscriptionResponseDiarized
)
