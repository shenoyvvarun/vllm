# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import io
import math
import os
import time
import zlib
from collections.abc import AsyncGenerator, Callable, Sequence, Set
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, TypeVar, cast

import numpy as np
from fastapi import Request
from transformers import PreTrainedTokenizerBase

import vllm.envs as envs
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
    RequestResponseMetadata,
)
from vllm.entrypoints.generate.base.serving import GenerateBaseServing
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo
from vllm.entrypoints.serve.engine.types import SpeechToTextRequest
from vllm.entrypoints.serve.utils.api_utils import get_max_tokens
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.exceptions import VLLMValidationError
from vllm.inputs import EncoderDecoderInput, EngineInput
from vllm.logger import init_logger
from vllm.logprobs import FlatLogprobs, Logprob
from vllm.model_executor.models import SupportsTranscription
from vllm.model_executor.models.ming_v3_asr_logits_processor import (
    NoRepeatNGramLogitsProcessor,
)
from vllm.model_executor.models.whisper_timestamp_logits_processor import (
    # The serving code writes settings under the key the sampler reads.
    WHISPER_TIMESTAMP_RULES_KEY,
    # The parser and sampler agree on the model's timestamp range.
    WHISPER_TIMESTAMP_STEPS,
    # The configured class also acts as the operator's opt-in.
    WhisperTimestampLogitsProcessor,
)
from vllm.multimodal.audio import AudioResampler, get_audio_duration, split_audio
from vllm.multimodal.media.audio import load_audio
from vllm.outputs import RequestOutput
from vllm.renderers.inputs import DictPrompt, EncoderDecoderDictPrompt
from vllm.renderers.inputs.preprocess import parse_enc_dec_prompt, parse_model_prompt
from vllm.sampling_params import BeamSearchParams, SamplingParams
from vllm.tokenizers import get_tokenizer
from vllm.utils.async_utils import make_async_with_semaphore, merge_async_iterators

from ..transcription.protocol import (
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionResponseDiarized,
    TranscriptionResponseStreamChoice,
    TranscriptionResponseVerbose,
    TranscriptionSegment,
    TranscriptionStreamResponse,
    TranscriptionWord,
)
from ..translation.protocol import (
    TranslationResponse,
    TranslationResponseStreamChoice,
    TranslationResponseVerbose,
    TranslationSegment,
    TranslationStreamResponse,
)
from .fallback import (
    COMPRESSION_RATIO_THRESHOLD,
    LOGPROB_THRESHOLD,
    TEMPERATURES,
    FallbackOutput,
    generate_with_temperature_fallback,
    select_whisper_candidate,
)

# Keep speech detection and the timing metadata in a Whisper-specific helper.
from .whisper_chunks import ChunkTiming, WhisperVadParameters, split_whisper_speech

if TYPE_CHECKING:
    from .whisper_word_alignment import WhisperWordAligner

SpeechToTextResponse: TypeAlias = (
    TranscriptionResponse | TranslationResponse | TranscriptionResponseDiarized
)
SpeechToTextResponseVerbose: TypeAlias = (
    TranscriptionResponseVerbose | TranslationResponseVerbose
)
SpeechToTextSegment: TypeAlias = TranscriptionSegment | TranslationSegment
T = TypeVar("T", bound=SpeechToTextResponse)
V = TypeVar("V", bound=SpeechToTextResponseVerbose)
S = TypeVar("S", bound=SpeechToTextSegment)


ResponseType: TypeAlias = (
    TranscriptionResponse
    | TranslationResponse
    | TranscriptionResponseVerbose
    | TranscriptionResponseDiarized
    | TranslationResponseVerbose
)

logger = init_logger(__name__)


def asr_inter_chunk_separator(
    language: str | None, no_space_languages: Set[str]
) -> str:
    """Space to insert between ASR text chunks for streaming and non-streaming join.

    Languages in `no_space_languages` (e.g. Chinese, Japanese) use an empty
    separator; others use a single ASCII space.
    """
    return "" if language and language.lower() in no_space_languages else " "


class SpeechToTextBaseServing(GenerateBaseServing):
    """Base class for speech-to-text operations like transcription and
    translation."""

    def __init__(
        self,
        engine_client: EngineClient,
        models: OpenAIServingModels,
        *,
        request_logger: RequestLogger | None,
        return_tokens_as_token_ids: bool = False,
        task_type: Literal["transcribe", "translate"] = "transcribe",
        enable_force_include_usage: bool = False,
    ):
        super().__init__(
            engine_client=engine_client,
            models=models,
            request_logger=request_logger,
            return_tokens_as_token_ids=return_tokens_as_token_ids,
        )

        self.default_sampling_params = self.model_config.get_diff_sampling_param()
        self.task_type: Final = task_type

        self.asr_config = self.model_cls.get_speech_to_text_config(
            self.model_config, task_type
        )
        self.streaming_post_processor_cls = (
            self.model_cls.get_streaming_post_processor_cls()
        )

        self.enable_force_include_usage = enable_force_include_usage

        self.max_audio_decode_duration_s: int = envs.VLLM_MAX_AUDIO_DECODE_DURATION_S
        self.max_audio_decode_bytes: int = envs.VLLM_MAX_AUDIO_DECODE_BYTES
        if self.model_cls.supports_segment_timestamp:
            self.tokenizer = cast(
                PreTrainedTokenizerBase,
                get_tokenizer(
                    tokenizer_name=self.model_config.tokenizer,
                    tokenizer_mode=self.model_config.tokenizer_mode,
                ),
            )

        if self.default_sampling_params:
            logger.info(
                "Overwriting default completion sampling param with: %s",
                self.default_sampling_params,
            )

        # setup preprocess resources
        # we keep separate thread pool for frontend preprocessing instead
        # of reusing the one from Renderer which showed lower throughput
        # https://github.com/vllm-project/vllm/pull/44612#issuecomment-4662757781
        num_audio_preprocess_workers = envs.VLLM_MAX_AUDIO_PREPROCESS_WORKERS
        self._preprocess_executor = ThreadPoolExecutor(
            max_workers=num_audio_preprocess_workers,
            thread_name_prefix="stt-preprocess",
        )
        self._decode_and_chunk_speech_async = make_async_with_semaphore(
            self._decode_and_chunk_speech, executor=self._preprocess_executor
        )

    @cached_property
    def model_cls(self) -> type[SupportsTranscription]:
        from vllm.model_executor.model_loader import get_model_cls

        model_cls = get_model_cls(self.model_config)
        return cast(type[SupportsTranscription], model_cls)

    def shutdown(self) -> None:
        self._preprocess_executor.shutdown(wait=False)
        if executor := self.__dict__.get("_whisper_alignment_executor"):
            executor.shutdown(wait=False, cancel_futures=True)

    @cached_property
    def _whisper_alignment_executor(self) -> ThreadPoolExecutor:
        return ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper-align")

    @cached_property
    def _whisper_word_aligner(self) -> "WhisperWordAligner":
        from .whisper_word_alignment import WhisperWordAligner

        return WhisperWordAligner(self.model_config.model, self.model_config.revision)

    def _align_whisper_words(
        self,
        audio: list[np.ndarray],
        segments: list[list[SpeechToTextSegment]],
        timings: list[ChunkTiming],
        language: str,
        silence_threshold: float | None,
    ) -> tuple[list[list[SpeechToTextSegment]], list[TranscriptionWord]]:
        from .whisper_word_alignment import find_hallucinations_in_silence

        segment_parts: list[list[SpeechToTextSegment]] = []
        words: list[TranscriptionWord] = []
        for chunk, chunk_segments, timing in zip(audio, segments, timings, strict=True):
            tokens = [segment.tokens for segment in chunk_segments]
            alignments = (
                self._whisper_word_aligner.words(
                    chunk,
                    tokens,
                    timing,
                    language,
                    score_words=silence_threshold is not None,
                )
                if any(tokens) and np.any(chunk)
                else [[] for _ in chunk_segments]
            )
            rejected = (
                find_hallucinations_in_silence(
                    chunk,
                    int(self.asr_config.sample_rate),
                    timing,
                    [(segment.start, segment.end) for segment in chunk_segments],
                    alignments,
                    silence_threshold,
                )
                if silence_threshold is not None
                else [False] * len(chunk_segments)
            )
            kept_segments = []
            for segment, aligned, reject in zip(
                chunk_segments, alignments, rejected, strict=True
            ):
                if not reject:
                    kept_segments.append(segment)
                    words.extend(word.timestamp for word in aligned)
            segment_parts.append(kept_segments)
        return segment_parts, words

    @property
    def _is_whisper(self) -> bool:
        return getattr(self.model_config.hf_config, "model_type", None) == "whisper"

    # The model and its configured processors stay fixed for this server.
    @cached_property
    def _whisper_timestamp_processor_enabled(self) -> bool:
        # vLLM accepts either a processor class or its module-and-class string.
        processor = WhisperTimestampLogitsProcessor
        name = f"{processor.__module__}:{processor.__name__}"
        # Treat an unset processor list as empty.
        configured = self.model_config.logits_processors or ()
        # Require the Whisper tokenizer and an explicit processor registration.
        return self._is_whisper and (name in configured or processor in configured)

    @cached_property
    def _no_repeat_ngram_processor_enabled(self) -> bool:
        processor = NoRepeatNGramLogitsProcessor
        name = f"{processor.__module__}:{processor.__name__}"
        configured = self.model_config.logits_processors or ()
        return name in configured or processor in configured

    def _use_whisper_speech_windows(self, request: SpeechToTextRequest) -> bool:
        if isinstance(request, TranscriptionRequest):
            if request.vad_filter is not None:
                return request.vad_filter
            if request.vad_parameters is not None:
                return True

        return (
            (
                request.response_format == "verbose_json"
                or (
                    self.task_type == "transcribe"
                    and request.response_format == "json"
                    and bool(request.prompt.strip())
                )
            )
            and not request.use_beam_search
            and self._whisper_timestamp_processor_enabled
        )

    def _use_whisper_timestamps(self, request: SpeechToTextRequest) -> bool:
        return (
            request.response_format == "verbose_json"
            and not request.use_beam_search
            and self._whisper_timestamp_processor_enabled
        )

    def _decode_and_chunk_speech(
        self,
        audio_data: bytes,
        # Select detection-based windows only for the experimental Whisper path.
        speech_aware: bool = False,
        vad_parameters: WhisperVadParameters | None = None,
    ) -> tuple[list[np.ndarray], float, list[ChunkTiming] | None]:
        # Decode audio bytes.  For container formats (MP4, M4A, WebM) that
        # soundfile cannot detect from a BytesIO stream, _load_audio_bytes
        # transparently falls back to ffmpeg via an in-memory fd.
        # NOTE resample to model SR here for efficiency. This is also a
        # pre-requisite for chunking, as it assumes Whisper SR.
        try:
            resample_method = self.asr_config.audio_resample_method
            with io.BytesIO(audio_data) as buf:
                y, sr = load_audio(
                    buf,
                    sr=None if resample_method else self.asr_config.sample_rate,
                    mono=True,
                    max_duration_s=self.max_audio_decode_duration_s,
                    max_decode_bytes=self.max_audio_decode_bytes,
                )
            if resample_method:
                y = AudioResampler(
                    target_sr=self.asr_config.sample_rate, method=resample_method
                ).resample(y, orig_sr=sr)
                sr = self.asr_config.sample_rate
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Invalid or unsupported audio file.") from exc

        duration = get_audio_duration(y=y, sr=sr)
        max_clip_s = self.asr_config.max_audio_clip_s
        do_split_audio = self.asr_config.allow_audio_chunking and (
            max_clip_s is not None and duration > max_clip_s
        )

        # An explicit request applies Silero even within one model window.
        if (
            speech_aware
            and max_clip_s is not None
            and (do_split_audio or vad_parameters is not None)
        ):
            # Produce bounded speech windows with offsets from the original audio.
            speech_chunks = split_whisper_speech(y, int(sr), max_clip_s, vad_parameters)
            if speech_chunks:
                return (
                    # Send only the audio slices to the request renderer.
                    [chunk for chunk, _ in speech_chunks],
                    # Usage and response duration still describe the whole upload.
                    duration,
                    # Keep the timings in the same order as the slices.
                    [timing for _, timing in speech_chunks],
                )

        if not do_split_audio:
            # An audio file that fits in one window starts at recording time zero.
            return [y], duration, None

        # Use the existing energy-based splitter when no speech windows are used.
        assert max_clip_s is not None
        assert self.asr_config.min_energy_split_window_size is not None
        chunks = split_audio(
            audio_data=y,
            sample_rate=int(sr),
            max_clip_duration_s=max_clip_s,
            overlap_duration_s=self.asr_config.overlap_chunk_second,
            min_energy_window_size=self.asr_config.min_energy_split_window_size,
        )
        # None tells preprocessing to reconstruct offsets from chunk lengths.
        return chunks, duration, None

    async def _detect_language(
        self,
        audio_chunk: np.ndarray,
        request_id: str,
        data_parallel_rank: int | None = None,
    ) -> str:
        """Auto-detect the spoken language from an audio chunk.

        Delegates prompt construction and output parsing to the model class
        via `get_language_detection_prompt` and
        `parse_language_detection_output`.
        """
        prompt = self.model_cls.get_language_detection_prompt(
            audio_chunk,
            self.asr_config,
        )
        allowed_token_ids = self.model_cls.get_language_token_ids(
            self.tokenizer,
        )
        sampling_params = SamplingParams(
            max_tokens=1,
            temperature=0.0,
            allowed_token_ids=allowed_token_ids,
            watermarking=False,
        )

        result_generator = self.engine_client.generate(
            prompt,
            sampling_params,
            request_id,
            data_parallel_rank=data_parallel_rank,
        )

        try:
            final_output: RequestOutput
            async for final_output in result_generator:
                if final_output.finished:
                    break
        except asyncio.CancelledError:
            await asyncio.gather(
                self.engine_client.abort(request_id),
                return_exceptions=True,
            )
            raise

        token_ids = list(final_output.outputs[0].token_ids)
        lang = self.model_cls.parse_language_detection_output(
            token_ids,
            self.tokenizer,
        )

        logger.info("Auto-detected language: '%s'", lang)
        return lang

    async def _preprocess_speech_to_text(
        self,
        request: SpeechToTextRequest,
        audio_data: bytes,
        request_id: str,
        data_parallel_rank: int | None = None,
        metadata_audio: list[np.ndarray] | None = None,
    ) -> tuple[list[EngineInput], float, list[ChunkTiming]]:
        # Validate request
        request.language = self.model_cls.validate_language(request.language)
        request.to_language = (
            self.model_cls.validate_language(request.to_language)
            if request.to_language
            else None
        )

        # Run cpu intensive preprocess step in a separate thread pool executor.
        speech_aware = self._use_whisper_speech_windows(request)
        vad_parameters = None
        if isinstance(request, TranscriptionRequest) and (
            request.vad_filter is True or request.vad_parameters is not None
        ):
            vad_parameters = request.vad_parameters or WhisperVadParameters()
        chunks, duration, timings = await self._decode_and_chunk_speech_async(
            audio_data, speech_aware, vad_parameters
        )
        if metadata_audio is not None:
            metadata_audio.extend(chunks)
        if timings is None:
            # Ordinary chunks cover the recording consecutively from time zero.
            timings = [ChunkTiming(0.0)]
            # Each chunk except the last supplies the next chunk's start.
            for chunk in chunks[:-1]:
                offset = timings[-1].audio_offset
                # Advance by the actual samples in this chunk, converted to seconds.
                timings.append(
                    ChunkTiming(offset + chunk.shape[-1] / self.asr_config.sample_rate)
                )

        if request.language is None and getattr(
            self.model_cls, "supports_explicit_language_detection", False
        ):
            # Auto-detect language from the first chunk.
            request.language = await self._detect_language(
                chunks[0],
                f"{request_id}-lang_detect",
                data_parallel_rank=data_parallel_rank,
            )

        parsed_prompts: list[DictPrompt] = []
        whisper_timestamps = self._use_whisper_timestamps(request)
        for chunk in chunks:
            stt_params = request.build_stt_params(
                audio=chunk,
                stt_config=self.asr_config,
                model_config=self.model_config,
                task_type=self.task_type,
            )
            prompt = self.model_cls.get_generation_prompt(stt_params)

            parsed_prompt: DictPrompt
            if request.response_format == "verbose_json":
                parsed_prompt = parse_enc_dec_prompt(prompt)
                # Let active requests generate their own first timestamp token.
                parsed_prompt = self._preprocess_verbose_prompt(
                    parsed_prompt, whisper_timestamps=whisper_timestamps
                )
            else:
                parsed_prompt = parse_model_prompt(self.model_config, prompt)

            parsed_prompts.append(parsed_prompt)

        engine_inputs = await self.renderer.render_cmpl_async(parsed_prompts)

        # Carry the timeline for each engine input into the response formatter.
        return engine_inputs, duration, timings

    # The default preserves the existing verbose prompt for other requests.
    def _preprocess_verbose_prompt(
        self, prompt: EncoderDecoderDictPrompt, whisper_timestamps: bool = False
    ):
        dec_prompt = prompt["decoder_prompt"]

        if not (isinstance(dec_prompt, dict) and "prompt" in dec_prompt):
            raise VLLMValidationError(
                "Expected decoder_prompt to contain text",
                parameter="decoder_prompt",
                value=type(dec_prompt).__name__,
            )

        # Opted-in requests let the processor pick a start. The legacy path seeds it.
        dec_prompt["prompt"] = dec_prompt["prompt"].replace(
            "<|notimestamps|>", "" if whisper_timestamps else "<|0.00|>"
        )

        return prompt

    @staticmethod
    def _get_decoder_prompt_len(engine_inputs: list[EngineInput]) -> int:
        """Get the length of the decoder prompt. Currently we need to offset
        by the decoder prompt length when running beam search because the mm
        encoder is not currently cached and runs on decode calls; because of
        this, we need to make sure the redundant encoder calls won't exceed
        the context :(

        FIXME (Alex) - this will be removed in the very near future once the
        encoder/decoder caching is implemented.
        """
        input_len = 0
        assert len(engine_inputs) > 0
        first_input = engine_inputs[0]

        if first_input.get("type") == "enc_dec":
            first_input = cast(EncoderDecoderInput, first_input)
            input_len = len(first_input["decoder_prompt"]["prompt_token_ids"])

        return input_len

    def _get_verbose_segments(
        self,
        tokens: tuple,
        log_probs: FlatLogprobs | list[dict[int, Logprob]],
        temperature: float,
        segment_class: type[SpeechToTextSegment],
        # The audio offset and optional detected onset for this engine output.
        timing: ChunkTiming,
        # Indicates whether the first timestamp was generated by the sampler.
        whisper_timestamps: bool = False,
    ) -> list[SpeechToTextSegment]:
        """Convert tokens to verbose segments.

        This method expects the model to produce
        timestamps as tokens (similar to Whisper).
        If the tokens do not include timestamp information,
        the segments may not be generated correctly.

        """
        BASE_OFFSET = 0.02
        init_token = self.tokenizer.encode("<|0.00|>", add_special_tokens=False)[0]
        # Drop the terminal marker so the parser sees only segment content.
        if tokens and tokens[-1] == self.tokenizer.eos_token_id:
            tokens = tokens[:-1]
        # There can be no segment if the decoder supplied no content.
        if not tokens:
            return []

        # Use the first model token only if it lies in Whisper's timestamp range.
        generated_start = whisper_timestamps and (
            init_token <= tokens[0] <= init_token + WHISPER_TIMESTAMP_STEPS
        )
        # Count any inserted token so later log probabilities stay aligned.
        prefix_length = 0 if generated_start else 1
        # Adding a second opening marker would create an empty first segment.
        tokens_with_start = tokens if generated_start else (init_token,) + tokens
        # A single timestamp alone cannot mark both boundaries.
        if len(tokens_with_start) < 2:
            return []
        segments: list[SpeechToTextSegment] = []
        last_timestamp_start = 0

        if tokens_with_start[-2] < init_token and tokens_with_start[-1] >= init_token:
            tokens_with_start = tokens_with_start + (tokens_with_start[-1],)
        avg_logprob = 0.0
        for idx in range(1, len(tokens_with_start)):
            # Timestamp tokens (e.g., <|0.00|>) are assumed to be sorted.
            # If the ordering is violated, this slicing may produce incorrect results.
            token = tokens_with_start[idx]
            if token >= init_token and tokens_with_start[idx - 1] >= init_token:
                sliced_timestamp_tokens = tokens_with_start[last_timestamp_start:idx]
                start_timestamp = sliced_timestamp_tokens[0] - init_token
                end_timestamp = sliced_timestamp_tokens[-1] - init_token
                text = self.tokenizer.decode(sliced_timestamp_tokens[1:-1])
                text_bytes = text.encode("utf-8")
                # Rebase Whisper's end token onto the original audio timeline.
                end = timing.audio_offset + BASE_OFFSET * end_timestamp

                casting_segment = cast(
                    SpeechToTextSegment,
                    segment_class(
                        id=len(segments),
                        # Keep the chunk location separate from the speech boundary.
                        seek=int(timing.audio_offset),
                        # Move a start in padding forward to the detected onset.
                        start=timing.segment_start(BASE_OFFSET * start_timestamp, end),
                        # Preserve the end time inferred by Whisper.
                        end=end,
                        temperature=temperature,
                        text=text,
                        # The compression ratio measures
                        # how compressible the generated text is.
                        # A higher ratio indicates more repetitive content,
                        # which is a strong sign of hallucination in outputs.
                        compression_ratio=len(text_bytes)
                        / len(zlib.compress(text_bytes)),
                        tokens=sliced_timestamp_tokens[1:-1],
                        avg_logprob=avg_logprob / (idx - last_timestamp_start),
                    ),
                )
                segments.append(casting_segment)
                last_timestamp_start = idx
                avg_logprob = 0
            else:
                # A synthetic prefix has no entry in the decoder's log probabilities.
                avg_logprob += log_probs[idx - prefix_length][token].logprob
        return segments

    async def _create_speech_to_text(
        self,
        audio_data: bytes,
        request: SpeechToTextRequest,
        raw_request: Request,
        response_class: type[ResponseType],
        stream_generator_method: Callable[..., AsyncGenerator[str, None]],
    ) -> T | V | AsyncGenerator[str, None] | ErrorResponse:
        """Base method for speech-to-text operations like transcription and
        translation."""
        if request.stream and request.use_beam_search:
            return self.create_error_response(
                "Streaming is not currently supported with beam search"
            )
        if isinstance(request, TranscriptionRequest) and request.no_repeat_ngram_size:
            if request.use_beam_search:
                return self.create_error_response(
                    "no_repeat_ngram_size requires standard sampling.",
                    param="no_repeat_ngram_size",
                )
            if not self._no_repeat_ngram_processor_enabled:
                return self.create_error_response(
                    "no_repeat_ngram_size requires the server to register "
                    "NoRepeatNGramLogitsProcessor.",
                    param="no_repeat_ngram_size",
                )

        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            return error_check_ret

        if not request.model:
            request.model = self.models.model_name()

        self._preflight()

        if request.response_format not in [
            "text",
            "json",
            "verbose_json",
            "diarized_json",
        ]:
            return self.create_error_response(
                "Currently only support response_format: "
                "`text`, `json`, `verbose_json` or `diarized_json`"
            )

        if (
            request.response_format == "verbose_json"
            and not self.model_cls.supports_segment_timestamp
        ):
            return self.create_error_response(
                f"Currently do not support verbose_json for {request.model}"
            )

        if (
            request.response_format == "diarized_json"
            and not self.model_cls.supports_diarized_transcription
        ):
            return self.create_error_response(
                f"Currently do not support diarized_json for {request.model}"
            )

        if request.response_format == "verbose_json" and request.stream:
            return self.create_error_response(
                "verbose_json format doesn't support streaming case"
            )

        temperatures: Sequence[float] = ()
        compression_threshold = COMPRESSION_RATIO_THRESHOLD
        logprob_threshold = LOGPROB_THRESHOLD
        best_of = None
        if isinstance(request, TranscriptionRequest):
            best_of = request.best_of
            if best_of is not None and (
                not self._is_whisper
                or request.stream
                or request.use_beam_search
                or request.response_format == "diarized_json"
            ):
                return self.create_error_response(
                    "best_of requires non-streaming Whisper transcription "
                    "without beam search.",
                    param="best_of",
                )
            if (
                request.vad_filter is not None or request.vad_parameters is not None
            ) and not self._is_whisper:
                return self.create_error_response(
                    "Silero VAD controls require a Whisper transcription model",
                    param="vad_filter",
                )
            if (request.vad_filter is True or request.vad_parameters is not None) and (
                request.use_beam_search
                or not self.asr_config.allow_audio_chunking
                or self.asr_config.max_audio_clip_s is None
            ):
                return self.create_error_response(
                    "Silero VAD requires audio chunking and standard sampling",
                    param="vad_filter",
                )
            requested_ladder = isinstance(request.temperature, list)
            custom_thresholds = (
                request.compression_ratio_threshold is not None
                or request.log_prob_threshold is not None
            )
            eligible = (
                self._is_whisper
                and not request.stream
                and not request.use_beam_search
                and request.response_format != "diarized_json"
                and (requested_ladder or request.temperature == 0)
            )
            if eligible:
                temperatures = (
                    request.temperature
                    if isinstance(request.temperature, list)
                    else TEMPERATURES
                )
                if request.compression_ratio_threshold is not None:
                    compression_threshold = request.compression_ratio_threshold
                if request.log_prob_threshold is not None:
                    logprob_threshold = request.log_prob_threshold
            elif requested_ladder or custom_thresholds:
                return self.create_error_response(
                    "Whisper temperature fallback requires non-streaming "
                    "transcription without beam search and a zero temperature "
                    "or a temperature ladder."
                )
            if (
                best_of is not None
                and best_of > 1
                and not any(
                    t > 0 for t in temperatures or (request.initial_temperature,)
                )
            ):
                return self.create_error_response(
                    "best_of above 1 requires a positive sampling temperature.",
                    param="best_of",
                )

        request_id = f"{self.task_type}-{self._base_request_id(raw_request)}"

        request_metadata = RequestResponseMetadata(request_id=request_id)
        if raw_request:
            raw_request.state.request_metadata = request_metadata

        lora_request = self._maybe_get_adapters(request)
        whisper_timestamps = self._use_whisper_timestamps(request)
        whisper_metadata = (
            whisper_timestamps
            and lora_request is None
            and isinstance(request, TranscriptionRequest)
            and os.getenv("VLLM_WHISPER_EXTENDED_METADATA") == "1"
        )
        align_words = False
        no_speech_threshold = None
        hallucination_silence_threshold = None
        if isinstance(request, TranscriptionRequest):
            align_words = (
                request.word_timestamps or "word" in request.timestamp_granularities
            )
            no_speech_threshold = request.no_speech_threshold
            hallucination_silence_threshold = request.hallucination_silence_threshold
            if hallucination_silence_threshold is not None and (
                not align_words or not whisper_metadata
            ):
                return self.create_error_response(
                    "hallucination_silence_threshold requires Whisper word timestamps "
                    "with verbose_json, the timestamp processor, and "
                    "VLLM_WHISPER_EXTENDED_METADATA=1 without beam search or LoRA.",
                    param="hallucination_silence_threshold",
                )
            if (
                align_words or no_speech_threshold is not None
            ) and not whisper_metadata:
                return self.create_error_response(
                    "Whisper word timestamps and no-speech threshold require "
                    "verbose_json, the timestamp processor, and "
                    "VLLM_WHISPER_EXTENDED_METADATA=1 without beam search or LoRA."
                )
        metadata_audio: list[np.ndarray] | None = (
            [] if align_words or no_speech_threshold is not None else None
        )

        data_parallel_rank = self._get_data_parallel_rank(raw_request)

        (
            engine_inputs,
            duration_s,
            # Match each engine input with its position on the original recording.
            chunk_timings,
        ) = await self._preprocess_speech_to_text(
            request=request,
            audio_data=audio_data,
            request_id=request_id,
            data_parallel_rank=data_parallel_rank,
            metadata_audio=metadata_audio,
        )

        # Schedule the request and get the result generator.
        max_model_len = self.model_config.max_model_len
        list_result_generator: list[
            AsyncGenerator[RequestOutput | FallbackOutput, None]
        ] = []

        input_len = (
            SpeechToTextBaseServing._get_decoder_prompt_len(engine_inputs)
            if request.use_beam_search
            else 0
        )

        # Unlike most decoder-only models, whisper generation length is not
        # constrained by the size of the input audio, which is mapped to a
        # fixed-size log-mel-spectogram. Still, allow for fewer tokens to be
        # generated by respecting the extra completion tokens arg.
        # A checkpoint's default output limit is for a chunk, not a whole recording
        is_chunked = self.asr_config.max_audio_clip_s is not None
        max_tokens = get_max_tokens(
            max_model_len,
            request.max_completion_tokens,
            input_len,
            self.default_sampling_params if is_chunked else {},
        )

        if request.use_beam_search:
            sampling_params = request.to_beam_search_params(
                max_tokens, self.default_sampling_params
            )
        else:
            sampling_params = request.to_sampling_params(
                max_tokens,
                self.default_sampling_params,
            )

        if request.response_format == "verbose_json":
            sampling_params.logprobs = 1
        # Add private sampler settings only for an eligible request.
        if whisper_timestamps:
            # The opt-in check excludes beam search, which uses a different type.
            assert isinstance(sampling_params, SamplingParams)
            # Derive the timestamp base ID from this model's tokenizer.
            timestamp_ids = self.tokenizer.encode("<|0.00|>", add_special_tokens=False)
            # The rules require a single zero-time token and a known ending token.
            if len(timestamp_ids) != 1 or self.tokenizer.eos_token_id is None:
                raise VLLMValidationError(
                    "Whisper timestamp and EOS tokens are required"
                )
            sampling_params.extra_args = {
                # Preserve settings supplied by the existing request path.
                **(sampling_params.extra_args or {}),
                WHISPER_TIMESTAMP_RULES_KEY: (
                    # Ignore the prompt when searching for generated timestamps.
                    self._get_decoder_prompt_len(engine_inputs),
                    # The first timestamp ID marks the start of the token range.
                    timestamp_ids[0],
                    # The ending token remains available after a closed segment.
                    self.tokenizer.eos_token_id,
                ),
            }
        if whisper_metadata:
            assert isinstance(sampling_params, SamplingParams)
            if self.model_config.logprobs_mode != "raw_logprobs":
                return self.create_error_response(
                    "Whisper no-speech scoring requires raw logprobs"
                )
            prompt = cast(EncoderDecoderInput, engine_inputs[0])["decoder_prompt"]
            prompt_ids = prompt["prompt_token_ids"]
            sot = self.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
            no_speech = self.tokenizer.convert_tokens_to_ids("<|nospeech|>")
            sot_index = prompt_ids.index(sot)
            # Score the vocabulary at SOT, before generation suppresses this token.
            scores = np.full((len(prompt_ids) - sot_index - 1, 1), -1, dtype=np.int32)
            scores[0, 0] = no_speech
            sampling_params.prompt_logprob_start = sot_index
            sampling_params.prompt_logprob_token_ids = scores

        fallback_attempts: list[SamplingParams] = []
        if temperatures:
            assert isinstance(request, TranscriptionRequest)
            assert isinstance(sampling_params, SamplingParams)
            if sampling_params.logprobs is None:
                # Zero returns the sampled token's logprob without top alternatives.
                sampling_params.logprobs = 0
            fallback_attempts.append(sampling_params)
            for retry_temperature in temperatures[1:]:
                # Greedy SamplingParams discard top-p, top-k and min-p.
                attempt = request.to_sampling_params(
                    max_tokens,
                    self.default_sampling_params,
                    temperature=retry_temperature,
                )
                attempt.logprobs = sampling_params.logprobs
                attempt.extra_args = sampling_params.extra_args
                attempt.prompt_logprob_start = sampling_params.prompt_logprob_start
                attempt.prompt_logprob_token_ids = (
                    sampling_params.prompt_logprob_token_ids
                )
                fallback_attempts.append(attempt)

        engine_request_ids = [
            request_id if len(engine_inputs) == 1 else f"{request_id}-{idx}"
            for idx in range(len(engine_inputs))
        ]
        try:
            for request_id_item, engine_input in zip(engine_request_ids, engine_inputs):
                self._log_inputs(
                    request_id_item,
                    engine_input,
                    params=sampling_params,
                    lora_request=lora_request,
                )

                trace_headers = (
                    None
                    if raw_request is None
                    else await self._get_trace_headers(raw_request.headers)
                )

                generator: AsyncGenerator[RequestOutput | FallbackOutput, None]
                if isinstance(sampling_params, BeamSearchParams):
                    generator = self.beam_search(
                        prompt=engine_input,
                        params=sampling_params,
                        request_id=request_id_item,
                        lora_request=lora_request,
                        trace_headers=trace_headers,
                        data_parallel_rank=data_parallel_rank,
                    )
                elif fallback_attempts:
                    generator = generate_with_temperature_fallback(
                        self.engine_client,
                        engine_input,
                        fallback_attempts,
                        request_id_item,
                        self.model_config.get_vocab_size(),
                        compression_threshold,
                        logprob_threshold,
                        eos_token_id=self.tokenizer.eos_token_id,
                        lora_request=lora_request,
                        trace_headers=trace_headers,
                        data_parallel_rank=data_parallel_rank,
                    )
                else:
                    generator = self.engine_client.generate(
                        engine_input,
                        sampling_params,
                        request_id_item,
                        lora_request=lora_request,
                        trace_headers=trace_headers,
                        data_parallel_rank=data_parallel_rank,
                    )

                list_result_generator.append(generator)
        except asyncio.CancelledError:
            logger.info(
                "Request %s cancelled; aborting %d transcription engine request(s).",
                request_id,
                len(engine_request_ids),
            )
            await asyncio.gather(
                self.engine_client.abort(engine_request_ids),
                return_exceptions=True,
            )
            raise

        separator = asr_inter_chunk_separator(
            request.language, self.model_cls.no_space_languages
        )

        if request.stream:
            return stream_generator_method(
                request,
                list_result_generator,
                request_id,
                request_metadata,
                duration_s,
                separator,
            )
        # Non-streaming response.
        try:
            initial_temperature = (
                request.initial_temperature
                if isinstance(request, TranscriptionRequest)
                else request.temperature
            )
            chunk_segment_parts: list[list[SpeechToTextSegment]] = [
                [] for _ in list_result_generator
            ]
            chunk_text_parts: list[list[str]] = [[] for _ in list_result_generator]
            segments_types: dict[str, type[SpeechToTextSegment]] = {
                "transcribe": TranscriptionSegment,
                "translate": TranslationSegment,
            }
            segment_class: type[SpeechToTextSegment] = segments_types[self.task_type]
            chunk_size_in_s = self.asr_config.max_audio_clip_s
            if chunk_size_in_s is None:
                assert len(list_result_generator) == 1, (
                    "`max_audio_clip_s` is set to None, audio cannot be chunked"
                )
            # Each decoder stream needs a corresponding chunk time reference.
            assert len(chunk_timings) == len(list_result_generator)
            result_generator = merge_async_iterators(*list_result_generator)
            async for idx, result in result_generator:
                if isinstance(result, FallbackOutput):
                    op, temperature, completion = result
                else:
                    op, temperature = result, initial_temperature
                    completion = (
                        select_whisper_candidate(op, self.tokenizer.eos_token_id)
                        if best_of is not None
                        else op.outputs[0]
                    )
                if request.response_format == "verbose_json":
                    no_speech_prob = None
                    if whisper_metadata:
                        scores = op.prompt_token_id_logprobs
                        if scores is None:
                            return self.create_error_response(
                                "Whisper did not return the requested no-speech score"
                            )
                        no_speech_prob = math.exp(float(scores[0, 0]))
                        if no_speech_threshold is not None:
                            assert metadata_audio is not None
                            # Digital silence is conclusive even for a low model score.
                            if no_speech_prob > no_speech_threshold or not np.any(
                                metadata_audio[idx]
                            ):
                                continue
                    if not completion.token_ids:
                        continue
                    assert completion.logprobs
                    segments: list[SpeechToTextSegment] = self._get_verbose_segments(
                        tokens=tuple(completion.token_ids),
                        segment_class=segment_class,
                        temperature=temperature,
                        # Streams can finish out of order. Use their chunk index.
                        timing=chunk_timings[idx],
                        # Parse a generated opening marker for opted-in requests.
                        whisper_timestamps=whisper_timestamps,
                        log_probs=completion.logprobs,
                    )

                    if no_speech_prob is not None:
                        for segment in segments:
                            segment.no_speech_prob = no_speech_prob
                    chunk_segment_parts[idx].extend(segments)
                    chunk_text_parts[idx].extend([seg.text for seg in segments])
                elif request.response_format == "diarized_json":
                    chunk_text_parts[idx].append(completion.text)
                else:
                    chunk_text_parts[idx].append(
                        self.model_cls.post_process_output(
                            completion.text, self.model_config
                        )
                    )
            words = None
            if align_words:
                assert request.language is not None and metadata_audio is not None
                (
                    chunk_segment_parts,
                    words,
                ) = await asyncio.get_running_loop().run_in_executor(
                    self._whisper_alignment_executor,
                    self._align_whisper_words,
                    metadata_audio,
                    chunk_segment_parts,
                    chunk_timings,
                    request.language,
                    hallucination_silence_threshold,
                )
                if hallucination_silence_threshold is not None:
                    chunk_text_parts = [
                        [segment.text for segment in parts]
                        for parts in chunk_segment_parts
                    ]
            total_segments = [
                segment
                for segment_parts in chunk_segment_parts
                for segment in segment_parts
            ]
            text_parts = [text for text_part in chunk_text_parts for text in text_part]
            text = separator.join(text_parts)
            if self.task_type == "transcribe":
                final_response: ResponseType
                # add usage in TranscriptionResponse.
                usage = {
                    "type": "duration",
                    # rounded up as per openAI specs
                    "seconds": int(math.ceil(duration_s)),
                }
                if request.response_format == "diarized_json":
                    diarized_segments = self.model_cls.parse_diarized_transcript(
                        text, self.model_config
                    )
                    if not diarized_segments:
                        return self.create_error_response(
                            "Model output did not contain a valid diarized transcript"
                        )
                    final_response = cast(
                        T,
                        TranscriptionResponseDiarized(
                            duration=duration_s,
                            text=separator.join(
                                segment.text for segment in diarized_segments
                            ),
                            segments=[
                                {
                                    "id": f"seg_{index}",
                                    "start": segment.start,
                                    "end": segment.end,
                                    "text": segment.text,
                                    "speaker": segment.speaker,
                                }
                                for index, segment in enumerate(diarized_segments)
                            ],
                            usage=usage,
                        ),
                    )
                elif request.response_format != "verbose_json":
                    final_response = cast(
                        T, TranscriptionResponse(text=text, usage=usage)
                    )
                else:
                    final_response = cast(
                        V,
                        TranscriptionResponseVerbose(
                            text=text,
                            language=request.language,
                            duration=duration_s,
                            segments=total_segments,
                            words=words,
                        ),
                    )
            else:
                # no usage in response for translation task
                if request.response_format != "verbose_json":
                    final_response = cast(T, TranslationResponse(text=text))
                else:
                    final_response = cast(
                        V,
                        TranslationResponseVerbose(
                            text=text,
                            language=request.language,
                            duration=duration_s,
                            segments=total_segments,
                        ),
                    )
            return final_response
        except asyncio.CancelledError:
            logger.info(
                "Request %s cancelled; aborting %d transcription engine request(s).",
                request_id,
                len(engine_request_ids),
            )
            await asyncio.gather(
                self.engine_client.abort(engine_request_ids),
                return_exceptions=True,
            )
            raise

    async def _speech_to_text_stream_generator(
        self,
        request: SpeechToTextRequest,
        list_result_generator: list[AsyncGenerator[RequestOutput, None]],
        request_id: str,
        request_metadata: RequestResponseMetadata,
        audio_duration_s: float,
        chunk_object_type: Literal["translation.chunk", "transcription.chunk"],
        response_stream_choice_class: type[TranscriptionResponseStreamChoice]
        | type[TranslationResponseStreamChoice],
        stream_response_class: type[TranscriptionStreamResponse]
        | type[TranslationStreamResponse],
        separator: str,
    ) -> AsyncGenerator[str, None]:
        created_time = int(time.time())
        model_name = request.model

        completion_tokens = 0
        num_prompt_tokens = 0

        include_usage = self.enable_force_include_usage or request.stream_include_usage
        include_continuous_usage = (
            request.stream_continuous_usage_stats
            if include_usage and request.stream_continuous_usage_stats
            else False
        )

        try:
            for result_generator in list_result_generator:
                beginning_of_chunk = True
                post_processor = self.streaming_post_processor_cls()
                async for res in result_generator:
                    # On first result.
                    if res.prompt_token_ids is not None:
                        num_prompt_tokens = len(res.prompt_token_ids)
                        if audio_tokens := self.model_cls.get_num_audio_tokens(
                            audio_duration_s, self.asr_config, self.model_config
                        ):
                            num_prompt_tokens += audio_tokens

                    # We need to do it here, because if there are exceptions in
                    # the result_generator, it needs to be sent as the FIRST
                    # response (by the try...catch).

                    # Just one output (n=1) supported.
                    assert len(res.outputs) == 1
                    output = res.outputs[0]

                    output_text = post_processor.process_delta(
                        output.text, output.finish_reason is not None
                    )

                    # dont add separator to the first chunk
                    if (
                        result_generator is not list_result_generator[0]
                        and beginning_of_chunk
                        and output_text
                    ):
                        output_text = separator + output_text
                        beginning_of_chunk = False

                    if output.finish_reason is None and not output_text:
                        completion_tokens += len(output.token_ids)
                        continue

                    delta_message = DeltaMessage(content=output_text)
                    completion_tokens += len(output.token_ids)

                    if output.finish_reason is None:
                        # Still generating, send delta update.
                        choice_data = response_stream_choice_class(delta=delta_message)
                    else:
                        # Model is finished generating.
                        choice_data = response_stream_choice_class(
                            delta=delta_message,
                            finish_reason=output.finish_reason,
                            stop_reason=output.stop_reason,
                        )

                    chunk = stream_response_class(
                        id=request_id,
                        object=chunk_object_type,
                        created=created_time,
                        choices=[choice_data],
                        model=model_name,
                    )

                    # handle usage stats if requested & if continuous
                    if include_continuous_usage:
                        chunk.usage = UsageInfo(
                            prompt_tokens=num_prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=num_prompt_tokens + completion_tokens,
                        )

                    data = chunk.model_dump_json(exclude_unset=True)
                    yield f"data: {data}\n\n"

            # Once the final token is handled, if stream_options.include_usage
            # is sent, send the usage.
            if include_usage:
                final_usage = UsageInfo(
                    prompt_tokens=num_prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=num_prompt_tokens + completion_tokens,
                )

                final_usage_chunk = stream_response_class(
                    id=request_id,
                    object=chunk_object_type,
                    created=created_time,
                    choices=[],
                    model=model_name,
                    usage=final_usage,
                )
                final_usage_data = final_usage_chunk.model_dump_json(
                    exclude_unset=True, exclude_none=True
                )
                yield f"data: {final_usage_data}\n\n"

            # report to FastAPI middleware aggregate usage across all choices
            request_metadata.final_usage_info = UsageInfo(
                prompt_tokens=num_prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=num_prompt_tokens + completion_tokens,
            )

        except Exception as e:
            logger.exception("Error in %s stream generator.", self.task_type)
            data = self.create_streaming_error_response(e)
            yield f"data: {data}\n\n"
        # Send the final done message after all response.n are finished
        yield "data: [DONE]\n\n"
