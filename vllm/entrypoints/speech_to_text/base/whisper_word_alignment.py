# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-demand forced alignment of Whisper's already decoded text tokens."""

import math
import string
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration
from transformers.models.whisper.generation_whisper import (
    _dynamic_time_warping,
    _median_filter,
)
from transformers.models.whisper.tokenization_whisper import (
    LANGUAGES,
    WhisperTokenizer,
    _combine_tokens_into_words,
)

from ..transcription.protocol import TranscriptionWord
from .whisper_chunks import ChunkTiming, WhisperVadParameters, split_whisper_speech

_PUNCTUATION = frozenset(string.punctuation + "、。，！？：；“”‘’¡¿")
_HALLUCINATION_VAD = WhisperVadParameters(
    min_speech_duration_ms=0, min_silence_duration_ms=100, speech_pad_ms=0
)


class AlignedWord(NamedTuple):
    timestamp: TranscriptionWord
    probability: float | None


def _has_anomalous_words(alignment: list[AlignedWord]) -> bool:
    words = [
        word
        for word in alignment
        if any(char not in _PUNCTUATION for char in word.timestamp.word)
    ][:8]
    score = 0.0
    for word, probability in words:
        assert probability is not None
        duration = word.end - word.start
        score += probability < 0.15
        score += max(0.0, 0.133 - duration) * 15
        score += max(0.0, duration - 2.0)
    return bool(words) and (score >= 3 or score + 0.01 >= len(words))


def find_hallucinations_in_silence(
    audio: np.ndarray,
    sample_rate: int,
    timing: ChunkTiming,
    segment_intervals: Sequence[tuple[float, float]],
    aligned_words: list[list[AlignedWord]],
    threshold: float,
) -> list[bool]:
    """Flag isolated anomalous text only where the audio supports silence."""
    start = timing.audio_offset
    end = start + len(audio) / sample_rate
    rejected = [False] * len(segment_intervals)
    if not segment_intervals or end - start <= threshold:
        return rejected

    # Check the actual waveform because forced alignment can stretch words
    # across silence or attach invented words to a nearby real utterance.
    speech_windows = (
        split_whisper_speech(audio, sample_rate, math.inf, _HALLUCINATION_VAD)
        if np.any(audio)
        else []
    )
    gaps: list[tuple[float, float]] = []
    previous_end = start
    for _, speech in speech_windows:
        assert speech.speech_onset is not None and speech.speech_end is not None
        next_start = start + speech.speech_onset
        if next_start - previous_end > threshold:
            gaps.append((previous_end, next_start))
        previous_end = start + speech.speech_end
    if end - previous_end > threshold:
        gaps.append((previous_end, end))

    for index, ((segment_start, segment_end), words) in enumerate(
        zip(segment_intervals, aligned_words, strict=True)
    ):
        if speech_windows and not _has_anomalous_words(words):
            continue
        if words:
            segment_start = min(segment_start, words[0].timestamp.start)
            segment_end = max(segment_end, words[-1].timestamp.end)
        left, right = max(start, segment_start), min(end, segment_end)
        # Segment timestamps are quantized to 20 ms. Use a sample of tolerance
        # at chunk boundaries to account for offsets and floating-point sums.
        epsilon = 1 / sample_rate
        rejected[index] = any(
            a - epsilon <= left <= right <= b + epsilon for a, b in gaps
        )
    return rejected


class WhisperWordAligner:
    def __init__(self, model_path: str, revision: str | None):
        settings = {"local_files_only": True, "revision": revision}
        self.extractor = WhisperFeatureExtractor.from_pretrained(model_path, **settings)
        self.tokenizer = WhisperTokenizer.from_pretrained(model_path, **settings)
        self.model = (
            WhisperForConditionalGeneration.from_pretrained(
                model_path, dtype=torch.float16, attn_implementation="eager", **settings
            )
            .eval()
            .to("cuda")
        )

    @torch.inference_mode()
    def words(
        self,
        audio: np.ndarray,
        segment_tokens: Sequence[Sequence[int]],
        timing: ChunkTiming,
        language: str,
        *,
        score_words: bool = False,
    ) -> list[list[AlignedWord]]:
        tokenizer = self.tokenizer
        # Keep only the text tokens used by the transcription response.
        text_tokens = []
        segment_indices = []
        aligned_words: list[list[AlignedWord]] = [[] for _ in segment_tokens]
        for index, tokens in enumerate(segment_tokens):
            for token in tokens:
                if token < tokenizer.eos_token_id:
                    text_tokens.append(token)
                    segment_indices.append(index)
        if not text_tokens:
            return aligned_words
        prefix = tokenizer.convert_tokens_to_ids(
            [
                "<|startoftranscript|>",
                f"<|{language}|>",
                "<|transcribe|>",
                "<|notimestamps|>",
            ]
        )
        features = self.extractor(
            audio, sampling_rate=self.extractor.sampling_rate, return_tensors="pt"
        ).input_features.to(device=self.model.device, dtype=self.model.dtype)
        input_ids = torch.tensor([prefix + text_tokens], device=self.model.device)
        encoded = self.model.model.encoder(features).last_hidden_state
        decoded = self.model.model.decoder(
            input_ids=input_ids,
            encoder_hidden_states=encoded,
            output_attentions=True,
            use_cache=False,
        )

        samples_per_frame = 2 * self.extractor.hop_length
        frames = max(1, math.ceil(audio.size / samples_per_frame))
        # The row before each text token predicts it. The final row predicts EOS.
        weights = torch.stack(
            [
                decoded.cross_attentions[layer][0, head, len(prefix) - 1 :, :frames]
                for layer, head in self.model.generation_config.alignment_heads
            ]
        ).float()
        mean = weights.mean(dim=-2, keepdim=True)
        std = weights.std(dim=-2, keepdim=True, unbiased=False).clamp_min(1e-6)
        weights = _median_filter(
            (weights - mean) / std, self.model.config.median_filter_width
        )
        text_rows, audio_frames = _dynamic_time_warping(
            -weights.mean(dim=0).cpu().numpy()
        )
        changes = np.concatenate(([True], np.diff(text_rows) != 0))
        frame_duration = samples_per_frame / self.extractor.sampling_rate
        edges = audio_frames[changes] * frame_duration + timing.audio_offset
        floor = (
            timing.speech_onset
            if timing.speech_onset is not None
            else timing.audio_offset
        )
        ceiling = timing.audio_offset + audio.size / self.extractor.sampling_rate
        if timing.speech_end is not None:
            ceiling = min(ceiling, timing.speech_end)
        edges = np.clip(edges, floor, ceiling)

        words, _, positions = _combine_tokens_into_words(
            tokenizer, text_tokens, language=LANGUAGES.get(language, language)
        )
        token_probs = None
        if score_words:
            # Teacher-forced decoder rows predict the matching text tokens.
            hidden = decoded.last_hidden_state[0, len(prefix) - 1 : -1]
            logits = self.model.proj_out(hidden).float()
            target = input_ids[0, len(prefix) :, None]
            token_probs = (
                (logits.gather(-1, target).squeeze(-1) - logits.logsumexp(dim=-1))
                .exp()
                .cpu()
                .numpy()
            )
        for word, indices in zip(words, positions, strict=True):
            if not word.strip() or not indices:
                continue
            timestamp = TranscriptionWord(
                word=word.strip(),
                start=round(float(edges[indices[0]]), 3),
                end=round(float(edges[indices[-1] + 1]), 3),
            )
            probability = (
                float(token_probs[indices].mean()) if token_probs is not None else None
            )
            aligned_words[segment_indices[indices[0]]].append(
                AlignedWord(timestamp, probability)
            )
        return aligned_words
