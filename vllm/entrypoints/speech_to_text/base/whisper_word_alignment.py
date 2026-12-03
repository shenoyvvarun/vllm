# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-demand forced alignment of Whisper's already decoded text tokens."""

import math
from collections.abc import Sequence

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
from .whisper_chunks import ChunkTiming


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
        tokens: Sequence[int],
        timing: ChunkTiming,
        language: str,
    ) -> list[TranscriptionWord]:
        tokenizer = self.tokenizer
        # Keep only the text tokens used by the transcription response.
        text_tokens = [token for token in tokens if token < tokenizer.eos_token_id]
        if not text_tokens:
            return []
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
        return [
            TranscriptionWord(
                word=word.strip(),
                start=round(float(edges[indices[0]]), 3),
                end=round(float(edges[indices[-1] + 1]), 3),
            )
            for word, indices in zip(words, positions, strict=True)
            if word.strip() and indices
        ]
