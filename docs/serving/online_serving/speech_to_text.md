# Speech to Text APIs

## Transcriptions API

Our Transcriptions API is compatible with [OpenAI's Transcriptions API](https://platform.openai.com/docs/api-reference/audio/createTranscription);
you can use the [official OpenAI Python client](https://github.com/openai/openai-python) to interact with it.

!!! note
    To use the Transcriptions API, please install with extra audio dependencies using `pip install vllm[audio]`.

Code example: [examples/speech_to_text/openai/openai_transcription_client.py](../../../examples/speech_to_text/openai/openai_transcription_client.py)

Online beam search is available for encoder-decoder models such as Whisper. In
this experiment, Model Runner V2 reuses Whisper's encoder output across beams
for the same audio chunk on requests without LoRA. The per-worker cache holds
up to 32 MiB. Each beam step still starts a separate decoder request.

### API Enforced Limits

Set the maximum audio file size (in MB) that VLLM will accept, via the
`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` environment variable. Default is 25 MB.

Models that transcribe long-form audio in a single pass, such as
`microsoft/VibeVoice-ASR-HF`, take the whole recording at once, so `--max-model-len`
must fit the audio and its transcript. Audio longer than 600 seconds also needs
`VLLM_MAX_AUDIO_DECODE_DURATION_S` raised, and `VLLM_MAX_AUDIO_DECODE_BYTES` too past
about 45 minutes at 24 kHz. Uncompressed files reach the 25 MB upload limit first.
vLLM sizes these models for the longest audio those two decode limits and
`--max-model-len` allow. `--limit-mm-per-prompt '{"audio": {"length": <samples>}}'`
changes that size, but not the audio the API accepts.

The Transformers modeling backend needs Transformers 5.23 or later for transcription.

### Experimental Speech-Aware Whisper Timestamps

On Model Runner V2, the Whisper timestamp processor can constrain segment
timestamp tokens to valid pairs in recording order. The serving path also uses
Silero to split long recordings at speech boundaries and to keep leading audio
padding out of the reported start time.

In the environment where vLLM and its audio dependencies are installed, run:

```bash
uv pip install silero-vad==6.2.0 onnxruntime==1.23.2
vllm serve openai/whisper-large-v3-turbo \
  --logits-processors \
  vllm.model_executor.models.whisper_timestamp_logits_processor:WhisperTimestampLogitsProcessor
```

Send a transcription with `response_format=verbose_json` and greedy decoding
(`temperature=0`). The example uses the standard vLLM upload and decode limits.
For recordings longer than the default decode limit, set
`VLLM_MAX_AUDIO_DECODE_DURATION_S` to an appropriate limit before starting the server.

The same server option also uses speech-aware windows for long Whisper
transcriptions with `response_format=json`, a non-empty `prompt`, and beam
search disabled. The response uses the standard JSON transcript schema.

Whisper transcription requests can explicitly enable Silero with
`-F vad_filter=true`, including for audio shorter than a Whisper window.
Silero VAD requires audio chunking and standard sampling. Send
`vad_parameters` as a JSON object in the multipart form. Supplying settings
also enables Silero.

```bash
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=openai/whisper-large-v3-turbo -F file=@audio.wav \
  -F response_format=verbose_json -F vad_filter=true \
  -F 'vad_parameters={"threshold":0.2,"neg_threshold":0.05,"min_silence_duration_ms":1500,"speech_pad_ms":400}'
```

Supported settings are `threshold` (default `0.5`), `neg_threshold` (Silero's
default when omitted), `min_speech_duration_ms` (default `250`),
`min_silence_duration_ms` (default `1000`), and `speech_pad_ms` (default
`400`). The server retains the original timeline and limits padding to the
model's window size. If Silero finds no speech windows, the server uses
ordinary chunking. Set `vad_filter=false` to use ordinary chunking explicitly.
Omitting both fields preserves the server's automatic behavior described above.

Set `VLLM_WHISPER_EXTENDED_METADATA=1` before starting the server to enable
extended metadata for greedy Whisper `verbose_json` transcriptions. This
experiment uses the local checkpoint, raw logprobs, and the timestamp
processor. Requests with LoRA or beam search use their existing decoding paths.

- Use `timestamp_granularities[]=word` or `word_timestamps=true` to return word
  intervals. Alignment loads an eager copy of the same checkpoint on the GPU
  and uses cross-attention over the decoded text.
- With word timestamps enabled, set `hallucination_silence_threshold=2.0` to
  suppress suspected hallucinated segments inside a non-speech gap longer
  than two seconds. The filter checks word alignment and Silero speech bounds
  after decoding. It removes the segment and its words from the response
  and preserves the original timestamps of the remaining speech. The threshold
  must be finite and non-negative. Omitting the threshold disables this filter.
- Each returned segment carries the raw `no_speech_prob` for its audio chunk.
  Set `no_speech_threshold` between 0 and 1 to filter chunks above that score
  and all-zero audio. The score remains the model's unfiltered probability.

### Uploading Audio Files

The Transcriptions API supports uploading audio files in various formats including FLAC, MP3, MP4, MPEG, MPGA, M4A, OGG, WAV, and WEBM.

**Using OpenAI Python Client:**

??? code

    ```python
    from openai import OpenAI

    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="token-abc123",
    )

    # Upload audio file from disk
    with open("audio.mp3", "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model="openai/whisper-large-v3-turbo",
            file=audio_file,
            language="en",
            response_format="verbose_json",
        )

    print(transcription.text)
    ```

**Using curl with multipart/form-data:**

??? code

    ```bash
    curl -X POST "http://localhost:8000/v1/audio/transcriptions" \
      -H "Authorization: Bearer token-abc123" \
      -F "file=@audio.mp3" \
      -F "model=openai/whisper-large-v3-turbo" \
      -F "language=en" \
      -F "response_format=verbose_json"
    ```

**Supported Parameters:**

- `file`: The audio file to transcribe (required)
- `model`: The model to use for transcription (required)
- `language`: The language code (e.g., "en", "zh") (optional; required by
  `nvidia/canary-1b-v2`, which cannot detect the language)
- `prompt`: Optional text to guide the transcription style (optional)
- `response_format`: Format of the response ("json", "text", "verbose_json", or
  "diarized_json") (optional)
- `temperature`: Sampling temperature between 0 and 1 (optional)
- `condition_on_previous_text`: Defaults to `false` and transcribes each chunk
  independently of earlier output. Explicit `false` uses the same behavior.
  The API rejects `true` and malformed values with HTTP 400.

For the complete list of supported parameters including sampling parameters and vLLM extensions, see the [protocol definitions](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/speech_to_text/transcription/protocol.py).

For non-streaming Whisper transcriptions, a scalar `temperature=0` starts
with greedy decoding and retries a chunk at the next temperature in
`[0, 0.2, 0.4, 0.6, 0.8, 1.0]` when the result is empty, too repetitive, or
below the mean token log-probability threshold. A JSON array in the multipart
`temperature` field, such as `-F 'temperature=[0,0.2,0.4]'`, sets the ladder
for the request. The ladder accepts one to six strictly increasing values
between 0 and 1.

Use `compression_ratio_threshold` (default `1.35`) and
`log_prob_threshold` (default `-1.0`) to adjust the retry checks. The
server keeps the first passing result for each chunk or the last attempt
if the ladder runs out. In `verbose_json`, each segment reports its selected
attempt's temperature. Streaming and beam search use a single scalar.

For non-streaming Whisper sampling, send `-F best_of=10 -F temperature=0.7`
to sample ten candidates per chunk and return the one with the highest
length-normalized log probability. The limit is `VLLM_MAX_N_SEQUENCES`.
For a temperature ladder, each positive-temperature attempt uses `best_of`
and the greedy attempt decodes once. The fallback checks use the winning
candidate from each attempt.

To block repeated token trigrams, send `-F no_repeat_ngram_size=3`.
Positive values require standard sampling on Model Runner V2 with
`vllm.model_executor.models.ming_v3_asr_logits_processor:NoRepeatNGramLogitsProcessor`
registered via `--logits-processors`. The processor checks the decoder
history for each audio chunk, including any decoder prompt. An explicit
`no_repeat_ngram_size` overrides the same key in `vllm_xargs`, and zero
disables blocking.

**Response Format:**

For `verbose_json` response format:

??? code

    ```json
    {
      "text": "Hello, this is a transcription of the audio file.",
      "language": "en",
      "duration": 5.42,
      "segments": [
        {
          "id": 0,
          "seek": 0,
          "start": 0.0,
          "end": 2.5,
          "text": "Hello, this is a transcription",
          "tokens": [50364, 938, 428, 307, 275, 28347],
          "temperature": 0.0,
          "avg_logprob": -0.245,
          "compression_ratio": 1.235,
          "no_speech_prob": 0.012
        }
      ]
    }
    ```
Currently “verbose_json” response format doesn’t support no_speech_prob.

For models with hotword support, `hotwords` takes a comma-separated list of terms
(names, jargon) to bias recognition toward. Currently, this is supported by
`FunAudioLLM/Fun-ASR-Nano-2512-vllm`, `OpenMOSS-Team/MOSS-Transcribe-Diarize`, `microsoft/VibeVoice-ASR-HF` and `hf-audio/MOSS-Transcribe-Diarize-HF` (with `--model-impl transformers`).
Speaker labels are passed through as generated by the model.
Keep the list short and relevant to the audio: long or unrelated lists can
degrade accuracy.

For models with diarization support, `diarized_json` returns OpenAI-compatible
speaker segments. Supported models include
`OpenMOSS-Team/MOSS-Transcribe-Diarize`, `microsoft/VibeVoice-ASR-HF`, and
`hf-audio/MOSS-Transcribe-Diarize-HF` with `--model-impl transformers`.

```json
{
  "task": "transcribe",
  "duration": 6.1,
  "text": "Hello. Hi, how are you?",
  "segments": [
    {
      "type": "transcript.text.segment",
      "id": "seg_0",
      "start": 0.0,
      "end": 2.8,
      "text": "Hello.",
      "speaker": "S01"
    }
  ],
  "usage": {"type": "duration", "seconds": 7}
}
```

With `stream=true`, `diarized_json` returns server-sent events. Each finalized
segment produces a `transcript.text.delta` event with a `segment_id`, followed
by a `transcript.text.segment` event with the same `id` and speaker information.
Concatenating the deltas, including their language-dependent separators, gives
the full text in the final `transcript.text.done` event, which also includes
token usage.
These deltas are emitted per segment, not per token.
`OpenMOSS-Team/MOSS-Transcribe-Diarize` sends each segment once the model starts
the next one, and the last segment when generation ends. The Transformers
backend sends the segments once generation completes. If the model produces
an invalid diarized transcript, the stream
sends an error after any completed segments.

```text
data: {"type":"transcript.text.delta","delta":"Hello.","segment_id":"seg_0"}

data: {"type":"transcript.text.segment","id":"seg_0","start":0.0,"end":2.8,"text":"Hello.","speaker":"S01"}

data: {"type":"transcript.text.delta","delta":" Hi, how are you?","segment_id":"seg_1"}

data: {"type":"transcript.text.segment","id":"seg_1","start":3.1,"end":5.9,"text":"Hi, how are you?","speaker":"S02"}

data: {"type":"transcript.text.done","text":"Hello. Hi, how are you?","usage":{"type":"tokens","input_tokens":96,"output_tokens":31,"total_tokens":127}}

data: [DONE]
```

### Extra Parameters

The following [sampling parameters](../../api/README.md#inference-parameters) are supported.

??? code

    ```python
    --8<-- "vllm/entrypoints/speech_to_text/transcription/protocol.py:transcription-sampling-params"
    ```

The following extra parameters are supported:

??? code

    ```python
    --8<-- "vllm/entrypoints/speech_to_text/transcription/protocol.py:transcription-extra-params"
    ```

## Translations API

Our Translation API is compatible with [OpenAI's Translations API](https://platform.openai.com/docs/api-reference/audio/createTranslation);
you can use the [official OpenAI Python client](https://github.com/openai/openai-python) to interact with it.
Whisper models can translate audio from one of the 55 non-English supported languages into English.
Please mind that the popular `openai/whisper-large-v3-turbo` model does not support translating.
`nvidia/canary-1b-v2` translates to or from English only and needs both `language` and `to_language`.
Models that cannot translate, such as Voxtral and GLM-ASR, return a 400 error.

!!! note
    To use the Translation API, please install with extra audio dependencies using `pip install vllm[audio]`.

Code example: [examples/speech_to_text/openai/openai_translation_client.py](../../../examples/speech_to_text/openai/openai_translation_client.py)

### Extra Parameters

The following [sampling parameters](../../api/README.md#inference-parameters) are supported.

```python
--8<-- "vllm/entrypoints/speech_to_text/translation/protocol.py:translation-sampling-params"
```

The following extra parameters are supported:

```python
--8<-- "vllm/entrypoints/speech_to_text/translation/protocol.py:translation-extra-params"
```

## Realtime API

The Realtime API provides WebSocket-based streaming audio transcription, allowing real-time speech-to-text as audio is being recorded.

!!! note
    To use the Realtime API, please install with extra audio dependencies using `uv pip install vllm[audio]`.

### Audio Format

Audio must be sent as base64-encoded PCM16 audio at 16kHz sample rate, mono channel.

### Protocol Overview

1. Client connects to `ws://host/v1/realtime`
2. Server sends `session.created` event
3. Client optionally sends `session.update` with model/params
4. Client sends `input_audio_buffer.commit` when ready
5. Client sends `input_audio_buffer.append` events with base64 PCM16 chunks
6. Server sends `transcription.delta` events with incremental text
7. Server sends `transcription.done` with final text + usage
8. Repeat from step 5 for next utterance
9. Optionally, client sends input_audio_buffer.commit with final=True
    to signal audio input is finished. Useful when streaming audio files

### Client → Server Events

| Event | Description |
| ----- | ----------- |
| `input_audio_buffer.append` | Send base64-encoded audio chunk: `{"type": "input_audio_buffer.append", "audio": "<base64>"}` |
| `input_audio_buffer.commit` | Trigger transcription processing or end: `{"type": "input_audio_buffer.commit", "final": bool}` |
| `session.update` | Configure session: `{"type": "session.update", "model": "model-name"}` |

### Server → Client Events

| Event | Description |
| ----- | ----------- |
| `session.created` | Connection established with session ID and timestamp |
| `transcription.delta` | Incremental transcription text: `{"type": "transcription.delta", "delta": "text"}` |
| `transcription.done` | Final transcription with usage stats |
| `error` | Error notification with message and optional code |

#### Example Clients

- [openai_realtime_client.py](https://github.com/vllm-project/vllm/tree/main/examples/speech_to_text/realtime/openai_realtime_client.py) - Upload and transcribe an audio file
- [openai_realtime_microphone_client.py](https://github.com/vllm-project/vllm/tree/main/examples/speech_to_text/realtime/openai_realtime_microphone_client.py) - Gradio demo for live microphone transcription
