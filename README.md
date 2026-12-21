# isocue

**The real-time human layer for multimodal AI.** Apache-2.0 Python SDK: canonical `BehaviorStream` (`tables@1`)
types, causal streaming kernels (`voice.acoustics.v1` and the `isocue-voice-rcs` runner), LiveKit and Pipecat
plugins, SHA-256-pinned ONNX weights, and the `lane0-audit` confound auditor. TypeScript types for the same contract
ship as [`@isocue/stream`](js/README.md) (and the unscoped [`isocue`](js-unscoped/README.md) umbrella package).

```bash
pip install isocue               # numpy + onnxruntime only
pip install "isocue[livekit]"    # + the LiveKit plugin
pip install "isocue[pipecat]"    # + the Pipecat plugin
```

## Quickstart

`lane0-audit`: does a behavior signal beat static "who" cues?

```bash
lane0-audit features.json --metric auc   # rows {behavior, who, target, cluster_id} -> all / who_only / within_group
```

`isocue-voice-rcs`: contrastive word stress, laughter and fillers, one probability per head every 10 ms

```python
from isocue.voice_rcs import VoiceRCS

rcs = VoiceRCS.from_pretrained()  # SHA-256-verified weights on CPU ONNX Runtime
for row in rcs.push(pcm, sample_rate=48000, num_channels=2):  # any chunk of live int16 or float PCM
    print(row["pts_us"], row["stress_prob"], row["laugh_prob"], row["filler_prob"])
```

LiveKit

```python
from isocue.plugins.livekit import events

async for event in events(track):  # a subscribed rtc.RemoteAudioTrack
    print(event.row["pts_us"], event.row["laugh_prob"])
```

Pipecat

```python
from isocue.plugins.pipecat import VoiceRCSProcessor

rcs = VoiceRCSProcessor(on_events=print)  # pass-through; events also flow downstream as BehaviorStreamFrames
pipeline = Pipeline([transport.input(), rcs, stt, user_aggregator, llm, tts, transport.output()])
```

No `isocue-voice-rcs` weights are pinned in this version yet: `from_pretrained()` and the plugins' default raise
`WeightsUnavailableError` until a release pins them. `VoiceRCS(session)` and the plugins' `session=` run any ONNX
Runtime session over an Isocue streaming step graph you trust.

## `isocue-voice-rcs` (`voice.rcs_expressive.v1`)

`VoiceRCS` runs the exported 10 ms step graph: raw PCM and the recurrent state in, one probability per head and
the next state out. The log-mel front-end lives inside the graph, so the runner adds no preprocessing, and the
file's own metadata names its heads, rate, hop and state; a file that does not match that contract is refused.

- **Rows** are `tables@1` steps rows: `pts_us` (end of the 10 ms hop, `step_idx * 10_000`), `step_idx`,
  `track_id`, then `<head>_prob` for each head the weights carry (`stress_prob`, `laugh_prob`, `filler_prob`),
  rounded to 4 decimals. `StreamEvent(rcs.producer_id, "steps", row)` is the zero-disk live event.
- **Causal and exact**: lookahead 0 (a row uses only audio before its `pts_us`), rows bit-identical however the
  audio is chunked, `reset(start_us)` gives exactly a fresh stream, and an exception inside `push()` closes the
  stream until `reset()`. Streaming opens no files.
- **Live audio**: `push(pcm, sample_rate=..., num_channels=...)` averages interleaved channels to mono and resamples
  with `isocue.resample.Resampler` (pure numpy, causal, chunk-invariant; FFmpeg swr's default filter design, about
  1 ms of delay from 48 kHz). Int16 LE bytes may be split anywhere; mono 16 kHz needs no arguments.
- **Latency** (Apple M3, ONNX Runtime 1.32, one thread, random weights of the published architecture): the default
  INT8 graph takes 0.16 ms p50 and 0.53 ms p99 per 10 ms step, 0.29 ms p99 from 48 kHz stereo frames including
  mixing and resampling. The budget is 12 ms for the model and 15 ms end to end.

## LiveKit and Pipecat plugins

Both read live frames with `VoiceRCS`, so every integration feeds the model identical samples, and both stamp rows
on the sample clock (their input frames carry no timestamps). Pass a loaded `session=load_session()` (from
`isocue.voice_rcs`) to share one ONNX session across streams.

- `isocue.plugins.livekit.events(source)` yields `StreamEvent`s from an `rtc.Track` (read through `rtc.AudioStream`
  and closed when the iteration ends) or from any async iterable of `rtc.AudioFrame`s. In LiveKit Agents,
  `tap(frames, on_events)` reads the user's audio on its way to speech-to-text and passes every frame on unchanged:

  ```python
  class Assistant(Agent):
      def stt_node(self, audio, model_settings):
          return Agent.default.stt_node(self, tap(audio, on_events=handle), model_settings)
  ```

- `isocue.plugins.pipecat.VoiceRCSProcessor` forwards every frame first, then reads each `InputAudioRawFrame` (one
  stream per `UserAudioRawFrame.user_id`) and pushes its events downstream in a `BehaviorStreamFrame`, a
  `SystemFrame` that stays behind its audio and survives interruptions. `StartFrame` starts fresh streams.
- `VoiceRCSProcessor(emit_perception=True)` also speaks Pipecat's expressive-conversation protocol, which Pipecat
  marks Alpha (it may change between releases). Place the processor after STT and before the user aggregator. Each
  final `TranscriptionFrame` then carries `laughter` and `filler` signals: the user's highest `laugh_prob` and
  `filler_prob` since their previous final transcription, rounded to 2 decimals and merged into any reading the
  frame already has. A window with no audio adds nothing, and `StartFrame`, `EndFrame` and `CancelFrame` clear every
  window. The signals are declared in a `PerceptionMetadataFrame` after the `StartFrame`, together with any earlier
  producer's, and the LLM reads them with `PipelineParams(enable_expressive_conversation=True)`. Word stress stays
  on the `BehaviorStreamFrame`s only. **These probabilities are uncalibrated** until Isocue's evaluation publishes
  operating points.

Written against `livekit` 1.4 and `pipecat-ai` 1.19; the tests drive both plugins with mock frames, offline.

## `voice.acoustics.v1`: causal streaming acoustics

```python
from isocue.audio import VoiceAcoustics

acoustics = VoiceAcoustics(sample_rate=16000)  # loads the SHA-256-pinned Silero VAD v5 (MIT) on first use
rows, unread = acoustics.push(pcm_chunk)        # mono int16 / float PCM or int16 LE bytes, any chunk size
unread += acoustics.flush()                     # at end of stream
```

Every 10 ms step yields one `tables@1` row: `rms_dbfs`, YIN `f0_hz` (`None` when unvoiced), `periodicity`,
`speech_prob`, `in_speech`, `pause_us`, `clause_us`, `clause_count`. Rows are causal (lookahead 0: a row stamped
`pts_us` uses only audio before `pts_us`), bit-identical however the audio is chunked, and cost well under 3 ms CPU
p99 per step. Non-speech intervals arrive as `SILENCE` unread spans, never as silent zeros. 8 and 16 kHz are
supported; any VAD exposing `sample_rate`, `chunk_samples`, `__call__(chunk) -> P(speech)` and `reset()` plugs in.

## `lane0-audit`

Speaker-cluster k-fold cross-validated ridge probes over a JSON list of `{behavior, who, target, cluster_id}` rows
(`--metric r2`, `auc` or `acc`; `--folds 5 --ridge 1.0` by default). It reports `all` (behavior + who), `who_only`
(static room/appearance/camera cues alone) and `within_group = all - who_only`, the out-of-fold lift that survives
the shortcut. Rows without `cluster_id`, ragged or non-finite features fail closed (`--allow-row-fallback` opts
into row-level CV explicitly). N=2,000 rows with 64 features audit in milliseconds.

## Weights

Weights never ship inside the wheel or this repository. `isocue.weights.fetch()` downloads from the R2 mirror
(`media.isocue.com/weights/`), the Hugging Face Hub, or the original publisher into `~/.cache/isocue/` (honoring
`XDG_CACHE_HOME`) and returns a path only after the byte size and SHA-256 match the pin; anything else raises and
is never cached. Set `ISOCUE_WEIGHTS_DIR=/path/to/dir` to run fully offline from a folder holding the files.

## Development

```bash
make test          # unit invariants in < 5 s: no network, no real weights, no agent frameworks
make check-slow    # real Silero v5 ONNX: latency budget, speech detection, chunk invariance
make build-check   # sdist + wheel into a temp dir, then a fresh-venv install smoke test
make js-check      # @isocue/stream & isocue: npm ci, build, npm pack --dry-run
```

Repository rules: zero PyTorch; zero committed audio, video, images or weight binaries (tests synthesize audio and
build their ONNX graphs in memory); zero imports from private Isocue packages; `lane0-audit` stays numerically
identical to the reference Lane-0 evaluator (pinned golden values in `tests/`).

License: Apache-2.0. Silero VAD weights: MIT, (c) Silero Team, fetched at runtime and verified by SHA-256.
