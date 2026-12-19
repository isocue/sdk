# isocue

**The real-time human layer for multimodal AI.** Apache-2.0 Python SDK: canonical `BehaviorStream` (`tables@1`)
types, the causal `voice.acoustics.v1` acoustics kernel, SHA-256-pinned ONNX weights, and the `lane0-audit`
confound auditor. TypeScript types for the same contract ship as [`@isocue/stream`](js/README.md) (and the unscoped [`isocue`](js-unscoped/README.md) umbrella package).

```bash
pip install isocue
```

## `lane0-audit`: does a behavior signal beat static "who" cues?

Speaker-cluster k-fold cross-validated ridge probes over a JSON list of `{behavior, who, target, cluster_id}` rows:

```bash
lane0-audit features.json --metric r2    # or auc / acc; --folds 5 --ridge 1.0 by default
```

It reports `all` (behavior + who), `who_only` (static room/appearance/camera cues alone) and
`within_group = all - who_only`, the out-of-fold lift that survives the shortcut. Rows without `cluster_id`, ragged
or non-finite features fail closed (`--allow-row-fallback` opts into row-level CV explicitly). N=2,000 rows with
64 features audit in milliseconds.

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

## Weights

Weights never ship inside the wheel or this repository. `isocue.weights.fetch()` downloads from the R2 mirror
(`media.isocue.com/weights/`), the Hugging Face Hub, or the original publisher into `~/.cache/isocue/` (honoring
`XDG_CACHE_HOME`) and returns a path only after the byte size and SHA-256 match the pin; anything else raises and
is never cached. Set `ISOCUE_WEIGHTS_DIR=/path/to/dir` to run fully offline from a folder holding the files.

## Development

```bash
make test          # unit invariants in < 5 s: no network, no real weights
make check-slow    # real Silero v5 ONNX: latency budget, speech detection, chunk invariance
make build-check   # sdist + wheel into a temp dir, then a fresh-venv install smoke test
make js-check      # @isocue/stream & isocue: npm ci, build, npm pack --dry-run
```

Repository rules: zero PyTorch; zero committed audio, video, images or weight binaries (tests synthesize audio in
memory); zero imports from private Isocue packages; `lane0-audit` stays numerically identical to the reference
Lane-0 evaluator (pinned golden values in `tests/`).

License: Apache-2.0. Silero VAD weights: MIT, (c) Silero Team, fetched at runtime and verified by SHA-256.
