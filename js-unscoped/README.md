# isocue

Apache-2.0 JavaScript/TypeScript umbrella package for **Isocue** — the real-time human layer for multimodal AI.

In `0.1.0`, `isocue` re-exports [`@isocue/stream`](https://www.npmjs.com/package/@isocue/stream) with zero duplicated definitions: the **BehaviorStream** (`tables@1`) header, row, unread-span, and live event types, closed vocabularies, and the `isUnreadReason` runtime type guard.

```bash
npm install isocue
```

```ts
import { SCHEMA, isUnreadReason, type BehaviorStreamEvent, type VoiceAcousticsRow } from "isocue";

function onEvent(event: BehaviorStreamEvent) {
  if (event.table === "unread" && isUnreadReason(event.row.reason)) {
    console.log(SCHEMA, "unreadable", event.row.reason, event.row.start_us, event.row.end_us);
  }
  if (event.table === "steps" && event.producer_id === "voice.acoustics.v1") {
    const row = event.row as VoiceAcousticsRow;
    console.log(row.pts_us, row.f0_hz ?? "unvoiced", row.speech_prob);
  }
}
```

If you only need the stream contract directly, install `@isocue/stream`. For the Python SDK (`voice.acoustics.v1` causal acoustics kernel, SHA-256-pinned weights, and `lane0-audit`), run `pip install isocue` or see [github.com/isocue/sdk](https://github.com/isocue/sdk).

License: Apache-2.0.
