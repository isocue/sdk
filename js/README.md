# @isocue/stream

Apache-2.0 TypeScript types for the Isocue **BehaviorStream** (`tables@1`) contract: the `header.json` of batch
artifacts (`BehaviorStreamHeaderV1`), the four row shapes (`frames`, `steps`, `spans`, `once`), closed-vocabulary
`UnreadSpan`s, and the zero-disk live `BehaviorStreamEvent`s emitted by Isocue streaming producers.

```bash
npm install @isocue/stream
```

```ts
import { isUnreadReason, type BehaviorStreamEvent, type VoiceAcousticsRow, type VoiceRCSRow } from "@isocue/stream";

function onEvent(event: BehaviorStreamEvent) {
  if (event.table === "unread") console.log("unreadable", event.row.reason, event.row.start_us, event.row.end_us);
  if (event.table === "steps" && event.producer_id === "voice.acoustics.v1") {
    const row = event.row as VoiceAcousticsRow;
    console.log(row.pts_us, row.f0_hz ?? "unvoiced", row.speech_prob);
  }
  if (event.table === "steps" && event.producer_id === "voice.rcs_expressive.v1") {
    const row = event.row as VoiceRCSRow; // isocue-voice-rcs: one probability per head every 10 ms
    console.log(row.pts_us, row.stress_prob, row.laugh_prob, row.filler_prob);
  }
}
```

Timestamps are integer microseconds (`pts_us`); intervals are half-open `[start_us, end_us)`; missing values are
explicit `null` or `UnreadSpan`s, never silent zeros. The vocabularies match the Python `isocue.stream` module
(`pip install isocue`) exactly.
