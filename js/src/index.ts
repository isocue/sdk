/**
 * @isocue/stream: Apache-2.0 TypeScript types for the Isocue BehaviorStream (`tables@1`) contract.
 * Mirrors `behavior-stream-header.v1.schema.json` and the Python `isocue.stream` module exactly.
 */

export const SCHEMA = "tables@1" as const;
export const TABLE_SHAPES = ["frames", "steps", "spans", "once"] as const;
export const COLUMN_KINDS = ["number", "whole", "flag", "label", "text", "points", "region", "vector"] as const;
export const UNITS = [
  "us", "ms", "s", "deg", "rad", "rad/s", "hz", "db",
  "px_norm", "prob", "z_score", "ratio", "count", "enum", "utf8", "unitless",
] as const;
export const UNREAD_REASONS = [
  "NO_FACE", "MULTI_FACE_AMBIGUOUS", "OCCLUDED_EYES", "OCCLUDED_MOUTH", "TOO_SMALL", "EXTREME_POSE",
  "SHOT_CUT", "CORRUPT_GOP", "NO_VIDEO_TRACK",
  "SILENCE", "MUSIC_NOISE", "CROSSTALK_OVERLAP", "CLIPPED_AUDIO", "NO_AUDIO_TRACK",
  "LOW_SIGNAL", "OUT_OF_SCOPE", "UNREVIEWED",
] as const;

export type TableShape = (typeof TABLE_SHAPES)[number];
export type ColumnKind = (typeof COLUMN_KINDS)[number];
export type Unit = (typeof UNITS)[number];
export type UnreadReason = (typeof UNREAD_REASONS)[number];
export type Sha256 = `sha256:${string}`;
export type TrackId = number | string;
export type OutputClass = "named_physical" | "learned_stream";
export type Mode = "causal" | "windowed_lookahead" | "offline";
export type RepresentationKind = "state" | "tangent_delta" | "discrete_token" | "distribution" | null;

/** One column declaration; every `flag` column names the continuous score it was cut from. */
export type ColumnSpec = { name: string; unit: Unit; dim?: number; bounds?: [number, number] } & (
  | { kind: "flag"; backing_score_column: string }
  | { kind: Exclude<ColumnKind, "flag">; backing_score_column?: string | null }
);

export interface TableSpec {
  file: string;
  row_count: number;
  columns: ColumnSpec[];
  origin_us?: number;
  step_us?: number;
  rate_num?: number;
  rate_den?: number;
  backing_score_column?: string | null;
}
export interface StepsTableSpec extends TableSpec {
  origin_us: number;
  step_us: number;
}
export interface SpansTableSpec extends TableSpec {
  backing_score_column: string;
}

interface HeaderCore {
  schema: typeof SCHEMA;
  asset_id: string;
  producer_id: string;
  producer_version: string;
  time_unit: "pts_us";
  av_lag_us: number | "unknown";
  storage_format: "parquet" | "jsonl";
  unread_file: string;
  has_dense_arrays?: boolean;
  tables: { frames?: TableSpec; steps?: StepsTableSpec; spans?: SpansTableSpec; once?: TableSpec };
  unread_reasons_vocab: UnreadReason[];
  content_sha256: Sha256;
  space_id?: string | null;
  weights_sha256?: Sha256 | null;
}

/** `header.json` of a `tables@1` artifact; the schema's if/then rules are encoded as unions. */
export type BehaviorStreamHeaderV1 = HeaderCore &
  ({ mode: "causal"; lookahead_us: 0 } | { mode: "windowed_lookahead" | "offline"; lookahead_us: number }) &
  ({ output_class: "named_physical" } | { output_class: "learned_stream"; space_id: string; weights_sha256: Sha256 }) &
  (
    | { representation_kind: "tangent_delta"; tangent_stride_us: number }
    | { representation_kind?: Exclude<RepresentationKind, "tangent_delta">; tangent_stride_us?: number | null }
  );

/** Cell values: numbers, ids, flags, labels, vectors/points, or an explicit `null` (never a silent zero). */
export type Cell = number | string | boolean | null | number[] | number[][];
interface RowBase {
  track_id?: TrackId;
  [column: string]: Cell | undefined;
}
export interface FrameRow extends RowBase {
  pts_us: number;
  dur_us?: number;
  frame_idx?: number;
}
export interface StepRow extends RowBase {
  pts_us?: number;
  step_idx?: number;
}
export interface SpanRow extends RowBase {
  start_us: number;
  end_us: number;
  apex_us?: number;
}
export interface OnceRow extends RowBase {
  entity_id: string;
}

/** Half-open `[start_us, end_us)` a producer could not read; `target_column: null` covers the whole modality. */
export interface UnreadSpan {
  start_us: number;
  end_us: number;
  reason: UnreadReason;
  modality: string;
  track_id: TrackId;
  target_column: string | null;
}

/** Live zero-disk event from a streaming producer (JSON form of Python `isocue.stream.StreamEvent`). */
export type BehaviorStreamEvent =
  | { producer_id: string; table: "frames"; row: FrameRow }
  | { producer_id: string; table: "steps"; row: StepRow }
  | { producer_id: string; table: "spans"; row: SpanRow }
  | { producer_id: string; table: "once"; row: OnceRow }
  | { producer_id: string; table: "unread"; row: UnreadSpan };

/** `voice.acoustics.v1` steps row on the 10 ms grid (`pts_us` = end of hop; `f0_hz` is `null` when unvoiced). */
export interface VoiceAcousticsRow extends StepRow {
  pts_us: number;
  step_idx: number;
  track_id: TrackId;
  rms_dbfs: number;
  f0_hz: number | null;
  periodicity: number;
  speech_prob: number;
  in_speech: boolean;
  pause_us: number;
  clause_us: number;
  clause_count: number;
}

/**
 * `voice.rcs_expressive.v1` (`isocue-voice-rcs`) steps row on the 10 ms grid (`pts_us` = end of hop): one
 * probability per head the loaded weights carry: contrastive word stress, laughter (quiet and overlapping
 * included), acoustic fillers.
 */
export interface VoiceRCSRow extends StepRow {
  pts_us: number;
  step_idx: number;
  track_id: TrackId;
  stress_prob?: number;
  laugh_prob?: number;
  filler_prob?: number;
}

/** Type guard for the closed 17-code unread vocabulary. */
export function isUnreadReason(value: unknown): value is UnreadReason {
  return typeof value === "string" && (UNREAD_REASONS as readonly string[]).includes(value);
}
