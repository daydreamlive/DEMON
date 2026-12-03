// AUTO-GENERATED — do not edit by hand.
//
// Projected from the Python wire-contract registry
//   demos/realtime_motion_graph_web/protocol.py :: wire_contract()
// by demos/realtime_motion_graph_web/scripts/gen_wire_types.py.
//
// Regenerate after any registry change:
//   python demos/realtime_motion_graph_web/scripts/gen_wire_types.py
// Drift-guarded by tests/unit/test_wire_contract.py
// (test_generated_wire_types_match_contract) — a stale copy fails CI.
//
// The `params` command's `raw` payload (the knob set) is described separately
// by the /api/knobs manifest. Binary framing (PCM uploads, the float16 slice
// stream) is documented per-entry in the source registry, not typed here.

export const PROTOCOL_VERSION = 1;

// Knob-manifest schema version (the `version` field served by GET
// /api/knobs and the MCP list_knobs tool). Compare against the live
// manifest to detect a stale build, exactly like PROTOCOL_VERSION.
export const KNOB_SCHEMA_VERSION = 1;

export type CommandName =
  | "params"
  | "loop_band"
  | "prompt"
  | "set_prompt_blend"
  | "set_interp_method"
  | "set_depth"
  | "enable_lora"
  | "disable_lora"
  | "add_lora"
  | "manual_slot_add"
  | "manual_slot_pop"
  | "set_timbre_strength"
  | "set_timbre_source"
  | "set_timbre_fixture"
  | "clear_timbre_source"
  | "set_structure_source"
  | "set_structure_fixture"
  | "clear_structure_source"
  | "swap_source"
  | "write_audio"
  | "midi_transcribe"
  | "analysis_tap"
  | "audio_in"
  | "bounce"
  | "result_latent"
  | "oneshot"
  | "extension_tool";

export const COMMAND_NAMES: readonly CommandName[] = [
  "params",
  "loop_band",
  "prompt",
  "set_prompt_blend",
  "set_interp_method",
  "set_depth",
  "enable_lora",
  "disable_lora",
  "add_lora",
  "manual_slot_add",
  "manual_slot_pop",
  "set_timbre_strength",
  "set_timbre_source",
  "set_timbre_fixture",
  "clear_timbre_source",
  "set_structure_source",
  "set_structure_fixture",
  "clear_structure_source",
  "swap_source",
  "write_audio",
  "midi_transcribe",
  "analysis_tap",
  "audio_in",
  "bounce",
  "result_latent",
  "oneshot",
  "extension_tool",
] as const;

export type EventName =
  | "init_ack"
  | "ready"
  | "error"
  | "params_update"
  | "params_echo"
  | "prompt_blend_echo"
  | "prompt_applied"
  | "lora_catalog"
  | "swap_ready"
  | "swap_failed"
  | "stem_assets"
  | "stem_failed"
  | "depth_applied"
  | "manual_slot_count"
  | "timbre_set"
  | "timbre_cleared"
  | "timbre_failed"
  | "structure_set"
  | "structure_cleared"
  | "structure_failed"
  | "audio_written"
  | "audio_write_failed"
  | "command_failed"
  | "midi_notes"
  | "midi_failed"
  | "bounce_ready"
  | "result_latent"
  | "bounce_failed"
  | "oneshot_ready"
  | "oneshot_slice"
  | "oneshot_done"
  | "oneshot_failed"
  | "analysis_state"
  | "audio_in_ack"
  | "analysis_update"
  | "tool_result";

export const EVENT_NAMES: readonly EventName[] = [
  "init_ack",
  "ready",
  "error",
  "params_update",
  "params_echo",
  "prompt_blend_echo",
  "prompt_applied",
  "lora_catalog",
  "swap_ready",
  "swap_failed",
  "stem_assets",
  "stem_failed",
  "depth_applied",
  "manual_slot_count",
  "timbre_set",
  "timbre_cleared",
  "timbre_failed",
  "structure_set",
  "structure_cleared",
  "structure_failed",
  "audio_written",
  "audio_write_failed",
  "command_failed",
  "midi_notes",
  "midi_failed",
  "bounce_ready",
  "result_latent",
  "bounce_failed",
  "oneshot_ready",
  "oneshot_slice",
  "oneshot_done",
  "oneshot_failed",
  "analysis_state",
  "audio_in_ack",
  "analysis_update",
  "tool_result",
] as const;

export type HandshakeCommandName =
  | "upload_track";

export type HandshakeEventName =
  | "upload_ok"
  | "upload_failed";

// ── Item kinds (elements of typed list fields) ──

export interface NoteAnalysisItem {
  /** Onset in canvas seconds (the frame of params.playback_pos). */
  start_s: number;
  /** Offset in canvas seconds. */
  end_s: number;
  /** MIDI pitch 0-127. */
  pitch: number;
  /** MuScriptor instrument label (e.g. 'piano', 'drums'). No velocity: the model has none. */
  instrument: string;
}

export type AnalysisItem =
  | NoteAnalysisItem;

export interface AnalysisItemByKind {
  note: NoteAnalysisItem;
}

// ── Command payloads (client → server) ──

export interface ParamsCommand {
  type: "params";
  /** Knob name -> value map. The payload schema is the separate /api/knobs manifest; values are clamped/validated server-side. */
  raw: Record<string, unknown>;
  /** Playhead position in SECONDS (not a 0..1 ratio); used for time-keyed curve sampling. */
  playback_pos?: number;
  /** Circular source-preservation envelope: 2..256 finite numbers in [0,1], equally spaced over the playable source (endpoint excluded). Last sample interpolates back to first. Adds a per-position X0 floor above scalar x0_target during late denoising; does not change denoise. Absent retains; null/empty clears; invalid updates retain the previous curve. Requires ready.capabilities.source_preservation. This is latent preservation, not exact PCM masking. */
  sa3_preservation_curve?: unknown[] | null;
  /** Optional stationary render placement in absolute buffer/song seconds. A finite value renders exactly at that position, bypassing transport lead and loop-band snapping. Absent retains the prior anchor; null clears it. */
  render_anchor_s?: number | null;
  /** Optional BATCH of stationary render anchors (absolute buffer/song seconds), rendered back-to-back one window per tick whenever the scalar render_anchor_s is clear (the scalar preempts; the queue resumes when it clears). Each anchor is popped after its window emits. A list REPLACES the prior queue; absent retains it; null/empty clears it. Gated on ready.capabilities.render_anchor_queue — older servers ignore the field. Non-finite entries are dropped; length is capped server-side (1024). Like the scalar anchor, IGNORED in walk-window mode (sources longer than walk_window_s): the DiT holds one chunk and cannot render outside it — clients must not queue-warm walk sources. */
  render_anchor_queue_s?: unknown[] | null;
  /** Client monotonic send time in seconds (performance.now()/1000; arbitrary origin). Lets the server estimate how stale a playback_pos report is when messages queue (network congestion, recv backlog) and advance its playhead estimate accordingly. Optional: absent on older clients, which get the uncompensated behavior. */
  client_time?: number | null;
  /** Flow-control ack: cumulative bytes of binary slice frames received on this connection. The server holds back slice emission while its sent-bytes minus this ack exceeds the in-flight window (DEMON_SLICE_WINDOW_BYTES, default 256 KiB) so a bandwidth-limited link receives fresh slices at link rate instead of an ever-staler buffered backlog. Optional; absent on older clients = no flow control. */
  slice_bytes_rx?: number | null;
  /** Worst observed slice landing lead since the previous params message: how far AHEAD of the audible playhead the most-behind audio slice landed when the client applied it (negative = it landed in already-played audio and the raw source was heard). Folded modulo track duration. The server widens its playback lead to keep this positive — covering network transit and client main-thread scheduling (e.g. throttled background tabs). Optional; omitted when no slice arrived since the last report. */
  slice_lead_s?: number | null;
}

export interface LoopBandCommand {
  type: "loop_band";
  /** Loop start in seconds; null/degenerate clears. */
  start_sec?: number | null;
  /** Loop end in seconds; null/degenerate clears. */
  end_sec?: number | null;
}

export interface PromptCommand {
  type: "prompt";
  /** Prompt A (wire text; enabled-LoRA triggers are prepended client-side). */
  tags: string;
  /** Optional prompt B, cached for A/B blend. */
  tags_b?: string;
  /** Optional BPM override for structured conditioning metadata. Does not retime or time-stretch the source audio. */
  bpm?: number;
  /** Musical key, e.g. "C major". */
  key?: string;
  /** Meter numerator, e.g. "3"/"4"/"6". */
  time_signature?: string;
}

export interface SetPromptBlendCommand {
  type: "set_prompt_blend";
  /** 0.0 = A, 1.0 = B. Clamped to [0,1]. */
  value: number;
}

export interface SetInterpMethodCommand {
  type: "set_interp_method";
  /** Which live blend to retune. */
  path: "prompt" | "timbre" | "structure" | "feedback";
  /** Interpolation curve. */
  method: "slerp" | "linear";
}

export interface SetDepthCommand {
  type: "set_depth";
  /** Target ring depth; clamped to [1, max_pipeline_depth]. */
  value: number;
}

export interface EnableLoraCommand {
  type: "enable_lora";
  /** LoRA id/stem (see /api/loras). A value matching no catalog id exactly is resolved as a case-insensitive stem/display-name alias over the compatible subset of the catalog; the enable lands on (and the catalog echo shows) the canonical id. */
  id: string;
  /** Target strength the refit lands at. */
  strength?: number;
}

export interface DisableLoraCommand {
  type: "disable_lora";
  /** LoRA id/stem; same alias resolution as enable_lora. */
  id: string;
}

export interface AddLoraCommand {
  type: "add_lora";
  /** Id to store it under; becomes the filename stem and the lora_str_<id> knob name. [A-Za-z0-9._-], <=64 chars. */
  id: string;
  /** https URL to fetch the .safetensors from. Host must be allow-listed on the pod (DEMON_LORA_URL_HOSTS). */
  url: string;
}

export interface ManualSlotAddCommand {
  type: "manual_slot_add";
}

export interface ManualSlotPopCommand {
  type: "manual_slot_pop";
}

export interface SetTimbreStrengthCommand {
  type: "set_timbre_strength";
  /** 1.0 = full reference, 0.0 = silence baseline. Clamped to [0,1]. */
  value: number;
}

export interface SetTimbreSourceCommand {
  type: "set_timbre_source";
  /** Label echoed back in timbre_set. */
  name?: string;
}

export interface SetTimbreFixtureCommand {
  type: "set_timbre_fixture";
  /** Fixture name (see /api/fixtures). */
  name: string;
}

export interface ClearTimbreSourceCommand {
  type: "clear_timbre_source";
}

export interface SetStructureSourceCommand {
  type: "set_structure_source";
  /** Label echoed back in structure_set. */
  name?: string;
}

export interface SetStructureFixtureCommand {
  type: "set_structure_fixture";
  /** Fixture name (see /api/fixtures). */
  name: string;
}

export interface ClearStructureSourceCommand {
  type: "clear_structure_source";
}

export interface SwapSourceCommand {
  type: "swap_source";
  /** Optional new prompt A. */
  tags?: string;
  /** Optional BPM override for the swapped source's structured conditioning metadata. */
  bpm?: number;
  key?: string;
  time_signature?: string;
  /** Source label; for server-side loads, the fixture/upload name to read off the pod's disk. */
  fixture_name?: string;
  /** For uploads: which model-ripped stem feeds inference. */
  stem_source_mode?: "full" | "vocals" | "instruments";
  /** When true, the server loads the named source off its own disk and NO binary frame is sent. */
  use_server_source?: boolean;
  /** Opt-in swap-resize: the render window (s) to re-derive for the new source, on backends whose geometry is otherwise frozen at session create (SA3). Honored only when ready's capabilities declare swap_resize — the session then re-conditions at the new duration and swap_ready carries the RESIZED duration + buffer. Absent/ignored = the legacy fixed-geometry swap (source padded/truncated into the old window). */
  duration_s?: number | null;
  /** Describes a compact binary frame: {encoding: f32le|s16le, channels: the full channel count, present: the channels the frame carries, in its order (default all)}. The frame's <II header gives its own channel count, which must equal len(present); every other channel is silence, and s16le samples read as value / 32768. Honored only when ready's capabilities declare compact_pcm. Absent = the full float32 frame. */
  pcm?: Record<string, unknown>;
  /** Optional per-stream keep for a stream layout, e.g. {drums: [[s0, e0], [s1, e1]]} (a list of [start_s, end_s] ranges; a single [start_s, end_s] is one range): the stream keeps its upload on those ranges and the layout generates around them. Handed to the layout's encode_source as keep=; the layout validates it. Absent = no change. */
  keep?: Record<string, unknown>;
  /** Optional in-place grow for a stream layout, e.g. {from_s: 16.0} (the session grows to duration_s from that point, keeping what it already made). Handed to the layout's encode_source as grow=; the layout validates it. Absent = no change. */
  grow?: Record<string, unknown>;
  /** Optional streams given as latents: {dtype: 'float16', shape: [P, C, L], streams: [k0, k1, ...]} (P streams, indices ascending, no repeats). ONE more binary frame follows the PCM frame: raw little-endian float16, P x C x L values, stream streams[i] at [i]. Each such stream takes its latent as its input as it is (no encode); its PCM channels are ignored. Honored only when ready's capabilities declare swap_latent; otherwise, or on any mismatch (frame length, shape, streams, L not the session's), the swap is refused with swap_failed. Absent = every stream from its PCM. */
  latent?: Record<string, unknown>;
}

export interface WriteAudioCommand {
  type: "write_audio";
  /** Where the buffer's first sample lands on the source, in playback seconds (sample-exact; no frame or grid alignment required). Default 0. Audio past the source end is trimmed, never wrapped. */
  at_s?: number | null;
  /** replace = overwrite the span (declicked against the existing audio at the edges); sum = overdub on top of what's there. */
  mix?: "replace" | "sum";
  /** fill = treat the buffer as ONE period of a loop and lay it across the whole source, phase-anchored at at_s (sample-exact audio-domain tiling; any period length works). Default none = write once. */
  repeat?: "none" | "fill";
  /** The source generation this write targets (from ready/swap_ready, bumped by every swap). A mismatch is rejected with audio_write_failed instead of splicing into the wrong source. Omit to write against whatever is live. */
  source_epoch?: number | null;
  /** Re-encode the self-timbre conditioning against the updated source (~+50 ms). Ignored when a timbre override is active. Default false. */
  refresh_timbre?: boolean;
}

export interface MidiTranscribeCommand {
  type: "midi_transcribe";
  /** Client-chosen token echoed on midi_notes / midi_failed so the answer can be matched to the clip it was asked for. */
  request_id: string;
}

export interface AnalysisTapCommand {
  type: "analysis_tap";
  /** Analyzer name, one of ready.capabilities.analysis_taps (e.g. 'notes'). */
  tap: string;
  /** true enables (or re-configures) the tap; false disables it. */
  enabled: boolean;
  /** Per-analyzer options, validated by the analyzer. notes: {size: small|medium|large, instruments: [MuScriptor names], horizon_s: 4..30 (default 8; how far ahead of the playhead ring canvases are analysed)}. Unknown options fail the enable. */
  options?: Record<string, unknown>;
}

export interface AudioInCommand {
  type: "audio_in";
  /** Client frame counter, +1 per frame. A seq that does not advance (the client restarted its stream) starts a new take; a skipped seq is a gap. */
  seq: number;
  /** The frame's position on the client's stream clock, seconds since its capture started. Optional: without it frames are contiguous and gaps come from seq. A gap up to 2 s is filled with silence; a longer one, or a step back, starts a new take. */
  start_s?: number | null;
}

export interface BounceCommand {
  type: "bounce";
  /** Client-chosen token echoed on bounce_ready / bounce_failed. */
  request_id: string;
}

export interface ResultLatentCommand {
  type: "result_latent";
  /** Caller's correlation id, echoed on the result_latent answer. */
  token: string;
}

export interface OneshotCommand {
  type: "oneshot";
  /** Client-chosen token echoed on oneshot_ready / oneshot_failed. */
  request_id: string;
  /** One version per seed (integers >= 0, at most 16). Required unless redo is set. */
  seeds?: unknown[];
  /** Knob values for these renders (same names as params), over the session's current ones. A stream layout adds its own per-version values on top (multistem: every stem's seed knob = the version seed). */
  knobs?: Record<string, unknown>;
  /** {id?, stream?, streams?, seed, denoise?, latent?}: re-denoise streams `streams` (0-based; `stream` is the single form, both given must agree) of a held version from `seed`, every other stream given from it. The held version is kept version `id` (an id from oneshot_ready) or `latent` {dtype: 'float16', shape: [n_streams, C, L]}: client-held state, sent as ONE binary frame after this header (raw little-endian float16, C-order); never both. `denoise` (0 < d <= 1, default 1): a number for every regenerated stream or a list in `streams` order; d < 1 adjusts that stream from its own held slice. seeds is ignored. The reply carries the regenerated streams only (ascending), under a new id. */
  redo?: Record<string, unknown> | null;
  /** Also return every version's full latent (every stream, also on a redo): a second binary frame after the PCM, announced by oneshot_ready.latents. */
  return_latents?: boolean;
  /** Per-stream weights (numbers >= 0, one per stream), under render_decode "windows": each version is decoded whole before its first oneshot_slice goes out, and that slice carries the version's `peaks`. Ignored by the song path. */
  mix?: unknown[] | null;
}

export interface ExtensionToolCommand {
  type: "extension_tool";
  /** Tool name, one the session's model extension declares in its tool_specs. */
  name: string;
  /** The tool's arguments, an object matching the tool's schema. The extension validates them; the server does not read them. */
  args: Record<string, unknown>;
  /** Caller's correlation id, echoed on tool_result. */
  token: string;
}

// ── Event payloads (server → client) ──

export interface InitAckEvent {
  type: "init_ack";
  /** Server-minted session id, sent as soon as log context binds so client startup failures correlate with pod logs. */
  session_id?: string;
  /** The config client_id echoed back, or null when the client sent none. */
  client_id?: string | null;
  /** This server understands config.text_only (pure text-to-audio, no source upload). Absent on servers that predate it. This is the ONLY pre-upload capability signal: it lands after config parse but before the audio recv, which is exactly when a client must decide whether to send a PCM frame. */
  supports_text_only?: boolean;
}

export interface ReadyEvent {
  type: "ready";
  duration: number;
  channels: number;
  sample_rate: number;
  /** Full catalog; entries carry a server-computed `compatible` bool (backend predicate — can this engine load it?) so clients filter/grey without re-deriving scale rules. */
  lora_catalog?: unknown[];
  lora_dir?: string;
  bpm?: number | null;
  key?: string | null;
  time_signature?: string | null;
  checkpoint?: string;
  checkpoint_scale?: string;
  pipeline_depth?: number;
  max_pipeline_depth?: number;
  /** LoRA ids the server will auto-enable on the first tick (from the session's initial enable set); empty when none. */
  lora_pending_enable?: unknown[];
  /** Server-minted session id, echoed for client/analytics log correlation. */
  session_id?: string;
  /** Source generation counter (0 at create, bumped by every swap). Echo it in write_audio to pin a write to the source it was computed against. */
  source_epoch?: number;
  /** Backend-declared audio geometry: {sample_rate, channels, chunk_rate_hz, duration_s|null}. chunk_rate_hz is the generation cadence (latent fps for diffusion, frame rate for AR models); duration_s null is reserved for endless streams. */
  geometry?: Record<string, unknown>;
  /** Backend capability mask: {capability: bool} over the Capabilities fields (swap, timbre, structure, lora, ...), plus analysis_taps: the analyzer names this pod can run as analysis_tap channels (empty list when none). Client panels and MCP tools gate on it; commands tagged with a matching `requires` fail with command_failed when the bit is false. */
  capabilities?: Record<string, unknown>;
  /** Names of the localhost side services this server proxies at /tools/<name>/<path> (GET/POST/PUT/DELETE, header X-Demon-Session: <session_id>) whose /health answered 200 recently; empty when none. Absent on older servers. */
  tools?: unknown[];
  /** Per-session knob manifest: the same {version, knobs} envelope GET /api/knobs serves, but backend-owned and session-resolved (SDE mode, enabled lora_str_<id> knobs). /api/knobs remains the static pre-session probe. */
  knob_manifest?: Record<string, unknown>;
  /** Active manual steering slot count; drives the client's man_*_<N> row rendering. Updated live via the manual_slot_count event. */
  manual_slot_count?: number;
  /** Server-imposed ceiling on manual steering slots; gates the client's + button. */
  manual_slot_cap?: number;
  /** True when the session's checkpoint has a reachable steering-vector bundle; false hides the steering surface (the steer_*\/man_* knobs are absent from the manifest too). */
  steering_available?: boolean;
  /** Present only for a config with derived_windows: the initial buffer is silent, so NO binary frame follows and the client builds frames × channels of zeros itself. */
  window?: "silent";
  /** The initial buffer's frame count, sent with window. */
  frames?: number;
}

export interface ErrorEvent {
  type: "error";
  code?: string;
  message?: string;
  build_command?: string;
  /** Present only on the engine_not_built code: the source duration whose TRT profile is missing. */
  duration_s?: number;
}

export interface ParamsUpdateEvent {
  type: "params_update";
  /** Applied params + runtime telemetry (num_gens, tick_ms, dec_ms). */
  params: Record<string, unknown>;
}

export interface ParamsEchoEvent {
  type: "params_echo";
  raw: Record<string, unknown>;
}

export interface PromptBlendEchoEvent {
  type: "prompt_blend_echo";
  value: number;
}

export interface PromptAppliedEvent {
  type: "prompt_applied";
  tags?: string;
}

export interface LoraCatalogEvent {
  type: "lora_catalog";
  /** Same entry shape as ready.lora_catalog, including the server-computed `compatible` bool. */
  catalog: unknown[];
}

export interface SwapReadyEvent {
  type: "swap_ready";
  duration: number;
  sample_rate: number;
  channels: number;
  bpm?: number | null;
  key?: string | null;
  time_signature?: string | null;
  fixture_name?: string | null;
  /** Source generation counter after this swap; write_audio sends targeting the old source are rejected. */
  source_epoch?: number;
  /** Present only for a config with derived_windows: NO binary frame follows. silent = the new buffer is frames × channels of zeros; kept = the swap left the playing buffer as it is, so the client keeps its own. */
  window?: "silent" | "kept";
  /** The new buffer's frame count, sent with window. */
  frames?: number;
}

export interface SwapFailedEvent {
  type: "swap_failed";
  error?: string;
  /** Present only when the swap failed on a missing TRT engine: the command to build the profile for the new source's duration. */
  build_command?: string;
}

export interface StemAssetsEvent {
  type: "stem_assets";
  fixture_name: string;
  sample_rate: number;
  channels: number;
  frames: number;
  /** Ordered subset of ("vocals","instruments"). */
  stems: unknown[];
  source_mode?: "full" | "vocals" | "instruments";
}

export interface StemFailedEvent {
  type: "stem_failed";
  fixture_name?: string;
  error?: string;
}

export interface DepthAppliedEvent {
  type: "depth_applied";
  /** The clamped applied depth. */
  value: number;
}

export interface ManualSlotCountEvent {
  type: "manual_slot_count";
  /** The live manual steering slot count after the command. */
  count: number;
}

export interface TimbreSetEvent {
  type: "timbre_set";
  name: string;
  duration: number;
}

export interface TimbreClearedEvent {
  type: "timbre_cleared";
}

export interface TimbreFailedEvent {
  type: "timbre_failed";
  error?: string;
}

export interface StructureSetEvent {
  type: "structure_set";
  name: string;
  duration: number;
}

export interface StructureClearedEvent {
  type: "structure_cleared";
}

export interface StructureFailedEvent {
  type: "structure_failed";
  error?: string;
}

export interface AudioWrittenEvent {
  type: "audio_written";
  start_s: number;
  end_s: number;
  /** The source generation the write landed on (matches ready/swap_ready). */
  source_epoch: number;
}

export interface AudioWriteFailedEvent {
  type: "audio_write_failed";
  error?: string;
}

export interface CommandFailedEvent {
  type: "command_failed";
  /** The rejected command's wire name. */
  command: string;
  /** The Capabilities field the command needs and the session's backend doesn't declare. */
  requires: string;
  /** Human-readable reason. */
  error?: string;
}

export interface MidiNotesEvent {
  type: "midi_notes";
  /** Echo of the midi_transcribe request_id. */
  request_id: string;
  /** Note events, sorted by start: {start_s, end_s, pitch, instrument}. Times are seconds from the start of the uploaded clip; pitch is MIDI 0-127; instrument is MuScriptor's label (e.g. 'drums', 'electric_bass'). No velocity — the model does not predict it. */
  notes: unknown[];
  /** Transcriber size that ran (small|medium|large). */
  model?: string;
  /** Length of the transcribed clip. */
  duration_s?: number;
  /** Transcription wall time, for telemetry. */
  wall_s?: number;
}

export interface MidiFailedEvent {
  type: "midi_failed";
  /** Echo of the midi_transcribe request_id (empty when the header itself was bad). */
  request_id?: string;
  error?: string;
}

export interface BounceReadyEvent {
  type: "bounce_ready";
  /** Echo of the bounce request_id. */
  request_id: string;
  sample_rate: number;
  channels: number;
  /** Samples per channel in the binary frame (the playable duration). */
  frames: number;
  /** Generation counter at render time (same counter as params_update.num_gens). */
  num_gens: number;
}

export interface ResultLatentEvent {
  type: "result_latent";
  /** Echo of the result_latent token. */
  token: string;
  /** true when a latent follows; false when there is none yet (nothing rendered since the session or the last swap began) or the backend has none. */
  ok: boolean;
  /** Why ok is false; empty when ok. */
  message: string;
  /** Present when ok: {dtype: 'float16', shape: [S, C, L], bytes} (S = every stream, in order). */
  latent?: Record<string, unknown>;
  /** The session's source_epoch at the copy (as on ready / swap_ready). */
  source_epoch: number;
}

export interface BounceFailedEvent {
  type: "bounce_failed";
  /** Echo of the bounce request_id. */
  request_id: string;
  error?: string;
}

export interface OneshotReadyEvent {
  type: "oneshot_ready";
  /** Echo of the oneshot request_id. */
  request_id: string;
  /** Per version: the id of its kept latent (the handle a redo names). */
  ids: unknown[];
  /** Per version: its seed. */
  seeds: unknown[];
  /** The stream indices carried per version (every stream, or a redo's one). */
  streams: unknown[];
  sample_rate: number;
  /** Channels per stream (2). */
  channels: number;
  /** Samples per channel per stream (the playable duration). */
  frames: number;
  /** Sample format of the binary frame: pcm_s16le. */
  encoding: string;
  /** Server wall time per phase: generate, decode, pack, total. */
  ms: Record<string, unknown>;
  /** The kept id a redo started from; null for a plain render and for a redo from a client-held latent. */
  redo_of?: string | null;
  /** {n_streams, channels, frames, seconds}: the geometry a held latent must match (shape [n_streams, channels, frames], frames per stream). */
  latent_header?: Record<string, unknown>;
  /** {dtype: 'float16', shape: [V, n_streams, C, L], bytes}: present when the request set return_latents; a second binary frame follows the PCM. */
  latents?: Record<string, unknown>;
}

export interface OneshotSliceEvent {
  type: "oneshot_slice";
  /** Echo of the oneshot request_id. */
  request_id: string;
  /** The version's kept id (the id oneshot_ready would carry). */
  version: string;
  seed: number;
  /** Window index from 0, in song order. */
  index: number;
  /** Windows in this version. */
  count: number;
  /** First delivery-rate frame of the kept slice. */
  start_frame: number;
  frames: number;
  /** 2 x n_streams; stream k on channels 2k, 2k + 1. */
  channels: number;
  sample_rate: number;
  /** slice_f16_zstd: the binary frame is a ring slice frame (SLICE_HDR_FMT header, flags SLICE_FLAG_DELTA against a zero basis, num_gens = index) + zstd of the float16 [frames, channels] samples. */
  encoding: string;
  /** On the first slice of a request that set `mix`: {mix, streams} over the whole version's float16 samples: mix = max |L|, |R| of the streams summed at the mix weights; streams = max |x| of each stream, in stream order. */
  peaks?: Record<string, unknown>;
  /** A request that set `mix`: this slice is the version's mix (the streams summed at the weights, stereo, channels 2, not clamped), sent over the whole window plan before the streams' slices; index counts the mix's own windows. */
  mix?: boolean;
}

export interface OneshotDoneEvent {
  type: "oneshot_done";
  /** Echo of the oneshot request_id. */
  request_id: string;
  version: string;
  seed: number;
  /** The song's length (delivery-rate frames). */
  frames: number;
  channels: number;
  sample_rate: number;
  windows: number;
  /** Hex sha256 of the assembled song as int16 floor(x * 32767 + 0.5) (float64, clamped), laid out as one oneshot_ready version: stream-major, each stream [frames, 2] interleaved, little-endian. */
  sha256: string;
  /** Server wall time: generate, first_slice (DiT end to the first slice), decode, pack, windows_wall. */
  ms: Record<string, unknown>;
  /** As on oneshot_ready. */
  latent_header?: Record<string, unknown>;
  /** {dtype: 'float16', shape: [1, n_streams, C, L], bytes}: present when the request set return_latents; ONE binary frame follows. */
  latents?: Record<string, unknown>;
}

export interface OneshotFailedEvent {
  type: "oneshot_failed";
  /** Echo of the oneshot request_id. */
  request_id: string;
  error?: string;
}

export interface AnalysisStateEvent {
  type: "analysis_state";
  /** Analyzer name. */
  tap: string;
  enabled: boolean;
  /** Engine that runs the tap (e.g. 'muscriptor'); empty when it never started. */
  engine: string;
  /** Model size loaded (small|medium|large). */
  size: string;
  /** Licence text of the model; show it verbatim. */
  licence: string;
  /** lookahead: ring canvas, cells ahead of the playhead first. confirm: append-only canvas, cells behind the write frontier. no_playhead: ring canvas without playhead reports, write order. backoff: held back to protect generation. off: disabled. */
  mode: "lookahead" | "confirm" | "no_playhead" | "backoff" | "off";
  /** User-facing error, or null. */
  error: string | null;
  /** Cumulative live requests withdrawn or dropped (queue full, stale result, engine busy). */
  dropped: number;
}

export interface AudioInAckEvent {
  type: "audio_in_ack";
  /** Newest audio_in frame applied. */
  seq: number;
  /** Write frontier after it, canvas seconds of the current take. */
  frontier_s: number;
}

export interface AnalysisUpdateEvent {
  type: "analysis_update";
  tap: string;
  /** Monotonic per session; a lower seq for the same range is ignored. */
  seq: number;
  /** Source generation the items were analysed from; an update older than the last clear is ignored. */
  source_epoch: number;
  /** Start of the replaced range, canvas seconds. */
  range_start_s: number;
  /** Length of the replaced range. */
  span_s: number;
  /** provisional: the region may still be rewritten. settled: append-only audio behind the frontier, or ring audio the playhead passed unchanged. */
  basis: "provisional" | "settled";
  /** The playhead had already passed range_start_s when the items arrived. */
  late: boolean;
  /** Drop every item of this tap first (on enable and swap; items empty). */
  clear: boolean;
  /** Item kind of every element of items. */
  kind: "note";
  /** Items whose start_s lies in [range_start_s, range_start_s + span_s); they replace the tap's items in that range. */
  items: AnalysisItem[];
  /** Server playhead estimate at publish, or null without one. */
  playhead_s: number | null;
  /** Engine wall time for this range. */
  wall_s: number;
}

export interface ToolResultEvent {
  type: "tool_result";
  /** Echo of the extension_tool token. */
  token: string;
  /** Echo of the tool name. */
  name: string;
  /** true when the call applied; false when it was refused (nothing changed). */
  ok: boolean;
  /** One line for the caller: what applied, or why it was refused. */
  message: string;
  /** Tool-defined JSON state after the call, or null. */
  state: Record<string, unknown> | null;
}

// ── Session-init config (client → server, sent at handshake) ──

export interface SessionConfigPayload {
  sde?: boolean;
  lora?: boolean;
  vae_window?: number;
  crop?: number;
  depth?: number;
  steps?: number;
  prompt?: string;
  bpm?: number | null;
  prompt_b?: string | null;
  fast_vae?: boolean;
  walk_window?: boolean;
  walk_window_s?: number;
  lead_floor_s?: number;
  lead_ceiling_s?: number;
  lead_release_tau_s?: number;
  fixture_name?: string | null;
  use_server_fixture?: boolean;
  stem_source_mode?: string | null;
  enabled_loras?: unknown[];
  lora_strengths?: Record<string, unknown>;
  lora_paths?: unknown[];
  client_id?: string | null;
  backend?: string;
  checkpoint?: string | null;
  text_only?: boolean;
  render_only?: boolean;
  telemetry_version?: number | null;
  derived_windows?: boolean;
  stereo_mix?: boolean;
  slice_emit_trim?: boolean;
  /** Fixed generation duration for sa3 sessions, seconds. Absent or null derives it from the uploaded source audio length (the audio-to-audio anchor); SA3 conditioning is captured per (prompt, duration), so this is fixed for the session lifetime. */
  sa3_duration_s?: number | null;
  /** Song-length label (seconds_total) for this sa3 session. Absent or null keeps the server default (a label longer than the loop: a crop of a longer file, so the loop never composes an ending). 0 labels the render with its own length, the upstream whole-file semantics: a one-shot decays to silence inside the loop. Fixed for the session lifetime. */
  sa3_song_seconds?: number | null;
  /** Rolling-window length for minimax sessions, seconds: the tape the append-only frontier overwrites and the player loops, NOT a song length. The piece ends when the autoregressive stage emits end-of-audio (ceiling 9000 frames at 25 Hz = 360 s). Absent or null = 60 s. */
  minimax_duration_s?: number | null;
  /** Lyrics for the minimax autoregressive stage. Absent or null = "[instrumental]", upstream's no-singing convention (the tokenizer refuses an empty lyric). */
  minimax_lyrics?: string | null;
  /** Drive the minimax autoregressive stage as one CUDA graph per frame over a static KV cache (default true). False selects the plain torch loop, kept for parity work against saved captures. */
  minimax_ar_graph?: boolean | null;
  /** Seed for the minimax autoregressive stage, i.e. the composition. Absent or null = a fresh random seed per session (echoed as minimax_ar_seed in params); give one to replay a composition for the same prompt and lyrics. The shared seed knob only seeds the renderer's noise. */
  minimax_seed?: number | null;
  /** Lyrics for yue2 sessions in YuE section format ([Verse], [Chorus], [Outro] headers, one lyric line per line). Absent or null renders an instrumental song. Fixed for the session lifetime. */
  yue2_lyrics?: string | null;
  /** Longest song yue2 may compose, seconds (2 to 100, clamped). The model decides the actual length within it. Absent or null allows 100 s. Fixed for the session lifetime. */
  yue2_duration_s?: number | null;
  /** Capture canvas length for live_input sessions created without a source, seconds: audio_in frames fill it, and when it is full a new take starts (swap_ready, new source_epoch). Clamped to 30..1800; absent or null = 240. Ignored for a session created from an uploaded clip (the clip is the canvas). */
  live_input_capture_s?: number | null;
  // SessionConfig is permissive; extras pass through.
  [k: string]: unknown;
}

// ── Init-phase upload handshake ──

export interface UploadTrackCommand {
  type: "upload_track";
  /** Requested track label; deduped server-side. */
  name?: string;
  /** Optional key override; forces a re-encode instead of the content-dedup fast path. */
  key?: string;
  /** Optional meter override; same effect as key. */
  time_signature?: string;
}

export interface UploadOkEvent {
  type: "upload_ok";
  /** Final persisted track name (may differ from the requested name after dedup/uniquify). */
  name: string;
  bpm?: number;
  key?: string;
  time_signature?: string;
  duration_s?: number;
  samples?: number;
  /** True when the vocal/instrument stem rip is still running on a background thread. The track is immediately swappable (full source); stems land later via a pushed stem_assets frame on the live session (or stem_failed). */
  stems_pending?: boolean;
}

export interface UploadFailedEvent {
  type: "upload_failed";
  error?: string;
}

// ── Discriminated unions ──

export type WireCommand =
  | ParamsCommand
  | LoopBandCommand
  | PromptCommand
  | SetPromptBlendCommand
  | SetInterpMethodCommand
  | SetDepthCommand
  | EnableLoraCommand
  | DisableLoraCommand
  | AddLoraCommand
  | ManualSlotAddCommand
  | ManualSlotPopCommand
  | SetTimbreStrengthCommand
  | SetTimbreSourceCommand
  | SetTimbreFixtureCommand
  | ClearTimbreSourceCommand
  | SetStructureSourceCommand
  | SetStructureFixtureCommand
  | ClearStructureSourceCommand
  | SwapSourceCommand
  | WriteAudioCommand
  | MidiTranscribeCommand
  | AnalysisTapCommand
  | AudioInCommand
  | BounceCommand
  | ResultLatentCommand
  | OneshotCommand
  | ExtensionToolCommand;

export type WireEvent =
  | InitAckEvent
  | ReadyEvent
  | ErrorEvent
  | ParamsUpdateEvent
  | ParamsEchoEvent
  | PromptBlendEchoEvent
  | PromptAppliedEvent
  | LoraCatalogEvent
  | SwapReadyEvent
  | SwapFailedEvent
  | StemAssetsEvent
  | StemFailedEvent
  | DepthAppliedEvent
  | ManualSlotCountEvent
  | TimbreSetEvent
  | TimbreClearedEvent
  | TimbreFailedEvent
  | StructureSetEvent
  | StructureClearedEvent
  | StructureFailedEvent
  | AudioWrittenEvent
  | AudioWriteFailedEvent
  | CommandFailedEvent
  | MidiNotesEvent
  | MidiFailedEvent
  | BounceReadyEvent
  | ResultLatentEvent
  | BounceFailedEvent
  | OneshotReadyEvent
  | OneshotSliceEvent
  | OneshotDoneEvent
  | OneshotFailedEvent
  | AnalysisStateEvent
  | AudioInAckEvent
  | AnalysisUpdateEvent
  | ToolResultEvent;

export type HandshakeCommand =
  | UploadTrackCommand;

export type HandshakeEvent =
  | UploadOkEvent
  | UploadFailedEvent;
