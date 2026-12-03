// AUTO-GENERATED — do not edit by hand.
//
// Projected from the Python wire-contract registry
//   demos/realtime_motion_graph_web/protocol.py :: wire_contract()
// by demos/realtime_motion_graph_web/scripts/gen_wire_types.py.
//
// Regenerate after any registry change:
//   python demos/realtime_motion_graph_web/scripts/gen_wire_types.py
// Drift-guarded by tests/unit/test_wire_contract.py
// (test_generated_wire_types_hpp_match_contract) — a stale copy fails CI.
//
// Contract-types-ONLY and JSON-library-agnostic: this header declares NO
// structs and pulls in NO JSON dependency. It provides the wire VOCABULARY as
// string constants — message "type" names, JSON field keys, and enum option
// values — so a C++ client (the rtmg-vst plugin) references generated names
// instead of hand-copied literals while keeping its own (de)serialization.
//
// The `params` command's `raw` payload (the knob set) is described separately
// by the /api/knobs manifest. Binary framing (PCM uploads, the float16 slice
// stream) is documented per-entry in the source registry, not encoded here.

#pragma once

namespace demon::wire {

inline constexpr int kProtocolVersion = 1;

// Knob-manifest schema version (the `version` field served by GET
// /api/knobs and the MCP list_knobs tool). Compare against the live
// manifest to detect a stale build, exactly like kProtocolVersion.
inline constexpr int kKnobSchemaVersion = 1;

// The JSON discriminator key carried by every command and event.
inline constexpr const char* kTypeKey = "type";

// ── Item kinds (elements of typed list fields) ──

namespace item {

  namespace analysis_item {

    namespace note {
      /** Onset in canvas seconds (the frame of params.playback_pos). */
      inline constexpr const char* kStartS = "start_s";
      /** Offset in canvas seconds. */
      inline constexpr const char* kEndS = "end_s";
      /** MIDI pitch 0-127. */
      inline constexpr const char* kPitch = "pitch";
      /** MuScriptor instrument label (e.g. 'piano', 'drums'). No velocity: the model has none. */
      inline constexpr const char* kInstrument = "instrument";
    }  // namespace note

  }  // namespace analysis_item

}  // namespace item

// ── Command payloads (client → server) ──

namespace command {

  namespace params {
    inline constexpr const char* kType = "params";
    /** Knob name -> value map. The payload schema is the separate /api/knobs manifest; values are clamped/validated server-side. */
    inline constexpr const char* kRaw = "raw";
    /** Playhead position in SECONDS (not a 0..1 ratio); used for time-keyed curve sampling. */
    inline constexpr const char* kPlaybackPos = "playback_pos";
    /** Circular source-preservation envelope: 2..256 finite numbers in [0,1], equally spaced over the playable source (endpoint excluded). Last sample interpolates back to first. Adds a per-position X0 floor above scalar x0_target during late denoising; does not change denoise. Absent retains; null/empty clears; invalid updates retain the previous curve. Requires ready.capabilities.source_preservation. This is latent preservation, not exact PCM masking. */
    inline constexpr const char* kSa3PreservationCurve = "sa3_preservation_curve";
    /** Optional stationary render placement in absolute buffer/song seconds. A finite value renders exactly at that position, bypassing transport lead and loop-band snapping. Absent retains the prior anchor; null clears it. */
    inline constexpr const char* kRenderAnchorS = "render_anchor_s";
    /** Optional BATCH of stationary render anchors (absolute buffer/song seconds), rendered back-to-back one window per tick whenever the scalar render_anchor_s is clear (the scalar preempts; the queue resumes when it clears). Each anchor is popped after its window emits. A list REPLACES the prior queue; absent retains it; null/empty clears it. Gated on ready.capabilities.render_anchor_queue — older servers ignore the field. Non-finite entries are dropped; length is capped server-side (1024). Like the scalar anchor, IGNORED in walk-window mode (sources longer than walk_window_s): the DiT holds one chunk and cannot render outside it — clients must not queue-warm walk sources. */
    inline constexpr const char* kRenderAnchorQueueS = "render_anchor_queue_s";
    /** Client monotonic send time in seconds (performance.now()/1000; arbitrary origin). Lets the server estimate how stale a playback_pos report is when messages queue (network congestion, recv backlog) and advance its playhead estimate accordingly. Optional: absent on older clients, which get the uncompensated behavior. */
    inline constexpr const char* kClientTime = "client_time";
    /** Flow-control ack: cumulative bytes of binary slice frames received on this connection. The server holds back slice emission while its sent-bytes minus this ack exceeds the in-flight window (DEMON_SLICE_WINDOW_BYTES, default 256 KiB) so a bandwidth-limited link receives fresh slices at link rate instead of an ever-staler buffered backlog. Optional; absent on older clients = no flow control. */
    inline constexpr const char* kSliceBytesRx = "slice_bytes_rx";
    /** Worst observed slice landing lead since the previous params message: how far AHEAD of the audible playhead the most-behind audio slice landed when the client applied it (negative = it landed in already-played audio and the raw source was heard). Folded modulo track duration. The server widens its playback lead to keep this positive — covering network transit and client main-thread scheduling (e.g. throttled background tabs). Optional; omitted when no slice arrived since the last report. */
    inline constexpr const char* kSliceLeadS = "slice_lead_s";
  }  // namespace params

  namespace loop_band {
    inline constexpr const char* kType = "loop_band";
    /** Loop start in seconds; null/degenerate clears. */
    inline constexpr const char* kStartSec = "start_sec";
    /** Loop end in seconds; null/degenerate clears. */
    inline constexpr const char* kEndSec = "end_sec";
  }  // namespace loop_band

  namespace prompt {
    inline constexpr const char* kType = "prompt";
    /** Prompt A (wire text; enabled-LoRA triggers are prepended client-side). */
    inline constexpr const char* kTags = "tags";
    /** Optional prompt B, cached for A/B blend. */
    inline constexpr const char* kTagsB = "tags_b";
    /** Optional BPM override for structured conditioning metadata. Does not retime or time-stretch the source audio. */
    inline constexpr const char* kBpm = "bpm";
    /** Musical key, e.g. "C major". */
    inline constexpr const char* kKey = "key";
    /** Meter numerator, e.g. "3"/"4"/"6". */
    inline constexpr const char* kTimeSignature = "time_signature";
  }  // namespace prompt

  namespace set_prompt_blend {
    inline constexpr const char* kType = "set_prompt_blend";
    /** 0.0 = A, 1.0 = B. Clamped to [0,1]. */
    inline constexpr const char* kValue = "value";
  }  // namespace set_prompt_blend

  namespace set_interp_method {
    inline constexpr const char* kType = "set_interp_method";
    /** Which live blend to retune. */
    inline constexpr const char* kPath = "path";
    /** Interpolation curve. */
    inline constexpr const char* kMethod = "method";

    namespace path {
      inline constexpr const char* kPrompt = "prompt";
      inline constexpr const char* kTimbre = "timbre";
      inline constexpr const char* kStructure = "structure";
      inline constexpr const char* kFeedback = "feedback";
    }  // namespace path

    namespace method {
      inline constexpr const char* kSlerp = "slerp";
      inline constexpr const char* kLinear = "linear";
    }  // namespace method
  }  // namespace set_interp_method

  namespace set_depth {
    inline constexpr const char* kType = "set_depth";
    /** Target ring depth; clamped to [1, max_pipeline_depth]. */
    inline constexpr const char* kValue = "value";
  }  // namespace set_depth

  namespace enable_lora {
    inline constexpr const char* kType = "enable_lora";
    /** LoRA id/stem (see /api/loras). A value matching no catalog id exactly is resolved as a case-insensitive stem/display-name alias over the compatible subset of the catalog; the enable lands on (and the catalog echo shows) the canonical id. */
    inline constexpr const char* kId = "id";
    /** Target strength the refit lands at. */
    inline constexpr const char* kStrength = "strength";
  }  // namespace enable_lora

  namespace disable_lora {
    inline constexpr const char* kType = "disable_lora";
    /** LoRA id/stem; same alias resolution as enable_lora. */
    inline constexpr const char* kId = "id";
  }  // namespace disable_lora

  namespace add_lora {
    inline constexpr const char* kType = "add_lora";
    /** Id to store it under; becomes the filename stem and the lora_str_<id> knob name. [A-Za-z0-9._-], <=64 chars. */
    inline constexpr const char* kId = "id";
    /** https URL to fetch the .safetensors from. Host must be allow-listed on the pod (DEMON_LORA_URL_HOSTS). */
    inline constexpr const char* kUrl = "url";
  }  // namespace add_lora

  namespace manual_slot_add {
    inline constexpr const char* kType = "manual_slot_add";
  }  // namespace manual_slot_add

  namespace manual_slot_pop {
    inline constexpr const char* kType = "manual_slot_pop";
  }  // namespace manual_slot_pop

  namespace set_timbre_strength {
    inline constexpr const char* kType = "set_timbre_strength";
    /** 1.0 = full reference, 0.0 = silence baseline. Clamped to [0,1]. */
    inline constexpr const char* kValue = "value";
  }  // namespace set_timbre_strength

  namespace set_timbre_source {
    inline constexpr const char* kType = "set_timbre_source";
    /** Label echoed back in timbre_set. */
    inline constexpr const char* kName = "name";
  }  // namespace set_timbre_source

  namespace set_timbre_fixture {
    inline constexpr const char* kType = "set_timbre_fixture";
    /** Fixture name (see /api/fixtures). */
    inline constexpr const char* kName = "name";
  }  // namespace set_timbre_fixture

  namespace clear_timbre_source {
    inline constexpr const char* kType = "clear_timbre_source";
  }  // namespace clear_timbre_source

  namespace set_structure_source {
    inline constexpr const char* kType = "set_structure_source";
    /** Label echoed back in structure_set. */
    inline constexpr const char* kName = "name";
  }  // namespace set_structure_source

  namespace set_structure_fixture {
    inline constexpr const char* kType = "set_structure_fixture";
    /** Fixture name (see /api/fixtures). */
    inline constexpr const char* kName = "name";
  }  // namespace set_structure_fixture

  namespace clear_structure_source {
    inline constexpr const char* kType = "clear_structure_source";
  }  // namespace clear_structure_source

  namespace swap_source {
    inline constexpr const char* kType = "swap_source";
    /** Optional new prompt A. */
    inline constexpr const char* kTags = "tags";
    /** Optional BPM override for the swapped source's structured conditioning metadata. */
    inline constexpr const char* kBpm = "bpm";
    inline constexpr const char* kKey = "key";
    inline constexpr const char* kTimeSignature = "time_signature";
    /** Source label; for server-side loads, the fixture/upload name to read off the pod's disk. */
    inline constexpr const char* kFixtureName = "fixture_name";
    /** For uploads: which model-ripped stem feeds inference. */
    inline constexpr const char* kStemSourceMode = "stem_source_mode";
    /** When true, the server loads the named source off its own disk and NO binary frame is sent. */
    inline constexpr const char* kUseServerSource = "use_server_source";
    /** Opt-in swap-resize: the render window (s) to re-derive for the new source, on backends whose geometry is otherwise frozen at session create (SA3). Honored only when ready's capabilities declare swap_resize — the session then re-conditions at the new duration and swap_ready carries the RESIZED duration + buffer. Absent/ignored = the legacy fixed-geometry swap (source padded/truncated into the old window). */
    inline constexpr const char* kDurationS = "duration_s";
    /** Describes a compact binary frame: {encoding: f32le|s16le, channels: the full channel count, present: the channels the frame carries, in its order (default all)}. The frame's <II header gives its own channel count, which must equal len(present); every other channel is silence, and s16le samples read as value / 32768. Honored only when ready's capabilities declare compact_pcm. Absent = the full float32 frame. */
    inline constexpr const char* kPcm = "pcm";
    /** Optional per-stream keep for a stream layout, e.g. {drums: [[s0, e0], [s1, e1]]} (a list of [start_s, end_s] ranges; a single [start_s, end_s] is one range): the stream keeps its upload on those ranges and the layout generates around them. Handed to the layout's encode_source as keep=; the layout validates it. Absent = no change. */
    inline constexpr const char* kKeep = "keep";
    /** Optional in-place grow for a stream layout, e.g. {from_s: 16.0} (the session grows to duration_s from that point, keeping what it already made). Handed to the layout's encode_source as grow=; the layout validates it. Absent = no change. */
    inline constexpr const char* kGrow = "grow";
    /** Optional streams given as latents: {dtype: 'float16', shape: [P, C, L], streams: [k0, k1, ...]} (P streams, indices ascending, no repeats). ONE more binary frame follows the PCM frame: raw little-endian float16, P x C x L values, stream streams[i] at [i]. Each such stream takes its latent as its input as it is (no encode); its PCM channels are ignored. Honored only when ready's capabilities declare swap_latent; otherwise, or on any mismatch (frame length, shape, streams, L not the session's), the swap is refused with swap_failed. Absent = every stream from its PCM. */
    inline constexpr const char* kLatent = "latent";

    namespace stem_source_mode {
      inline constexpr const char* kFull = "full";
      inline constexpr const char* kVocals = "vocals";
      inline constexpr const char* kInstruments = "instruments";
    }  // namespace stem_source_mode
  }  // namespace swap_source

  namespace write_audio {
    inline constexpr const char* kType = "write_audio";
    /** Where the buffer's first sample lands on the source, in playback seconds (sample-exact; no frame or grid alignment required). Default 0. Audio past the source end is trimmed, never wrapped. */
    inline constexpr const char* kAtS = "at_s";
    /** replace = overwrite the span (declicked against the existing audio at the edges); sum = overdub on top of what's there. */
    inline constexpr const char* kMix = "mix";
    /** fill = treat the buffer as ONE period of a loop and lay it across the whole source, phase-anchored at at_s (sample-exact audio-domain tiling; any period length works). Default none = write once. */
    inline constexpr const char* kRepeat = "repeat";
    /** The source generation this write targets (from ready/swap_ready, bumped by every swap). A mismatch is rejected with audio_write_failed instead of splicing into the wrong source. Omit to write against whatever is live. */
    inline constexpr const char* kSourceEpoch = "source_epoch";
    /** Re-encode the self-timbre conditioning against the updated source (~+50 ms). Ignored when a timbre override is active. Default false. */
    inline constexpr const char* kRefreshTimbre = "refresh_timbre";

    namespace mix {
      inline constexpr const char* kReplace = "replace";
      inline constexpr const char* kSum = "sum";
    }  // namespace mix

    namespace repeat {
      inline constexpr const char* kNone = "none";
      inline constexpr const char* kFill = "fill";
    }  // namespace repeat
  }  // namespace write_audio

  namespace midi_transcribe {
    inline constexpr const char* kType = "midi_transcribe";
    /** Client-chosen token echoed on midi_notes / midi_failed so the answer can be matched to the clip it was asked for. */
    inline constexpr const char* kRequestId = "request_id";
  }  // namespace midi_transcribe

  namespace analysis_tap {
    inline constexpr const char* kType = "analysis_tap";
    /** Analyzer name, one of ready.capabilities.analysis_taps (e.g. 'notes'). */
    inline constexpr const char* kTap = "tap";
    /** true enables (or re-configures) the tap; false disables it. */
    inline constexpr const char* kEnabled = "enabled";
    /** Per-analyzer options, validated by the analyzer. notes: {size: small|medium|large, instruments: [MuScriptor names], horizon_s: 4..30 (default 8; how far ahead of the playhead ring canvases are analysed)}. Unknown options fail the enable. */
    inline constexpr const char* kOptions = "options";
  }  // namespace analysis_tap

  namespace audio_in {
    inline constexpr const char* kType = "audio_in";
    /** Client frame counter, +1 per frame. A seq that does not advance (the client restarted its stream) starts a new take; a skipped seq is a gap. */
    inline constexpr const char* kSeq = "seq";
    /** The frame's position on the client's stream clock, seconds since its capture started. Optional: without it frames are contiguous and gaps come from seq. A gap up to 2 s is filled with silence; a longer one, or a step back, starts a new take. */
    inline constexpr const char* kStartS = "start_s";
  }  // namespace audio_in

  namespace bounce {
    inline constexpr const char* kType = "bounce";
    /** Client-chosen token echoed on bounce_ready / bounce_failed. */
    inline constexpr const char* kRequestId = "request_id";
  }  // namespace bounce

  namespace result_latent {
    inline constexpr const char* kType = "result_latent";
    /** Caller's correlation id, echoed on the result_latent answer. */
    inline constexpr const char* kToken = "token";
  }  // namespace result_latent

  namespace oneshot {
    inline constexpr const char* kType = "oneshot";
    /** Client-chosen token echoed on oneshot_ready / oneshot_failed. */
    inline constexpr const char* kRequestId = "request_id";
    /** One version per seed (integers >= 0, at most 16). Required unless redo is set. */
    inline constexpr const char* kSeeds = "seeds";
    /** Knob values for these renders (same names as params), over the session's current ones. A stream layout adds its own per-version values on top (multistem: every stem's seed knob = the version seed). */
    inline constexpr const char* kKnobs = "knobs";
    /** {id?, stream?, streams?, seed, denoise?, latent?}: re-denoise streams `streams` (0-based; `stream` is the single form, both given must agree) of a held version from `seed`, every other stream given from it. The held version is kept version `id` (an id from oneshot_ready) or `latent` {dtype: 'float16', shape: [n_streams, C, L]}: client-held state, sent as ONE binary frame after this header (raw little-endian float16, C-order); never both. `denoise` (0 < d <= 1, default 1): a number for every regenerated stream or a list in `streams` order; d < 1 adjusts that stream from its own held slice. seeds is ignored. The reply carries the regenerated streams only (ascending), under a new id. */
    inline constexpr const char* kRedo = "redo";
    /** Also return every version's full latent (every stream, also on a redo): a second binary frame after the PCM, announced by oneshot_ready.latents. */
    inline constexpr const char* kReturnLatents = "return_latents";
    /** Per-stream weights (numbers >= 0, one per stream), under render_decode "windows": each version is decoded whole before its first oneshot_slice goes out, and that slice carries the version's `peaks`. Ignored by the song path. */
    inline constexpr const char* kMix = "mix";
  }  // namespace oneshot

  namespace extension_tool {
    inline constexpr const char* kType = "extension_tool";
    /** Tool name, one the session's model extension declares in its tool_specs. */
    inline constexpr const char* kName = "name";
    /** The tool's arguments, an object matching the tool's schema. The extension validates them; the server does not read them. */
    inline constexpr const char* kArgs = "args";
    /** Caller's correlation id, echoed on tool_result. */
    inline constexpr const char* kToken = "token";
  }  // namespace extension_tool

}  // namespace command

// ── Event payloads (server → client) ──

namespace event {

  namespace init_ack {
    inline constexpr const char* kType = "init_ack";
    /** Server-minted session id, sent as soon as log context binds so client startup failures correlate with pod logs. */
    inline constexpr const char* kSessionId = "session_id";
    /** The config client_id echoed back, or null when the client sent none. */
    inline constexpr const char* kClientId = "client_id";
    /** This server understands config.text_only (pure text-to-audio, no source upload). Absent on servers that predate it. This is the ONLY pre-upload capability signal: it lands after config parse but before the audio recv, which is exactly when a client must decide whether to send a PCM frame. */
    inline constexpr const char* kSupportsTextOnly = "supports_text_only";
  }  // namespace init_ack

  namespace ready {
    inline constexpr const char* kType = "ready";
    inline constexpr const char* kDuration = "duration";
    inline constexpr const char* kChannels = "channels";
    inline constexpr const char* kSampleRate = "sample_rate";
    /** Full catalog; entries carry a server-computed `compatible` bool (backend predicate — can this engine load it?) so clients filter/grey without re-deriving scale rules. */
    inline constexpr const char* kLoraCatalog = "lora_catalog";
    inline constexpr const char* kLoraDir = "lora_dir";
    inline constexpr const char* kBpm = "bpm";
    inline constexpr const char* kKey = "key";
    inline constexpr const char* kTimeSignature = "time_signature";
    inline constexpr const char* kCheckpoint = "checkpoint";
    inline constexpr const char* kCheckpointScale = "checkpoint_scale";
    inline constexpr const char* kPipelineDepth = "pipeline_depth";
    inline constexpr const char* kMaxPipelineDepth = "max_pipeline_depth";
    /** LoRA ids the server will auto-enable on the first tick (from the session's initial enable set); empty when none. */
    inline constexpr const char* kLoraPendingEnable = "lora_pending_enable";
    /** Server-minted session id, echoed for client/analytics log correlation. */
    inline constexpr const char* kSessionId = "session_id";
    /** Source generation counter (0 at create, bumped by every swap). Echo it in write_audio to pin a write to the source it was computed against. */
    inline constexpr const char* kSourceEpoch = "source_epoch";
    /** Backend-declared audio geometry: {sample_rate, channels, chunk_rate_hz, duration_s|null}. chunk_rate_hz is the generation cadence (latent fps for diffusion, frame rate for AR models); duration_s null is reserved for endless streams. */
    inline constexpr const char* kGeometry = "geometry";
    /** Backend capability mask: {capability: bool} over the Capabilities fields (swap, timbre, structure, lora, ...), plus analysis_taps: the analyzer names this pod can run as analysis_tap channels (empty list when none). Client panels and MCP tools gate on it; commands tagged with a matching `requires` fail with command_failed when the bit is false. */
    inline constexpr const char* kCapabilities = "capabilities";
    /** Names of the localhost side services this server proxies at /tools/<name>/<path> (GET/POST/PUT/DELETE, header X-Demon-Session: <session_id>) whose /health answered 200 recently; empty when none. Absent on older servers. */
    inline constexpr const char* kTools = "tools";
    /** Per-session knob manifest: the same {version, knobs} envelope GET /api/knobs serves, but backend-owned and session-resolved (SDE mode, enabled lora_str_<id> knobs). /api/knobs remains the static pre-session probe. */
    inline constexpr const char* kKnobManifest = "knob_manifest";
    /** Active manual steering slot count; drives the client's man_*_<N> row rendering. Updated live via the manual_slot_count event. */
    inline constexpr const char* kManualSlotCount = "manual_slot_count";
    /** Server-imposed ceiling on manual steering slots; gates the client's + button. */
    inline constexpr const char* kManualSlotCap = "manual_slot_cap";
    /** True when the session's checkpoint has a reachable steering-vector bundle; false hides the steering surface (the steer_*\/man_* knobs are absent from the manifest too). */
    inline constexpr const char* kSteeringAvailable = "steering_available";
    /** Present only for a config with derived_windows: the initial buffer is silent, so NO binary frame follows and the client builds frames × channels of zeros itself. */
    inline constexpr const char* kWindow = "window";
    /** The initial buffer's frame count, sent with window. */
    inline constexpr const char* kFrames = "frames";

    namespace window {
      inline constexpr const char* kSilent = "silent";
    }  // namespace window
  }  // namespace ready

  namespace error {
    inline constexpr const char* kType = "error";
    inline constexpr const char* kCode = "code";
    inline constexpr const char* kMessage = "message";
    inline constexpr const char* kBuildCommand = "build_command";
    /** Present only on the engine_not_built code: the source duration whose TRT profile is missing. */
    inline constexpr const char* kDurationS = "duration_s";
  }  // namespace error

  namespace params_update {
    inline constexpr const char* kType = "params_update";
    /** Applied params + runtime telemetry (num_gens, tick_ms, dec_ms). */
    inline constexpr const char* kParams = "params";
  }  // namespace params_update

  namespace params_echo {
    inline constexpr const char* kType = "params_echo";
    inline constexpr const char* kRaw = "raw";
  }  // namespace params_echo

  namespace prompt_blend_echo {
    inline constexpr const char* kType = "prompt_blend_echo";
    inline constexpr const char* kValue = "value";
  }  // namespace prompt_blend_echo

  namespace prompt_applied {
    inline constexpr const char* kType = "prompt_applied";
    inline constexpr const char* kTags = "tags";
  }  // namespace prompt_applied

  namespace lora_catalog {
    inline constexpr const char* kType = "lora_catalog";
    /** Same entry shape as ready.lora_catalog, including the server-computed `compatible` bool. */
    inline constexpr const char* kCatalog = "catalog";
  }  // namespace lora_catalog

  namespace swap_ready {
    inline constexpr const char* kType = "swap_ready";
    inline constexpr const char* kDuration = "duration";
    inline constexpr const char* kSampleRate = "sample_rate";
    inline constexpr const char* kChannels = "channels";
    inline constexpr const char* kBpm = "bpm";
    inline constexpr const char* kKey = "key";
    inline constexpr const char* kTimeSignature = "time_signature";
    inline constexpr const char* kFixtureName = "fixture_name";
    /** Source generation counter after this swap; write_audio sends targeting the old source are rejected. */
    inline constexpr const char* kSourceEpoch = "source_epoch";
    /** Present only for a config with derived_windows: NO binary frame follows. silent = the new buffer is frames × channels of zeros; kept = the swap left the playing buffer as it is, so the client keeps its own. */
    inline constexpr const char* kWindow = "window";
    /** The new buffer's frame count, sent with window. */
    inline constexpr const char* kFrames = "frames";

    namespace window {
      inline constexpr const char* kSilent = "silent";
      inline constexpr const char* kKept = "kept";
    }  // namespace window
  }  // namespace swap_ready

  namespace swap_failed {
    inline constexpr const char* kType = "swap_failed";
    inline constexpr const char* kError = "error";
    /** Present only when the swap failed on a missing TRT engine: the command to build the profile for the new source's duration. */
    inline constexpr const char* kBuildCommand = "build_command";
  }  // namespace swap_failed

  namespace stem_assets {
    inline constexpr const char* kType = "stem_assets";
    inline constexpr const char* kFixtureName = "fixture_name";
    inline constexpr const char* kSampleRate = "sample_rate";
    inline constexpr const char* kChannels = "channels";
    inline constexpr const char* kFrames = "frames";
    /** Ordered subset of ("vocals","instruments"). */
    inline constexpr const char* kStems = "stems";
    inline constexpr const char* kSourceMode = "source_mode";

    namespace source_mode {
      inline constexpr const char* kFull = "full";
      inline constexpr const char* kVocals = "vocals";
      inline constexpr const char* kInstruments = "instruments";
    }  // namespace source_mode
  }  // namespace stem_assets

  namespace stem_failed {
    inline constexpr const char* kType = "stem_failed";
    inline constexpr const char* kFixtureName = "fixture_name";
    inline constexpr const char* kError = "error";
  }  // namespace stem_failed

  namespace depth_applied {
    inline constexpr const char* kType = "depth_applied";
    /** The clamped applied depth. */
    inline constexpr const char* kValue = "value";
  }  // namespace depth_applied

  namespace manual_slot_count {
    inline constexpr const char* kType = "manual_slot_count";
    /** The live manual steering slot count after the command. */
    inline constexpr const char* kCount = "count";
  }  // namespace manual_slot_count

  namespace timbre_set {
    inline constexpr const char* kType = "timbre_set";
    inline constexpr const char* kName = "name";
    inline constexpr const char* kDuration = "duration";
  }  // namespace timbre_set

  namespace timbre_cleared {
    inline constexpr const char* kType = "timbre_cleared";
  }  // namespace timbre_cleared

  namespace timbre_failed {
    inline constexpr const char* kType = "timbre_failed";
    inline constexpr const char* kError = "error";
  }  // namespace timbre_failed

  namespace structure_set {
    inline constexpr const char* kType = "structure_set";
    inline constexpr const char* kName = "name";
    inline constexpr const char* kDuration = "duration";
  }  // namespace structure_set

  namespace structure_cleared {
    inline constexpr const char* kType = "structure_cleared";
  }  // namespace structure_cleared

  namespace structure_failed {
    inline constexpr const char* kType = "structure_failed";
    inline constexpr const char* kError = "error";
  }  // namespace structure_failed

  namespace audio_written {
    inline constexpr const char* kType = "audio_written";
    inline constexpr const char* kStartS = "start_s";
    inline constexpr const char* kEndS = "end_s";
    /** The source generation the write landed on (matches ready/swap_ready). */
    inline constexpr const char* kSourceEpoch = "source_epoch";
  }  // namespace audio_written

  namespace audio_write_failed {
    inline constexpr const char* kType = "audio_write_failed";
    inline constexpr const char* kError = "error";
  }  // namespace audio_write_failed

  namespace command_failed {
    inline constexpr const char* kType = "command_failed";
    /** The rejected command's wire name. */
    inline constexpr const char* kCommand = "command";
    /** The Capabilities field the command needs and the session's backend doesn't declare. */
    inline constexpr const char* kRequires = "requires";
    /** Human-readable reason. */
    inline constexpr const char* kError = "error";
  }  // namespace command_failed

  namespace midi_notes {
    inline constexpr const char* kType = "midi_notes";
    /** Echo of the midi_transcribe request_id. */
    inline constexpr const char* kRequestId = "request_id";
    /** Note events, sorted by start: {start_s, end_s, pitch, instrument}. Times are seconds from the start of the uploaded clip; pitch is MIDI 0-127; instrument is MuScriptor's label (e.g. 'drums', 'electric_bass'). No velocity — the model does not predict it. */
    inline constexpr const char* kNotes = "notes";
    /** Transcriber size that ran (small|medium|large). */
    inline constexpr const char* kModel = "model";
    /** Length of the transcribed clip. */
    inline constexpr const char* kDurationS = "duration_s";
    /** Transcription wall time, for telemetry. */
    inline constexpr const char* kWallS = "wall_s";
  }  // namespace midi_notes

  namespace midi_failed {
    inline constexpr const char* kType = "midi_failed";
    /** Echo of the midi_transcribe request_id (empty when the header itself was bad). */
    inline constexpr const char* kRequestId = "request_id";
    inline constexpr const char* kError = "error";
  }  // namespace midi_failed

  namespace bounce_ready {
    inline constexpr const char* kType = "bounce_ready";
    /** Echo of the bounce request_id. */
    inline constexpr const char* kRequestId = "request_id";
    inline constexpr const char* kSampleRate = "sample_rate";
    inline constexpr const char* kChannels = "channels";
    /** Samples per channel in the binary frame (the playable duration). */
    inline constexpr const char* kFrames = "frames";
    /** Generation counter at render time (same counter as params_update.num_gens). */
    inline constexpr const char* kNumGens = "num_gens";
  }  // namespace bounce_ready

  namespace result_latent {
    inline constexpr const char* kType = "result_latent";
    /** Echo of the result_latent token. */
    inline constexpr const char* kToken = "token";
    /** true when a latent follows; false when there is none yet (nothing rendered since the session or the last swap began) or the backend has none. */
    inline constexpr const char* kOk = "ok";
    /** Why ok is false; empty when ok. */
    inline constexpr const char* kMessage = "message";
    /** Present when ok: {dtype: 'float16', shape: [S, C, L], bytes} (S = every stream, in order). */
    inline constexpr const char* kLatent = "latent";
    /** The session's source_epoch at the copy (as on ready / swap_ready). */
    inline constexpr const char* kSourceEpoch = "source_epoch";
  }  // namespace result_latent

  namespace bounce_failed {
    inline constexpr const char* kType = "bounce_failed";
    /** Echo of the bounce request_id. */
    inline constexpr const char* kRequestId = "request_id";
    inline constexpr const char* kError = "error";
  }  // namespace bounce_failed

  namespace oneshot_ready {
    inline constexpr const char* kType = "oneshot_ready";
    /** Echo of the oneshot request_id. */
    inline constexpr const char* kRequestId = "request_id";
    /** Per version: the id of its kept latent (the handle a redo names). */
    inline constexpr const char* kIds = "ids";
    /** Per version: its seed. */
    inline constexpr const char* kSeeds = "seeds";
    /** The stream indices carried per version (every stream, or a redo's one). */
    inline constexpr const char* kStreams = "streams";
    inline constexpr const char* kSampleRate = "sample_rate";
    /** Channels per stream (2). */
    inline constexpr const char* kChannels = "channels";
    /** Samples per channel per stream (the playable duration). */
    inline constexpr const char* kFrames = "frames";
    /** Sample format of the binary frame: pcm_s16le. */
    inline constexpr const char* kEncoding = "encoding";
    /** Server wall time per phase: generate, decode, pack, total. */
    inline constexpr const char* kMs = "ms";
    /** The kept id a redo started from; null for a plain render and for a redo from a client-held latent. */
    inline constexpr const char* kRedoOf = "redo_of";
    /** {n_streams, channels, frames, seconds}: the geometry a held latent must match (shape [n_streams, channels, frames], frames per stream). */
    inline constexpr const char* kLatentHeader = "latent_header";
    /** {dtype: 'float16', shape: [V, n_streams, C, L], bytes}: present when the request set return_latents; a second binary frame follows the PCM. */
    inline constexpr const char* kLatents = "latents";
  }  // namespace oneshot_ready

  namespace oneshot_slice {
    inline constexpr const char* kType = "oneshot_slice";
    /** Echo of the oneshot request_id. */
    inline constexpr const char* kRequestId = "request_id";
    /** The version's kept id (the id oneshot_ready would carry). */
    inline constexpr const char* kVersion = "version";
    inline constexpr const char* kSeed = "seed";
    /** Window index from 0, in song order. */
    inline constexpr const char* kIndex = "index";
    /** Windows in this version. */
    inline constexpr const char* kCount = "count";
    /** First delivery-rate frame of the kept slice. */
    inline constexpr const char* kStartFrame = "start_frame";
    inline constexpr const char* kFrames = "frames";
    /** 2 x n_streams; stream k on channels 2k, 2k + 1. */
    inline constexpr const char* kChannels = "channels";
    inline constexpr const char* kSampleRate = "sample_rate";
    /** slice_f16_zstd: the binary frame is a ring slice frame (SLICE_HDR_FMT header, flags SLICE_FLAG_DELTA against a zero basis, num_gens = index) + zstd of the float16 [frames, channels] samples. */
    inline constexpr const char* kEncoding = "encoding";
    /** On the first slice of a request that set `mix`: {mix, streams} over the whole version's float16 samples: mix = max |L|, |R| of the streams summed at the mix weights; streams = max |x| of each stream, in stream order. */
    inline constexpr const char* kPeaks = "peaks";
    /** A request that set `mix`: this slice is the version's mix (the streams summed at the weights, stereo, channels 2, not clamped), sent over the whole window plan before the streams' slices; index counts the mix's own windows. */
    inline constexpr const char* kMix = "mix";
  }  // namespace oneshot_slice

  namespace oneshot_done {
    inline constexpr const char* kType = "oneshot_done";
    /** Echo of the oneshot request_id. */
    inline constexpr const char* kRequestId = "request_id";
    inline constexpr const char* kVersion = "version";
    inline constexpr const char* kSeed = "seed";
    /** The song's length (delivery-rate frames). */
    inline constexpr const char* kFrames = "frames";
    inline constexpr const char* kChannels = "channels";
    inline constexpr const char* kSampleRate = "sample_rate";
    inline constexpr const char* kWindows = "windows";
    /** Hex sha256 of the assembled song as int16 floor(x * 32767 + 0.5) (float64, clamped), laid out as one oneshot_ready version: stream-major, each stream [frames, 2] interleaved, little-endian. */
    inline constexpr const char* kSha256 = "sha256";
    /** Server wall time: generate, first_slice (DiT end to the first slice), decode, pack, windows_wall. */
    inline constexpr const char* kMs = "ms";
    /** As on oneshot_ready. */
    inline constexpr const char* kLatentHeader = "latent_header";
    /** {dtype: 'float16', shape: [1, n_streams, C, L], bytes}: present when the request set return_latents; ONE binary frame follows. */
    inline constexpr const char* kLatents = "latents";
  }  // namespace oneshot_done

  namespace oneshot_failed {
    inline constexpr const char* kType = "oneshot_failed";
    /** Echo of the oneshot request_id. */
    inline constexpr const char* kRequestId = "request_id";
    inline constexpr const char* kError = "error";
  }  // namespace oneshot_failed

  namespace analysis_state {
    inline constexpr const char* kType = "analysis_state";
    /** Analyzer name. */
    inline constexpr const char* kTap = "tap";
    inline constexpr const char* kEnabled = "enabled";
    /** Engine that runs the tap (e.g. 'muscriptor'); empty when it never started. */
    inline constexpr const char* kEngine = "engine";
    /** Model size loaded (small|medium|large). */
    inline constexpr const char* kSize = "size";
    /** Licence text of the model; show it verbatim. */
    inline constexpr const char* kLicence = "licence";
    /** lookahead: ring canvas, cells ahead of the playhead first. confirm: append-only canvas, cells behind the write frontier. no_playhead: ring canvas without playhead reports, write order. backoff: held back to protect generation. off: disabled. */
    inline constexpr const char* kMode = "mode";
    /** User-facing error, or null. */
    inline constexpr const char* kError = "error";
    /** Cumulative live requests withdrawn or dropped (queue full, stale result, engine busy). */
    inline constexpr const char* kDropped = "dropped";

    namespace mode {
      inline constexpr const char* kLookahead = "lookahead";
      inline constexpr const char* kConfirm = "confirm";
      inline constexpr const char* kNoPlayhead = "no_playhead";
      inline constexpr const char* kBackoff = "backoff";
      inline constexpr const char* kOff = "off";
    }  // namespace mode
  }  // namespace analysis_state

  namespace audio_in_ack {
    inline constexpr const char* kType = "audio_in_ack";
    /** Newest audio_in frame applied. */
    inline constexpr const char* kSeq = "seq";
    /** Write frontier after it, canvas seconds of the current take. */
    inline constexpr const char* kFrontierS = "frontier_s";
  }  // namespace audio_in_ack

  namespace analysis_update {
    inline constexpr const char* kType = "analysis_update";
    inline constexpr const char* kTap = "tap";
    /** Monotonic per session; a lower seq for the same range is ignored. */
    inline constexpr const char* kSeq = "seq";
    /** Source generation the items were analysed from; an update older than the last clear is ignored. */
    inline constexpr const char* kSourceEpoch = "source_epoch";
    /** Start of the replaced range, canvas seconds. */
    inline constexpr const char* kRangeStartS = "range_start_s";
    /** Length of the replaced range. */
    inline constexpr const char* kSpanS = "span_s";
    /** provisional: the region may still be rewritten. settled: append-only audio behind the frontier, or ring audio the playhead passed unchanged. */
    inline constexpr const char* kBasis = "basis";
    /** The playhead had already passed range_start_s when the items arrived. */
    inline constexpr const char* kLate = "late";
    /** Drop every item of this tap first (on enable and swap; items empty). */
    inline constexpr const char* kClear = "clear";
    /** Item kind of every element of items. */
    inline constexpr const char* kKind = "kind";
    /** Items whose start_s lies in [range_start_s, range_start_s + span_s); they replace the tap's items in that range. */
    inline constexpr const char* kItems = "items";
    /** Server playhead estimate at publish, or null without one. */
    inline constexpr const char* kPlayheadS = "playhead_s";
    /** Engine wall time for this range. */
    inline constexpr const char* kWallS = "wall_s";

    namespace basis {
      inline constexpr const char* kProvisional = "provisional";
      inline constexpr const char* kSettled = "settled";
    }  // namespace basis

    namespace kind {
      inline constexpr const char* kNote = "note";
    }  // namespace kind
  }  // namespace analysis_update

  namespace tool_result {
    inline constexpr const char* kType = "tool_result";
    /** Echo of the extension_tool token. */
    inline constexpr const char* kToken = "token";
    /** Echo of the tool name. */
    inline constexpr const char* kName = "name";
    /** true when the call applied; false when it was refused (nothing changed). */
    inline constexpr const char* kOk = "ok";
    /** One line for the caller: what applied, or why it was refused. */
    inline constexpr const char* kMessage = "message";
    /** Tool-defined JSON state after the call, or null. */
    inline constexpr const char* kState = "state";
  }  // namespace tool_result

}  // namespace event

// ── Session-init config (client → server, sent at handshake) ──

namespace config {
  inline constexpr const char* kSde = "sde";
  inline constexpr const char* kLora = "lora";
  inline constexpr const char* kVaeWindow = "vae_window";
  inline constexpr const char* kCrop = "crop";
  inline constexpr const char* kDepth = "depth";
  inline constexpr const char* kSteps = "steps";
  inline constexpr const char* kPrompt = "prompt";
  inline constexpr const char* kBpm = "bpm";
  inline constexpr const char* kPromptB = "prompt_b";
  inline constexpr const char* kFastVae = "fast_vae";
  inline constexpr const char* kWalkWindow = "walk_window";
  inline constexpr const char* kWalkWindowS = "walk_window_s";
  inline constexpr const char* kLeadFloorS = "lead_floor_s";
  inline constexpr const char* kLeadCeilingS = "lead_ceiling_s";
  inline constexpr const char* kLeadReleaseTauS = "lead_release_tau_s";
  inline constexpr const char* kFixtureName = "fixture_name";
  inline constexpr const char* kUseServerFixture = "use_server_fixture";
  inline constexpr const char* kStemSourceMode = "stem_source_mode";
  inline constexpr const char* kEnabledLoras = "enabled_loras";
  inline constexpr const char* kLoraStrengths = "lora_strengths";
  inline constexpr const char* kLoraPaths = "lora_paths";
  inline constexpr const char* kClientId = "client_id";
  inline constexpr const char* kBackend = "backend";
  inline constexpr const char* kCheckpoint = "checkpoint";
  inline constexpr const char* kTextOnly = "text_only";
  inline constexpr const char* kRenderOnly = "render_only";
  inline constexpr const char* kTelemetryVersion = "telemetry_version";
  inline constexpr const char* kDerivedWindows = "derived_windows";
  inline constexpr const char* kStereoMix = "stereo_mix";
  inline constexpr const char* kSliceEmitTrim = "slice_emit_trim";
  /** Fixed generation duration for sa3 sessions, seconds. Absent or null derives it from the uploaded source audio length (the audio-to-audio anchor); SA3 conditioning is captured per (prompt, duration), so this is fixed for the session lifetime. */
  inline constexpr const char* kSa3DurationS = "sa3_duration_s";
  /** Song-length label (seconds_total) for this sa3 session. Absent or null keeps the server default (a label longer than the loop: a crop of a longer file, so the loop never composes an ending). 0 labels the render with its own length, the upstream whole-file semantics: a one-shot decays to silence inside the loop. Fixed for the session lifetime. */
  inline constexpr const char* kSa3SongSeconds = "sa3_song_seconds";
  /** Rolling-window length for minimax sessions, seconds: the tape the append-only frontier overwrites and the player loops, NOT a song length. The piece ends when the autoregressive stage emits end-of-audio (ceiling 9000 frames at 25 Hz = 360 s). Absent or null = 60 s. */
  inline constexpr const char* kMinimaxDurationS = "minimax_duration_s";
  /** Lyrics for the minimax autoregressive stage. Absent or null = "[instrumental]", upstream's no-singing convention (the tokenizer refuses an empty lyric). */
  inline constexpr const char* kMinimaxLyrics = "minimax_lyrics";
  /** Drive the minimax autoregressive stage as one CUDA graph per frame over a static KV cache (default true). False selects the plain torch loop, kept for parity work against saved captures. */
  inline constexpr const char* kMinimaxArGraph = "minimax_ar_graph";
  /** Seed for the minimax autoregressive stage, i.e. the composition. Absent or null = a fresh random seed per session (echoed as minimax_ar_seed in params); give one to replay a composition for the same prompt and lyrics. The shared seed knob only seeds the renderer's noise. */
  inline constexpr const char* kMinimaxSeed = "minimax_seed";
  /** Lyrics for yue2 sessions in YuE section format ([Verse], [Chorus], [Outro] headers, one lyric line per line). Absent or null renders an instrumental song. Fixed for the session lifetime. */
  inline constexpr const char* kYue2Lyrics = "yue2_lyrics";
  /** Longest song yue2 may compose, seconds (2 to 100, clamped). The model decides the actual length within it. Absent or null allows 100 s. Fixed for the session lifetime. */
  inline constexpr const char* kYue2DurationS = "yue2_duration_s";
  /** Capture canvas length for live_input sessions created without a source, seconds: audio_in frames fill it, and when it is full a new take starts (swap_ready, new source_epoch). Clamped to 30..1800; absent or null = 240. Ignored for a session created from an uploaded clip (the clip is the canvas). */
  inline constexpr const char* kLiveInputCaptureS = "live_input_capture_s";
}  // namespace config

// ── Init-phase upload handshake ──

namespace handshake {

  namespace command {

    namespace upload_track {
      inline constexpr const char* kType = "upload_track";
      /** Requested track label; deduped server-side. */
      inline constexpr const char* kName = "name";
      /** Optional key override; forces a re-encode instead of the content-dedup fast path. */
      inline constexpr const char* kKey = "key";
      /** Optional meter override; same effect as key. */
      inline constexpr const char* kTimeSignature = "time_signature";
    }  // namespace upload_track

  }  // namespace command

  namespace event {

    namespace upload_ok {
      inline constexpr const char* kType = "upload_ok";
      /** Final persisted track name (may differ from the requested name after dedup/uniquify). */
      inline constexpr const char* kName = "name";
      inline constexpr const char* kBpm = "bpm";
      inline constexpr const char* kKey = "key";
      inline constexpr const char* kTimeSignature = "time_signature";
      inline constexpr const char* kDurationS = "duration_s";
      inline constexpr const char* kSamples = "samples";
      /** True when the vocal/instrument stem rip is still running on a background thread. The track is immediately swappable (full source); stems land later via a pushed stem_assets frame on the live session (or stem_failed). */
      inline constexpr const char* kStemsPending = "stems_pending";
    }  // namespace upload_ok

    namespace upload_failed {
      inline constexpr const char* kType = "upload_failed";
      inline constexpr const char* kError = "error";
    }  // namespace upload_failed

  }  // namespace event

}  // namespace handshake

}  // namespace demon::wire
