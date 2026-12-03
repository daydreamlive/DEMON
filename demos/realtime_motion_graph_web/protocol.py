"""WebSocket protocol shared by the client, the server, and the full demo.

Torch-free. Only depends on numpy, websockets, and zstandard.
"""

import json
import struct
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

# Legacy module constants. Since the Phase-2 contract surface, the
# DECLARED truth for a session's audio shape is the backend-sourced
# ``ready.geometry`` block (sample_rate / channels / chunk_rate_hz /
# duration_s); these constants remain for the ACE-only code paths and
# tooling that predate it.
SAMPLE_RATE = 48000
T = 1500  # 60s at 25fps latents
CROSSFADE_SECONDS = 0.025

# Binary slice header: flags, start_sample, num_samples, channels, tick_ms, dec_ms, num_gens
# flags: 0 = raw float16, 1 = zstd-compressed float16 delta
SLICE_HDR_FMT = "<BIIHffI"
SLICE_HDR_SIZE = struct.calcsize(SLICE_HDR_FMT)
SLICE_FLAG_RAW = 0
SLICE_FLAG_DELTA = 1


class RemoteBackend:
    """WebSocket connection to a remote GPU pipeline server.

    Accepts the source audio as either a torch.Tensor with shape
    ``(channels, samples)`` (via ``.numpy()``) or a plain numpy array with
    the same shape. This keeps the thin client torch-free while remaining
    compatible with the full local+remote demo.
    """

    def __init__(self, url: str, waveform, config: dict):
        from websockets.sync.client import connect as ws_connect

        print(f"[Remote] Connecting to {url}...")
        self.ws = ws_connect(url, max_size=50 * 1024 * 1024, open_timeout=30)
        self._send_lock = threading.Lock()

        print("[Remote] Sending config...")
        self.ws.send(json.dumps(config))

        if hasattr(waveform, "numpy"):
            audio_np = waveform.numpy()
        else:
            audio_np = np.asarray(waveform)
        # Normalize to (samples, channels) layout for the wire format.
        # Callers pass (channels, samples); transpose here.
        audio_np = audio_np.T
        hdr = struct.pack("<II", audio_np.shape[1], audio_np.shape[0])
        self.ws.send(hdr + audio_np.astype(np.float32).tobytes())
        print(f"[Remote] Uploaded audio ({audio_np.nbytes / 1024 / 1024:.1f} MB)")

        print("[Remote] Waiting for server init...")
        ready = json.loads(self.ws.recv())
        self.duration = ready["duration"]
        self.channels = ready["channels"]
        self.sample_rate = ready["sample_rate"]
        self.lora_count = ready.get("lora_count", 0)

        init_bytes = self.ws.recv()
        self.initial_buffer = (
            np.frombuffer(init_bytes, dtype=np.float16)
            .astype(np.float32)
            .reshape(-1, self.channels)
        )
        print(f"[Remote] Ready: {self.duration:.1f}s, {self.channels}ch")

    def send_raw(self, raw_dict: dict, playback_pos: float):
        msg = {"type": "params", "raw": raw_dict, "playback_pos": playback_pos}
        try:
            with self._send_lock:
                self.ws.send(json.dumps(msg))
        except Exception:
            pass

    def send_prompt(self, tags: str):
        try:
            with self._send_lock:
                self.ws.send(json.dumps({"type": "prompt", "tags": tags}))
        except Exception:
            pass

    def recv(self, timeout: float = 0.01):
        try:
            msg = self.ws.recv(timeout=timeout)
            if isinstance(msg, bytes) and len(msg) > SLICE_HDR_SIZE:
                hdr = struct.unpack(SLICE_HDR_FMT, msg[:SLICE_HDR_SIZE])
                flags = hdr[0]
                payload = msg[SLICE_HDR_SIZE:]
                if flags == SLICE_FLAG_DELTA:
                    import zstandard as zstd
                    payload = zstd.decompress(payload)
                audio_f16 = np.frombuffer(payload, dtype=np.float16)
                return ("audio", {
                    "flags": flags,
                    "start_sample": hdr[1],
                    "num_samples": hdr[2],
                    "channels": hdr[3],
                    "tick_ms": hdr[4],
                    "dec_ms": hdr[5],
                    "num_gens": hdr[6],
                    "audio": audio_f16.astype(np.float32).reshape(hdr[2], hdr[3]),
                })
            elif isinstance(msg, str):
                return ("json", json.loads(msg))
        except TimeoutError:
            return None
        except Exception:
            return None
        return None

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Wire-contract registry
# ---------------------------------------------------------------------------
# Single source of truth for the WebSocket control vocabulary: every command
# the client may send (client -> server) and every event the server may emit
# (server -> client). Projected into a transport-agnostic catalog served at
# ``GET /api/protocol`` and by the MCP ``describe_protocol`` tool, so a
# re-skinned / vibecoded UI -- or an MCP agent -- builds against this contract
# instead of reverse-engineering ``ws_adapter.py`` and ``web/engine/
# protocol.ts``. Mirrors the role ``acestep/streaming/knobs.py`` plays for
# the parameter surface.
#
# Authoritative, not just descriptive: ``tests/unit/test_wire_contract.py``
# AST-parses the dispatcher and asserts its handled message types are exactly
# ``COMMAND_NAMES``, and that every event the browser client handles appears
# in ``EVENT_NAMES``. So a new verb can't be added to either side without
# being registered here, or the suite fails.
#
# Out of scope here (these are framing, not part of the JSON command/event
# vocabulary): the phase-1 ``config`` handshake (the JSON config + binary PCM
# upload sent before streaming begins; see the ``SessionConfig`` TS interface)
# and the binary audio-slice stream (see ``SLICE_*`` constants above). The
# per-command ``params`` knob payload has its own manifest at ``/api/knobs``.

PROTOCOL_VERSION = 1


@dataclass
class FieldSpec:
    """One field of a command/event JSON payload."""
    name: str
    type: str                 # str | float | int | bool | dict | list | enum
    required: bool = False
    default: Any = None
    options: tuple = ()        # allowed values for enum fields
    nullable: bool = False     # explicit JSON null is a valid value
    description: str = ""
    # For ``list`` fields: the registered item union (a key of ITEM_UNIONS)
    # every element belongs to. "" = untyped elements.
    of: str = ""


@dataclass
class CommandSpec:
    """One client -> server message type."""
    name: str
    fields: tuple = ()
    binary: bool = False           # a trailing binary audio frame follows
    binary_optional: bool = False  # binary present only in some variants
    # True = an EXTERNAL (MCP / control-bus) send is NOT applied; the server
    # echoes it back on ``echo_event`` for the session's own UI to mirror
    # and re-send through its smoothing tween. Commands without this flag
    # apply identically from any origin and ack via their normal events.
    # Must match the session's actual origin handling (StreamingSession:
    # only set_knobs and set_prompt_blend are origin-aware).
    origin_sensitive: bool = False
    echo_event: str = ""           # mirror event for EXTERNAL sends
    # Backend capability this command needs (a Capabilities field name,
    # acestep.streaming.generator_backend). On a backend whose mask lacks
    # it, the session rejects the command with the typed ``command_failed``
    # event instead of applying it (plan §3.4 — loud failure, never a
    # silent no-op). "" = universal command, every backend honors it.
    # Drift-guarded: every tagged command must have a matching
    # @requires_capability gate on its StreamingSession operation.
    requires: str = ""
    description: str = ""


@dataclass
class EventSpec:
    """One server -> client message type."""
    name: str
    fields: tuple = ()
    binary_follow: bool = False    # one or more binary frames follow the JSON
    description: str = ""


# Reusable framing note for the two binary upload commands.
_PCM_FRAME = (
    "JSON header followed by one binary PCM frame: ``<II`` (channels, samples) "
    "then interleaved float32 at 48 kHz."
)

# ---------------------------------------------------------------------------
# Analysis item kinds (the ``analysis_update.items`` tagged union)
# ---------------------------------------------------------------------------
# One entry per registered item kind; the update's ``kind`` field names the
# kind every element of ``items`` has. A new kind (beats, chords) is ONE
# entry here plus the matching name in acestep.analysis.engine.ITEM_KINDS,
# then a codegen run. Drift-guarded by tests/unit/test_wire_contract.py.

ANALYSIS_ITEM_KINDS: dict = {
    "note": (
        FieldSpec("start_s", "float", required=True,
                  description="Onset in canvas seconds (the frame of "
                              "params.playback_pos)."),
        FieldSpec("end_s", "float", required=True,
                  description="Offset in canvas seconds."),
        FieldSpec("pitch", "int", required=True,
                  description="MIDI pitch 0-127."),
        FieldSpec("instrument", "str", required=True,
                  description="MuScriptor instrument label (e.g. 'piano', "
                              "'drums'). No velocity: the model has none."),
    ),
}

#: ``FieldSpec.of`` names -> ``{kind: fields}``.
ITEM_UNIONS: dict = {"analysis_item": ANALYSIS_ITEM_KINDS}

_ANALYSIS_MODES = ("lookahead", "confirm", "no_playhead", "backoff", "off")
_ANALYSIS_BASES = ("provisional", "settled")

COMMANDS: tuple = (
    CommandSpec(
        "params",
        fields=(
            FieldSpec("raw", "dict", required=True,
                      description="Knob name -> value map. The payload schema "
                                  "is the separate /api/knobs manifest; values "
                                  "are clamped/validated server-side."),
            FieldSpec("playback_pos", "float", default=0.0,
                      description="Playhead position in SECONDS (not a 0..1 "
                                  "ratio); used for time-keyed curve sampling."),
            FieldSpec("sa3_preservation_curve", "list", nullable=True,
                      description="Circular source-preservation envelope: 2..256 "
                                  "finite numbers in [0,1], equally spaced over "
                                  "the playable source (endpoint excluded). "
                                  "Last sample interpolates back to first. Adds "
                                  "a per-position X0 floor above scalar x0_target "
                                  "during late denoising; does not change denoise. "
                                  "Absent retains; null/empty clears; invalid "
                                  "updates retain the previous curve. Requires "
                                  "ready.capabilities.source_preservation. "
                                  "This is latent preservation, not exact PCM masking."),
            FieldSpec("render_anchor_s", "float", nullable=True,
                      description="Optional stationary render placement in "
                                  "absolute buffer/song seconds. A finite value "
                                  "renders exactly at that position, bypassing "
                                  "transport lead and loop-band snapping. Absent "
                                  "retains the prior anchor; null clears it."),
            FieldSpec("render_anchor_queue_s", "list", nullable=True,
                      description="Optional BATCH of stationary render anchors "
                                  "(absolute buffer/song seconds), rendered "
                                  "back-to-back one window per tick whenever "
                                  "the scalar render_anchor_s is clear (the "
                                  "scalar preempts; the queue resumes when it "
                                  "clears). Each anchor is popped after its "
                                  "window emits. A list REPLACES the prior "
                                  "queue; absent retains it; null/empty clears "
                                  "it. Gated on ready.capabilities."
                                  "render_anchor_queue — older servers ignore "
                                  "the field. Non-finite entries are dropped; "
                                  "length is capped server-side (1024). Like "
                                  "the scalar anchor, IGNORED in walk-window "
                                  "mode (sources longer than walk_window_s): "
                                  "the DiT holds one chunk and cannot render "
                                  "outside it — clients must not queue-warm "
                                  "walk sources."),
            FieldSpec("client_time", "float", nullable=True,
                      description="Client monotonic send time in seconds "
                                  "(performance.now()/1000; arbitrary origin). "
                                  "Lets the server estimate how stale a "
                                  "playback_pos report is when messages queue "
                                  "(network congestion, recv backlog) and "
                                  "advance its playhead estimate accordingly. "
                                  "Optional: absent on older clients, which "
                                  "get the uncompensated behavior."),
            FieldSpec("slice_bytes_rx", "float", nullable=True,
                      description="Flow-control ack: cumulative bytes of "
                                  "binary slice frames received on this "
                                  "connection. The server holds back slice "
                                  "emission while its sent-bytes minus this "
                                  "ack exceeds the in-flight window "
                                  "(DEMON_SLICE_WINDOW_BYTES, default 256 KiB) "
                                  "so a bandwidth-limited link receives fresh "
                                  "slices at link rate instead of an ever-"
                                  "staler buffered backlog. Optional; absent "
                                  "on older clients = no flow control."),
            FieldSpec("slice_lead_s", "float", nullable=True,
                      description="Worst observed slice landing lead since "
                                  "the previous params message: how far AHEAD "
                                  "of the audible playhead the most-behind "
                                  "audio slice landed when the client applied "
                                  "it (negative = it landed in already-played "
                                  "audio and the raw source was heard). Folded "
                                  "modulo track duration. The server widens "
                                  "its playback lead to keep this positive — "
                                  "covering network transit and client "
                                  "main-thread scheduling (e.g. throttled "
                                  "background tabs). Optional; omitted when "
                                  "no slice arrived since the last report."),
        ),
        origin_sensitive=True,
        echo_event="params_echo",
        description="Continuous parameter update; sent every tick (~125 Hz) "
                    "carrying the full knob dict.",
    ),
    CommandSpec(
        "loop_band",
        fields=(
            FieldSpec("start_sec", "float", nullable=True,
                      description="Loop start in seconds; null/degenerate clears."),
            FieldSpec("end_sec", "float", nullable=True,
                      description="Loop end in seconds; null/degenerate clears."),
        ),
        requires="loop_band",
        description="Arm / move / clear the playback loop band.",
    ),
    CommandSpec(
        "prompt",
        fields=(
            FieldSpec("tags", "str", required=True,
                      description="Prompt A (wire text; enabled-LoRA triggers "
                                  "are prepended client-side)."),
            FieldSpec("tags_b", "str",
                      description="Optional prompt B, cached for A/B blend."),
            FieldSpec("bpm", "int",
                      description="Optional BPM override for structured "
                                  "conditioning metadata. Does not retime or "
                                  "time-stretch the source audio."),
            FieldSpec("key", "str", description='Musical key, e.g. "C major".'),
            FieldSpec("time_signature", "str",
                      description='Meter numerator, e.g. "3"/"4"/"6".'),
        ),
        description="Re-encode the live prompt (text-encoder pass).",
    ),
    CommandSpec(
        "set_prompt_blend",
        fields=(FieldSpec("value", "float", required=True, default=0.0,
                          description="0.0 = A, 1.0 = B. Clamped to [0,1]."),),
        origin_sensitive=True,
        echo_event="prompt_blend_echo",
        description="Lerp cached prompt A/B conditioning. Cheap; no encode pass.",
    ),
    CommandSpec(
        "set_interp_method",
        fields=(
            FieldSpec("path", "enum", required=True,
                      options=("prompt", "timbre", "structure", "feedback"),
                      description="Which live blend to retune."),
            FieldSpec("method", "enum", required=True,
                      options=("slerp", "linear"),
                      description="Interpolation curve."),
        ),
        description="Switch a blend path between slerp (norm-preserving) and "
                    "linear.",
    ),
    CommandSpec(
        "set_depth",
        fields=(FieldSpec("value", "int", required=True,
                          description="Target ring depth; clamped to "
                                      "[1, max_pipeline_depth]."),),
        requires="depth",
        description="Live pipeline_depth retune. Echoed back as depth_applied.",
    ),
    CommandSpec(
        "enable_lora",
        fields=(
            FieldSpec("id", "str", required=True,
                      description="LoRA id/stem (see /api/loras). A value "
                                  "matching no catalog id exactly is resolved "
                                  "as a case-insensitive stem/display-name "
                                  "alias over the compatible subset of the "
                                  "catalog; the enable lands on (and the "
                                  "catalog echo shows) the canonical id."),
            FieldSpec("strength", "float",
                      description="Target strength the refit lands at."),
        ),
        requires="lora",
        description="Enable a LoRA; allocates a lora_str_<id> knob.",
    ),
    CommandSpec(
        "disable_lora",
        fields=(FieldSpec("id", "str", required=True,
                          description="LoRA id/stem; same alias resolution "
                                      "as enable_lora."),),
        requires="lora",
        description="Disable a LoRA and drop its lora_str_<id> knob.",
    ),
    CommandSpec(
        "add_lora",
        fields=(
            FieldSpec("id", "str", required=True,
                      description="Id to store it under; becomes the "
                                  "filename stem and the lora_str_<id> "
                                  "knob name. [A-Za-z0-9._-], <=64 chars."),
            FieldSpec("url", "str", required=True,
                      description="https URL to fetch the .safetensors "
                                  "from. Host must be allow-listed on the "
                                  "pod (DEMON_LORA_URL_HOSTS)."),
        ),
        requires="lora",
        description="Fetch a LoRA into the library and register it, so one "
                    "trained after this pod booted can be enabled. Returns "
                    "immediately; watch lora_catalog for the id, then send "
                    "enable_lora.",
    ),
    CommandSpec(
        "manual_slot_add",
        requires="steering",
        description="Allocate the next manual steering slot (LIFO); "
                    "allocates its four man_*_<N> knobs. Echoed back as "
                    "manual_slot_count on success AND refusal (at "
                    "manual_slot_cap).",
    ),
    CommandSpec(
        "manual_slot_pop",
        requires="steering",
        description="Remove the highest-numbered manual steering slot and "
                    "drop its man_*_<N> knobs (LIFO; interior deletion is "
                    "not supported). Echoed back as manual_slot_count on "
                    "success AND refusal (empty registry).",
    ),
    CommandSpec(
        "set_timbre_strength",
        fields=(FieldSpec("value", "float", required=True, default=1.0,
                          description="1.0 = full reference, 0.0 = silence "
                                      "baseline. Clamped to [0,1]."),),
        requires="timbre",
        description="Blend the cached (silence, full) timbre conditioning pair.",
    ),
    CommandSpec(
        "set_timbre_source",
        fields=(FieldSpec("name", "str", default="timbre",
                          description="Label echoed back in timbre_set."),),
        binary=True,
        requires="timbre",
        description="Upload audio as the timbre reference. " + _PCM_FRAME +
                    " Acked by timbre_set / timbre_failed.",
    ),
    CommandSpec(
        "set_timbre_fixture",
        fields=(FieldSpec("name", "str", required=True,
                          description="Fixture name (see /api/fixtures)."),),
        requires="timbre",
        description="Use a server-side fixture as the timbre reference (no "
                    "upload round-trip).",
    ),
    CommandSpec(
        "clear_timbre_source",
        requires="timbre",
        description="Drop the timbre override; fall back to self-timbre. Acked "
                    "by timbre_cleared.",
    ),
    CommandSpec(
        "set_structure_source",
        fields=(FieldSpec("name", "str", default="structure",
                          description="Label echoed back in structure_set."),),
        binary=True,
        requires="structure",
        description="Upload audio as the structure (semantic-hint) reference. "
                    + _PCM_FRAME + " Acked by structure_set / structure_failed.",
    ),
    CommandSpec(
        "set_structure_fixture",
        fields=(FieldSpec("name", "str", required=True,
                          description="Fixture name (see /api/fixtures)."),),
        requires="structure",
        description="Use a server-side fixture as the structure reference (no "
                    "upload round-trip).",
    ),
    CommandSpec(
        "clear_structure_source",
        requires="structure",
        description="Drop the structure override; restore the source's own "
                    "context_latent. Acked by structure_cleared.",
    ),
    CommandSpec(
        "swap_source",
        fields=(
            FieldSpec("tags", "str", description="Optional new prompt A."),
            FieldSpec("bpm", "int",
                      description="Optional BPM override for the swapped "
                                  "source's structured conditioning metadata."),
            FieldSpec("key", "str"),
            FieldSpec("time_signature", "str"),
            FieldSpec("fixture_name", "str",
                      description="Source label; for server-side loads, the "
                                  "fixture/upload name to read off the pod's "
                                  "disk."),
            FieldSpec("stem_source_mode", "enum",
                      options=("full", "vocals", "instruments"),
                      description="For uploads: which model-ripped stem feeds "
                                  "inference."),
            FieldSpec("use_server_source", "bool",
                      description="When true, the server loads the named source "
                                  "off its own disk and NO binary frame is "
                                  "sent."),
            FieldSpec("duration_s", "float", nullable=True,
                      description="Opt-in swap-resize: the render window (s) to "
                                  "re-derive for the new source, on backends "
                                  "whose geometry is otherwise frozen at session "
                                  "create (SA3). Honored only when ready's "
                                  "capabilities declare swap_resize — the "
                                  "session then re-conditions at the new "
                                  "duration and swap_ready carries the RESIZED "
                                  "duration + buffer. Absent/ignored = the "
                                  "legacy fixed-geometry swap (source padded/"
                                  "truncated into the old window)."),
            FieldSpec("pcm", "dict",
                      description="Describes a compact binary frame: "
                                  "{encoding: f32le|s16le, channels: the "
                                  "full channel count, present: the "
                                  "channels the frame carries, in its "
                                  "order (default all)}. The frame's <II "
                                  "header gives its own channel count, "
                                  "which must equal len(present); every "
                                  "other channel is silence, and s16le "
                                  "samples read as value / 32768. Honored "
                                  "only when ready's capabilities declare "
                                  "compact_pcm. Absent = the full float32 "
                                  "frame."),
            FieldSpec("keep", "dict",
                      description="Optional per-stream keep for a stream "
                                  "layout, e.g. {drums: [[s0, e0], [s1, e1]]} "
                                  "(a list of [start_s, end_s] ranges; a "
                                  "single [start_s, end_s] is one range): "
                                  "the stream keeps its upload on those ranges "
                                  "and the layout generates around them. Handed "
                                  "to the layout's encode_source as keep=; "
                                  "the layout validates it. Absent = no "
                                  "change."),
            FieldSpec("grow", "dict",
                      description="Optional in-place grow for a stream "
                                  "layout, e.g. {from_s: 16.0} (the session "
                                  "grows to duration_s from that point, "
                                  "keeping what it already made). Handed to "
                                  "the layout's encode_source as grow=; the "
                                  "layout validates it. Absent = no change."),
            FieldSpec("latent", "dict",
                      description="Optional streams given as latents: "
                                  "{dtype: 'float16', shape: [P, C, L], "
                                  "streams: [k0, k1, ...]} (P streams, "
                                  "indices ascending, no repeats). ONE more "
                                  "binary frame follows the PCM frame: raw "
                                  "little-endian float16, P x C x L values, "
                                  "stream streams[i] at [i]. Each such "
                                  "stream takes its latent as its input as "
                                  "it is (no encode); its PCM channels are "
                                  "ignored. Honored only when ready's "
                                  "capabilities declare swap_latent; "
                                  "otherwise, or on any mismatch (frame "
                                  "length, shape, streams, L not the "
                                  "session's), the swap is refused with "
                                  "swap_failed. Absent = every stream from "
                                  "its PCM."),
        ),
        binary=True,
        binary_optional=True,
        requires="swap",
        description="Replace the playback source in-flight. A binary PCM frame "
                    "follows UNLESS use_server_source is set, then one latent "
                    "frame when latent is set. Acked by swap_ready (+ binary "
                    "buffer) / swap_failed.",
    ),
    CommandSpec(
        "write_audio",
        fields=(
            FieldSpec("at_s", "float", nullable=True, default=0.0,
                      description="Where the buffer's first sample lands on the "
                                  "source, in playback seconds (sample-exact; no "
                                  "frame or grid alignment required). Default 0. "
                                  "Audio past the source end is trimmed, never "
                                  "wrapped."),
            FieldSpec("mix", "enum", options=("replace", "sum"),
                      default="replace",
                      description="replace = overwrite the span (declicked "
                                  "against the existing audio at the edges); "
                                  "sum = overdub on top of what's there."),
            FieldSpec("repeat", "enum", options=("none", "fill"),
                      default="none",
                      description="fill = treat the buffer as ONE period of a "
                                  "loop and lay it across the whole source, "
                                  "phase-anchored at at_s (sample-exact audio-"
                                  "domain tiling; any period length works). "
                                  "Default none = write once."),
            FieldSpec("source_epoch", "int", nullable=True,
                      description="The source generation this write targets "
                                  "(from ready/swap_ready, bumped by every "
                                  "swap). A mismatch is rejected with "
                                  "audio_write_failed instead of splicing into "
                                  "the wrong source. Omit to write against "
                                  "whatever is live."),
            FieldSpec("refresh_timbre", "bool",
                      description="Re-encode the self-timbre conditioning against "
                                  "the updated source (~+50 ms). Ignored when a "
                                  "timbre override is active. Default false."),
        ),
        binary=True,
        requires="write_audio",
        description="Write audio onto the live source in place — the 'play "
                    "into the model' path, NO song restart / playhead reset / "
                    "BPM-key detect. The binary PCM frame is ONLY the audio "
                    "being written (a bar, a chunk, or the whole track): the "
                    "server keeps a sample-exact mirror of the source audio "
                    "and pulls all re-encode context from it, so no context "
                    "margins, window math, or full-loop re-uploads. "
                    + _PCM_FRAME + " Acked by audio_written / "
                    "audio_write_failed.",
    ),
    CommandSpec(
        "midi_transcribe",
        fields=(
            FieldSpec("request_id", "str", required=True,
                      description="Client-chosen token echoed on midi_notes / "
                                  "midi_failed so the answer can be matched "
                                  "to the clip it was asked for."),
        ),
        binary=True,
        description="Transcribe the uploaded audio to MIDI notes (MuScriptor) "
                    "— the plugin's 'drag MIDI out'. The binary PCM frame is "
                    "the exact clip the client is about to export, so note "
                    "times are relative to ITS start, not the session canvas. "
                    "One-shot and stateless: nothing restarts, no session "
                    "state changes. Available only when ready.capabilities."
                    "midi_transcribe is true (the pod has the transcriber "
                    "installed); otherwise answered with midi_failed. "
                    + _PCM_FRAME + " Acked by midi_notes / midi_failed.",
    ),
    CommandSpec(
        "analysis_tap",
        fields=(
            FieldSpec("tap", "str", required=True,
                      description="Analyzer name, one of ready.capabilities."
                                  "analysis_taps (e.g. 'notes')."),
            FieldSpec("enabled", "bool", required=True,
                      description="true enables (or re-configures) the "
                                  "tap; false disables it."),
            FieldSpec("options", "dict",
                      description="Per-analyzer options, validated by the "
                                  "analyzer. notes: {size: "
                                  "small|medium|large, instruments: "
                                  "[MuScriptor names], horizon_s: 4..30 "
                                  "(default 8; how far ahead of the "
                                  "playhead ring canvases are analysed)}. "
                                  "Unknown options fail the enable."),
        ),
        description="Turn a live analysis channel on or off: the server "
                    "listens to the canvas it renders and streams items "
                    "(notes first) as analysis_update range replaces. "
                    "Acked by analysis_state; analyzer problems (unknown "
                    "tap, not available on this pod, bad options) come "
                    "back as analysis_state.error, never command_failed. "
                    "Ring canvases are analysed ahead of the playhead, so "
                    "keep sending params.playback_pos.",
    ),
    CommandSpec(
        "audio_in",
        fields=(
            FieldSpec("seq", "int", required=True,
                      description="Client frame counter, +1 per frame. A "
                                  "seq that does not advance (the client "
                                  "restarted its stream) starts a new take; "
                                  "a skipped seq is a gap."),
            FieldSpec("start_s", "float", nullable=True,
                      description="The frame's position on the client's "
                                  "stream clock, seconds since its capture "
                                  "started. Optional: without it frames are "
                                  "contiguous and gaps come from seq. A gap "
                                  "up to 2 s is filled with silence; a "
                                  "longer one, or a step back, starts a new "
                                  "take."),
        ),
        binary=True,
        requires="audio_in",
        description="Live audio input: append one PCM frame (typically "
                    "100 ms of microphone audio, mono or stereo) at the "
                    "canvas write frontier. Only families whose canvas the "
                    "client feeds declare it (ready.capabilities.audio_in, "
                    "the live_input family on a session created without a "
                    "source). The server playhead follows the frontier "
                    "(0.25 s behind), so no params.playback_pos is needed. "
                    "When the capture canvas is full a new take starts: "
                    "swap_ready with a new source_epoch (analysis taps "
                    "clear). " + _PCM_FRAME + " Acked by audio_in_ack, at "
                    "most 5 per second.",
    ),
    CommandSpec(
        "bounce",
        fields=(
            FieldSpec("request_id", "str", required=True,
                      description="Client-chosen token echoed on "
                                  "bounce_ready / bounce_failed."),
        ),
        description="Return the WHOLE playable window of the current render "
                    "in one go, instead of recording the stream in real "
                    "time. The answer reflects every command sent before "
                    "this one: the server waits for a generation that began "
                    "denoising after those changes were applied (one "
                    "pipeline latency: queued requests + denoise steps, a "
                    "few ticks). Read-only; "
                    "streaming continues. Available only when ready."
                    "capabilities.bounce is true (fixed-window families); "
                    "otherwise, or when no fresh generation lands within "
                    "30 s, answered with bounce_failed. Acked by "
                    "bounce_ready (+ binary) / bounce_failed.",
    ),
    CommandSpec(
        "result_latent",
        fields=(
            FieldSpec("token", "str", required=True,
                      description="Caller's correlation id, echoed on the "
                                  "result_latent answer."),
        ),
        description="Return the latent the session is rendering now (its "
                    "newest rendered generation), every stream, as ONE "
                    "float16 binary frame, copied where no new generation "
                    "can land mid-copy, after every command sent before "
                    "this one. Read-only; streaming continues. Available "
                    "when ready.capabilities.result_latent is true. "
                    "Answered by result_latent (+ binary when ok).",
    ),
    CommandSpec(
        "oneshot",
        fields=(
            FieldSpec("request_id", "str", required=True,
                      description="Client-chosen token echoed on "
                                  "oneshot_ready / oneshot_failed."),
            FieldSpec("seeds", "list",
                      description="One version per seed (integers >= 0, at "
                                  "most 16). Required unless redo is set."),
            FieldSpec("knobs", "dict",
                      description="Knob values for these renders (same names "
                                  "as params), over the session's current "
                                  "ones. A stream layout adds its own per-"
                                  "version values on top (multistem: every "
                                  "stem's seed knob = the version seed)."),
            FieldSpec("redo", "dict", nullable=True,
                      description="{id?, stream?, streams?, seed, denoise?, "
                                  "latent?}: re-denoise streams `streams` "
                                  "(0-based; `stream` is the single form, "
                                  "both given must agree) of a held version "
                                  "from `seed`, every other stream given "
                                  "from it. The held version is kept "
                                  "version `id` (an id from oneshot_ready) "
                                  "or `latent` {dtype: 'float16', shape: "
                                  "[n_streams, C, L]}: client-held state, "
                                  "sent as ONE binary frame after this "
                                  "header (raw little-endian float16, "
                                  "C-order); never both. `denoise` (0 < d "
                                  "<= 1, default 1): a number for every "
                                  "regenerated stream or a list in "
                                  "`streams` order; d < 1 adjusts that "
                                  "stream from its own held slice. seeds is "
                                  "ignored. The reply carries the "
                                  "regenerated streams only (ascending), "
                                  "under a new id."),
            FieldSpec("return_latents", "bool", default=False,
                      description="Also return every version's full latent "
                                  "(every stream, also on a redo): a second "
                                  "binary frame after the PCM, announced by "
                                  "oneshot_ready.latents."),
            FieldSpec("mix", "list", nullable=True,
                      description="Per-stream weights (numbers >= 0, one per "
                                  "stream), under render_decode \"windows\": "
                                  "each version is decoded whole before its "
                                  "first oneshot_slice goes out, and that "
                                  "slice carries the version's `peaks`. "
                                  "Ignored by the song path."),
        ),
        binary=True,
        binary_optional=True,
        description="Render whole versions of the session's window in one "
                    "go, outside the streaming ring: one denoise per "
                    "version, a full decode of every stream, int16 audio "
                    "back. Each version's latent is kept on the server by "
                    "id (15 min, 32 at most) for a redo. Available when "
                    "ready.capabilities.oneshot is true; best on a session "
                    "created with config.render_only (no ring runs "
                    "beside it). Served after every command sent before "
                    "it. A redo with `latent` is followed by ONE binary "
                    "frame (the held latent); every other request has "
                    "none. Acked by oneshot_ready (+ binary) / "
                    "oneshot_failed.",
    ),
    CommandSpec(
        "extension_tool",
        fields=(
            FieldSpec("name", "str", required=True,
                      description="Tool name, one the session's model "
                                  "extension declares in its tool_specs."),
            FieldSpec("args", "dict", required=True,
                      description="The tool's arguments, an object matching "
                                  "the tool's schema. The extension "
                                  "validates them; the server does not "
                                  "read them."),
            FieldSpec("token", "str", required=True,
                      description="Caller's correlation id, echoed on "
                                  "tool_result."),
        ),
        description="Call one tool of the session's model extension. A "
                    "tool is a discrete call, not a knob: it applies once, "
                    "on arrival, from either origin (the page WebSocket or "
                    "the control bus), and is never re-sent with params. "
                    "Answered with tool_result to the caller only (the "
                    "page's socket, or the control bus request). An unknown "
                    "tool, a session without an extension, or a refused "
                    "call answers ok false and changes nothing.",
    ),
)

EVENTS: tuple = (
    EventSpec(
        "init_ack",
        fields=(
            FieldSpec("session_id", "str",
                      description="Server-minted session id, sent as soon as "
                                  "log context binds so client startup "
                                  "failures correlate with pod logs."),
            FieldSpec("client_id", "str", nullable=True,
                      description="The config client_id echoed back, or null "
                                  "when the client sent none."),
            FieldSpec("supports_text_only", "bool",
                      description="This server understands config.text_only "
                                  "(pure text-to-audio, no source upload). "
                                  "Absent on servers that predate it. This is "
                                  "the ONLY pre-upload capability signal: it "
                                  "lands after config parse but before the "
                                  "audio recv, which is exactly when a client "
                                  "must decide whether to send a PCM frame."),
        ),
        description="Optional telemetry ack emitted after config parse but "
                    "before audio/model init. Sent ONLY when the config opts "
                    "in via telemetry_version, so old clients never see it.",
    ),
    EventSpec(
        "ready",
        fields=(
            FieldSpec("duration", "float", required=True),
            FieldSpec("channels", "int", required=True),
            FieldSpec("sample_rate", "int", required=True),
            FieldSpec("lora_catalog", "list",
                      description="Full catalog; entries carry a server-"
                                  "computed `compatible` bool (backend "
                                  "predicate — can this engine load it?) so "
                                  "clients filter/grey without re-deriving "
                                  "scale rules."),
            FieldSpec("lora_dir", "str"),
            FieldSpec("bpm", "float", nullable=True),
            FieldSpec("key", "str", nullable=True),
            FieldSpec("time_signature", "str", nullable=True),
            FieldSpec("checkpoint", "str"),
            FieldSpec("checkpoint_scale", "str"),
            FieldSpec("pipeline_depth", "int"),
            FieldSpec("max_pipeline_depth", "int"),
            FieldSpec("lora_pending_enable", "list",
                      description="LoRA ids the server will auto-enable on the "
                                  "first tick (from the session's initial "
                                  "enable set); empty when none."),
            FieldSpec("session_id", "str",
                      description="Server-minted session id, echoed for "
                                  "client/analytics log correlation."),
            FieldSpec("source_epoch", "int",
                      description="Source generation counter (0 at create, "
                                  "bumped by every swap). Echo it in "
                                  "write_audio to pin a write to the source "
                                  "it was computed against."),
            # Phase-2 contract surface (backend-seam plan §3.1–3.3).
            # Wire-optional: golden replay transcripts recorded before
            # Phase 2 lack them, and the client falls back to its
            # constants / /api/knobs when absent.
            FieldSpec("geometry", "dict",
                      description="Backend-declared audio geometry: "
                                  "{sample_rate, channels, chunk_rate_hz, "
                                  "duration_s|null}. chunk_rate_hz is the "
                                  "generation cadence (latent fps for "
                                  "diffusion, frame rate for AR models); "
                                  "duration_s null is reserved for endless "
                                  "streams."),
            FieldSpec("capabilities", "dict",
                      description="Backend capability mask: {capability: "
                                  "bool} over the Capabilities fields "
                                  "(swap, timbre, structure, lora, ...), "
                                  "plus analysis_taps: the analyzer names "
                                  "this pod can run as analysis_tap "
                                  "channels (empty list when none). "
                                  "Client panels and MCP tools gate on it; "
                                  "commands tagged with a matching "
                                  "`requires` fail with command_failed "
                                  "when the bit is false."),
            FieldSpec("tools", "list",
                      description="Names of the localhost side services "
                                  "this server proxies at "
                                  "/tools/<name>/<path> (GET/POST/PUT/DELETE, header "
                                  "X-Demon-Session: <session_id>) whose "
                                  "/health answered 200 recently; empty "
                                  "when none. Absent on older servers."),
            FieldSpec("knob_manifest", "dict",
                      description="Per-session knob manifest: the same "
                                  "{version, knobs} envelope GET /api/knobs "
                                  "serves, but backend-owned and session-"
                                  "resolved (SDE mode, enabled lora_str_<id> "
                                  "knobs). /api/knobs remains the static "
                                  "pre-session probe."),
            # Activation-steering surface. Wire-optional like the
            # Phase-2 fields above: absent on backends without the
            # steering capability, and the client hides the steering
            # tiles when steering_available isn't explicitly true.
            FieldSpec("manual_slot_count", "int",
                      description="Active manual steering slot count; "
                                  "drives the client's man_*_<N> row "
                                  "rendering. Updated live via the "
                                  "manual_slot_count event."),
            FieldSpec("manual_slot_cap", "int",
                      description="Server-imposed ceiling on manual "
                                  "steering slots; gates the client's "
                                  "+ button."),
            FieldSpec("steering_available", "bool",
                      description="True when the session's checkpoint has "
                                  "a reachable steering-vector bundle; "
                                  "false hides the steering surface (the "
                                  "steer_*/man_* knobs are absent from "
                                  "the manifest too)."),
            FieldSpec("window", "enum", options=("silent",),
                      description="Present only for a config with "
                                  "derived_windows: the initial buffer is "
                                  "silent, so NO binary frame follows and "
                                  "the client builds frames × channels of "
                                  "zeros itself."),
            FieldSpec("frames", "int",
                      description="The initial buffer's frame count, sent "
                                  "with window."),
        ),
        binary_follow=True,
        description="First JSON after the upload handshake, followed by the "
                    "binary float16 initial buffer (unless window says the "
                    "client builds it).",
    ),
    EventSpec(
        "error",
        fields=(
            FieldSpec("code", "str"),
            FieldSpec("message", "str"),
            FieldSpec("build_command", "str"),
            FieldSpec("duration_s", "float",
                      description="Present only on the engine_not_built code: "
                                  "the source duration whose TRT profile is "
                                  "missing."),
        ),
        description="Structured failure. Sent during the init handshake "
                    "(engine_not_built, unsupported_trt_checkpoint, ...) "
                    "AND mid-session when the pipeline runner dies "
                    "(code=pipeline_error) so the client can show a "
                    "reason instead of a silently frozen UI.",
    ),
    EventSpec(
        "params_update",
        fields=(FieldSpec("params", "dict", required=True,
                          description="Applied params + runtime telemetry "
                                      "(num_gens, tick_ms, dec_ms)."),),
        description="Periodic echo of the live param/telemetry snapshot.",
    ),
    EventSpec(
        "params_echo",
        fields=(FieldSpec("raw", "dict", required=True),),
        description="MCP-driven knob change echoed so the browser mirrors it; "
                    "the browser's own param updates do not echo.",
    ),
    EventSpec(
        "prompt_blend_echo",
        fields=(FieldSpec("value", "float", required=True),),
        description="MCP-driven prompt-blend echo (the dedicated blend slider "
                    "rides its own channel, not params).",
    ),
    EventSpec(
        "prompt_applied",
        fields=(FieldSpec("tags", "str"),),
        description="Ack that a prompt re-encode completed.",
    ),
    EventSpec(
        "lora_catalog",
        fields=(FieldSpec("catalog", "list", required=True,
                          description="Same entry shape as "
                                      "ready.lora_catalog, including the "
                                      "server-computed `compatible` bool."),),
        description="Refreshed LoRA catalog after enable/disable.",
    ),
    EventSpec(
        "swap_ready",
        fields=(
            FieldSpec("duration", "float", required=True),
            FieldSpec("sample_rate", "int", required=True),
            FieldSpec("channels", "int", required=True),
            FieldSpec("bpm", "float", nullable=True),
            FieldSpec("key", "str", nullable=True),
            FieldSpec("time_signature", "str", nullable=True),
            FieldSpec("fixture_name", "str", nullable=True),
            FieldSpec("source_epoch", "int",
                      description="Source generation counter after this swap; "
                                  "write_audio sends targeting the old source "
                                  "are rejected."),
            FieldSpec("window", "enum", options=("silent", "kept"),
                      description="Present only for a config with "
                                  "derived_windows: NO binary frame follows. "
                                  "silent = the new buffer is frames × "
                                  "channels of zeros; kept = the swap left "
                                  "the playing buffer as it is, so the "
                                  "client keeps its own."),
            FieldSpec("frames", "int",
                      description="The new buffer's frame count, sent with "
                                  "window."),
        ),
        binary_follow=True,
        description="Swap accepted; a binary float16 replacement buffer follows "
                    "the JSON (unless window says the client builds or keeps "
                    "it).",
    ),
    EventSpec(
        "swap_failed",
        fields=(
            FieldSpec("error", "str"),
            FieldSpec("build_command", "str",
                      description="Present only when the swap failed on a "
                                  "missing TRT engine: the command to build "
                                  "the profile for the new source's duration."),
        ),
        description="Swap rejected (decode/load failure).",
    ),
    EventSpec(
        "stem_assets",
        fields=(
            FieldSpec("fixture_name", "str", required=True),
            FieldSpec("sample_rate", "int", required=True),
            FieldSpec("channels", "int", required=True),
            FieldSpec("frames", "int", required=True),
            FieldSpec("stems", "list", required=True,
                      description='Ordered subset of ("vocals","instruments").'),
            FieldSpec("source_mode", "enum",
                      options=("full", "vocals", "instruments")),
        ),
        binary_follow=True,
        description="Stem-overlay header; one binary float16 buffer per listed "
                    "stem follows, in order.",
    ),
    EventSpec(
        "stem_failed",
        fields=(FieldSpec("fixture_name", "str"), FieldSpec("error", "str")),
        description="Stem extraction/overlay failure.",
    ),
    EventSpec(
        "depth_applied",
        fields=(FieldSpec("value", "int", required=True,
                          description="The clamped applied depth."),),
        description="Ack for set_depth.",
    ),
    EventSpec(
        "manual_slot_count",
        fields=(FieldSpec("count", "int", required=True,
                          description="The live manual steering slot "
                                      "count after the command."),),
        description="Ack for manual_slot_add / manual_slot_pop — emitted on "
                    "success and refusal alike so the client's +/- UI "
                    "resyncs either way.",
    ),
    EventSpec(
        "timbre_set",
        fields=(FieldSpec("name", "str", required=True),
                FieldSpec("duration", "float", required=True)),
        description="Ack for set_timbre_source / set_timbre_fixture.",
    ),
    EventSpec("timbre_cleared", description="Ack for clear_timbre_source."),
    EventSpec(
        "timbre_failed",
        fields=(FieldSpec("error", "str"),),
        description="Failure ack for any set_timbre_* path.",
    ),
    EventSpec(
        "structure_set",
        fields=(FieldSpec("name", "str", required=True),
                FieldSpec("duration", "float", required=True)),
        description="Ack for set_structure_source / set_structure_fixture.",
    ),
    EventSpec("structure_cleared",
              description="Ack for clear_structure_source."),
    EventSpec(
        "structure_failed",
        fields=(FieldSpec("error", "str"),),
        description="Failure ack for any set_structure_* path, and the notice "
                    'emitted when a swap drops a structure override ("dropped '
                    'after swap: ...").',
    ),
    EventSpec(
        "audio_written",
        fields=(FieldSpec("start_s", "float", required=True),
                FieldSpec("end_s", "float", required=True),
                FieldSpec("source_epoch", "int", required=True,
                          description="The source generation the write landed "
                                      "on (matches ready/swap_ready).")),
        description="Ack for write_audio: the (start_s, end_s) playback span "
                    "whose latent was refreshed (the written audio plus the "
                    "encoder's receptive-field margin).",
    ),
    EventSpec(
        "audio_write_failed",
        fields=(FieldSpec("error", "str"),),
        description="Failure ack for write_audio (stale source_epoch, write "
                    "past the source end, bad mix/repeat, no encode path).",
    ),
    EventSpec(
        "command_failed",
        fields=(
            FieldSpec("command", "str", required=True,
                      description="The rejected command's wire name."),
            FieldSpec("requires", "str", required=True,
                      description="The Capabilities field the command needs "
                                  "and the session's backend doesn't "
                                  "declare."),
            FieldSpec("error", "str",
                      description="Human-readable reason."),
        ),
        description="A `requires`-tagged command was rejected because the "
                    "session's backend lacks the capability (loud failure, "
                    "never a silent no-op). The command was NOT applied. "
                    "Which commands fire it depends on the session's backend "
                    "family (ready.capabilities); e.g. LoRA commands on a "
                    "lora-disabled session.",
    ),
    EventSpec(
        "midi_notes",
        fields=(
            FieldSpec("request_id", "str", required=True,
                      description="Echo of the midi_transcribe request_id."),
            FieldSpec("notes", "list", required=True,
                      description="Note events, sorted by start: "
                                  "{start_s, end_s, pitch, instrument}. Times "
                                  "are seconds from the start of the uploaded "
                                  "clip; pitch is MIDI 0-127; instrument is "
                                  "MuScriptor's label (e.g. 'drums', "
                                  "'electric_bass'). No velocity — the model "
                                  "does not predict it."),
            FieldSpec("model", "str",
                      description="Transcriber size that ran (small|medium|large)."),
            FieldSpec("duration_s", "float",
                      description="Length of the transcribed clip."),
            FieldSpec("wall_s", "float",
                      description="Transcription wall time, for telemetry."),
        ),
        description="Answer to midi_transcribe: the clip's MIDI notes.",
    ),
    EventSpec(
        "midi_failed",
        fields=(
            FieldSpec("request_id", "str",
                      description="Echo of the midi_transcribe request_id "
                                  "(empty when the header itself was bad)."),
            FieldSpec("error", "str"),
        ),
        description="midi_transcribe rejected or failed (transcriber not "
                    "installed / weights unavailable / decode error). The "
                    "session is unaffected.",
    ),
    EventSpec(
        "bounce_ready",
        fields=(
            FieldSpec("request_id", "str", required=True,
                      description="Echo of the bounce request_id."),
            FieldSpec("sample_rate", "int", required=True),
            FieldSpec("channels", "int", required=True),
            FieldSpec("frames", "int", required=True,
                      description="Samples per channel in the binary frame "
                                  "(the playable duration)."),
            FieldSpec("num_gens", "int", required=True,
                      description="Generation counter at render time (same "
                                  "counter as params_update.num_gens)."),
        ),
        binary_follow=True,
        description="Answer to bounce. ONE binary frame follows: the whole "
                    "window from sample 0, interleaved [frames, channels] "
                    "float16 (the ready initial-buffer framing; ~11.5 MB "
                    "for 60 s stereo, sent as a fragmented message).",
    ),
    EventSpec(
        "result_latent",
        fields=(
            FieldSpec("token", "str", required=True,
                      description="Echo of the result_latent token."),
            FieldSpec("ok", "bool", required=True,
                      description="true when a latent follows; false when "
                                  "there is none yet (nothing rendered "
                                  "since the session or the last swap "
                                  "began) or the backend has none."),
            FieldSpec("message", "str", required=True,
                      description="Why ok is false; empty when ok."),
            FieldSpec("latent", "dict",
                      description="Present when ok: {dtype: 'float16', "
                                  "shape: [S, C, L], bytes} (S = every "
                                  "stream, in order)."),
            FieldSpec("source_epoch", "int", required=True,
                      description="The session's source_epoch at the copy "
                                  "(as on ready / swap_ready)."),
        ),
        binary_follow=True,
        description="Answer to result_latent. When ok, ONE binary frame "
                    "follows: raw little-endian float16 [S, C, L], C-order "
                    "(the same framing as oneshot_ready's latents). None "
                    "when not ok.",
    ),
    EventSpec(
        "bounce_failed",
        fields=(
            FieldSpec("request_id", "str", required=True,
                      description="Echo of the bounce request_id."),
            FieldSpec("error", "str"),
        ),
        description="bounce not served: the backend cannot bounce "
                    "(ready.capabilities.bounce false, e.g. append-only "
                    "families or walk mode), or no fresh generation landed "
                    "in time. The session is unaffected.",
    ),
    EventSpec(
        "oneshot_ready",
        fields=(
            FieldSpec("request_id", "str", required=True,
                      description="Echo of the oneshot request_id."),
            FieldSpec("ids", "list", required=True,
                      description="Per version: the id of its kept latent "
                                  "(the handle a redo names)."),
            FieldSpec("seeds", "list", required=True,
                      description="Per version: its seed."),
            FieldSpec("streams", "list", required=True,
                      description="The stream indices carried per version "
                                  "(every stream, or a redo's one)."),
            FieldSpec("sample_rate", "int", required=True),
            FieldSpec("channels", "int", required=True,
                      description="Channels per stream (2)."),
            FieldSpec("frames", "int", required=True,
                      description="Samples per channel per stream (the "
                                  "playable duration)."),
            FieldSpec("encoding", "str", required=True,
                      description="Sample format of the binary frame: "
                                  "pcm_s16le."),
            FieldSpec("ms", "dict", required=True,
                      description="Server wall time per phase: generate, "
                                  "decode, pack, total."),
            FieldSpec("redo_of", "str", nullable=True,
                      description="The kept id a redo started from; null "
                                  "for a plain render and for a redo from "
                                  "a client-held latent."),
            FieldSpec("latent_header", "dict",
                      description="{n_streams, channels, frames, seconds}: "
                                  "the geometry a held latent must match "
                                  "(shape [n_streams, channels, frames], "
                                  "frames per stream)."),
            FieldSpec("latents", "dict",
                      description="{dtype: 'float16', shape: [V, n_streams, "
                                  "C, L], bytes}: present when the request "
                                  "set return_latents; a second binary "
                                  "frame follows the PCM."),
        ),
        binary_follow=True,
        description="Answer to oneshot. ONE binary frame follows: int16 "
                    "little-endian, blocks version-major then stream (in "
                    "`streams` order), each block [frames, channels] "
                    "interleaved (versions x streams x frames x channels "
                    "x 2 bytes). When `latents` is on the header, a SECOND "
                    "frame follows it: raw little-endian float16, C-order "
                    "[V, n_streams, C, L] (every stream of every version).",
    ),
    EventSpec(
        "oneshot_slice",
        fields=(
            FieldSpec("request_id", "str", required=True,
                      description="Echo of the oneshot request_id."),
            FieldSpec("version", "str", required=True,
                      description="The version's kept id (the id "
                                  "oneshot_ready would carry)."),
            FieldSpec("seed", "int", required=True),
            FieldSpec("index", "int", required=True,
                      description="Window index from 0, in song order."),
            FieldSpec("count", "int", required=True,
                      description="Windows in this version."),
            FieldSpec("start_frame", "int", required=True,
                      description="First delivery-rate frame of the kept "
                                  "slice."),
            FieldSpec("frames", "int", required=True),
            FieldSpec("channels", "int", required=True,
                      description="2 x n_streams; stream k on channels "
                                  "2k, 2k + 1."),
            FieldSpec("sample_rate", "int", required=True),
            FieldSpec("encoding", "str", required=True,
                      description="slice_f16_zstd: the binary frame is a "
                                  "ring slice frame (SLICE_HDR_FMT header, "
                                  "flags SLICE_FLAG_DELTA against a zero "
                                  "basis, num_gens = index) + zstd of the "
                                  "float16 [frames, channels] samples."),
            FieldSpec("peaks", "dict",
                      description="On the first slice of a request that set "
                                  "`mix`: {mix, streams} over the whole "
                                  "version's float16 samples: mix = max |L|, "
                                  "|R| of the streams summed at the mix "
                                  "weights; streams = max |x| of each "
                                  "stream, in stream order."),
            FieldSpec("mix", "bool",
                      description="A request that set `mix`: this slice is "
                                  "the version's mix (the streams summed at "
                                  "the weights, stereo, channels 2, not "
                                  "clamped), sent over the whole window plan "
                                  "before the streams' slices; index counts "
                                  "the mix's own windows."),
        ),
        binary_follow=True,
        description="One window of a one-shot version under the session's "
                    "render_decode \"windows\" (a plugin_* key the model "
                    "extension reads). Sent as each window's streams finish, "
                    "in index order; written at start_frame in index order, "
                    "later over earlier, they tile the song (the last "
                    "window is clamped to the song's end as the ring "
                    "clamps). ONE binary frame follows. A version ends with "
                    "oneshot_done; oneshot_failed drops its slices.",
    ),
    EventSpec(
        "oneshot_done",
        fields=(
            FieldSpec("request_id", "str", required=True,
                      description="Echo of the oneshot request_id."),
            FieldSpec("version", "str", required=True),
            FieldSpec("seed", "int", required=True),
            FieldSpec("frames", "int", required=True,
                      description="The song's length (delivery-rate "
                                  "frames)."),
            FieldSpec("channels", "int", required=True),
            FieldSpec("sample_rate", "int", required=True),
            FieldSpec("windows", "int", required=True),
            FieldSpec("sha256", "str", required=True,
                      description="Hex sha256 of the assembled song as "
                                  "int16 floor(x * 32767 + 0.5) (float64, "
                                  "clamped), laid out as one oneshot_ready "
                                  "version: stream-major, each stream "
                                  "[frames, 2] interleaved, little-endian."),
            FieldSpec("ms", "dict", required=True,
                      description="Server wall time: generate, "
                                  "first_slice (DiT end to the first "
                                  "slice), decode, pack, windows_wall."),
            FieldSpec("latent_header", "dict",
                      description="As on oneshot_ready."),
            FieldSpec("latents", "dict",
                      description="{dtype: 'float16', shape: [1, "
                                  "n_streams, C, L], bytes}: present when "
                                  "the request set return_latents; ONE "
                                  "binary frame follows."),
        ),
        binary_follow=True,
        description="The end of a one-shot version under render_decode "
                    "\"windows\", in place of oneshot_ready. A binary "
                    "frame follows only when `latents` is on the header.",
    ),
    EventSpec(
        "oneshot_failed",
        fields=(
            FieldSpec("request_id", "str", required=True,
                      description="Echo of the oneshot request_id."),
            FieldSpec("error", "str"),
        ),
        description="oneshot not served: the backend cannot render one-shot "
                    "(ready.capabilities.oneshot false), a bad request, an "
                    "unknown or expired redo id, or a render error. The "
                    "session is unaffected.",
    ),
    EventSpec(
        "analysis_state",
        fields=(
            FieldSpec("tap", "str", required=True,
                      description="Analyzer name."),
            FieldSpec("enabled", "bool", required=True),
            FieldSpec("engine", "str", required=True,
                      description="Engine that runs the tap (e.g. "
                                  "'muscriptor'); empty when it never "
                                  "started."),
            FieldSpec("size", "str", required=True,
                      description="Model size loaded (small|medium|large)."),
            FieldSpec("licence", "str", required=True,
                      description="Licence text of the model; show it "
                                  "verbatim."),
            FieldSpec("mode", "enum", required=True, options=_ANALYSIS_MODES,
                      description="lookahead: ring canvas, cells ahead of "
                                  "the playhead first. confirm: append-"
                                  "only canvas, cells behind the write "
                                  "frontier. no_playhead: ring canvas "
                                  "without playhead reports, write order. "
                                  "backoff: held back to protect "
                                  "generation. off: disabled."),
            FieldSpec("error", "str", required=True, nullable=True,
                      description="User-facing error, or null."),
            FieldSpec("dropped", "int", required=True,
                      description="Cumulative live requests withdrawn or "
                                  "dropped (queue full, stale result, "
                                  "engine busy)."),
        ),
        description="State of one analysis tap: sent on enable, disable, "
                    "mode change and error.",
    ),
    EventSpec(
        "audio_in_ack",
        fields=(
            FieldSpec("seq", "int", required=True,
                      description="Newest audio_in frame applied."),
            FieldSpec("frontier_s", "float", required=True,
                      description="Write frontier after it, canvas seconds "
                                  "of the current take."),
        ),
        description="Acknowledges audio_in frames; coalesced to at most 5 "
                    "per second (each ack covers every frame up to seq).",
    ),
    EventSpec(
        "analysis_update",
        fields=(
            FieldSpec("tap", "str", required=True),
            FieldSpec("seq", "int", required=True,
                      description="Monotonic per session; a lower seq for "
                                  "the same range is ignored."),
            FieldSpec("source_epoch", "int", required=True,
                      description="Source generation the items were "
                                  "analysed from; an update older than the "
                                  "last clear is ignored."),
            FieldSpec("range_start_s", "float", required=True,
                      description="Start of the replaced range, canvas "
                                  "seconds."),
            FieldSpec("span_s", "float", required=True,
                      description="Length of the replaced range."),
            FieldSpec("basis", "enum", required=True, options=_ANALYSIS_BASES,
                      description="provisional: the region may still be "
                                  "rewritten. settled: append-only audio "
                                  "behind the frontier, or ring audio the "
                                  "playhead passed unchanged."),
            FieldSpec("late", "bool", required=True,
                      description="The playhead had already passed "
                                  "range_start_s when the items arrived."),
            FieldSpec("clear", "bool", required=True,
                      description="Drop every item of this tap first (on "
                                  "enable and swap; items empty)."),
            FieldSpec("kind", "enum", required=True,
                      options=tuple(ANALYSIS_ITEM_KINDS),
                      description="Item kind of every element of items."),
            FieldSpec("items", "list", required=True, of="analysis_item",
                      description="Items whose start_s lies in [range_"
                                  "start_s, range_start_s + span_s); they "
                                  "replace the tap's items in that range."),
            FieldSpec("playhead_s", "float", required=True, nullable=True,
                      description="Server playhead estimate at publish, or "
                                  "null without one."),
            FieldSpec("wall_s", "float", required=True,
                      description="Engine wall time for this range."),
        ),
        description="Range replace for one analysis tap: drop the tap's "
                    "items starting in [range_start_s, range_start_s + "
                    "span_s), insert items. Times are canvas seconds.",
    ),
    EventSpec(
        "tool_result",
        fields=(
            FieldSpec("token", "str", required=True,
                      description="Echo of the extension_tool token."),
            FieldSpec("name", "str", required=True,
                      description="Echo of the tool name."),
            FieldSpec("ok", "bool", required=True,
                      description="true when the call applied; false when "
                                  "it was refused (nothing changed)."),
            FieldSpec("message", "str", required=True,
                      description="One line for the caller: what applied, "
                                  "or why it was refused."),
            FieldSpec("state", "dict", required=True, nullable=True,
                      description="Tool-defined JSON state after the call, "
                                  "or null."),
        ),
        description="Answer to extension_tool, sent to the caller only.",
    ),
)

COMMAND_NAMES = frozenset(c.name for c in COMMANDS)
EVENT_NAMES = frozenset(e.name for e in EVENTS)


# ---------------------------------------------------------------------------
# Init-phase handshake vocabulary (pre-stream)
# ---------------------------------------------------------------------------
# These ride the connection BEFORE streaming begins and are dispatched
# differently from the per-tick commands above: the session-init ``config``
# JSON (projected from ``acestep.streaming.config.SessionConfig`` by
# :func:`config_catalog`) and the standalone ``upload_track`` sub-protocol that
# persists + encodes a track on the pod without starting a stream. Kept OUT of
# COMMANDS / EVENTS so the dispatcher drift guard (which matches the streaming
# ``mtype ==`` chain) stays exact; surfaced under ``handshake`` in
# :func:`wire_contract`.

HANDSHAKE_COMMANDS: tuple = (
    CommandSpec(
        "upload_track",
        fields=(
            FieldSpec("name", "str", default="upload",
                      description="Requested track label; deduped server-side."),
            FieldSpec("key", "str",
                      description="Optional key override; forces a re-encode "
                                  "instead of the content-dedup fast path."),
            FieldSpec("time_signature", "str",
                      description="Optional meter override; same effect as key."),
        ),
        binary=True,
        description="Init-phase: persist + encode an uploaded track on the pod "
                    "WITHOUT starting a stream (sent as the FIRST frame in place "
                    "of the session config). " + _PCM_FRAME + " Acked by "
                    "upload_ok / upload_failed, after which the socket closes.",
    ),
)

HANDSHAKE_EVENTS: tuple = (
    EventSpec(
        "upload_ok",
        fields=(
            FieldSpec("name", "str", required=True,
                      description="Final persisted track name (may differ from "
                                  "the requested name after dedup/uniquify)."),
            FieldSpec("bpm", "int"),
            FieldSpec("key", "str"),
            FieldSpec("time_signature", "str"),
            FieldSpec("duration_s", "float"),
            FieldSpec("samples", "int"),
            FieldSpec("stems_pending", "bool",
                      description="True when the vocal/instrument stem rip is "
                                  "still running on a background thread. The "
                                  "track is immediately swappable (full source); "
                                  "stems land later via a pushed stem_assets "
                                  "frame on the live session (or stem_failed)."),
        ),
        description="Init-phase ack: the uploaded track was persisted + encoded "
                    "(or an identical existing one was reused). Sent as soon as "
                    "the FULL source is ready; stem separation continues in the "
                    "background when stems_pending is true.",
    ),
    EventSpec(
        "upload_failed",
        fields=(FieldSpec("error", "str"),),
        description="Init-phase upload failure (decode/encode/persist error).",
    ),
)

HANDSHAKE_COMMAND_NAMES = frozenset(c.name for c in HANDSHAKE_COMMANDS)
HANDSHAKE_EVENT_NAMES = frozenset(e.name for e in HANDSHAKE_EVENTS)


def _field_payload(f: "FieldSpec") -> dict:
    out: dict = {"type": f.type, "required": f.required}
    if f.default is not None:
        out["default"] = f.default
    if f.options:
        out["options"] = list(f.options)
    if f.nullable:
        out["nullable"] = True
    if f.description:
        out["description"] = f.description
    if f.of:
        out["of"] = f.of
    return out


def _command_catalog_of(specs) -> dict:
    out: dict = {}
    for c in specs:
        entry: dict = {
            "fields": {f.name: _field_payload(f) for f in c.fields},
            "binary": c.binary,
            "binary_optional": c.binary_optional,
            "origin_sensitive": c.origin_sensitive,
            "description": c.description,
        }
        if c.echo_event:
            entry["echo_event"] = c.echo_event
        if c.requires:
            entry["requires"] = c.requires
        out[c.name] = entry
    return out


def _event_catalog_of(specs) -> dict:
    return {
        e.name: {
            "fields": {f.name: _field_payload(f) for f in e.fields},
            "binary_follow": e.binary_follow,
            "description": e.description,
        }
        for e in specs
    }


def command_catalog() -> dict:
    """Project COMMANDS into a transport-agnostic ``name -> spec`` catalog."""
    return _command_catalog_of(COMMANDS)


def event_catalog() -> dict:
    """Project EVENTS into a transport-agnostic ``name -> spec`` catalog."""
    return _event_catalog_of(EVENTS)


# Python type -> wire type for the SessionConfig projection.
_CONFIG_WIRE_TYPES = {
    bool: "bool",
    int: "int",
    float: "float",
    str: "str",
    list: "list",
    dict: "dict",
}


def _project_config_type(tp) -> tuple:
    """Resolve one SessionConfig annotation to ``(wire_type, nullable)``.

    Unwraps ``X | None`` / ``Optional[X]`` into the inner type with
    ``nullable=True``. Raises ``TypeError`` on an annotation with no wire
    projection, so a novel field type fails loudly at codegen/serve time
    instead of silently landing in the contract as ``str``.
    """
    import types as _pytypes
    import typing as _typing

    origin = _typing.get_origin(tp)
    if origin is _typing.Union or origin is getattr(_pytypes, "UnionType", None):
        args = [a for a in _typing.get_args(tp) if a is not type(None)]
        if len(args) != 1:
            raise TypeError(
                f"SessionConfig union annotation {tp!r} is not a simple "
                f"Optional; no wire projection"
            )
        inner, _ = _project_config_type(args[0])
        return inner, True
    wire = _CONFIG_WIRE_TYPES.get(tp)
    if wire is None:
        raise TypeError(
            f"SessionConfig annotation {tp!r} has no wire projection; "
            f"extend _CONFIG_WIRE_TYPES / _project_config_type"
        )
    return wire, False


def config_catalog() -> dict:
    """Project the session-init handshake
    (:class:`acestep.streaming.config.SessionConfig`) into the same
    transport-agnostic ``name -> {type, required, nullable?, default?}``
    shape as the command/event catalogs.

    DERIVED from the dataclass via ``typing.get_type_hints`` (real resolved
    types, not annotation strings), so the config payload a UI sends at
    session start can't drift from what the server actually parses
    (``SessionConfig.from_dict``), and ``X | None`` fields project to
    ``nullable`` for free. Every field is wire-optional (the dataclass
    supplies defaults). Family-declared fields (``FamilySpec.config_fields``)
    are appended from the registry. The imports are local so this module's
    top-level import stays torch-free / acestep-free.
    """
    from dataclasses import MISSING
    from dataclasses import fields as _dc_fields
    from typing import get_type_hints

    from acestep.streaming.config import SessionConfig

    from acestep.streaming.families import family_config_fields

    hints = get_type_hints(SessionConfig)
    out: dict = {}
    for f in _dc_fields(SessionConfig):
        if f.name in ("family_config", "plugin_params"):
            # Not wire keys: containers the family-declared keys below
            # and the raw ``plugin_*`` keys are parsed into.
            continue
        wire_type, nullable = _project_config_type(hints[f.name])
        entry: dict = {"type": wire_type, "required": False}
        if nullable:
            entry["nullable"] = True
        if f.default is not MISSING and f.default is not None:
            entry["default"] = f.default
        elif f.default_factory is not MISSING:
            # Container fields (enabled_loras, lora_strengths, lora_paths)
            # default via factory; surface the produced value so the
            # contract shows their empty-container defaults too.
            entry["default"] = f.default_factory()
        out[f.name] = entry
    # Family-declared keys (FamilySpec.config_fields), flat next to the
    # platform fields so a client assembles one payload. Always optional
    # and nullable: absent or null means the family's own default.
    for cf in family_config_fields():
        entry = {"type": cf.type, "required": False, "nullable": True}
        if cf.description:
            entry["description"] = cf.description
        out[cf.name] = entry
    return out


def item_kinds_catalog() -> dict:
    """``{union: {kind: {"fields": {...}}}}`` for every registered item
    union (today ``analysis_item``: the ``analysis_update.items`` kinds)."""
    return {
        union: {
            kind: {"fields": {f.name: _field_payload(f) for f in fields}}
            for kind, fields in kinds.items()
        }
        for union, kinds in ITEM_UNIONS.items()
    }


def handshake_contract() -> dict:
    """The pre-stream handshake sub-protocol: the ``upload_track`` command and
    its ``upload_ok`` / ``upload_failed`` acks. Separate from the streaming
    commands/events because it's dispatched before a session exists."""
    return {
        "commands": _command_catalog_of(HANDSHAKE_COMMANDS),
        "events": _event_catalog_of(HANDSHAKE_EVENTS),
    }


def wire_contract() -> dict:
    """Full self-describing WS contract.

    ``{version, commands, events, config, handshake}``. Backs
    ``GET /api/protocol`` and the MCP ``describe_protocol`` tool. A consumer
    can build (and validate) every control message, decode every server event,
    assemble the session-init ``config`` payload, and run the pre-stream
    upload handshake from this alone — modulo the binary framing documented in
    each entry and the ``/api/knobs`` payload schema for ``params``.

    * ``commands`` / ``events`` — the per-tick streaming vocabulary.
    * ``config`` — the session-init payload, derived from SessionConfig.
    * ``handshake`` — the init-phase ``upload_track`` sub-protocol.
    * ``item_kinds`` — element shapes of typed list fields (a field's
      ``of`` names its union), e.g. ``analysis_update.items``.
    """
    return {
        "version": PROTOCOL_VERSION,
        "commands": command_catalog(),
        "events": event_catalog(),
        "config": config_catalog(),
        "handshake": handshake_contract(),
        "item_kinds": item_kinds_catalog(),
    }


# ---------------------------------------------------------------------------
# Command-envelope validation
# ---------------------------------------------------------------------------

_COMMANDS_BY_NAME = {c.name: c for c in COMMANDS}
# Per-command {field name: FieldSpec}, precomputed once: coerce_command_payload
# runs on the 125 Hz params channel, so it must not rebuild this per call.
_COMMAND_FIELDS_BY_NAME = {
    c.name: {f.name: f for f in c.fields} for c in COMMANDS
}


def _coerce_command_field(cmd: str, field: "FieldSpec", val):
    """Coerce one command field by its declared type.

    Returns ``(value, error, keep)``; ``keep`` False means drop the field
    from the cleaned envelope (a type mismatch a prior value can't recover).
    Commands carry no numeric bounds (unlike knobs), so this only does type
    coercion + enum membership, never clamping.
    """
    t = field.type
    label = f"{cmd}.{field.name}"
    if val is None and field.nullable:
        return None, None, True  # explicit JSON null is part of the contract
    if t == "float":
        try:
            return float(val), None, True
        except (TypeError, ValueError):
            return None, f"{label}: {val!r} is not a number", False
    if t == "int":
        try:
            return int(round(float(val))), None, True
        except (TypeError, ValueError):
            return None, f"{label}: {val!r} is not an integer", False
    if t == "bool":
        if isinstance(val, bool):
            return val, None, True
        if isinstance(val, int) and val in (0, 1):
            return bool(val), None, True  # tolerate JSON 0/1
        return None, f"{label}: {val!r} is not a bool", False
    if t == "str":
        if isinstance(val, str):
            return val, None, True
        if val is None:
            return None, f"{label}: expected str, got None", False
        return str(val), None, True
    if t == "enum":
        if field.options and val not in field.options:
            return None, f"{label}: {val!r} not one of {list(field.options)}", False
        return val, None, True
    if t == "dict":
        if isinstance(val, dict):
            return val, None, True
        return None, f"{label}: expected object, got {type(val).__name__}", False
    if t == "list":
        if isinstance(val, list):
            return val, None, True
        return None, f"{label}: expected array, got {type(val).__name__}", False
    return val, None, True


def coerce_command_payload(name: str, payload: dict) -> tuple:
    """Validate a command envelope against its :class:`CommandSpec`.

    The wire-vocabulary analog of
    :func:`acestep.streaming.knobs.coerce_knob_values`: the single place that
    turns the command registry into enforcement, so every transport (the
    onboard MCP control bus today; the ws_adapter dispatcher in a later phase)
    validates inbound commands against one contract instead of re-deriving
    per-field checks inline. Returns ``(clean, errors)``:

    * ``clean`` — a NEW envelope safe to forward. Declared scalar fields are
      coerced to their type; ``enum`` fields are checked against ``options``;
      ``dict``/``list`` fields are type-checked. The ``type`` key and any field
      absent from the spec pass through untouched (forward-compat, plus
      free-form payloads like ``params.raw`` whose schema is the separate
      ``/api/knobs`` manifest, NOT this contract).
    * ``errors`` — human-readable strings for every missing required field and
      every value dropped on a type/enum mismatch.

    Discrete callers (the MCP tools) raise when ``errors`` is non-empty so the
    agent gets feedback. This function itself never raises.

    Deliberately divergent from the knob coercer
    (:func:`acestep.streaming.knobs.coerce_knob_values`): command fields
    carry no numeric bounds and DROP on type mismatch; knobs CLAMP
    out-of-range numerics into ``[min, max]``. Don't merge the two — the
    divergence is the contract.
    """
    spec = _COMMANDS_BY_NAME.get(name)
    if spec is None:
        return dict(payload), [f"unknown command {name!r}"]
    fields_by_name = _COMMAND_FIELDS_BY_NAME[name]
    errors: list = []
    for f in spec.fields:
        if f.required and f.name not in payload:
            errors.append(f"{name}.{f.name}: required field missing")
    clean: dict = {}
    for key, val in payload.items():
        if key == "type":
            clean[key] = val
            continue
        f = fields_by_name.get(key)
        if f is None:
            clean[key] = val  # unknown field: pass through verbatim
            continue
        coerced, err, keep = _coerce_command_field(name, f, val)
        if err:
            errors.append(err)
        if keep:
            clean[key] = coerced
    return clean, errors
