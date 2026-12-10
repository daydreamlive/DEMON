"""Magenta RealTime sidecar frame protocol: the single source of truth.

One protocol serves every Magenta RealTime model the sidecar can load
(MRT2 text-to-music, MRT3 audio-to-audio accompaniment). The model runs
out-of-process (JAX has no CUDA on native
Windows; the generation loop lives in a WSL venv or on a pod) behind a
deliberately tiny TCP protocol. This module defines it once; both ends
import it:

* the in-process :class:`~acestep.streaming.mrt.backend.MRTBackend`
  imports it normally, and
* ``scripts/mrt_sidecar.py`` loads THIS FILE via
  ``importlib.util.spec_from_file_location``, never ``import acestep``,
  because the sidecar venv has magenta_rt + JAX but no torch, and the
  ``acestep`` package import would pull the GPU stack.

So: stdlib only. No numpy, no acestep imports.

Framing (both directions, little-endian):

    u32 payload_length | u8 kind | payload

``kind == MSG_JSON``: payload is a UTF-8 JSON object with a ``"type"``
field. Control plane:

    backend -> sidecar: {"type": "hello"}
                        {"type": "prompt", "tags": str, "tags_b": str|null}
                        {"type": "blend", "value": float}          # A<->B style blend in [0,1]
                        {"type": "knobs", "temperature"?: float, "top_k"?: int,
                         "cfg_musiccoca"?: float, "cfg_notes"?: float,
                         "cfg_drums"?: float,                  # MRT2 models
                         "cfg_audio"?: float, "cfg_role"?: float,
                         "role"?: str}                         # MRT3 models
                        {"type": "credit", "frames": int}          # grant N more 40ms frames
                        {"type": "ping", "t": float}           # every PING_EVERY_S
    sidecar -> backend: {"type": "meta", "sample_rate": int, "channels": int,
                         "frame_samples": int, "model": str,
                         "mode"?: "t2m" | "a2a",               # absent = "t2m"
                         "roles"?: [str],                      # a2a: upstream ROLE_NAMES order
                         "anticipation_frames"?: int,          # a2a: see below
                         "primed_after_frames"?: int}          # a2a: see MSG_AUDIO_IN
                        {"type": "pong", "t": float}
                        {"type": "err", "message": str,
                         "dropped_credit"?: int}               # credit discarded on a generate error

``kind == MSG_AUDIO`` (sidecar -> backend only): payload is

    u64 frame_index | u16 num_frames | f32 PCM interleaved
                                       [num_frames * FRAME_SAMPLES * CHANNELS]

``kind == MSG_AUDIO_IN`` (backend -> sidecar only, a2a mode): the same
header and PCM layout, carrying the input track the model listens to:

    u64 in_frame_index | u16 num_frames | f32 PCM interleaved
                                          [num_frames * FRAME_SAMPLES * CHANNELS]

At most ``MAX_AUDIO_IN_FRAMES`` frames per message.
``meta.anticipation_frames``: the output frame of a step belongs this many
frames after the PCM frame sent for that step (the step encoder's
one-frame delay is already taken out). ``role`` in
``knobs`` is a name from ``meta.roles`` or ``"auto"`` (role masked).

a2a flow control: one input frame is one credit. The sidecar runs one
model step per input frame and emits one output frame per step, in
order. ``credit`` is used in a2a mode only by a session with no track
(input masked; the model free-runs from prompt and role). The step
encoder delays by one frame, so the first input frame of a run yields
no output (``primed_after_frames`` in ``meta``, 1). A run starts at the
first frame of a connection and again after any GAP in
``in_frame_index`` (a message whose index is not the previous message's
index + num_frames): the backend leaves a gap whenever it re-anchors
the timeline, and the sidecar then re-primes its step encoder (the
model state carries on), so the first frame after a gap also yields no
output. The backend sends that priming frame itself and does not count
it as outstanding.

``frame_index`` is the index of the FIRST frame in the chunk, counting
every frame the sidecar has emitted since its process started (it does
NOT reset per connection; the backend anchors on the first chunk it
sees). Audio is final on first emit: the model is autoregressive and
never refines, so frames are append-only by construction.

Flow control is credit-based: the sidecar generates only while it holds
credit, the backend grants credit to keep the frontier a configured
lead ahead of the playhead. The model outruns real time (mrt2_small =
~1.7x RT on the dev 5090), so credit, not throughput, paces generation,
and the buffered lead stays small because for an append-only model
the buffered lead IS the knob-to-ear latency.
"""

import json
import os
import struct

# Audio shape (matches Magenta RT 2's SpectroStream output and,
# fortuitously, DEMON's engine rate, so no resample is needed).
SAMPLE_RATE = 48000
CHANNELS = 2
FRAME_SAMPLES = 1920          # one model frame = 40 ms at 48 kHz
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE

# Message kinds.
MSG_JSON = 1
MSG_AUDIO = 2
MSG_AUDIO_IN = 3

# Largest input chunk per MSG_AUDIO_IN (25 frames = 1 s = 0.37 MiB of
# f32 stereo, under MAX_PAYLOAD).
MAX_AUDIO_IN_FRAMES = 25

# Upstream MRT3 role vocabulary (magenta_rt ROLE_NAMES order); "auto"
# masks the role token. The sidecar's meta.roles is authoritative at
# run time; this copy feeds the knob manifest, which is built from it.
MRT3_ROLES = (
    "bass", "drums", "other", "bass+drums", "bass+other", "drums+other",
    "bass+drums+other",
)
ROLE_AUTO = "auto"

_LEN = struct.Struct("<I")
_KIND = struct.Struct("<B")
AUDIO_HDR = struct.Struct("<QH")  # frame_index, num_frames

# Default sidecar address. WSL2 forwards localhost, so the Windows-side
# server reaches a sidecar bound inside WSL at the same address.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7531

# Link liveness, both directions. The backend's client pings every
# PING_EVERY_S from its own heartbeat thread (independent of the
# runner, which stops ticking during the idle pause) and declares the
# link lost after LOST_AFTER_S without any message. The sidecar drops a
# connection that has sent nothing for PEER_IDLE_DROP_S, so a backend
# that vanished without a FIN (host crash, half-open TCP) cannot hold
# the one-session sidecar forever.
PING_EVERY_S = 2.0
LOST_AFTER_S = 8.0
PEER_IDLE_DROP_S = 20.0


def parse_sidecar_address(raw: str) -> tuple:
    """Parse a ``host:port`` sidecar address (empty host = DEFAULT_HOST).

    Raises ``ValueError`` with a message naming ``DEMON_MRT_SIDECAR`` and
    the expected form, so the boot preflight and the session create path
    report the same thing.
    """
    host, sep, port = raw.rpartition(":")
    try:
        if not sep:
            raise ValueError
        port_n = int(port)
        if not 0 < port_n < 65536:
            raise ValueError
    except ValueError:
        raise ValueError(
            f"DEMON_MRT_SIDECAR={raw!r} is not a valid address; expected "
            f"host:port, e.g. {DEFAULT_HOST}:{DEFAULT_PORT}"
        ) from None
    return host or DEFAULT_HOST, port_n


def sidecar_address() -> tuple:
    """Resolve the sidecar address from ``DEMON_MRT_SIDECAR``
    (``host:port``), defaulting to the localhost port above. Lives here
    (stdlib only) so the boot preflight can resolve it without importing
    the backend. Raises ``ValueError`` (see :func:`parse_sidecar_address`)
    on a malformed value."""
    raw = os.environ.get("DEMON_MRT_SIDECAR", "")
    if raw:
        return parse_sidecar_address(raw)
    return DEFAULT_HOST, DEFAULT_PORT

# Hard ceiling on one message's payload (1 MiB covers ~34 frames of
# f32 stereo; chunks are a handful of frames). Protects both ends from
# a corrupt length prefix.
MAX_PAYLOAD = 1 << 20


def pack_msg(kind: int, payload: bytes) -> bytes:
    """One wire message: length prefix + kind byte + payload."""
    return _LEN.pack(len(payload) + 1) + _KIND.pack(kind) + payload


def pack_json(obj: dict) -> bytes:
    return pack_msg(MSG_JSON, json.dumps(obj).encode("utf-8"))


def pack_audio(frame_index: int, num_frames: int, pcm_bytes: bytes) -> bytes:
    return pack_msg(
        MSG_AUDIO, AUDIO_HDR.pack(frame_index, num_frames) + pcm_bytes,
    )


def pack_audio_in(in_frame_index: int, num_frames: int, pcm_bytes: bytes) -> bytes:
    if not 0 < num_frames <= MAX_AUDIO_IN_FRAMES:
        raise ValueError(
            f"audio_in chunk of {num_frames} frames; 1..{MAX_AUDIO_IN_FRAMES} allowed"
        )
    return pack_msg(
        MSG_AUDIO_IN, AUDIO_HDR.pack(in_frame_index, num_frames) + pcm_bytes,
    )


def recv_exact(sock, n: int) -> bytes:
    """Read exactly ``n`` bytes from a blocking socket, or raise
    ``ConnectionError`` on EOF."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("sidecar connection closed")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock) -> tuple:
    """Read one framed message. Returns ``(kind, payload_bytes)``."""
    (length,) = _LEN.unpack(recv_exact(sock, _LEN.size))
    if not 1 <= length <= MAX_PAYLOAD + 1:
        raise ConnectionError(f"bad frame length {length}")
    body = recv_exact(sock, length)
    return body[0], body[1:]


def unpack_json(payload: bytes) -> dict:
    return json.loads(payload.decode("utf-8"))


def unpack_audio(payload: bytes) -> tuple:
    """Returns ``(frame_index, num_frames, pcm_bytes)``. Also decodes
    ``MSG_AUDIO_IN`` payloads (same layout)."""
    frame_index, num_frames = AUDIO_HDR.unpack_from(payload, 0)
    return frame_index, num_frames, payload[AUDIO_HDR.size:]
