"""MRTBackend: Magenta RealTime (MRT2 and MRT3) behind the GeneratorBackend seam.

The models are autoregressive over SpectroStream codec tokens: it emits final 40 ms frames from a recurrent state and can
never revise them. That inverts most of the diffusion backend's
contract, and this class is the reference for how an append-only
family sits behind the seam:

* ``render_window`` IGNORES the runner's position hint and returns the
  next frontier chunk (the seam documents this for append-only
  backends). Committed audio is never re-rendered.
* Song shape is the rolling window (plan §3.6 v1): a synthetic
  ``WINDOW_S`` duration; the frontier writes advance modulo the window
  and the player loops it like any fixed song. The "song" is a tape
  loop continuously overwritten just behind the playhead.
* The runner writes append-only chunks verbatim (no edge crossfades,
  no wrap-spill re-render; gated on ``refines_audio``). Each emitted
  chunk still re-emits the previous chunk's final ``XFADE`` samples at
  its head; that overlap rewrites identical samples and is redundant
  under the gated runner.
* Generation runs out-of-process (JAX has no CUDA on native Windows):
  this class is a thin TCP client to ``scripts/mrt_sidecar.py``
  (protocol: :mod:`acestep.streaming.mrt.protocol`), pacing the
  sidecar with credit (or, for MRT3 with a track, with input frames:
  one per output frame) so the frontier stays ``mrt_lead`` seconds
  ahead of the playhead. For an append-only model that buffered lead
  IS the knob-to-ear latency, so it is an operator knob, not a
  constant.

Conditioning: ``set_prompt`` / ``set_prompt_blend`` route here from
the session (backend control hooks); the sidecar embeds tags via
MusicCoCa and lerps A↔B embeddings for the blend. Sampling knobs
(temperature / top_k / the model's guidance scales / the MRT3 role)
ride the ordinary params
channel as ``mrt_``-prefixed bank knobs (group ``"mrt"``) and are
forwarded to the sidecar when they move; they apply at 40 ms frame
granularity on the generation frontier.
"""

from __future__ import annotations

import os
import socket
import threading
import time
import weakref
from collections import deque

import numpy as np

from acestep.engine.obs import logger
from acestep.streaming.generator_backend import (
    AudioChunk,
    AudioGeometry,
    Capabilities,
    LeadProfile,
    ProduceMode,
    TickContext,
    UnsupportedOperation,
)
from acestep.streaming.knobs import KnobSpec
from acestep.streaming.mrt import protocol as mp

# Rolling-window song shape (plan §3.6 v1): the synthetic duration the
# session declares and the player loops.
WINDOW_S = 60.0
WINDOW_SAMPLES = int(WINDOW_S * mp.SAMPLE_RATE)

# Overlap re-emitted at each chunk head so the runner's leading-edge
# crossfade blends against identical samples. Matches the runner's
# fade length (min(1200, len // 4) at 48 kHz = 25 ms).
XFADE = 1200

# Cap on one render's emission. Keeps a post-stall burst from writing
# a multi-second slab in one tick (and from out-running the wire).
MAX_EMIT_S = 1.5

# Heartbeat cadence / liveness deadline for the sidecar link (shared
# with the sidecar; see protocol.py).
PING_EVERY_S = mp.PING_EVERY_S
LOST_AFTER_S = mp.LOST_AFTER_S

# Largest credit grant per tick. The sidecar holds at most ~this much
# un-asked-for work, so a stale grant can't run far past a knob change.
MAX_GRANT_FRAMES = 50


def is_mrt3_model(model) -> bool:
    """True for an MRT3 model name as the sidecar reports it in
    ``meta.model`` (``mrt3_base``, ...)."""
    return str(model or "").startswith("mrt3")


def _lead_spec() -> KnobSpec:
    return KnobSpec(
        "mrt_lead", default=0.75, min_val=0.3, max_val=3.0,
        group="mrt",
        description="Target generation lead over the playhead in "
                    "seconds. Append-only audio cannot be revised, "
                    "so this IS the knob-to-ear latency floor; "
                    "raise it for underrun safety, lower it for "
                    "responsiveness.",
    )


def _mrt_model_specs() -> list:
    # CFG bounds mirror MRT2's documented [-1, 7] range.
    return [
        KnobSpec(
            "mrt_temperature", default=1.3, min_val=0.0, max_val=4.0,
            group="mrt",
            description="Sampling temperature for the token sampler.",
        ),
        KnobSpec(
            "mrt_top_k", default=40, min_val=1.0, max_val=1024.0,
            type="int", group="mrt",
            description="Top-k sampling threshold.",
        ),
        KnobSpec(
            "mrt_cfg_musiccoca", default=3.0, min_val=-1.0, max_val=7.0,
            group="mrt",
            description="MusicCoCa (style/prompt) CFG scale.",
        ),
        KnobSpec(
            "mrt_cfg_notes", default=1.0, min_val=-1.0, max_val=7.0,
            group="mrt",
            description="Notes-conditioning CFG scale.",
        ),
        KnobSpec(
            "mrt_cfg_drums", default=1.0, min_val=-1.0, max_val=7.0,
            group="mrt",
            description="Drums-conditioning CFG scale.",
        ),
        _lead_spec(),
    ]


def _mrt3_only_specs() -> list:
    """Knobs only an MRT3 model has (its distilled guidance tokens, the
    role, and the backend-local track level). The guidance ranges and
    steps are the model's token grid: audio [0, 2], role [-1, 4]."""
    return [
        KnobSpec(
            "mrt_cfg_audio", default=0.6, min_val=0.0, max_val=2.0,
            group="mrt",
            description="Input-audio guidance: how closely the part "
                        "follows the track.",
        ),
        KnobSpec(
            "mrt_cfg_role", default=3.6, min_val=-1.0, max_val=4.0,
            group="mrt",
            description="Role guidance: how strongly the part keeps to "
                        "the chosen role.",
        ),
        KnobSpec(
            "mrt_role", default="bass", group="mrt", type="enum",
            options=(mp.ROLE_AUTO,) + tuple(mp.MRT3_ROLES), bank=False,
            description="The part the model plays over the track "
                        "(auto = role left to the model).",
        ),
        KnobSpec(
            "mrt_input_level", default=1.0, min_val=0.0, max_val=1.0,
            group="mrt",
            description="Level of the track mixed under the part on the "
                        "timeline (0 = the part alone).",
        ),
    ]


def mrt_knob_specs(model: str | None = None) -> list:
    """The family's knob bank for the sidecar's model.

    ``model`` is the sidecar's ``meta.model``. ``None`` returns the
    family universe (the homonym-guard manifest; see
    families.FAMILY_KNOB_UNIVERSES): every name either model can expose,
    one spec per name. All names carry the family prefix per plan §3.3.
    A name means the same thing under both models; only defaults and
    bounds differ (an MRT3 model uses upstream's recommended sampler
    settings and its guidance-token range). ``mrt_cfg_notes`` and
    ``mrt_cfg_drums`` are MRT2-only; the role, the two extra guidance
    scales and the track level are MRT3-only.
    """
    if model is None:
        return _mrt_model_specs() + _mrt3_only_specs()
    if not is_mrt3_model(model):
        return _mrt_model_specs()
    return [
        KnobSpec(
            "mrt_temperature", default=1.0, min_val=0.0, max_val=4.0,
            group="mrt",
            description="Sampling temperature for the token sampler.",
        ),
        KnobSpec(
            "mrt_top_k", default=30, min_val=1.0, max_val=1024.0,
            type="int", group="mrt",
            description="Top-k sampling threshold.",
        ),
        KnobSpec(
            "mrt_cfg_musiccoca", default=1.4, min_val=-1.0, max_val=4.0,
            group="mrt",
            description="MusicCoCa (style/prompt) guidance.",
        ),
        *_mrt3_only_specs(),
        _lead_spec(),
    ]


# Knob name -> sidecar control field. (mrt_lead and mrt_input_level
# are backend-local.) Only the knobs in the session's bank are sent.
_SIDECAR_KNOBS = {
    "mrt_temperature": "temperature",
    "mrt_top_k": "top_k",
    "mrt_cfg_musiccoca": "cfg_musiccoca",
    "mrt_cfg_notes": "cfg_notes",
    "mrt_cfg_drums": "cfg_drums",
    "mrt_cfg_audio": "cfg_audio",
    "mrt_cfg_role": "cfg_role",
    "mrt_role": "role",
}

# Bounds on an MRT3 track (session window); longer sources are cut.
MIN_TRACK_S = 4.0
MAX_TRACK_S = 240.0

# Default meta.anticipation_frames if the sidecar does not report one
# (PCM terms: the model's 7-frame token offset minus the step encoder's
# one-frame delay).
DEFAULT_ANTICIPATION_FRAMES = 6

# a2a: how long (seconds of playhead) the written frontier may sit behind
# the playhead before the stream re-anchors. In-flight frames do not
# excuse it: a sidecar below real time must be seen.
A2A_LATE_GRACE_S = 0.25


# Re-exported for existing importers; the resolver lives in protocol.py
# so the boot preflight can use it without importing this module.
sidecar_address = mp.sidecar_address

# Sidecar links currently open in this process (a session's backend
# closes its own on stop; the family shutdown hook sweeps any left over).
_OPEN_CLIENTS: "weakref.WeakSet" = weakref.WeakSet()


def close_open_clients() -> int:
    """Close every sidecar link still open; returns how many were."""
    n = 0
    for client in list(_OPEN_CLIENTS):
        if not client.lost:
            n += 1
        client.close()
    return n


class SidecarClient:
    """Blocking-socket client to the MRT sidecar with a reader thread.

    Audio chunks land in an internal queue the backend drains on the
    runner thread; control sends happen from whatever thread the
    session op runs on, serialized by a lock. A heartbeat thread pings
    the sidecar and enforces the liveness deadline, so liveness does
    not depend on the runner ticking (it pauses when idle). Link
    failures set ``lost = True`` and ``lost_reason`` (logged once);
    the backend turns that into a session error on its next tick.
    ``close()`` sets ``lost`` without a reason.
    """

    def __init__(self, host: str, port: int, connect_timeout_s: float = 5.0):
        self._addr = (host, port)
        self._sock = socket.create_connection((host, port), timeout=connect_timeout_s)
        self._send_lock = threading.Lock()
        self._audio: deque = deque()
        self._audio_lock = threading.Lock()
        self.frames_received = 0
        # Credit the sidecar discarded on a generate error (reported in
        # its ``err``); the backend refunds it from its grant ledger.
        self.credit_dropped = 0
        self.last_rx_ts = time.monotonic()
        self.lost = False
        self.lost_reason: str | None = None
        self.meta: dict = {}
        self._closed = threading.Event()

        # Handshake: hello -> meta, still on the connect timeout.
        self._sock.sendall(mp.pack_json({"type": "hello"}))
        kind, payload = mp.recv_msg(self._sock)
        if kind != mp.MSG_JSON:
            raise ConnectionError("mrt sidecar: expected meta, got audio")
        meta = mp.unpack_json(payload)
        if meta.get("type") != "meta":
            raise ConnectionError(f"mrt sidecar: expected meta, got {meta.get('type')!r}")
        if (
            meta.get("sample_rate") != mp.SAMPLE_RATE
            or meta.get("channels") != mp.CHANNELS
            or meta.get("frame_samples") != mp.FRAME_SAMPLES
        ):
            raise ConnectionError(f"mrt sidecar: geometry mismatch: {meta}")
        self.meta = meta

        self._sock.settimeout(None)
        self._reader = threading.Thread(
            target=self._read_loop, name="mrt-sidecar-reader", daemon=True,
        )
        self._reader.start()
        self._heartbeat = threading.Thread(
            target=self._heartbeat_loop, name="mrt-sidecar-heartbeat",
            daemon=True,
        )
        self._heartbeat.start()
        _OPEN_CLIENTS.add(self)

    def _mark_lost(self, reason: str) -> None:
        if self.lost:
            return
        self.lost_reason = reason
        self.lost = True
        logger.error("mrt_sidecar_lost {}", reason)

    # ---- reader thread ----------------------------------------------------

    def _read_loop(self) -> None:
        try:
            while True:
                kind, payload = mp.recv_msg(self._sock)
                self.last_rx_ts = time.monotonic()
                if kind == mp.MSG_AUDIO:
                    _idx, num_frames, pcm = mp.unpack_audio(payload)
                    arr = np.frombuffer(pcm, dtype=np.float32).reshape(
                        -1, mp.CHANNELS,
                    )
                    with self._audio_lock:
                        self._audio.append(arr)
                        self.frames_received += num_frames
                else:
                    msg = mp.unpack_json(payload)
                    if msg.get("type") == "err":
                        dropped = int(msg.get("dropped_credit", 0) or 0)
                        with self._audio_lock:
                            self.credit_dropped += dropped
                        logger.error(
                            "mrt_sidecar_err message={} dropped_credit={}",
                            msg.get("message"), dropped,
                        )
                    # pong and anything else: last_rx_ts update is enough.
        except (ConnectionError, OSError) as exc:
            self._mark_lost(f"reader error={exc}")

    def _heartbeat_loop(self) -> None:
        while not self._closed.wait(PING_EVERY_S):
            if self.lost:
                return
            self.send_json({"type": "ping", "t": time.monotonic()})
            silent_s = time.monotonic() - self.last_rx_ts
            if silent_s > LOST_AFTER_S:
                self._mark_lost(
                    f"liveness: no message for {silent_s:.1f}s "
                    f"(deadline {LOST_AFTER_S:.0f}s)"
                )
                return

    # ---- senders (any thread) ----------------------------------------------

    def send_json(self, obj: dict) -> None:
        self._send(mp.pack_json(obj))

    def send_audio_in(self, in_frame_index: int, pcm: np.ndarray) -> None:
        """Send input-track frames (a2a mode). ``pcm`` is ``[n *
        FRAME_SAMPLES, CHANNELS]`` float32, split into messages of at
        most ``MAX_AUDIO_IN_FRAMES`` frames with consecutive indices."""
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        n = pcm.shape[0] // mp.FRAME_SAMPLES
        step = mp.MAX_AUDIO_IN_FRAMES
        for i in range(0, n, step):
            k = min(step, n - i)
            part = pcm[i * mp.FRAME_SAMPLES:(i + k) * mp.FRAME_SAMPLES]
            self._send(mp.pack_audio_in(in_frame_index + i, k, part.tobytes()))

    def _send(self, data: bytes) -> None:
        if self.lost:
            return
        try:
            with self._send_lock:
                self._sock.sendall(data)
        except (ConnectionError, OSError) as exc:
            self._mark_lost(f"send error={exc}")

    # ---- runner-thread drains ----------------------------------------------

    def pop_credit_dropped(self) -> int:
        with self._audio_lock:
            n, self.credit_dropped = self.credit_dropped, 0
        return n

    def pop_audio(self) -> list:
        with self._audio_lock:
            out = list(self._audio)
            self._audio.clear()
        return out

    def close(self) -> None:
        self.lost = True
        self._closed.set()
        # shutdown() first: on Linux, close() from another thread while
        # the reader is blocked in recv() sends no FIN, so the sidecar
        # would keep serving a dead peer and refuse the next session.
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass


def connect_sidecar() -> SidecarClient:
    """Open the sidecar link (hello -> meta) at the configured address.

    Session create calls this FIRST: the sidecar's ``meta`` (model,
    mode) decides the knob bank and whether the upload is a track, so
    the link exists before the session is built and is handed to the
    backend (which then owns it). Raises ``RuntimeError`` naming
    ``DEMON_MRT_SIDECAR`` on a bad address or an unreachable sidecar
    (config-time failure: the client asked for a generator this
    deployment isn't running)."""
    try:
        host, port = sidecar_address()
    except ValueError as exc:
        raise RuntimeError(f"mrt sidecar address invalid: {exc}") from None
    try:
        return SidecarClient(host, port)
    except (ConnectionError, OSError, ValueError) as exc:
        raise RuntimeError(
            f"mrt sidecar unreachable at {host}:{port} "
            f"(start scripts/mrt_sidecar.py in the Magenta RT venv, "
            f"or set DEMON_MRT_SIDECAR): {exc}"
        ) from exc


class MRTBackend:
    """Magenta RealTime generation behind the GeneratorBackend seam.

    Append-only, sidecar-hosted, rolling-window song shape. See module
    docstring; the seam-contract notes live on each method.

    Two modes, decided by the sidecar's model at session create:

    * t2m (MRT2 models, and an MRT3 model with no track): credit pacing,
      a ``WINDOW_S`` silent window, exactly as MRT2 has always run.
    * a2a (an MRT3 model with a track): ``source`` is the pristine track
      (``[W, 2]`` float32, W a whole number of frames), the window is
      the track, and the backend feeds the sidecar input frames instead
      of credit. The input for output frame F is track frame
      ``(F - anticipation_frames) mod W_frames``, so the part lands in
      phase by construction. Each emitted chunk is the sidecar's part
      plus ``mrt_input_level`` times the track at that position.
    """

    name = "mrt"

    def __init__(
        self, *, config, state, midi_knobs, client,
        source: np.ndarray | None = None,
        knob_specs: list | None = None,
    ):
        """``client`` is an open link (see :func:`connect_sidecar`); the
        backend owns it from here on and closes it on ``close()`` and on
        a failed construction."""
        self.config = config
        self.state = state
        self.midi_knobs = midi_knobs

        # Runner slice-width bookkeeping (PipelineRunner reads this for
        # its stall/shortfall math and the windowed-mode switch). The
        # emission itself is frontier-driven and variable-length.
        self.vae_window = 1.0
        self.decode_span_s = 0.0
        self.last_tick_ms = 0.0
        self.last_dec_ms = 0.0

        self.client = client
        logger.info("mrt_sidecar_connected meta={}", client.meta)

        # The TCP link is a real acquired resource: from here on, any
        # failure before __init__ returns (e.g. the initial prompt seed
        # below hitting a sidecar protocol error) must not strand it:
        # the caller can't close a backend it never received. Mirrors
        # ModelContext/Session's transactional constructors.
        try:
            meta = client.meta or {}
            model = meta.get("model")
            self._knob_specs = (
                list(knob_specs) if knob_specs is not None
                else mrt_knob_specs(model or "")
            )
            self._bank_names = {s.name for s in self._knob_specs}

            # ---- session window + a2a state ----
            self._a2a = source is not None
            if self._a2a:
                if meta.get("mode") != "a2a":
                    raise RuntimeError(
                        f"mrt sidecar model {model!r} does not take a track "
                        f"(meta mode {meta.get('mode')!r})"
                    )
                src = np.ascontiguousarray(source, dtype=np.float32)
                if src.ndim != 2 or src.shape[1] != mp.CHANNELS:
                    raise ValueError(f"track must be [W, {mp.CHANNELS}], got {src.shape}")
                if src.shape[0] == 0 or src.shape[0] % mp.FRAME_SAMPLES:
                    raise ValueError(
                        f"track length {src.shape[0]} is not a whole number "
                        f"of {mp.FRAME_SAMPLES}-sample frames"
                    )
                self._source = src
                self._window_samples = int(src.shape[0])
            else:
                self._source = None
                self._window_samples = WINDOW_SAMPLES
            self._window_s = self._window_samples / mp.SAMPLE_RATE
            self._window_frames = self._window_samples // mp.FRAME_SAMPLES
            self.anticipation_frames = int(
                meta.get("anticipation_frames", DEFAULT_ANTICIPATION_FRAMES)
            )
            self._primed_after = int(meta.get("primed_after_frames", 1))
            # Non-priming input frames sent (cumulative).
            self.in_frames_sent = 0
            # Output frames the sidecar dropped on a step error (refunded).
            self._out_dropped = 0
            # Output frames drained from the client (cumulative).
            self._out_rx = 0
            # In-flight output frames to throw away (sent before a
            # re-anchor; they belong to the old timeline position).
            self._discard_frames = 0
            # Absolute output frame the next input frame produces.
            self._next_out = 0
            # Wire index of the next MSG_AUDIO_IN; a re-anchor skips one
            # so the sidecar sees the gap and re-primes.
            self._in_index = 0
            self._need_prime = True
            self._input_level = 1.0
            # First tick anchors the frontier (not an underrun).
            self._started = False
            # Unwrapped playhead (samples) at which the written frontier
            # fell behind it, or None while it is ahead.
            self._late_since: int | None = None
            # Written frontier (arrived audio) minus playhead, seconds.
            self._frontier_lead_s = 0.0

            # ---- frontier / rolling-window state (runner thread only) ----
            # Absolute samples handed to the runner (exclusive); the wire
            # position is this modulo the session window.
            self._abs_written = 0
            # Pending PCM drained from the client but not yet emitted.
            self._pending: deque = deque()
            self._pending_samples = 0
            # Last XFADE emitted samples, re-emitted at the next chunk head.
            self._tail: np.ndarray | None = None

            # Unwrapped playhead estimate (laps over the rolling window).
            self._playhead_wrapped_prev = 0.0
            self._playhead_laps = 0

            # Credit accounting (frames granted vs received).
            self._granted = 0
            # Frontier re-anchors after falling behind the playhead.
            self.underruns = 0

            # Last knob values forwarded to the sidecar.
            self._sent_knobs: dict = {}


            # Stashed for the params echo.
            self._echo: dict = {}

            # Initial conditioning: the session seeds prompts into state
            # before the backend is constructed.
            self.handle_set_prompt(
                getattr(state, "prompt_text", "") or "",
                tags_b=getattr(state, "prompt_text_b", None),
            )
        except BaseException:
            try:
                client.close()
            except Exception:
                pass
            raise

    @property
    def a2a(self) -> bool:
        """True when this session feeds a track to an MRT3 model."""
        return self._a2a

    @property
    def window_samples(self) -> int:
        return self._window_samples

    @property
    def outstanding_frames(self) -> int:
        """a2a: output frames the sidecar still owes for the live
        timeline (sent, not dropped, not yet drained, not discarded).
        ``in_frames_sent == drained + dropped + discarded-pending +
        outstanding``."""
        return (
            self.in_frames_sent - self._out_dropped - self._out_rx
            - self._discard_frames
        )

    # ---- contract ----------------------------------------------------------

    def capabilities(self) -> Capabilities:
        # Everything defaults False: no refinement (append-only), no
        # swap/timbre/structure/stems (a new track is a new session), no
        # LoRA, no depth, no curves. notes_conditioning is real in MRT2
        # but not wired yet (plan Phase 3.5).
        return Capabilities()

    def geometry(self) -> AudioGeometry:
        return AudioGeometry(
            sample_rate=mp.SAMPLE_RATE,
            channels=mp.CHANNELS,
            chunk_rate_hz=1.0 / mp.FRAME_SECONDS,
            duration_s=self._window_s,
        )

    def lead_profile(self) -> LeadProfile:
        # The runner's adaptive lead positions diffusion re-renders;
        # append-only emission ignores the position hint, so the
        # runner defaults are fine. The lead that matters here is the
        # mrt_lead knob (credit pacing).
        return LeadProfile()

    def knob_specs(self, lora_ids=()) -> list:
        return list(self._knob_specs)

    # ---- LoRA facade: no LoRA surface on this family ------------------------
    # Capabilities.lora is False, so the session rejects the wire commands
    # before they get here and never consults the catalog; these exist for
    # protocol conformance and raise rather than silently no-op.

    def lora_compatible(self, metadata: dict) -> bool:
        return False

    def lora_available(self) -> bool:
        return False

    def register_lora(self, path: str) -> str:
        raise UnsupportedOperation("lora")

    def prewarm_lora(self, lora_id: str):
        raise UnsupportedOperation("lora")

    def enable_lora(self, lora_id: str, strength=None) -> None:
        raise UnsupportedOperation("lora")

    def disable_lora(self, lora_id: str) -> None:
        raise UnsupportedOperation("lora")

    def set_lora_strength(self, lora_id: str, strength: float) -> None:
        raise UnsupportedOperation("lora")

    def list_loras(self) -> list:
        return []

    # ---- session control hooks ----------------------------------------------

    def handle_set_prompt(self, tags: str, *, tags_b: str | None = None) -> None:
        """Backend route for the universal ``set_prompt`` op: forward
        the raw tags; the sidecar owns MusicCoCa embedding (and caches
        per-tags embeddings, so blend moves don't re-embed)."""
        self.client.send_json({
            "type": "prompt", "tags": tags or "", "tags_b": tags_b,
        })

    def handle_set_prompt_blend(self, value: float) -> None:
        """Backend route for ``set_prompt_blend``: the sidecar lerps
        the cached A/B style embeddings."""
        self.client.send_json({"type": "blend", "value": float(value)})

    def close(self) -> None:
        self.client.close()

    # ---- hot loop -------------------------------------------------------------

    def sync_source(self, ctx: TickContext) -> None:
        # No swappable source: nothing to reconcile. Unwrap the
        # playhead here (once per tick, before produce) so pacing sees
        # a monotonic clock across window laps.
        pos = ctx.playhead_s
        if pos < self._playhead_wrapped_prev - self._window_s * 0.5:
            self._playhead_laps += 1
        self._playhead_wrapped_prev = pos

    def read_knobs(self) -> dict:
        return self.midi_knobs.get_all_values()

    def has_pending_refit(self) -> bool:
        return False

    def rebuild_imminent(self, knobs: dict) -> bool:
        return False

    def has_renderable_state(self) -> bool:
        return self._abs_written > 0 or self._pending_samples > 0

    def playable_duration_s(self):
        return self._window_s

    def max_duration_s(self):
        # The session window is the only song shape; swap_resize is not
        # declared, so this is informational.
        return self._window_s

    def _playhead_abs_samples(self) -> int:
        return int(
            (self._playhead_laps * self._window_s + self._playhead_wrapped_prev)
            * mp.SAMPLE_RATE
        )

    def _forward_knobs(self, raw: dict) -> None:
        update = {}
        for knob, field in _SIDECAR_KNOBS.items():
            if knob not in self._bank_names:
                continue
            val = raw.get(knob)
            if val is None:
                continue
            if field == "role":
                val = str(val)
            elif field == "top_k":
                val = int(val)
            else:
                val = round(float(val), 4)
            if self._sent_knobs.get(field) != val:
                update[field] = val
        if update:
            self._sent_knobs.update(update)
            self.client.send_json({"type": "knobs", **update})

    # ---- a2a input feed ------------------------------------------------------

    def _anchor_input(self, out_frame: int) -> None:
        """Restart the input feed so the next input frame produces
        absolute output frame ``out_frame``. Everything still in flight
        belongs to the old position and is discarded on arrival; the
        wire index skips one so the sidecar sees the gap and re-primes
        its step encoder, and the next send carries a priming frame."""
        self._discard_frames += max(0, self.outstanding_frames)
        self._next_out = int(out_frame)
        self._in_index += 1
        self._need_prime = True

    def _track_frames(self, first: int, count: int) -> np.ndarray:
        """Track frames ``first .. first+count-1`` (modulo the loop) as
        ``[count * FRAME_SAMPLES, CHANNELS]``."""
        fs = mp.FRAME_SAMPLES
        wf = self._window_frames
        idx = (np.arange(first, first + count) % wf)
        frames = self._source.reshape(wf, fs, mp.CHANNELS)[idx]
        return frames.reshape(count * fs, mp.CHANNELS)

    def _send_input(self, n: int) -> None:
        """Send the input frames that produce output frames
        ``_next_out .. _next_out+n-1``: track frame ``F - A`` for output
        frame F, plus the priming frame (``F0 - A - 1``) after an
        anchor. Priming frames are not counted as outstanding."""
        a = self.anticipation_frames
        first = self._next_out - a
        prime = self._primed_after if self._need_prime else 0
        pcm = self._track_frames(first - prime, n + prime)
        self.client.send_audio_in(self._in_index, pcm)
        self._in_index += n + prime
        self._need_prime = False
        self._next_out += n
        self.in_frames_sent += n

    def _drain_audio(self) -> None:
        fs = mp.FRAME_SAMPLES
        for arr in self.client.pop_audio():
            frames = arr.shape[0] // fs
            self._out_rx += frames
            if self._discard_frames > 0:
                drop = min(self._discard_frames, frames)
                self._discard_frames -= drop
                arr = arr[drop * fs:]
                if arr.shape[0] == 0:
                    continue
            self._pending.append(arr)
            self._pending_samples += arr.shape[0]

    def _produce_a2a(self, knobs: dict, lead_samples: int, playhead_abs: int) -> None:
        fs = mp.FRAME_SAMPLES
        client = self.client
        self._input_level = float(knobs.get("mrt_input_level", 1.0))

        # Frames the sidecar dropped on a step error never arrive, and
        # which ones were lost is not knowable from here, so the stream
        # after them cannot be trusted to sit in phase: refund them and
        # re-anchor the input at the current frontier.
        pop_dropped = getattr(client, "pop_credit_dropped", None)
        dropped = pop_dropped() if pop_dropped is not None else 0
        self._drain_audio()
        if dropped:
            self._out_dropped += dropped
            logger.warning("mrt_a2a_dropped_reanchor frames={}", dropped)
            self._anchor_input(
                (self._abs_written + self._pending_samples) // fs
            )

        written = self._abs_written + self._pending_samples
        if not self._started:
            # Stream start is an anchor, not an underrun: the frontier and
            # the input feed start on the first whole frame one lead
            # ahead of the playhead. Until then lap 1 is the bare track.
            self._started = True
            f0 = -(-(playhead_abs + lead_samples) // fs)
            self._abs_written = f0 * fs
            self._next_out = f0
            self._late_since = None
        elif written < playhead_abs:
            # The written frontier (what has arrived) is behind the
            # listener. A short stall is tolerated; behind for longer
            # than A2A_LATE_GRACE_S of playhead means the sidecar cannot
            # keep up: drop what is pending, discard what is in flight,
            # and restart one lead ahead of the playhead.
            if self._late_since is None:
                self._late_since = playhead_abs
            elif playhead_abs - self._late_since > A2A_LATE_GRACE_S * mp.SAMPLE_RATE:
                logger.warning(
                    "mrt_underrun_reanchor behind_s={:.2f}",
                    (playhead_abs - written) / mp.SAMPLE_RATE,
                )
                self._pending.clear()
                self._pending_samples = 0
                f0 = -(-(playhead_abs + lead_samples) // fs)
                self._abs_written = f0 * fs
                self._tail = None
                self.underruns += 1
                self._anchor_input(f0)
                self._late_since = None
        else:
            self._late_since = None

        # One input frame is one credit: keep the input feed
        # ``mrt_lead`` ahead of the unwrapped playhead.
        target = playhead_abs + lead_samples
        deficit = target - self._next_out * fs
        if deficit > 0:
            n = min(MAX_GRANT_FRAMES, -(-deficit // fs))
            self._send_input(n)

    def produce(self, knobs: dict, ctx: TickContext, mode: ProduceMode) -> bool:
        """One tick: forward control changes, pace the sidecar (credit,
        or input frames in a2a mode), drain arrived audio. Modes are a
        no-op distinction here: there is no expensive local generate
        step to skip, and music must keep flowing through DiT-pause idle
        ("reuse"), so every mode runs the same pull path."""
        t0 = time.perf_counter()

        client = self.client
        if client.lost:
            # Nothing reconnects a lost link; looping the stale tape
            # with a healthy-looking UI would hide that. Raising ends the
            # session through the runner's error path, which publishes a
            # SessionError("pipeline_error") to the client.
            reason = getattr(client, "lost_reason", None) or "link closed"
            raise RuntimeError(f"mrt sidecar link lost: {reason}")

        # Heartbeat + liveness live on the client's own thread.
        self._forward_knobs(knobs)

        lead_s = float(knobs.get("mrt_lead", 0.75))
        lead_samples = int(lead_s * mp.SAMPLE_RATE)
        playhead_abs = self._playhead_abs_samples()

        if self._a2a:
            self._produce_a2a(knobs, lead_samples, playhead_abs)
        else:
            self._produce_credit(lead_samples, playhead_abs)
        self._frontier_lead_s = (
            self._abs_written + self._pending_samples - playhead_abs
        ) / mp.SAMPLE_RATE

        self._echo = {
            k: knobs.get(k) for k in _SIDECAR_KNOBS if k in self._bank_names
        }
        self._echo["mrt_lead"] = knobs.get("mrt_lead")
        if "mrt_input_level" in self._bank_names:
            self._echo["mrt_input_level"] = knobs.get("mrt_input_level")
        # Lead of the arrived audio over the listener (negative = the
        # listener hears stale audio): the health signal for a sidecar.
        self._echo["mrt_frontier_lead_s"] = self._frontier_lead_s
        self.last_tick_ms = (time.perf_counter() - t0) * 1000

        if self._pending_samples == 0:
            # Nothing landed this tick. The ACE backend's GPU step paces
            # the loop; here the socket does, so nap briefly instead of
            # spinning the runner at CPU speed.
            time.sleep(0.01)
            return False
        return True

    def _produce_credit(self, lead_samples: int, playhead_abs: int) -> None:
        client = self.client
        # Credit the sidecar dropped on a generate error will never
        # arrive; without the refund it would count as covered forever
        # and the lead would shrink by that much for the session.
        pop_dropped = getattr(client, "pop_credit_dropped", None)
        if pop_dropped is not None:
            self._granted -= pop_dropped()

        # Underrun: everything emitted and pending lies behind the
        # listener, so continuing from the frontier would write fresh
        # audio a lap late. Drop the pending audio and restart the
        # frontier one lead ahead of the playhead (a hard seam there).
        if self._abs_written + self._pending_samples < playhead_abs:
            logger.warning(
                "mrt_underrun_reanchor behind_s={:.2f}",
                (playhead_abs - self._abs_written - self._pending_samples)
                / mp.SAMPLE_RATE,
            )
            self._pending.clear()
            self._pending_samples = 0
            self._abs_written = playhead_abs + lead_samples
            self._tail = None
            self.underruns += 1

        # Credit pacing: keep (emitted + pending + outstanding)
        # ``mrt_lead`` seconds ahead of the unwrapped playhead.
        outstanding = self._granted - client.frames_received
        covered = (
            self._abs_written
            + self._pending_samples
            + max(0, outstanding) * mp.FRAME_SAMPLES
        )
        target = playhead_abs + lead_samples
        deficit = target - covered
        if deficit > 0:
            grant = min(
                MAX_GRANT_FRAMES,
                -(-deficit // mp.FRAME_SAMPLES),  # ceil div
            )
            self._granted += grant
            client.send_json({"type": "credit", "frames": int(grant)})

        for arr in client.pop_audio():
            self._pending.append(arr)
            self._pending_samples += arr.shape[0]

    def render_window(self, t_start_s: float):
        """Emit the next frontier chunk. The position hint is ignored
        (append-only: there is exactly one place new audio can go).
        Returns None when no new frames are pending; the runner's
        gap-fill tick then writes nothing, which is correct: committed
        audio is already in the buffer and never changes."""
        if self._pending_samples == 0:
            return None
        t0 = time.perf_counter()
        window = self._window_samples

        # Gather up to MAX_EMIT_S, clamped at the rolling-window edge
        # so a chunk never spans the wrap seam (the remainder stays
        # pending for the next tick, ~one loop iteration later).
        wrapped_start = self._abs_written % window
        room = window - wrapped_start
        budget = min(int(MAX_EMIT_S * mp.SAMPLE_RATE), room)

        parts = []
        taken = 0
        while self._pending and taken < budget:
            arr = self._pending.popleft()
            if taken + arr.shape[0] > budget:
                cut = budget - taken
                parts.append(arr[:cut])
                self._pending.appendleft(arr[cut:])
                taken = budget
            else:
                parts.append(arr)
                taken += arr.shape[0]
        self._pending_samples -= taken
        new_pcm = parts[0] if len(parts) == 1 else np.concatenate(parts)

        if self._a2a:
            # The canvas holds the track mixed with the part: the
            # sidecar's frames plus the pristine track at the same
            # timeline position (never the mixed buffer, so the level
            # does not compound lap over lap).
            new_pcm = new_pcm + self._input_level * self._source[
                wrapped_start:wrapped_start + taken
            ]

        # Overlap head: re-emit the tail of the previous emission so
        # the runner's leading-edge crossfade blends identical samples.
        # Skipped when it would cross the wrap seam backwards (once per
        # lap) and on the very first chunk.
        head = None
        if self._tail is not None and 0 < XFADE <= wrapped_start:
            head = self._tail[-XFADE:]

        if head is not None:
            pcm = np.concatenate([head, new_pcm])
            start_sample = wrapped_start - head.shape[0]
        else:
            pcm = np.array(new_pcm, copy=True)  # runner mutates in place
            start_sample = wrapped_start

        # Update the tail from pristine data BEFORE handing the chunk
        # out (the runner crossfades win_np in place).
        if self._tail is None:
            self._tail = np.array(new_pcm[-XFADE:], copy=True)
        else:
            self._tail = np.concatenate([self._tail, new_pcm])[-XFADE:].copy()

        self._abs_written += taken
        self.last_dec_ms = (time.perf_counter() - t0) * 1000
        return AudioChunk(pcm=pcm, start_sample=int(start_sample))

    def render_full(self):
        # Legacy full-buffer mode (vae_window <= 0) never applies: this
        # backend always declares a positive window.
        return None

    # ---- bookkeeping ------------------------------------------------------

    def on_fresh_generation(self, knobs: dict) -> None:
        params = self.state.params
        params["num_gens"] = params.get("num_gens", 0) + 1
        params["tick_ms"] = self.last_tick_ms
        params["dec_ms"] = self.last_dec_ms
        for name, val in self._echo.items():
            if val is None:
                continue
            params[name] = val if isinstance(val, str) else round(float(val), 3)
        params["_prompt"] = self.state.prompt_text


# ---------------------------------------------------------------------------
# Session creation (families.MRT.create_session)
# ---------------------------------------------------------------------------


def track_from_upload(audio, config) -> np.ndarray | None:
    """The session track from the handshake upload, or ``None`` when
    there is none.

    No track: no upload, a text-only session (its anchor is synthesised
    silence), or an all-zero stub (the /mrt page's no-file Start).
    A track is cut at ``MAX_TRACK_S`` and down to a whole number of
    40 ms frames; a real track shorter than ``MIN_TRACK_S`` is refused
    loudly rather than silently played as a text-only session."""
    if audio is None or getattr(audio, "waveform", None) is None:
        return None
    if bool(getattr(config, "text_only", False)):
        return None
    wf = audio.waveform
    if hasattr(wf, "detach"):
        wf = wf.detach().float().cpu().numpy()
    wf = np.asarray(wf, dtype=np.float32)
    if wf.ndim == 1:
        wf = wf[None, :]
    if wf.shape[-1] == 0 or not np.any(wf):
        return None
    if wf.shape[0] == 1:
        wf = np.repeat(wf, mp.CHANNELS, axis=0)
    wf = wf[:mp.CHANNELS]
    n = min(wf.shape[-1], int(MAX_TRACK_S * mp.SAMPLE_RATE))
    n -= n % mp.FRAME_SAMPLES
    if n < MIN_TRACK_S * mp.SAMPLE_RATE:
        raise RuntimeError(
            f"mrt: the track is {wf.shape[-1] / mp.SAMPLE_RATE:.2f} s; "
            f"an MRT3 track must be at least {MIN_TRACK_S:.0f} s"
        )
    return np.ascontiguousarray(wf[:, :n].T)


def create_mrt_session(cls, *, audio, config, checkpoint, session_id, **_unused):
    """Build a StreamingSession for the Magenta RealTime family.

    The ACE create path (TRT profiles, model load, demucs, conditioning
    encode) doesn't apply: the model lives in the sidecar. The sidecar
    link opens FIRST (hello -> meta): its model decides the knob bank,
    and its mode whether the upload is a track.

    * MRT2 model (meta mode ``t2m``): the upload is ignored, the session
      is a ``WINDOW_S`` silent rolling window, as it always was.
    * MRT3 model (meta mode ``a2a``) with a track: the window is the
      track (cut to whole frames, 4-240 s), the canvas starts as the
      track alone, and the model writes its part over it in phase.
    * MRT3 model with no track: the ``WINDOW_S`` window, input masked,
      the model free-runs from prompt and role.

    ``checkpoint`` is recorded but unused; the sidecar picks the model
    at ITS launch (``--model``).
    """
    from contextlib import ExitStack

    from acestep.streaming.audio_engine import AudioEngine
    from acestep.streaming.knobs import KnobState
    from acestep.streaming.session import _cleanup_create_resource
    from acestep.streaming.state import SessionState

    prompt = config.prompt or ""
    prompt_b = config.prompt_b if config.prompt_b is not None else prompt

    # Same transactional create shape as StreamingSession.create's ACE
    # body: resources acquired before ``cls(...)`` succeeds register on
    # the stack the moment they exist; ownership transfers via
    # ``pop_all()`` only on success. The sidecar link is handed to the
    # backend through ``backend_init``; if ``cls(...)`` fails after
    # make_backend, StreamingSession.__init__ closes the backend (and so
    # the link) and the callback below closes it again, harmlessly.
    with ExitStack() as cleanup:
        client = connect_sidecar()
        cleanup.callback(_cleanup_create_resource, "mrt_sidecar", client.close)
        meta = client.meta or {}
        model = meta.get("model") or ""
        a2a_model = meta.get("mode") == "a2a"

        source = None
        if a2a_model:
            source = track_from_upload(audio, config)
        elif audio is not None and getattr(audio, "waveform", None) is not None:
            logger.info(
                "mrt_create_ignoring_source duration_s={:.1f} model={} reason=t2m_model",
                audio.waveform.shape[-1] / mp.SAMPLE_RATE, model,
            )
        specs = mrt_knob_specs(model)

        if source is not None:
            window_samples = int(source.shape[0])
            buf = source.copy()  # the canvas starts as the track alone
        else:
            window_samples = WINDOW_SAMPLES
            buf = np.zeros((WINDOW_SAMPLES, mp.CHANNELS), dtype=np.float32)
        window_s = window_samples / mp.SAMPLE_RATE
        logger.info(
            "mrt_create model={} mode={} track_s={} window_s={:.2f}",
            model, meta.get("mode", "t2m"),
            None if source is None else round(window_s, 2), window_s,
        )

        state = SessionState(
            source=None,
            bpm=0,
            key="",
            time_signature="4/4",
            duration=window_s,
            n_channels=mp.CHANNELS,
            playback_samples=window_samples,
            cond_pair=None,
            cond_pair_b=None,
            prompt_text=prompt,
            prompt_text_b=prompt_b,
            current_depth=1,
        )

        audio_eng = AudioEngine(buf, mp.SAMPLE_RATE)
        cleanup.callback(
            _cleanup_create_resource,
            "audio_engine",
            audio_eng.stop,
        )
        streaming = cls(
            session_id=session_id,
            checkpoint=checkpoint,
            config=config,
            engine_session=None,
            stream=None,
            state=state,
            audio_eng=audio_eng,
            canvas=None,  # no swappable source: write_audio/swap gated off
            virtual_knobs=KnobState(specs),
            engine_obj=None,
            profile_mgr=None,
            cond_negative=None,
            initial_buffer=buf,
            initial_upload_stems=None,
            initial_stem_error=None,
            initial_stem_source_mode=None,
            initial_enable_ids=[],
            lora_strengths_init={},
            lora_available=False,
            max_pipeline_depth=1,
            max_seconds=window_s,
            walk_window=False,
            walk_window_s=window_s,
            vae_window=1.0,
            crop_seconds=0.0,
            use_sde=False,
            use_lora=False,
            k1_name="mrt_temperature",
            backend_init={"client": client, "source": source, "knob_specs": specs},
        )
        cleanup.pop_all()
        return streaming
