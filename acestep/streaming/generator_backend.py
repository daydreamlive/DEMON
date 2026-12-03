"""GeneratorBackend: the universal seam between the streaming runner and
whatever generates the audio.

The runner (:mod:`acestep.streaming.pipeline_runner`) owns pacing, the
adaptive playback lead, idle pause staging, loop-band decode targeting,
crossfading, and emission. Everything model-shaped — knob supply and
translation, generation, decode/render, stall signaling, per-generation
params echo — lives behind this protocol. The ACE-Step diffusion stack
implements it in :mod:`acestep.streaming.ace_backend`; future families
(SA3 via a ``ModelAdapter`` inside the diffusion backend, token/AR
models like Magenta RT2 directly) implement it without forking the
runner.

Design reference: ``round_3_BACKEND_PLAN_FINAL.md`` (repo root of the
authoring worktree). Deviations from that document's sketch, forced by
the real runner loop and recorded here so the doc can be updated from
working code:

* ``tick(knobs) -> AudioChunk`` is split into :meth:`~GeneratorBackend.produce`
  (one generation step) and :meth:`~GeneratorBackend.render_window`
  (audio at a position from current state). The runner performs up to
  two renders per tick (main window + loop-band wrap), gap-fills from
  the backend's cached state when production stalls, and keeps
  rendering through DiT-pause — one fused call cannot express that.
* :meth:`~GeneratorBackend.produce` takes a mode because the historical
  loop runs the full knob-translation/prepare path on EVERY active tick
  (shared-curve writes land even on ticks that skip the engine), and
  the idle DiT-pause path re-adopts cached state *as a fresh
  generation* (it bumps ``num_gens``, restamps the params echo, and
  feeds the feedback history). Byte-identical extraction requires
  modeling those modes explicitly.
* :meth:`~GeneratorBackend.sync_source` exists because source-swap /
  walk-chunk cache resets happen at a fixed point in the historical
  loop (after idle staging, before the knob read), and the runner's
  stall-deferral choreography observes backend cache state both before
  and after that point.
* Stall signaling is two boolean hooks at the two points the loop
  pre-covers today: refit work that happens inside ``before_tick``
  (:meth:`~GeneratorBackend.has_pending_refit`, checked before the hook
  runs) and rebuilds triggered by knob changes observed this tick
  (:meth:`~GeneratorBackend.rebuild_imminent`, checked after the knob
  read). The stall-magnitude estimate (prewarm) stays in the runner: it
  is learned from observed inter-write gaps, which are runner state.
* GPU timing (``tick_ms`` / ``dec_ms``) is measured inside the backend
  (it owns the device synchronization points); the runner reads
  :attr:`~GeneratorBackend.last_tick_ms` / :attr:`~GeneratorBackend.last_dec_ms`
  only for its latency trace line.
* :meth:`~GeneratorBackend.knob_specs` takes the session's enabled-LoRA
  id list instead of the plan's no-arg sketch: the enabled set is
  session-tracked state (pending initial enables at ``ready`` time,
  live toggles afterwards) that the backend cannot observe on its own,
  while WHICH specs that set expands to stays family knowledge behind
  the seam.

Transport-agnostic: numpy in, numpy out. No demo imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Protocol, runtime_checkable

import numpy as np

# Produce modes (see GeneratorBackend.produce):
#   "generate": run the engine for one step (the normal path).
#   "reuse":    DiT-pause — re-adopt cached state as this tick's fresh
#               result without touching the engine.
#   "skip":     stall deferral — run the prepare path but produce
#               nothing; the runner gap-fills from cached state.
ProduceMode = Literal["generate", "reuse", "skip"]


class UnsupportedOperation(Exception):
    """A capability-gated operation was invoked on a backend whose
    :class:`Capabilities` mask doesn't include it.

    Raised by the session's capability gate (and, for future backends,
    by backend control methods themselves) and mapped by the session to
    the typed ``command_failed`` wire event — never a silent no-op
    (plan §3.4). ``capability`` is the :class:`Capabilities` field name
    the operation requires.
    """

    def __init__(self, capability: str, message: str = ""):
        super().__init__(message or f"requires capability {capability!r}")
        self.capability = capability


@dataclass(frozen=True)
class TickContext:
    """Runner-side facts a backend may need for one tick.

    ``playhead_s`` is the monotonic estimate of the client's audible
    playhead; ``buffer_duration_s`` is the playable audio buffer length.
    Walk-window chunk selection is the current consumer; append-only
    backends ignore both.
    """

    playhead_s: float
    buffer_duration_s: float


@dataclass(frozen=True)
class AudioChunk:
    """One rendered window of audio, placed in song time.

    ``pcm`` is interleaved ``[frames, channels]`` float32 at the
    backend's declared :class:`AudioGeometry` sample rate.
    ``start_sample`` is the absolute song position of ``pcm[0]``.
    Backends with ``Capabilities.refines_audio`` may re-render
    previously emitted regions; append-only backends always return new
    regions.
    """

    pcm: np.ndarray
    start_sample: int


@dataclass(frozen=True)
class AudioGeometry:
    """Declared audio shape of a backend's output.

    ``duration_s = None`` is reserved for endless streams (the v2
    ``append`` song shape); fixed-duration backends always declare a
    real duration. ``chunk_rate_hz`` is the generation cadence (latent
    frame rate for diffusion, frame rate for AR models) — the lead
    tuning's prior, not a wire constant.
    """

    sample_rate: int
    channels: int
    chunk_rate_hz: float
    duration_s: Optional[float]


@dataclass(frozen=True)
class Capabilities:
    """What this backend can honor. Consumed by the session's typed ops
    (loud rejection of unsupported commands), the wire ``ready`` payload
    (Phase 2), and client panel gating. The union list from the plan;
    every field defaults False so a new backend starts minimal and opts
    in explicitly."""

    refines_audio: bool = False
    swap: bool = False
    # ``swap_source`` accepts an optional ``duration_s``: the backend
    # re-derives its render geometry for the new source instead of
    # padding/truncating it into the window frozen at session create.
    # Meaningful only alongside ``swap``; backends whose swap already
    # follows the source length (ACE) leave it False — there the resize
    # is implicit and the field would promise nothing new. Clients use
    # this bit to skip the disconnect→reconnect they otherwise need for
    # a different-length source (the DreamSampler resize-reconnect).
    swap_resize: bool = False
    timbre: bool = False
    structure: bool = False
    write_audio: bool = False
    lora: bool = False
    stems: bool = False
    loop_band: bool = False
    depth: bool = False
    curves: bool = False
    # A circular envelope over source time, applied as an X0 preservation
    # floor. Distinct from ACE's generic time/step curve command surface.
    source_preservation: bool = False
    notes_conditioning: bool = False
    # Activation steering (per-layer residual shifts driven by the
    # steer_* / man_*_<N> knobs and the manual_slot_add/pop commands).
    # True only when the backend has a steering controller with a
    # reachable vector bundle for its checkpoint.
    steering: bool = False
    # Batch stationary render placement: the params command's optional
    # render_anchor_queue_s list, drained by the shared pipeline_runner
    # one window per tick (scalar render_anchor_s preempts). Runner-level
    # like loop_band, so any backend on the windowed render path can
    # declare it; clients use it to prewarm every sampler pad in one
    # round trip instead of one client-confirmed anchor at a time.
    render_anchor_queue: bool = False
    # Server-level, not a backend trait: the pod can answer the
    # ``midi_transcribe`` command (MuScriptor installed). Backends leave it
    # False; the WS adapter fills the wire bit from the transcriber probe
    # when it builds ``ready.capabilities``, so clients gate the "drag MIDI
    # out" affordance on what THIS pod can actually do.
    midi_transcribe: bool = False
    # Server-level as well: the WS adapter decodes a ``swap_source`` frame
    # described by its ``pcm`` field (16-bit samples, and only the channels
    # that carry audio; the rest are silence), so a client holding one
    # stereo pair of a wide layout sends that pair, not every channel as
    # float32. Backends leave it False; the adapter sets the wire bit.
    compact_pcm: bool = False
    # ``swap_source`` may give streams as latents (its ``latent`` field and
    # a second binary frame): each such stream takes the latent as its
    # input as it is, with no encode. True only when the backend's stream
    # layout takes them (its ``encode_source`` has a ``latent`` keyword);
    # otherwise a swap with a latent is refused.
    swap_latent: bool = False
    # The ``result_latent`` command: the backend hands back the latent it
    # is rendering now, every stream, as one float16 binary frame.
    result_latent: bool = False
    # The ``bounce`` command: the backend regenerates its whole fixed
    # window every generation and can hand back a full-window render of
    # a generation that started after a given point. A backend that
    # declares it implements ``bounce_mark()`` / ``bounce_ready(mark)``
    # / ``render_bounce()`` (DiffusionBackend provides all three).
    # Append-only families leave it False: they have no "whole window"
    # to re-render.
    bounce: bool = False
    # The ``oneshot`` command: the backend renders N whole versions of its
    # fixed window in one go, outside the ring (``render_oneshot``), keeps
    # each version's latent by id and re-denoises streams of a kept one
    # (redo, when its stream layout has ``hold_streams``). Required for a
    # ``render_only`` session; the session advertises it only there.
    oneshot: bool = False
    # A one-shot ``redo`` (re-denoise streams of a held version) is served:
    # the backend's stream layout has ``hold_streams``. Only alongside
    # ``oneshot``; the session clears both on a ring session.
    oneshot_redo: bool = False
    # Server-level, not a backend trait, like ``midi_transcribe``: the
    # analyzer names (``acestep.analysis.registry``) this pod can run as
    # live ``analysis_tap`` channels. Backends leave it empty; the WS
    # adapter fills it from ``registry.available_analyzers()`` when it
    # builds ``ready.capabilities``.
    analysis_taps: tuple[str, ...] = ()
    # The canvas is written by a generator the platform must protect. True
    # for every model family; False only for a family whose canvas the
    # client feeds (``live_input``: microphone stream or an uploaded clip),
    # where no generation runs at all. The analysis governor reads it: with
    # no generator to protect, session health is always good and analysis
    # runs as fast as the engine allows. Defaults True (unlike the opt-in
    # bits above) so a new model family is protected without declaring it.
    generates_audio: bool = True
    # The ``audio_in`` command: the session appends client PCM frames at
    # its write frontier (the live microphone path). True only for the
    # ``live_input`` family.
    audio_in: bool = False


@dataclass(frozen=True)
class LeadProfile:
    """Default adaptive-lead bounds for this producer class.

    For a diffusion backend these mirror the historical runner
    defaults. For an append-only backend the buffered lead IS the
    knob-to-ear latency (committed audio cannot be revised), so its
    profile should sit near the underrun floor. ``SessionConfig``'s
    ``lead_*`` fields override per session; ``None`` here means "no
    backend opinion, use the runner's default".
    """

    floor_s: Optional[float] = None
    ceiling_s: Optional[float] = None
    release_tau_s: Optional[float] = None


@runtime_checkable
class GeneratorBackend(Protocol):
    """The universal generation seam. See module docstring.

    Per-tick call order from the runner (one iteration of its loop):

    1. :meth:`has_pending_refit` (+ :meth:`has_renderable_state`) —
       stall-deferral choreography around ``before_tick``.
    2. Runner idle staging (may end the iteration).
    3. :meth:`sync_source` — source-swap / walk-chunk cache resets.
    4. :meth:`read_knobs` — the coerced knob view for this tick.
    5. :meth:`rebuild_imminent` — second stall-deferral point.
    6. :meth:`produce` with the runner-chosen mode.
    7. :meth:`render_window` (windowed; possibly twice for a loop-band
       wrap) or :meth:`render_full` (legacy full-buffer mode).
    8. :meth:`on_fresh_generation` when produce reported fresh.

    Threading contract: every method is called on the runner thread
    only. Cross-thread mutations reach the backend the same way they
    reached the old loop body — via the session's ``before_tick``
    rendezvous — so implementations need no internal locking beyond
    what the wrapped engine already does.
    """

    name: str

    # GPU timing of the most recent produce / render, for the runner's
    # latency trace. Backend-measured because the backend owns the
    # device synchronization points.
    last_tick_ms: float
    last_dec_ms: float

    def capabilities(self) -> Capabilities: ...

    def geometry(self) -> AudioGeometry: ...

    def lead_profile(self) -> LeadProfile: ...

    def knob_specs(self, lora_ids=()) -> list:
        """The backend-owned knob manifest: the list of ``KnobSpec``
        (:mod:`acestep.streaming.knobs`) this backend exposes for the
        current session. Family knowledge lives here; the shared
        registry module stays pure schema/coercion machinery.

        ``lora_ids`` is the session's enabled-LoRA id set (the initial
        enable set at session start, the live set after runtime
        toggles) — session-tracked state the backend folds into its
        per-id strength knobs. Backends without the ``lora``
        capability ignore it.
        """
        ...

    def lora_compatible(self, metadata: dict) -> bool:
        """Whether a catalog LoRA can actually load on this backend's
        engine. ``metadata`` is the wire-shaped sidecar record
        (``load_lora_metadata(...).to_wire()``) already carried by every
        catalog entry.

        Backend-owned so the compatibility axes can grow per family:
        ACE checks the weight-format family + trained base-model scale
        against its checkpoint; SA3 checks family + training lineage.
        The session projects this verdict as the ``compatible`` bool on
        every catalog entry (clients decide whether to hide or grey
        incompatible rows) and restricts enable-time alias resolution
        to the compatible subset. Implementations must be permissive on
        unknowns — a LoRA or engine the predicate can't classify is
        compatible, never hidden.
        """
        ...

    # ---- LoRA facade -----------------------------------------------------
    #
    # The session's LoRA plumbing (pending-drain, catalog payload, alias
    # resolution, knob-manifest rebuilds, startup enablement) speaks to
    # the backend through these instead of reaching into the ACE
    # engine_obj — the seam that lets SA3 (a parametrization manager
    # over a process-cached torch model) and ACE (a delta/refit manager
    # inside the DiffusionEngine) serve the same wire surface.
    # DiffusionBackend provides engine_obj-delegating defaults, so ACE
    # backends inherit their historical behavior unchanged.

    def lora_available(self) -> bool:
        """Whether this backend has a live LoRA manager to drive. The
        capability bit (``Capabilities.lora``) gates the wire commands;
        this gates the session-side plumbing (catalog, pending drain)."""
        ...

    def register_lora(self, path: str) -> str:
        """Add a file to the backend's LoRA catalog (startup
        ``config.lora_paths``); returns the catalog id."""
        ...

    def prewarm_lora(self, lora_id: str):
        """Kick off background materialization; returns a Future."""
        ...

    def enable_lora(self, lora_id: str, strength: Optional[float] = None) -> None:
        """Enable at ``strength`` in one shot (atomic-strength
        contract). Runs on the runner thread inside the pending-drain
        rendezvous. Failures raise — never a silent no-op."""
        ...

    def disable_lora(self, lora_id: str) -> None:
        """Disable and release the adapter's GPU footprint."""
        ...

    def set_lora_strength(self, lora_id: str, strength: float) -> None:
        """Live strength update for an ENABLED LoRA."""
        ...

    def list_loras(self) -> list:
        """Catalog descriptors (id/path/name/state/strength/bytes);
        empty when no manager exists."""
        ...

    # ---- hot loop --------------------------------------------------------

    def sync_source(self, ctx: TickContext) -> None:
        """Reconcile per-tick source state before the knob read:
        source-identity / length change detection (swap path) and
        walk-window chunk selection, including any cache invalidation
        those imply. No-op for backends without a positional source."""
        ...

    def read_knobs(self) -> dict:
        """Return the coerced knob view for this tick (the backend owns
        its knob state; the registry's coercion has already been
        applied upstream of it)."""
        ...

    def produce(self, knobs: dict, ctx: TickContext, mode: ProduceMode) -> bool:
        """Run one tick of the prepare+generate path.

        The prepare half (knob translation, conditioning/curve updates)
        runs in EVERY mode — live control changes must keep landing on
        in-flight work even when the engine step itself is skipped. The
        generate half depends on ``mode`` (see :data:`ProduceMode`).

        Returns True when this tick ended with a fresh generation to
        render and book-keep ("reuse" counts as fresh — that is the
        historical DiT-pause behavior); False when there is nothing new
        (mid-flight engine, or "skip") and the runner should gap-fill.
        """
        ...

    def render_window(self, t_start_s: float) -> Optional[AudioChunk]:
        """Render audio at song position ``t_start_s`` from the current
        generation state (fresh or cached). Position-honoring backends
        (``refines_audio``) decode exactly there; append-only backends
        ignore the hint and return their next frontier chunk. Returns
        None when no renderable state exists yet."""
        ...

    def render_full(self) -> Optional[AudioChunk]:
        """Render the entire playable buffer (legacy full-buffer path,
        ``vae_window <= 0``). May return None to skip emission this
        tick (e.g. the latent-MSE skip when the result barely moved).
        """
        ...

    def has_renderable_state(self) -> bool:
        """True once at least one successful :meth:`produce` has left
        state behind that :meth:`render_window` can re-render (gates
        gap-fill, DiT-pause reuse, and stall pre-coverage)."""
        ...

    def playable_duration_s(self) -> Optional[float]:
        """Current playable song duration in seconds, or None to let
        the runner fall back to the audio buffer length (walk-window
        mode does this). Tracks crop and source swaps."""
        ...

    def max_duration_s(self) -> Optional[float]:
        """Longest render window this backend can ever hold, or None
        when it has no fixed ceiling. Read by the session's swap path to
        cap a ``swap_resize`` request before the source is truncated for
        the backend, so the ceiling stays backend-owned rather than
        hardcoded family-by-family in the session layer."""
        ...

    # ---- stall signaling --------------------------------------------------

    def has_pending_refit(self) -> bool:
        """True when the NEXT ``before_tick`` will perform blocking
        refit work (e.g. a queued LoRA enable/disable). Checked by the
        runner BEFORE invoking ``before_tick`` so it can pre-cover the
        buffer and defer the hook by one iteration."""
        ...

    def rebuild_imminent(self, knobs: dict) -> bool:
        """True when producing with these knob values will trigger a
        blocking pipeline rebuild (e.g. a step-count change). Called
        exactly once per tick, after the knob read; implementations may
        use it to advance their change-detection state."""
        ...

    # ---- bookkeeping ------------------------------------------------------

    def on_fresh_generation(self, knobs: dict) -> None:
        """Mirror per-generation state (params echo, counters, sampled
        trace) after a fresh produce+render completed. A gap-fill tick
        never calls this."""
        ...
