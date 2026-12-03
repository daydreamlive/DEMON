"""SA3Backend: Stable Audio 3 behind the GeneratorBackend seam.

The second :class:`~acestep.streaming.diffusion_backend.DiffusionBackend`
family, parameterized by (:class:`~acestep.engine.sa3_adapter.SA3Adapter`,
:class:`~acestep.engine.sa3_context.SA3SAMECodec`). It owns BOTH halves
of the parameterization (unlike ACE, whose adapter is pipeline-default
and whose codec is the engine Session): a shared
:class:`~acestep.engine.stream.StreamPipeline` is built here with
``engine=None`` and the SA3 adapter, and rendering decodes through the
SAME codec with the 44.1 → 48 kHz delivery resample applied at the
decode boundary (round_3 decision 2: AudioEngine / worklet / client
stay 48 kHz-untouched in v1; ``geometry().sample_rate`` declares the
DELIVERED rate, 48000 — native-44.1k delivery later is a geometry +
client change only).

Control surface (everything else off, capability-gated):

* ``prompt`` — per-prompt re-conditioning via
  :meth:`SA3Backend.handle_set_prompt`; an A/B pair when ``tags_b``
  differs, crossfaded by :meth:`SA3Backend.handle_set_prompt_blend`
  (per-token slerp of the T5Gemma cross-attn conditioning, the same
  geodesic ACE's ``blend_for_strength`` walks — a linear midpoint
  collapses conditioning norm and sounds washed out).
* ``sa3_denoise`` — SA3's ``init_noise_level``, the audio-to-audio
  blend against the source anchor. The name is load-bearing: ACE's
  ``denoise`` is a different control, and the homonym rule
  (``tests/unit/test_knob_homonyms.py``) forbids reusing the name with
  different semantics.
* ``sa3_shift`` — relative schedule warp on top of the checkpoint's
  dist_shift (``SA3Adapter.shift_alpha``); changes invalidate the
  pipeline's per-denoise schedule cache.
* ``x0_target`` / ``feedback`` / ``feedback_depth`` — taken FROM the
  shared registry (identical semantics to ACE, solver-level latent
  mechanics that are family-agnostic): the source-lock morph toward
  the anchor latent and the past-latent delay-tap blend. Feedback needs
  ``sa3_denoise`` < 1, where slot init reads ``source_latents``. X0
  preservation also works at full denoise, since it acts later.
* ``sa3_preservation_curve`` — a params sidecar declared in protocol.py,
  gated by ``source_preservation``. Circular samples over playable source
  time add a per-frame floor above scalar ``x0_target`` during late
  denoising. Null clears the envelope; global X0 still applies. Requires
  a source anchor. This preserves latents, not exact waveform samples.
* ``seed`` / ``steps_override`` — shared registry, as before.

Continuity comes the same way the spike demo proved
(``demos/test_stream_sa3_graph.py``): every emit is a partial-denoise
cover of the SAME source latent at the same seed, so advancing playback
windows reconstruct one evolving song.

Capabilities: ``refines_audio`` + ``loop_band`` + ``swap``. ``swap``
re-anchors the session in place: the new upload is SAME-encoded into a
replacement source latent (:meth:`SA3Backend.handle_swap_source`, the
session's backend-owned swap hook) while duration/conditioning stay
fixed — the geometry-invariant analog of ``handle_set_prompt``. No
timbre/structure/LoRA/stems/depth/curves until validated (canonical
plan Phase 5).
"""

from __future__ import annotations

import inspect
import json
import math
import threading
import time
from collections import deque
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import replace
from typing import Callable, Optional

import numpy as np
import torch

from acestep.engine.obs import logger
from acestep.engine.sa3_placement import pinned_part
from acestep.nodes.interpolation import INTERPOLATIONS, slerp
from acestep.streaming.diffusion_backend import DiffusionBackend
from acestep.streaming.generator_backend import (
    AudioChunk,
    AudioGeometry,
    Capabilities,
    TickContext,
)
from acestep.streaming.knobs import (
    KnobSpec,
    knob_specs as registry_knob_specs,
    lora_strength_spec,
)
from acestep.streaming.preservation import parse_preservation_curve

# Delivery rate (v1): SA3's native 44.1 kHz is resampled at the decode
# boundary so everything downstream of the backend stays at the engine
# rate. See module docstring / round_3 decision 2.
DELIVERY_SAMPLE_RATE = 48000
SA3_SAMPLE_RATE = 44100
SA3_SAMPLES_PER_LATENT = 4096
SA3_LATENT_RATE_HZ = 44100.0 / SA3_SAMPLES_PER_LATENT

# small-music generates at most a 120 s window (sample_size 5292032 at
# 44.1 kHz); longer sources are anchored by their first 120 s. Defined
# here (not sa3_session, which imports this module) so the swap-resize
# path can clamp a requested window without an import cycle.
SA3_MAX_DURATION_S = 120.0

#: The one-shot's windowed decode (``render_decode`` "windows"): a 6 s kept
#: slice (20 windows over 2:00 instead of 40: decode about 0.61 s vs 0.86 s,
#: per-stem SNR vs the whole-song decode within 0.05 dB of 3 s kept) and a
#: decode context per side sized to the SAME-L decoder's measured ~0.5 s
#: effective field (the ring keeps its 2 s). Two limits: kept * 48000 must
#: be a multiple of 160 (the exact 147:160 bookkeeping of window_decode_span;
#: 7.125 s puts every other window half a sample off, 16 dB), and kept plus
#: context must stay within the window engine's 96 frames (7.5 s needs 100
#: and lands on the whole-song engine, eager on a pod; 7.12 s is the max).
ONESHOT_WINDOW_S = 6.0
ONESHOT_WINDOW_CONTEXT_S = 0.75
#: ``StreamLayout.render_decode`` values: one whole-song decode per stream,
#: answered as one ``OneshotReady``; or the ring's windows in song order,
#: each emitted as it lands (``OneshotSlice``), then ``OneshotDone``.
RENDER_DECODE_MODES = ("song", "windows")
#: Guard margin of a windowed decode request (44.1 kHz samples): the
#: resampler's filter edges land outside the kept slice; 588 * 160 / 147 = 640.
WINDOW_GUARD_44 = 588


def clamp_window_start(start48: int, n48: int, dur48: int) -> int:
    """The ring's clamp of a window start (delivery rate): inside
    ``[0, dur48 - n48]``, and 0 when the song is shorter than a window."""
    return max(0, min(int(start48), max(0, int(dur48) - int(n48))))


def window_decode_span(start48: int, n48: int) -> tuple:
    """The ring's decode request for the kept slice ``[start48, start48 +
    n48)`` (delivery rate): ``(lo44, total44, lead48)``, the 44.1 kHz
    start and length handed to the codec (the kept slice plus the guard
    margin each side, clamped at 0) and the delivery-rate offset of the
    kept slice inside the resampled request. The 44.1 k <-> 48 k
    bookkeeping uses the exact 147:160 ratio."""
    start44 = (int(start48) * SA3_SAMPLE_RATE) // DELIVERY_SAMPLE_RATE
    n44 = -(-int(n48) * 147 // 160)              # ceil to cover n48 after resample
    lo44 = max(0, start44 - WINDOW_GUARD_44)
    lead44 = start44 - lo44
    total44 = lead44 + n44 + WINDOW_GUARD_44
    lead48 = (lead44 * DELIVERY_SAMPLE_RATE) // SA3_SAMPLE_RATE
    return lo44, total44, lead48


def oneshot_window_plan(total48: int, n48: int) -> list:
    """The one-shot's windows over a song of ``total48`` delivery-rate
    frames, in song order: ``[(start48, frames), ...]``. Window ``i``
    starts at ``i * n48`` clamped exactly as the ring clamps a window
    (:func:`clamp_window_start`, so the last one ends at the song's end
    and overlaps its predecessor), and keeps ``min(n48, total48 -
    start48)`` frames. Written in order, later over earlier, they tile
    ``[0, total48)``."""
    total48, n48 = int(total48), int(n48)
    if total48 < 1 or n48 < 1:
        raise ValueError(f"window plan needs total48, n48 >= 1, got {total48}, {n48}")
    count = -(-total48 // n48)
    plan = []
    for i in range(count):
        s = clamp_window_start(i * n48, n48, total48)
        plan.append((s, min(n48, total48 - s)))
    return plan


def max_session_duration_s(layout=None) -> float:
    """The render ceiling for a session: an installed stream layout's own
    ``max_duration_s`` when it declares one (it sizes its own streams),
    else :data:`SA3_MAX_DURATION_S`."""
    cap = getattr(layout, "max_duration_s", None) if layout is not None else None
    return float(cap) if cap else SA3_MAX_DURATION_S


def delivered_samples(n_44k: int) -> int:
    """48 kHz sample count of the backend's delivery resample for an
    ``n_44k``-sample native decode — mirrors torchaudio's
    ``ceil(new * n / orig)`` (gcd-reduced) so the audio engine buffer
    and the rendered windows agree on geometry to the sample."""
    g = math.gcd(DELIVERY_SAMPLE_RATE, SA3_SAMPLE_RATE)
    new, orig = DELIVERY_SAMPLE_RATE // g, SA3_SAMPLE_RATE // g
    return -(-new * n_44k // orig)

# Largest tap index the feedback delay can address. Derived from the
# shared registry spec (the same one the manifest serves) so the knob
# bound and the history ring can never drift apart.
MAX_FEEDBACK_DEPTH = int(
    next(s for s in registry_knob_specs(False) if s.name == "feedback_depth").max_val
)


def sa3_lora_compatible(metadata: dict, model_id: str) -> bool:
    """The SA3 compatibility predicate: weight-format family +
    training lineage.

    Family: a file whose sniffed ``lora_family`` names a different
    family (e.g. "ace") can never load on the SA3 parametrization
    engine — hard no. Unknown family stays permissive.

    Lineage: the file's ``base_model`` (sidecar wins, else the
    embedded trainer config) canonicalized to a runtime checkpoint id
    must match the loaded model. Unknown/unrecognized lineage stays
    permissive per the seam contract.

    Module-level (not a method) because the create path
    (:mod:`acestep.streaming.sa3_session`) needs the same verdict for
    startup alias resolution before the backend exists — mirroring how
    the ACE create path applies its scale axis directly.
    """
    from acestep.lora_metadata import canonical_sa3_lineage

    family = metadata.get("lora_family")
    if family and family != "sa3":
        return False
    lineage = canonical_sa3_lineage(metadata.get("base_model"))
    if lineage is None or not model_id:
        # Unknown on either side is compatible (the same permissive
        # stance as the scale axis).
        return True
    return lineage == model_id


def sa3_knob_specs(loras: tuple | list = (), *, extension_specs=()) -> list:
    """The SA3 family knob manifest (backend-owned, plan §3.3).

    ``seed``, ``steps_override``, ``x0_target``, ``feedback`` and
    ``feedback_depth`` are genuinely neutral controls (solver-level
    latent mechanics for the latter three) and are taken FROM the
    shared registry by name, so their semantics can never fork from
    ACE's (the homonym test would catch it; this makes the fork
    impossible instead). ``sa3_denoise`` / ``sa3_shift`` are
    family-prefixed because ACE's ``denoise`` and ``shift`` mean
    different things.

    ``loras`` is the session's enabled-LoRA id list; each id expands to
    the shared ``lora_str_<id>`` strength spec — the same registry
    factory ACE uses, so the knob's shape (and therefore its wire
    semantics) cannot fork across families.

    ``extension_specs`` appends the controls contributed by a
    startup-selected model extension. They are already namespaced and
    validated at plugin-registration time, and they join the manifest
    HERE so they reach the session's spec map — and therefore
    ``coerce_knob_values`` — by the same route as every core knob. A knob
    that reached the client but not that map would be accepted from the
    wire unvalidated and unclamped, with no error.
    """
    shared = {s.name: s for s in registry_knob_specs(False)}
    return [
        KnobSpec(
            "sa3_denoise", default=1.0, max_val=1.0, group="sa3",
            description=(
                "Measured SA3 audio-change amount: 1.0 generates from pure "
                "noise, while lower values stay progressively closer to the "
                "source. Mapped onto init_noise_level so useful change is "
                "spread across the dial. Distinct from ACE's 'denoise' "
                "(k1 strength), hence the prefix."
            ),
        ),
        KnobSpec(
            "sa3_shift", default=1.0, min_val=0.25, max_val=4.0, group="sa3",
            description=(
                "Relative timestep-schedule warp on top of the "
                "checkpoint's own dist_shift (Flux alpha map). 1.0 = "
                "stock schedule; >1 spends steps near noise (structure), "
                "<1 near data (refinement). Distinct from ACE's 'shift' "
                "(absolute flow-matching shift), hence the prefix."
            ),
        ),
        shared["x0_target"],
        shared["feedback"],
        shared["feedback_depth"],
        shared["seed"],
        shared["steps_override"],
    ] + [lora_strength_spec(lid) for lid in loras] + list(extension_specs or ())


class SA3Backend(DiffusionBackend):
    """Stable Audio 3 streaming generation. See module docstring.

    Decoupled from :class:`~acestep.engine.sa3_context.SA3Context` for
    testability: takes the adapter, codec, conditioning, and a
    schedule-builder factory (``steps -> (denoise -> schedule)``)
    directly, so unit tests drive it with a mock DiT and codec. The
    production assembly (context → adapter/codec/cond → backend) is
    :meth:`from_context`.
    """

    name = "sa3"

    def __init__(
        self,
        *,
        adapter,
        codec,
        cond,
        schedule_builder_factory: Callable[[int], Callable],
        knob_state,
        state=None,
        source_latent_bct: Optional[torch.Tensor] = None,
        steps: int = 8,
        depth: int = 4,
        default_seed: int = 1528,
        vae_window_s: float = 3.0,
        # SA3 checkpoints are ``diffusion_objective: rf_denoiser`` —
        # upstream samples them with pingpong ONLY (euler isn't even
        # offered in their UI for this objective, and 8-step euler is
        # audibly degraded). Determinism — and therefore window-splice
        # continuity — is preserved via the seeded per-slot renoise
        # stream (SlotRequest.sde_noise_seeded), the spike pipeline's
        # per-slot generator semantics.
        sampler: str = "pingpong",
        # The requested loop length in seconds — the audio we play. The
        # render window (cond.audio_sample_size) can be LONGER:
        # prepare_sa3_conditioning pads it by the context's outro_pad_s
        # (6 s under the legacy whole-song label, where the model fades
        # to silence past seconds_total and upstream generate() trims it
        # via truncate_output_to_duration; 0 under the song-length label)
        # plus alignment rounding. None (directly-constructed test
        # backends) falls back to the full window, the pre-fix behavior.
        playable_duration_s: Optional[float] = None,
        # ``(tags, steps, duration_s) -> (cond, schedule_builder_factory)``
        # — the per-prompt re-conditioning hook behind
        # :meth:`handle_set_prompt`. The backend passes its LIVE
        # duration (``_duration_s``) so a post-resize prompt swap
        # re-captures at the new geometry.
        prompt_rebuilder: Optional[Callable] = None,
        prompt_tags: Optional[str] = None,
        prompt_tags_b: Optional[str] = None,
        # ``(new_duration_s, tags_a, tags_b, steps) -> (duration_s, cond,
        # cond_b | None, dit, schedule_builder_factory)`` — the render-
        # geometry rebuild behind the swap-resize path
        # (:meth:`handle_swap_source` with ``duration_s``). Must be PURE:
        # it builds the new geometry and returns it, mutating nothing, so
        # a resize that fails downstream (the anchor encode) leaves the
        # session exactly as it was. Supplied by :meth:`from_context` (a
        # closure over the SA3Context + the session's accel/LoRA
        # preferences); None on directly-constructed test backends, where
        # a resize request fails loudly and the ``swap_resize``
        # capability bit stays off.
        resizer: Optional[Callable] = None,
        # Prompt-B conditioning capture for the A/B crossfade. None
        # (or identical to ``cond``) means no B prompt: the blend is a
        # no-op and handle_set_prompt_blend keeps serving bundle A.
        cond_b=None,
        # ``(waveform, sample_rate, audio_sample_size) -> [1, 256, T]``
        # — the source re-encode hook behind :meth:`handle_swap_source`.
        # Supplied by :meth:`from_context` (a closure over the
        # SA3Context); None on directly-constructed test backends, where
        # handle_swap_source fails loudly instead.
        source_encoder: Optional[Callable] = None,
        # SA3 LoRA (notes/SA3_LORA_PLAN.md Phase 1): the family's
        # parametrization manager (acestep.engine.sa3_lora), constructed
        # by the create path against the process-cached model. None =
        # no LoRA surface (directly-constructed test backends).
        lora_manager=None,
        # Session-level LoRA toggle (config.lora); gates the capability
        # bit, the per-tick strength reads, and has_pending_refit.
        use_lora: bool = False,
        # The always-resident eager DiT module, for the interim
        # TRT→eager swap (D6a): when a LoRA enables on a TRT-DiT
        # session the adapter's dit swaps to this; when the last
        # disables it swaps back. None/identical when the session is
        # already eager (swap becomes a no-op).
        eager_dit=None,
        # The context's holder for that eager module
        # (acestep.engine.sa3_placement.CardPart): the backend holds it
        # on the card while it runs or reads it, and releases its holds
        # on close. None = a part that never moves (test backends).
        torch_dit=None,
        # Runtime checkpoint id ("medium"/"small-music"/…) for the
        # lineage axis of lora_compatible.
        model_id: str = "",
        # Phase-2 TRT endgame: an SA3TRTRefitMirror over a refit-built,
        # exclusively-owned engine. When present, LoRA mutations refit
        # the engine in place instead of swapping to the eager DiT, and
        # knob-driven strength changes route through the pending stash
        # (D6b.5) so the refit stall is always announced.
        refit_mirror=None,
        # ``(sample_rate, waveform)`` for the audio ``source_latent_bct``
        # was encoded from. Retained ONLY so an extension's conditioning
        # hook can see it (``acestep.plugins.SourceView``); nothing on the
        # denoising path reads it. None when the caller did not supply it,
        # which is a supported shape rather than an error.
        source_audio=None,
        # Startup-selected model extension (a SelectedExtension) and its
        # installed runtime. Both None on stock sessions, which must
        # behave exactly as if the plugin system did not exist.
        model_extension=None,
        extension_runtime=None,
        # A model extension's StreamLayout (acestep.plugins): the ring
        # carries n_streams stacked streams on the token axis, each
        # decoded separately and mixed to one delivery stream. None on
        # every stock session, whose render path is then untouched.
        stream_layout=None,
    ):
        super().__init__(adapter=adapter, codec=codec)
        self._layout = stream_layout
        self._n_streams = (
            int(stream_layout.n_streams) if stream_layout is not None else 1
        )
        self._extension = model_extension
        self._extension_runtime = extension_runtime
        self._extension_knob_names = tuple(
            spec.name for spec in (
                model_extension.knob_specs if model_extension is not None else ()
            )
        )
        self._extension_tool_names = tuple(
            spec.name for spec in (
                getattr(model_extension, "tool_specs", ())
                if model_extension is not None else ()
            )
        )
        # Source anchor for audio-to-audio: engine layout [1, T, 256].
        # Assigned BEFORE the decorate calls below, which read it back
        # out through _source_view().
        self._source_latent_btc = (
            source_latent_bct.movedim(1, 2).contiguous()
            if source_latent_bct is not None else None
        )
        self._source_sample_rate, self._source_waveform = (
            (int(source_audio[0]), source_audio[1])
            if source_audio is not None else (None, None)
        )
        cond = self._decorate(cond, self._source_view(), text=prompt_tags)
        cond_b = self._decorate(
            cond_b, self._source_view(), text=prompt_tags_b,
        )
        self._cond = cond
        self._cond_b = cond_b if cond_b is not None else cond
        # Live A↔B crossfade value and the bundle the next submit
        # carries (A verbatim at 0, B verbatim at 1, slerp between).
        # Swapped GIL-atomically from the command thread, exactly like
        # handle_set_prompt's reference swaps.
        self._blend = 0.0
        self._active_bundle = cond.cond_bundle
        # Ring of past finished latents for the feedback delay-tap
        # (engine layout [1, T, C]; [0] is the most recent).
        self._latent_history: deque = deque(maxlen=MAX_FEEDBACK_DEPTH)
        self._schedule_builder_factory = schedule_builder_factory
        # ``(tags, steps) -> (cond, steps -> (denoise -> schedule))`` —
        # the per-prompt re-conditioning hook behind :meth:`handle_set_prompt`.
        # Supplied by :meth:`from_context` (a closure over the
        # SA3Context); None on directly-constructed test backends, where
        # handle_set_prompt fails loudly instead.
        self._prompt_rebuilder = prompt_rebuilder
        # Source re-encode hook for handle_swap_source (see ctor arg).
        self._source_encoder = source_encoder
        # Render-geometry rebuild hook for the swap-resize path (see
        # ctor arg); gates the swap_resize capability bit.
        self._resizer = resizer
        # The live prompt pair, tracked for geometry rebuilds: a resize
        # must re-capture conditioning for what the user is CURRENTLY
        # hearing, not the create-time prompts. handle_set_prompt keeps
        # these current.
        self._tags_a = prompt_tags
        self._tags_b = (
            prompt_tags_b if prompt_tags_b not in (None, "", prompt_tags)
            else None
        )
        self.knob_state = knob_state
        self.state = state
        self._steps = int(steps)
        self._depth = int(depth)
        self._default_seed = int(default_seed)
        self.vae_window = float(vae_window_s)
        # Playable region: the conditioned song, never the padded outro
        # headroom (see the ctor arg comment). Clamped into the window so
        # a caller mistake can't declare more audio than the render holds.
        window_s = cond.audio_sample_size / SA3_SAMPLE_RATE
        # The LIVE conditioning duration — what seconds_total was told,
        # BEFORE the playable clamp. The single owner of the session's
        # render geometry: prompt rebuilds capture at it, and the
        # swap-resize path commits a new value here (under
        # ``_control_lock``, atomically with the cond it belongs to)
        # only once the whole resize has landed. Keeping it on the
        # backend rather than in a from_context closure is what makes a
        # resize that fails downstream of its captures a clean no-op.
        self._duration_s = (
            float(playable_duration_s) if playable_duration_s else window_s
        )
        self._playable_s = min(self._duration_s, window_s)
        # "pingpong"/"sde" (rf_denoiser-native, deterministic via seeded
        # renoise) | "ode" (euler; off-objective for SA3, debug only)
        self._sampler = sampler

        # (The source anchor is assigned near the top of __init__, ahead
        # of the conditioning decoration that reads it.)

        # Emerged-generation observability. SA3 knob/prompt changes ride
        # the NEXT SlotRequest only (no shared-curve writes onto
        # in-flight slots), so the effect of a control change surfaces
        # one pipeline-flush later. To make that observable on the wire
        # (knob→ear measurement, params panel truth), we label each
        # fresh latent with the request it was generated FROM
        # (pipeline.last_finished_request) and stamp those values into
        # ``state.params`` as ``gen_*`` keys BEFORE the same tick's
        # windowed render publishes its params echo. Conditioning
        # bundles are tracked by identity: ``_cond_history`` holds
        # (bundle, epoch, tags) strong refs (bounded) so an in-flight
        # request's ``aux_cond`` can be mapped back to the prompt it
        # carried even after a handle_set_prompt swap.
        self._cond_epoch = 0
        self._prompt_tags = prompt_tags
        self._cond_history: list = [(cond.cond_bundle, 0, prompt_tags)]
        self._emerged_request = None
        self._emerged_marker = None  # (denoise, epoch) of the last log

        # Guards the conditioning control state shared between the
        # command thread (handle_set_prompt / handle_set_prompt_blend,
        # called outside the session state lock) and the runner thread
        # (_prepare_tick / _generate / _cond_meta_for). A prompt swap
        # mutates several fields together — the schedule builder + cache,
        # _cond/_cond_b, _active_bundle, and the _cond_history list (a
        # non-atomic append+truncate the runner iterates) — so the bare
        # GIL-atomic reference-swap argument doesn't cover it. The runner
        # only ever holds this to snapshot, never across pipeline work.
        self._control_lock = threading.Lock()

        # ---- LoRA (plan D4/D5/D6a) ------------------------------------
        self._lora_mgr = lora_manager
        self._use_lora = bool(use_lora)
        self._model_id = str(model_id)
        # D5 serialization point: conditioner EXECUTION (prompt-swap
        # T5Gemma captures on the command thread) and conditioner
        # MUTATION (LoRA parametrization changes at the runner
        # rendezvous) are mutually exclusive under this lock. Mutating
        # parametrizations under a concurrently executing conditioner is
        # not safe; the create path's captures predate the backend, so
        # they need no lock.
        self._conditioner_lock = threading.Lock()
        # D6a: the accelerated (possibly TRT) DiT the session was built
        # with, and the always-resident eager module. _sync_dit_for_lora
        # flips adapter.dit between them by LoRA activity.
        self._dit_accel = adapter.dit if adapter is not None else None
        self._dit_eager = eager_dit if eager_dit is not None else self._dit_accel
        self._torch_dit = (
            torch_dit if torch_dit is not None else pinned_part("dit", eager_dit)
        )
        # The context's make_dit takes a hold when it hands out the eager
        # module; this session owns that hold while that is its DiT.
        self._holds_torch_dit = (
            eager_dit is not None and self._dit_accel is eager_dit
        )
        # The hold the D6a LoRA swap takes while the eager DiT stands in
        # for the engine.
        self._lora_holds_torch_dit = False
        # Whether close() already ended the session DiT (release_session).
        self._dit_session_released = False
        self._refit_mirror = refit_mirror
        # Knob-driven strength changes stashed by rebuild_imminent under
        # the refit mirror (a strength change is a full engine refit
        # there, and must be announced via rebuild_imminent /
        # has_pending_refit before it runs — never applied mid-tick
        # unannounced). Empty and unused in eager mode, where a
        # strength change is a ~5 ms buffer write applied inline.
        self._pending_lora_strengths: dict = {}

        # Rendered-audio cache: one full decode+resample per fresh
        # latent (SAME-S decodes the whole window in ~11 ms); window
        # renders slice it, so gap-fill re-renders are bit-stable.
        # Windowed codecs (SAME-L / medium: full decode ~80 ms) bypass
        # the cache and decode per render instead — see render_window.
        self._rendered_for = None     # latent tensor identity
        self._rendered_48k = None     # np.ndarray [N, C] float32
        # Stream layouts cache the per-stream decodes instead
        # ([n_streams, N, C]); the mix runs on every render so a gain
        # change lands without a re-decode.
        self._rendered_streams = None
        # Seed pinning the SAME decoder's inference-time noise for the
        # latest emerged latent (stamped in _after_produce), so repeated
        # decodes — and re-runs of the same session inputs — produce
        # bit-identical audio. None until the first fresh latent.
        self._decode_seed = None
        self._windowed_codec = hasattr(codec, "decode_window")

        self.pipeline = self._build_pipeline(self._steps)

    # ---- assembly -----------------------------------------------------------

    @classmethod
    def from_context(
        cls,
        context,
        *,
        prompt: str,
        duration_s: float,
        knob_state,
        state=None,
        source_audio=None,
        cond=None,
        prompt_b: Optional[str] = None,
        cond_b=None,
        source_latent_bct=None,
        dit_backend: str = "eager",
        codec_backend: str = "eager",
        model_extension=None,
        **kwargs,
    ) -> "SA3Backend":
        """Production assembly over a loaded
        :class:`~acestep.engine.sa3_context.SA3Context`.

        ``cond`` / ``cond_b`` / ``source_latent_bct`` accept precomputed
        values so the serving-layer create path
        (:mod:`acestep.streaming.sa3_session`), which runs
        ``prepare_cond`` + source encode itself before the session
        exists, doesn't pay them twice; absent, they're computed here
        (the in-process assembly the GPU smoke validated). ``prompt_b``
        seeds the A/B crossfade pair; a missing/empty/identical B means
        the blend is a no-op until a later ``set_prompt`` supplies one.

        ``dit_backend`` / ``codec_backend`` are the session's resolved
        acceleration values (the serving layer's decoder/vae accel
        params, compile already normalized to eager by the create
        path); the context maps them onto its components (``make_dit``
        / ``make_codec``): "tensorrt" selects the built engines when
        they cover the session, with eager fallback (small: the DiT
        engines plus the SAME-S full-decode engine)."""
        from acestep.engine.sa3_adapter import SA3Adapter

        layout_hook = getattr(context, "stream_layout", None)
        layout = layout_hook() if callable(layout_hook) else None
        steps = int(kwargs.get("steps", 8))
        if cond is None:
            cond = context.prepare_cond(
                prompt=prompt, duration=duration_s, steps=steps,
            )
        if cond_b is None and prompt_b not in (None, "", prompt):
            cond_b = context.prepare_cond(
                prompt=prompt_b, duration=duration_s, steps=steps,
            )
        if cond_b is not None and int(cond_b.latent_frames) != int(cond.latent_frames):
            # Same fixed duration must mean the same latent geometry;
            # a mismatch would desync the blend against the ring
            # buffer and the source anchor (cf. handle_set_prompt).
            raise ValueError(
                f"sa3 prompt-B conditioning changed latent_frames "
                f"({cond.latent_frames} -> {cond_b.latent_frames})"
            )
        source_latent = (
            source_latent_bct if source_latent_bct is not None
            else context.encode_source(source_audio, cond.audio_sample_size)
            if source_audio is not None else None
        )
        # LoRA sessions prefer a refit-built engine (and avoid fp8,
        # whose refit story is unproven) — see find_dit_engine.
        want_lora = bool(kwargs.get("use_lora")) and (
            kwargs.get("lora_manager") is not None
        )
        session_dit = context.make_dit(
            latent_frames=cond.latent_frames,
            # The song-length LABEL (not the render length): the
            # TRT DiT rebuilds its seconds token from this scalar
            # and must embed what the eager cond bundle embeds.
            seconds_total=context.cond_seconds_total(duration_s),
            backend=dit_backend,
            prefer_refittable=want_lora,
        )
        # A session that fails to assemble never installs its DiT: end it.
        try:
            adapter = SA3Adapter(
                session_dit,
                schedule_builder=context.make_schedule_builder(cond, steps),
                device=context.device,
                dtype=context.dtype,
                make_noise=layout.make_noise if layout is not None else None,
                make_renoise=(
                    getattr(layout, "make_renoise", None) if layout is not None else None
                ),
                on_slot_done=(
                    getattr(layout, "on_slot_done", None) if layout is not None else None
                ),
                keep_mask=(
                    getattr(layout, "keep_mask", None) if layout is not None else None
                ),
                keep_overwrite=(
                    getattr(layout, "keep_overwrite", False) if layout is not None else False
                ),
            )

            # Phase-2 refit mirror: engaged only when the selected DiT is a
            # refit-built engine AND its validated manifest exists;
            # otherwise the interim eager swap (D6a) covers LoRA.
            refit_mirror = None
            if want_lora and getattr(adapter.dit, "refittable", False):
                from acestep.engine.sa3_trt_lora import (
                    SA3TRTRefitMirror,
                    find_refit_manifest,
                )

                manifest = find_refit_manifest(adapter.dit.engine_path)
                if manifest is None:
                    logger.warning(
                        "sa3_refit_manifest_missing engine={} — LoRA will use "
                        "the eager-DiT swap; generate the manifest with "
                        "scripts/sa3/gen_sa3_refit_manifest.py",
                        adapter.dit.engine_path.parent.name,
                    )
                else:
                    try:
                        refit_mirror = SA3TRTRefitMirror(
                            adapter.dit.engine, context.sam.model.model, manifest,
                        )
                    except Exception as exc:
                        logger.warning(
                            "sa3_refit_mirror_init_failed error={} — LoRA will "
                            "use the eager-DiT swap", exc,
                        )

            def _prompt_rebuilder(tags: str, steps_now: int, duration_now: float):
                # Per-prompt re-conditioning (handle_set_prompt): a fresh
                # T5Gemma capture at the duration the BACKEND says is live
                # (create-time, or whatever a swap-resize committed) + a
                # schedule-builder factory closed over the NEW cond's
                # sched_args. The duration is passed in rather than closed
                # over so the backend stays the single owner of the live
                # geometry — a resize that fails downstream of its captures
                # can then leave nothing behind to retarget later rebuilds.
                new_cond = context.prepare_cond(
                    prompt=tags, duration=float(duration_now), steps=steps_now,
                )
                return new_cond, (
                    lambda s, _c=new_cond: context.make_schedule_builder(_c, s)
                )

            def _resizer(new_duration_s: float, tags_a: str,
                         tags_b: Optional[str], steps_now: int):
                # Render-geometry rebuild (handle_swap_source's resize path):
                # the same clamp + capture + DiT-selection recipe the create
                # path runs (sa3_session), against the live prompt pair.
                # PURE: nothing here mutates session state, so a failure
                # anywhere in (or after) it leaves the old geometry whole —
                # the backend commits the new duration only once the resize
                # has fully landed.
                layout_hook = getattr(context, "stream_layout", None)
                ceiling = max_session_duration_s(
                    layout_hook() if callable(layout_hook) else None,
                )
                d = min(float(new_duration_s), ceiling)
                d = context.clamp_duration_for_trt(d, backend=dit_backend)
                new_cond = context.prepare_cond(
                    prompt=tags_a, duration=d, steps=steps_now,
                )
                new_cond_b = (
                    context.prepare_cond(prompt=tags_b, duration=d, steps=steps_now)
                    if tags_b and tags_b != tags_a else None
                )
                new_dit = context.make_dit(
                    latent_frames=new_cond.latent_frames,
                    seconds_total=context.cond_seconds_total(d),
                    backend=dit_backend,
                    prefer_refittable=want_lora,
                )
                return d, new_cond, new_cond_b, new_dit, (
                    lambda s, _c=new_cond: context.make_schedule_builder(_c, s)
                )

            def _source_encoder(waveform, sample_rate, sample_size, **kw):
                # Source re-anchor (handle_swap_source): the same
                # SAME-encode the create path ran for the initial upload —
                # the (sample_rate, waveform) tuple rides prepare_audio's
                # resample, and sample_size (the session's fixed
                # cond.audio_sample_size) pins the latent geometry.
                return context.encode_source(
                    (int(sample_rate), waveform), int(sample_size), **kw,
                )

            # Sampler follows the loaded checkpoint's training objective.
            # Post-trained SA3 releases ("rf_denoiser") were trained and
            # evaluated with deterministic ping-pong; a plain rectified-flow
            # base wants Euler ODE. Assuming the post-trained objective for
            # every SA3 checkpoint silently mis-samples the other family.
            # An explicit caller-supplied ``sampler`` still wins.
            kwargs.setdefault(
                "sampler",
                "ode"
                if getattr(context, "diffusion_objective", None) == "rectified_flow"
                else "pingpong",
            )

            return cls(
                adapter=adapter,
                codec=context.make_codec(backend=codec_backend),
                cond=cond,
                cond_b=cond_b,
                playable_duration_s=duration_s,
                schedule_builder_factory=(
                    lambda s: context.make_schedule_builder(cond, s)
                ),
                knob_state=knob_state,
                state=state,
                source_latent_bct=source_latent,
                # Carried for the extension conditioning hook only; see the
                # ctor arg. ``source_audio`` is already the ``(sample_rate,
                # waveform)`` pair ``context.encode_source`` consumes.
                source_audio=source_audio,
                prompt_rebuilder=_prompt_rebuilder,
                prompt_tags=prompt,
                prompt_tags_b=prompt_b,
                source_encoder=_source_encoder,
                # Swap-resize runs under a stream layout too: the resizer's
                # make_dit reaches the layout's own make_dit at the new
                # stacked length, which picks the engine for it.
                resizer=_resizer,
                stream_layout=layout,
                # D6a: the eager DiT module stays resident on the context
                # even when make_dit returned a TRT wrapper — the interim
                # LoRA fallback swaps to it.
                eager_dit=context.dit,
                torch_dit=context.torch_dit,
                model_id=str(context.model_id),
                refit_mirror=refit_mirror,
                model_extension=model_extension,
                extension_runtime=getattr(context, "extension_runtime", None),
                **kwargs,
            )
        except BaseException:
            cls._release_session_dit(session_dit)
            raise

    @staticmethod
    def _release_session_dit(dit) -> None:
        """End a session's use of a DiT made for it: call its optional
        ``release_session()`` (a model extension's step object gives back
        whatever it holds there). Teardown never raises."""
        release = getattr(dit, "release_session", None)
        if not callable(release):
            return
        try:
            release()
        except Exception as exc:  # noqa: BLE001 - teardown must not raise
            logger.error("sa3_dit_release_session_failed error={}", exc)

    def _source_view(self, latent_bct=None, audio=None):
        """The session source as an extension sees it, or None if absent.

        The latent is handed over in SA3-native ``[1, 256, T]``: it is
        stored engine-layout ``[1, T, 256]``, and extensions get the
        native layout their model actually consumes.

        ``latent_bct`` / ``audio`` override the stored anchor, for a swap
        that has already computed the new one but not yet published it.
        """
        if latent_bct is None and self._source_latent_btc is not None:
            latent_bct = self._source_latent_btc.movedim(1, 2)
        sample_rate, waveform = (
            (int(audio[0]), audio[1]) if audio is not None
            else (self._source_sample_rate, self._source_waveform)
        )
        if latent_bct is None and waveform is None:
            return None
        from acestep.plugins.model_extensions import SourceView

        return SourceView(
            latent=latent_bct, waveform=waveform, sample_rate=sample_rate,
        )

    def _decorate(self, cond, source, text=None):
        """Apply the extension's conditioning contribution to a capture.

        Always builds a FRESH bundle: an in-flight SlotRequest holds a
        reference to the bundle it was submitted with, and must keep
        seeing that one across a prompt or source swap. The extension is
        handed a copy, so even one that mutates its argument in place
        cannot reach a bundle anyone else is holding.

        ``text`` is the exact prompt string ``cond`` was encoded from;
        the public helper passes it on only to an extension that
        declares it.
        """
        runtime = self._extension_runtime
        if cond is None or runtime is None:
            return cond
        from acestep.plugins.model_extensions import decorate_conditioning

        decorated = decorate_conditioning(
            runtime, dict(cond.cond_bundle), source, text=text,
        )
        return replace(cond, cond_bundle=dict(decorated))

    def _apply_extension_controls(self, knobs: dict) -> None:
        """Hand the extension its own namespaced knob values.

        Runs unlocked, on the streaming runner — the same thread the
        extension's model code runs on. ``_control_lock`` exists to order
        the COMMAND thread's prompt/source swaps against the tick loop,
        and holding it here would only put arbitrary plugin code, every
        tick, in the path of a swap. An extension that keeps state its
        ``decorate_conditioning`` also touches (which the command thread
        does call) owns that synchronization itself; the contract is
        documented on ``ModelExtensionRuntime.apply_controls``.
        """
        if self._extension_runtime is None or not self._extension_knob_names:
            return
        values = {
            name: knobs[name]
            for name in self._extension_knob_names
            if name in knobs
        }
        if values:
            self._extension_runtime.apply_controls(values)

    def call_extension_tool(self, name: str, args: dict) -> dict:
        """Hand one tool call to the extension runtime's ``call_tool``.

        The tool counterpart of :meth:`_apply_extension_controls`: only a
        name the extension registered in ``tool_specs`` reaches the
        runtime, the way only registered knob names reach
        ``apply_controls``. Runs on the command (dispatch) thread and
        returns ``{"ok", "message", "state"}``; a refusal or a raising
        runtime answers ok False and the caller hears why. ``state`` is
        dropped to None unless it is a JSON object, since it goes on the
        wire.
        """
        runtime = self._extension_runtime
        call = getattr(runtime, "call_tool", None)
        if runtime is None or not callable(call):
            return {
                "ok": False,
                "message": "this session's model has no extension tools",
                "state": None,
            }
        if name not in self._extension_tool_names:
            known = ", ".join(self._extension_tool_names) or "none"
            return {
                "ok": False,
                "message": f"unknown tool {name!r} (known: {known})",
                "state": None,
            }
        try:
            out = call(name, dict(args))
        except Exception as exc:
            logger.opt(exception=True).warning(
                "sa3_extension_tool_raised name={} error={}", name, exc,
            )
            return {
                "ok": False,
                "message": f"tool {name!r} failed: {exc}",
                "state": None,
            }
        if not isinstance(out, Mapping):
            return {
                "ok": False,
                "message": f"tool {name!r} returned no result",
                "state": None,
            }
        state = out.get("state")
        if state is not None:
            try:
                state = json.loads(json.dumps(dict(state)))
            except (TypeError, ValueError):
                state = None
        return {
            "ok": bool(out.get("ok")),
            "message": str(out.get("message") or ""),
            "state": state,
        }

    def _build_pipeline(self, steps: int):
        from acestep.engine.diffusion import DiffusionConfig
        from acestep.engine.stream import StreamPipeline

        self.adapter.schedule_builder = self._schedule_builder_factory(steps)
        config = DiffusionConfig(
            infer_steps=int(steps),
            infer_method="sde" if self._sampler in ("sde", "pingpong") else "ode",
            noise_on_cpu=True,
            dcw_enabled=False,  # ACE wavelet corrector semantics; off for SA3
        )
        return StreamPipeline(
            None, config, pipeline_depth=self._depth, adapter=self.adapter,
        )

    # ---- contract ------------------------------------------------------------

    def capabilities(self) -> Capabilities:
        # loop_band: arm the playback band [A, B] server-side so the windowed
        # renderer pre-fills the seam after A while the playhead finishes the
        # lap near B (pipeline_runner band-awareness). Without it the region
        # at the loop start holds pre-change audio for one window on every
        # restart — the audible "snap back to the old buffer" at the loop
        # point. SA3 uses the shared pipeline_runner, so the band path (and
        # its band-wrap second render) work unchanged via render_window.
        # swap: backend-owned in-place re-anchor (handle_swap_source) — the
        # session's _apply_swap_if_pending dispatches there instead of the
        # ACE prepare_source body, so duration/conditioning stay fixed.
        # render_anchor_queue: batch pad prewarm, drained by the shared
        # pipeline_runner exactly like the scalar stationary anchor.
        # lora: on when the session asked for it (config.lora) AND the
        # create path built the family manager — the same gate shape as
        # ACE's use_lora bit.
        # swap_resize: the swap may carry duration_s and the backend
        # re-derives its render geometry for it (handle_swap_source's
        # resize path) — declared only when the from_context assembly
        # supplied both the resizer and the source encoder, so a client
        # can trust the bit instead of probing.
        return Capabilities(
            refines_audio=True, loop_band=True, swap=True,
            source_preservation=True,
            swap_resize=bool(
                self._resizer is not None and self._source_encoder is not None
            ),
            render_anchor_queue=True,
            lora=bool(self._use_lora and self._lora_mgr is not None),
            bounce=True,
            oneshot=True,
            oneshot_redo=bool(
                self._layout is not None
                and getattr(self._layout, "hold_streams", None) is not None
            ),
            swap_latent=bool(
                self._source_encoder is not None and self._layout_takes_latent()
            ),
            result_latent=True,
        )

    def _layout_takes_latent(self) -> bool:
        """The stream layout's ``encode_source`` names a ``latent`` keyword
        (checked by signature: a bare ``**kw`` does not count, it could
        drop the latent unread)."""
        enc = getattr(self._layout, "encode_source", None)
        if enc is None:
            return False
        try:
            return "latent" in inspect.signature(enc).parameters
        except (TypeError, ValueError):
            return False

    def result_latent(self):
        """The latent this backend is rendering now (this tick's result,
        else the newest one), every stream: float16 ``[S, C, L]`` on the
        CPU, SA3-native per stream, a copy of its own. None when nothing
        has been rendered since the session or the last swap began.
        Session thread only, so no slot lands mid-copy. A stream the
        layout holds (its ``held_latent`` hook) is answered with the held
        content instead, when that is ``[C, L]`` at this length."""
        src = (
            self._current_result if self._current_result is not None
            else self._last_result_latent
        )
        if src is None:
            return None
        n = int(self._layout.n_streams) if self._layout is not None else 1
        x = src.detach()[0]                              # [n * L, C]
        x = x.reshape(n, x.shape[0] // n, x.shape[1])    # [n, L, C]
        out = x.transpose(1, 2).to("cpu", torch.float16).contiguous()
        hook = getattr(self._layout, "held_latent", None)
        held = hook() if hook is not None else None
        for k, t in (held or {}).items():
            if (
                0 <= int(k) < n and isinstance(t, torch.Tensor)
                and tuple(t.shape) == tuple(out.shape[1:])
            ):
                out[int(k)] = t.detach().to("cpu", torch.float16)
        return out.numpy()

    def geometry(self) -> AudioGeometry:
        return AudioGeometry(
            sample_rate=DELIVERY_SAMPLE_RATE,
            channels=self.delivery_channels(),
            chunk_rate_hz=SA3_LATENT_RATE_HZ,
            duration_s=self.playable_duration_s(),
        )

    def knob_specs(self, lora_ids=()) -> list:
        return sa3_knob_specs(
            loras=list(lora_ids or []),
            extension_specs=(
                self._extension.knob_specs if self._extension is not None else ()
            ),
        )

    def lora_compatible(self, metadata: dict) -> bool:
        return sa3_lora_compatible(metadata, self._model_id)

    def has_pending_refit(self) -> bool:
        """True when ``before_tick`` is about to apply LoRA commands —
        the same pending-queue read as ACE's implementation, so the
        runner pre-covers the enable stall (which can synchronously
        materialize + register 200+ parametrizations)."""
        if not self._use_lora:
            return False
        # Stashed TRT strength refits count too (D6b.5): they apply at
        # the next prepare and stall exactly like a queued enable.
        if self._pending_lora_strengths:
            return True
        if self.state is None:
            return False
        try:
            with self.state._lock:
                return bool(
                    self.state.pending_enable or self.state.pending_disable
                )
        except AttributeError:
            return False

    # ---- LoRA facade (D2 overrides; see notes/SA3_LORA_PLAN.md) ---------

    def _require_lora_manager(self):
        if self._lora_mgr is None:
            raise RuntimeError(
                "SA3 backend has no LoRA manager; the session's "
                "capability gate should have rejected this command"
            )
        return self._lora_mgr

    def lora_available(self) -> bool:
        return self._lora_mgr is not None

    def register_lora(self, path: str) -> str:
        return self._require_lora_manager().register_lora(path)

    def prewarm_lora(self, lora_id: str):
        return self._require_lora_manager().prewarm_lora(lora_id)

    def list_loras(self) -> list:
        return self._lora_mgr.list_loras() if self._lora_mgr else []

    def enable_lora(self, lora_id: str, strength=None) -> None:
        """Transactional manager enable + the backend-side effects:
        the D6a DiT swap and, for conditioner-targeting files, the D5
        cond-bundle rebuild. Runs on the runner thread inside the
        pending-drain rendezvous (session._apply_lora_pending)."""
        mgr = self._require_lora_manager()
        # D5: conditioner mutation is mutually exclusive with
        # conditioner execution (prompt-swap captures on the command
        # thread). DiT-only files pay this lock for microseconds.
        with self._conditioner_lock:
            mgr.enable_lora(lora_id, strength=strength)
        self._sync_dit_for_lora()
        if self._refit_mirror is not None:
            self._mirror_sync("enable_lora")
        if mgr.touches_conditioner(lora_id):
            self._rebuild_conditioning_after_lora("enable_lora", lora_id)

    def disable_lora(self, lora_id: str) -> None:
        mgr = self._require_lora_manager()
        # Read the conditioner flag BEFORE disable drops the staged
        # payload.
        touched = mgr.touches_conditioner(lora_id)
        with self._conditioner_lock:
            mgr.disable_lora(lora_id)
        self._sync_dit_for_lora()
        if self._refit_mirror is not None:
            # The mirror's dirty-set pushes this adapter's base weights
            # back — the engine must not keep the merged values.
            self._mirror_sync("disable_lora")
        self._pending_lora_strengths.pop(lora_id, None)
        if touched:
            self._rebuild_conditioning_after_lora("disable_lora", lora_id)

    def set_lora_strength(self, lora_id: str, strength: float) -> None:
        mgr = self._require_lora_manager()
        with self._conditioner_lock:
            mgr.set_lora_strength(lora_id, strength)
        if self._refit_mirror is not None:
            # Direct facade calls sync immediately; the knob-driven path
            # batches instead (_apply_pending_lora_strengths calls the
            # manager directly and syncs once for the whole stash).
            self._mirror_sync("set_lora_strength")
        # A strength change on a conditioner-targeting LoRA changes the
        # conditioner's output too — the cached cond bundle must follow.
        # (Per-tick slider sweeps on such files pay a T5Gemma capture
        # per applied step; the common DiT-only case skips this
        # entirely.)
        if mgr.touches_conditioner(lora_id):
            self._rebuild_conditioning_after_lora("set_lora_strength", lora_id)

    def _apply_pending_lora_strengths(self) -> None:
        """Drain the D6b.5 stash: apply each strength through the facade
        (manager buffer write + conditioner rebuild where the file
        targets it), then ONE mirror sync covers the whole batch."""
        if not self._pending_lora_strengths:
            return
        pending, self._pending_lora_strengths = (
            self._pending_lora_strengths, {},
        )
        mgr = self._lora_mgr
        for lora_id, strength in pending.items():
            try:
                with self._conditioner_lock:
                    mgr.set_lora_strength(lora_id, strength)
                if mgr.touches_conditioner(lora_id):
                    self._rebuild_conditioning_after_lora(
                        "set_lora_strength", lora_id,
                    )
            except Exception as exc:
                logger.exception(
                    "sa3_lora_pending_strength_failed id={} error={}",
                    lora_id, exc,
                )
        if self._refit_mirror is not None:
            self._mirror_sync("strength")

    def _mirror_sync(self, reason: str) -> None:
        """One refit-mirror sync. The merged weights are computed from
        the eager modules, so they are held on the card for the merge:
        the pushed values are the same bits as with a resident model."""
        with self._torch_dit.held("lora_refit"):
            self._refit_mirror.sync(reason=reason)

    def _release_lora_hold(self) -> None:
        if self._lora_holds_torch_dit:
            self._lora_holds_torch_dit = False
            self._torch_dit.release()

    def _sync_dit_for_lora(self) -> None:
        """D6a interim: LoRA weights live on the eager torch modules, so
        a TRT-DiT session swaps to the eager DiT while any LoRA is
        active and back when the last disables. Loud log both ways;
        no-op for sessions already on the eager DiT — and for refit-
        mirror sessions, where the engine itself carries the LoRA
        weights (the Phase-2 endgame) and must NOT be swapped away.

        Any session with an active LoRA, refit or not, holds the eager
        DiT on the card for as long as the LoRA is active: a refit
        session then pays no move per strength change."""
        active = bool(self._lora_mgr is not None and self._lora_mgr.has_active_loras)
        if active and not self._lora_holds_torch_dit:
            self._torch_dit.hold("lora_active")
            self._lora_holds_torch_dit = True
        elif not active:
            self._release_lora_hold()
        if self._refit_mirror is not None:
            return
        if self.adapter is None or self._dit_eager is None:
            return
        if self._dit_accel is self._dit_eager:
            return  # eager session; nothing to swap
        if active and self.adapter.dit is not self._dit_eager:
            self.adapter.dit = self._dit_eager
            logger.warning(
                "sa3_dit_swap reason=lora_active dit=eager (no refit engine "
                "or refit manifest serves this session's LoRA weights)"
            )
        elif not active and self.adapter.dit is not self._dit_accel:
            self.adapter.dit = self._dit_accel
            logger.info("sa3_dit_swap reason=lora_inactive dit=accelerated")

    def _rebuild_conditioning_after_lora(self, op: str, lora_id: str) -> None:
        """D5: re-run the conditioner (through the exact prompt-swap
        path, which takes the conditioner lock itself) after a
        conditioner-mutating LoRA change commits, so the cached
        cond_bundle reflects the mutated weights."""
        if self._prompt_rebuilder is None:
            logger.warning(
                "sa3_lora_cond_rebuild_skipped op={} id={} "
                "reason=no_prompt_rebuilder", op, lora_id,
            )
            return
        tags = (
            getattr(self.state, "prompt_text", None)
            if self.state is not None else None
        )
        tags_b = (
            getattr(self.state, "prompt_text_b", None)
            if self.state is not None else None
        )
        if not tags:
            # Directly-constructed backends without session state: fall
            # back to the newest tags the cond history recorded.
            with self._control_lock:
                tags = self._cond_history[-1][2]
        if not tags:
            logger.warning(
                "sa3_lora_cond_rebuild_skipped op={} id={} reason=no_tags",
                op, lora_id,
            )
            return
        t0 = time.perf_counter()
        self.handle_set_prompt(tags, tags_b=tags_b)
        logger.info(
            "sa3_lora_cond_rebuilt op={} id={} rebuild_ms={:.1f}",
            op, lora_id, (time.perf_counter() - t0) * 1000,
        )

    def max_duration_s(self):
        """The family's render ceiling — small-music generates at most a
        120 s window. Read by the session's swap-resize path so the
        clamp stays backend-owned (the resizer applies the same bound
        to the request it conditions at). An installed stream layout's
        ``max_duration_s`` replaces it."""
        return max_session_duration_s(self._layout)

    def playable_duration_s(self):
        # The requested loop length, NOT cond.audio_sample_size /
        # SA3_SAMPLE_RATE: the render window can carry outro headroom
        # (and alignment rounding) past the loop. Under the legacy
        # whole-song label the model fades that headroom to silence by
        # design, and serving it as playable audio put a fade-out +
        # silent tail at the end of every SA3 loop (the "silence from
        # 9:30 to midnight" bug, #336).
        return self._playable_s

    def read_knobs(self) -> dict:
        return self.knob_state.get_all_values()

    def rebuild_imminent(self, knobs: dict) -> bool:
        steps_changed = (
            int(knobs.get("steps_override", self._steps)) != self._steps
        )
        return steps_changed or self._detect_pending_lora_strengths(knobs)

    def _detect_pending_lora_strengths(self, knobs: dict) -> bool:
        """D6b.5: under the refit mirror a strength change is a full
        engine refit, and ``rebuild_imminent`` is the sanctioned
        announcement point for knob-driven stalls (called once per tick,
        after the knob read, before produce). Deltas are stashed here
        and applied by the SAME tick's ``_prepare_tick`` — after the
        runner has pre-covered. Eager mode returns False: its strength
        writes are ~5 ms buffer updates applied inline."""
        if (
            self._refit_mirror is None
            or not self._use_lora
            or self._lora_mgr is None
        ):
            return False
        for desc in self._lora_mgr.list_loras():
            if desc.state != "enabled":
                continue
            try:
                v = float(knobs.get(f"lora_str_{desc.id}", desc.strength))
            except (TypeError, ValueError):
                continue
            if abs(v - desc.strength) > 0.02:
                self._pending_lora_strengths[desc.id] = v
        return bool(self._pending_lora_strengths)

    # ---- control (universal): per-prompt re-conditioning ------------------------

    def handle_set_prompt(self, tags: str, *, tags_b: Optional[str] = None) -> None:
        """Re-run ``prepare_cond`` for ``tags`` (and ``tags_b`` when it
        differs) and swap the conditioning captures (the session's
        backend control hook — plan §2: prompt is the universal
        control). Per-prompt, OUTSIDE the hot loop: T5Gemma captures on
        the dispatcher thread, then GIL-atomic reference swaps;
        in-flight slots finish on the old bundle, the next ``submit``
        carries the new one. An absent/empty/identical ``tags_b``
        resets B to A (the ACE ``set_prompt`` convention:
        ``cond_pair_b = cond_pair``), so a stale B can't linger behind
        the blend knob.
        """
        if self._prompt_rebuilder is None:
            raise RuntimeError(
                "SA3Backend was constructed without a prompt_rebuilder; "
                "handle_set_prompt requires the from_context assembly"
            )
        t0 = time.perf_counter()
        # Conditioner EXECUTION under the D5 lock: a concurrent LoRA
        # mutation of the conditioner's parametrizations (runner
        # rendezvous) must not interleave with this capture. Extension
        # decoration is NOT conditioner execution and stays outside it.
        with self._conditioner_lock:
            # ``_duration_s`` is read under the same lock the resize
            # path holds across its whole publish, so this capture can
            # never straddle a geometry change.
            cond, sched_factory = self._prompt_rebuilder(
                tags, self._steps, self._duration_s,
            )
        rebuild_ms = (time.perf_counter() - t0) * 1000
        if int(cond.latent_frames) != int(self._cond.latent_frames):
            # A prompt swap never changes geometry — it captures at the
            # live ``_duration_s``, which only ``handle_swap_source``'s
            # resize path moves (and only atomically with ``_cond``). A
            # mismatch here means those two drifted apart, which would
            # desync the ring buffer, the source anchor, and the cond
            # bundle.
            raise ValueError(
                f"sa3 prompt swap changed latent_frames "
                f"({self._cond.latent_frames} -> {cond.latent_frames}) at "
                f"duration_s={self._duration_s:.1f}; geometry only moves "
                f"through a swap-resize"
            )
        if tags_b and tags_b != tags:
            with self._conditioner_lock:
                cond_b, _ = self._prompt_rebuilder(
                    tags_b, self._steps, self._duration_s,
                )
            if int(cond_b.latent_frames) != int(cond.latent_frames):
                raise ValueError(
                    f"sa3 prompt-B swap changed latent_frames "
                    f"({cond.latent_frames} -> {cond_b.latent_frames}); "
                    f"the A/B pair must share one geometry"
                )
        else:
            cond_b = cond
        # Publish the whole new conditioning state atomically w.r.t. the
        # runner (the GPU rebuild above ran lock-free). Without this the
        # runner can read a half-swapped state — e.g. iterate
        # _cond_history mid append+truncate, or submit the new bundle
        # against the stale schedule cache.
        with self._control_lock:
            self._schedule_builder_factory = sched_factory
            self.adapter.schedule_builder = sched_factory(self._steps)
            # The pipeline caches schedules per denoise value; the builder
            # swap changes what build_schedule returns for the same key.
            # (Same duration means the same effective_seq_len today, so
            # this is currently belt-and-braces — but the cache key carries
            # no prompt identity, so correctness must not depend on that.)
            self.pipeline.invalidate_schedule_cache()
            # Decorate under the lock: the source view must be the anchor
            # the runner's swap path has already published. Read outside
            # it, a prompt overlapping a swap would republish conditioning
            # derived from the OLD source, after the swap re-decorated.
            view = self._source_view()
            # Compare BEFORE decorating A: decoration builds a new capture,
            # so after it ``cond_b is cond`` would never hold and B would
            # become a separate copy of A (losing the blend's identity
            # short-circuit and decorating it with no B text).
            b_is_a = cond_b is cond
            cond = self._decorate(cond, view, text=tags)
            cond_b = (
                cond if b_is_a
                else self._decorate(cond_b, view, text=tags_b)
            )
            self._cond = cond
            self._cond_b = cond_b
            self._active_bundle = self._blend_bundles(self._blend)
            # Emerged-generation labeling (see __init__): the new bundle gets
            # the next cond epoch; keep a short identity history so latents
            # still in flight on the OLD bundle stay attributable.
            self._cond_epoch += 1
            self._prompt_tags = tags
            self._cond_history.append((cond.cond_bundle, self._cond_epoch, tags))
            del self._cond_history[:-4]
            # Keep the live pair current for geometry rebuilds (the
            # swap-resize path re-captures conditioning at these tags).
            self._tags_a = tags
            self._tags_b = tags_b if (tags_b and tags_b != tags) else None
        logger.info(
            "sa3_prompt_applied tags={!r} tags_b={!r} cond_epoch={} "
            "rebuild_ms={:.1f}",
            tags, tags_b, self._cond_epoch, rebuild_ms,
        )

    def handle_swap_source(self, waveform, sample_rate,
                           duration_s: Optional[float] = None,
                           keep=None, grow=None, latent=None) -> Optional[int]:
        """Re-anchor the session on a new source (the session's
        backend-owned ``swap_source`` hook, dispatched from
        ``_apply_swap_if_pending`` on the runner thread). SAME-encodes
        ``waveform`` at the session's latent geometry
        (``cond.audio_sample_size`` — prepare_audio pads/truncates, so
        any upload length lands on the same [1, T, 256] anchor shape),
        then swaps the anchor and drops the feedback latent ring (its
        taps are covers of the OLD source; blending them into the new
        anchor would smear the previous song across the swap).

        ``duration_s`` (the wire's opt-in swap-resize request) re-derives
        the render geometry FIRST: fresh conditioning captures for the
        live prompt pair at the new duration, a DiT re-selected for the
        new latent window, a rebuilt pipeline (which structurally drops
        every in-flight old-geometry slot), and the anchor encoded at the
        NEW ``audio_sample_size``. Returns the new playback-buffer length
        in delivery-rate samples when the geometry changed, else None —
        the session resizes its buffer/state from that. Absent
        ``duration_s`` (legacy clients) the geometry stays frozen at its
        session-create value, byte-identical to the old behavior.

        ``keep`` (the wire's optional ``keep`` field) is handed to a stream
        layout's ``encode_source`` as ``keep=`` (the layout parses it; see
        ``StreamLayout.keep_mask``). Absent, the encode call is unchanged.
        ``grow`` (the wire's optional ``grow`` field) reaches it the same
        way, as ``grow=``, and ``latent`` (``{stream: [C, L]}``, the
        streams given as latents) as ``latent=``: refused (RuntimeError,
        before anything moves) unless the layout takes it
        (``Capabilities.swap_latent``) and every stream index is the
        layout's. The layout checks the rest (length, dtype, conflicts with
        ``keep``). After the encode a layout's ``carried_latent``
        is asked once: a tensor at the new stacked length becomes the
        cached latent the runner renders until the first new slot lands
        (instead of nothing).

        In-flight pipeline slots were initialised from the old anchor
        and finish on it; what emerges from them is a cover of the
        PREVIOUS source. Unlike a prompt swap (where the old bundle
        emerging for a few ticks is a soft transition) that audio does
        not belong in the new buffer at all, so ``_generate`` discards
        those latents as they emerge and the cached latent is dropped
        here: the runner then has nothing to render until the first
        new-anchor slot completes, and the client keeps playing the
        source it was just handed. At ``sa3_denoise`` = 1.0 slot init is
        pure noise and the anchor only re-enters when denoise drops
        below 1 (or via x0_target), matching create-time semantics.
        """
        if self._source_encoder is None:
            raise RuntimeError(
                "SA3Backend was constructed without a source_encoder; "
                "handle_swap_source requires the from_context assembly"
            )
        if duration_s is not None and self._resizer is None:
            raise RuntimeError(
                "SA3Backend was constructed without a resizer; "
                "swap-resize requires the from_context assembly"
            )
        if latent is not None:
            if not self._layout_takes_latent():
                raise RuntimeError(
                    "this model takes no latent in a swap; send the streams "
                    "as audio"
                )
            n = int(self._layout.n_streams)
            bad = sorted(k for k in latent if not 0 <= int(k) < n)
            if bad:
                raise ValueError(
                    f"swap latent names stream(s) {bad}; this session has "
                    f"streams 0..{n - 1}"
                )
        # Only a stream layout's own encode_source reads channels past
        # the first two (the raw upload, e.g. one stereo pair per
        # stream); everything else encodes the stereo source as before.
        if (self._layout is None or self._layout.encode_source is None) and (
            int(waveform.shape[0]) > 2
        ):
            waveform = waveform[:2]
        new_geom = None
        dropped_mirror = False
        degraded_to_eager = False
        # A RESIZE holds the D5 conditioner lock across its whole span —
        # captures, encode AND publish — where handle_set_prompt holds it
        # for the captures alone. Both extra reasons are about a
        # handle_set_prompt racing this on the command thread:
        #   * its capture must not read _duration_s and _cond from
        #     opposite sides of the change, which would trip its own
        #     latent_frames guard on a perfectly ordinary prompt swap;
        #   * a prompt swap that published INTO the gap would be silently
        #     reverted by the captures this resize already took against
        #     the pre-swap _tags_a.
        # Lock order is conditioner -> control, the only nesting in this
        # class (handle_set_prompt takes them strictly one after the
        # other). A PLAIN swap enters neither and stays byte-identical to
        # the pre-resize path.
        with ExitStack() as resize_guard:
            if duration_s is not None:
                resize_guard.enter_context(self._conditioner_lock)
                t0 = time.perf_counter()
                d, cond, cond_b, dit, sched_factory = self._resizer(
                    float(duration_s), self._tags_a or "",
                    self._tags_b, self._steps,
                )
                # make_dit took a hold if it handed out the eager module;
                # a resize that does not publish it gives that hold back.
                # A DiT the resize does not publish is never the session's:
                # it is ended here too (a published one is ended when it is
                # replaced, or at close).
                new_dit_hold = {
                    "open": self._dit_eager is not None and dit is self._dit_eager,
                    "unpublished": dit is not self._dit_accel,
                }

                def _drop_unpublished_hold(_h=new_dit_hold, _dit=dit):
                    if _h["open"]:
                        _h["open"] = False
                        self._torch_dit.release()
                    if _h["unpublished"]:
                        _h["unpublished"] = False
                        self._release_session_dit(_dit)

                resize_guard.callback(_drop_unpublished_hold)
                resize_ms = (time.perf_counter() - t0) * 1000
                if int(cond.latent_frames) == int(self._cond.latent_frames):
                    # The request lands on the geometry we already have
                    # (clamped to the same window, or within one latent
                    # frame): keep the session exactly as-is — including
                    # _duration_s — and take the cheap re-anchor path
                    # below. The fresh captures are dropped; publishing
                    # them would only churn the cond epoch for a no-op.
                    logger.info(
                        "sa3_swap_resize_noop requested_s={:.1f} "
                        "playable_s={:.1f}",
                        float(duration_s), self._playable_s,
                    )
                else:
                    new_geom = {
                        "duration_s": d, "cond": cond, "cond_b": cond_b,
                        "dit": dit, "sched_factory": sched_factory,
                    }
                    logger.info(
                        "sa3_swap_resize requested_s={:.1f} duration_s={:.1f} "
                        "latent_frames={}->{} rebuild_ms={:.1f}",
                        float(duration_s), d, int(self._cond.latent_frames),
                        int(cond.latent_frames), resize_ms,
                    )

            # Read unlocked: audio_sample_size is invariant for a given
            # geometry (handle_set_prompt's guard enforces exactly that),
            # and a resize can't be racing us — either we hold the
            # conditioner lock above, or no geometry change is in play.
            sample_size = int(
                (new_geom["cond"] if new_geom else self._cond).audio_sample_size
            )
            t0 = time.perf_counter()
            # Encode BEFORE publishing any geometry: if this raises, the
            # session keeps its previous consistent state end to end (the
            # session layer publishes SwapFailed and nothing moved). The
            # resizer is pure, so there is nothing of the new geometry to
            # roll back here.
            enc_kw = {}
            if keep is not None:
                enc_kw["keep"] = keep
            if grow is not None:
                enc_kw["grow"] = grow
            if latent is not None:
                enc_kw["latent"] = latent
            latent_bct = self._source_encoder(
                waveform, sample_rate, sample_size, **enc_kw,
            )
            encode_ms = (time.perf_counter() - t0) * 1000
            latent_btc = latent_bct.movedim(1, 2).contiguous()
            # The layout's carried latent (asked once per swap, it clears
            # itself): the latent the session already had, at the swap's
            # stacked length. Accepted only at the geometry this swap
            # publishes; anything else keeps today's nothing-to-render.
            carried_btc = None
            carried_hook = getattr(self._layout, "carried_latent", None)
            if callable(carried_hook):
                carried = carried_hook()
                want = int(
                    (new_geom["cond"] if new_geom else self._cond).latent_frames
                )
                if (
                    isinstance(carried, torch.Tensor)
                    and carried.dim() == 3
                    and int(carried.shape[0]) == 1
                    and int(carried.shape[-1]) == want
                    and int(carried.shape[1]) == int(latent_bct.shape[1])
                ):
                    carried_btc = carried.movedim(1, 2).contiguous()
                elif carried is not None:
                    logger.warning(
                        "sa3_swap_grow_carried_dropped shape={} want_frames={}",
                        tuple(getattr(carried, "shape", ())), want,
                    )
            # Publish atomically w.r.t. the command thread's conditioning
            # swaps (same lock discipline as handle_set_prompt); the runner
            # reads the anchor on its own thread, which is also the thread
            # calling this hook.
            with self._control_lock:
                if new_geom is not None:
                    self._cond = new_geom["cond"]
                    self._cond_b = (
                        new_geom["cond_b"] if new_geom["cond_b"] is not None
                        else new_geom["cond"]
                    )
                    if self._extension_runtime is not None:
                        # The resizer rebuilt the captures from the prompt
                        # alone; an extension may condition on the source,
                        # so decorate them against the NEW anchor before
                        # they are published.
                        view = self._source_view(
                            latent_bct=latent_bct,
                            audio=(int(sample_rate), waveform),
                        )
                        old_a, old_b = self._cond, self._cond_b
                        self._cond = self._decorate(
                            old_a, view, text=self._tags_a,
                        )
                        self._cond_b = (
                            self._cond if old_b is old_a
                            else self._decorate(
                                old_b, view, text=self._tags_b,
                            )
                        )
                    self._active_bundle = self._blend_bundles(self._blend)
                    self._schedule_builder_factory = new_geom["sched_factory"]
                    # New window, new (possibly eager-fallback) DiT: publish
                    # both the accelerated reference and the live one, then
                    # let the D6a sync below re-assert the LoRA-active eager
                    # preference. The refit mirror wrapped the OLD engine —
                    # it cannot survive a geometry change; dropping it
                    # degrades LoRA to the eager-DiT swap (weights still
                    # live on the shared torch modules via the manager).
                    # The outgoing wrapper is released by refcount: nothing
                    # else holds it once the pipeline below is rebuilt, and
                    # its TRT execution context + device buffers go with it.
                    degraded_to_eager = (
                        self._dit_eager is not None
                        and new_geom["dit"] is self._dit_eager
                        and self._dit_accel is not self._dit_eager
                    )
                    old_dit = self._dit_accel
                    self._dit_accel = new_geom["dit"]
                    self.adapter.dit = new_geom["dit"]
                    # The new DiT is live: its hold (if it is the eager
                    # module) is now the session's, and the old one's goes.
                    old_held = self._holds_torch_dit
                    self._holds_torch_dit = new_dit_hold["open"]
                    new_dit_hold["open"] = False
                    new_dit_hold["unpublished"] = False
                    if old_held:
                        self._torch_dit.release()
                    # The outgoing DiT is no longer the session's: end it.
                    if old_dit is not new_geom["dit"]:
                        self._release_session_dit(old_dit)
                    if self._refit_mirror is not None:
                        self._refit_mirror = None
                        dropped_mirror = True
                    window_s = self._cond.audio_sample_size / SA3_SAMPLE_RATE
                    # Commit the new geometry LAST-ish, and only here:
                    # _duration_s and _cond move together under one lock,
                    # so a prompt rebuild can never capture at a duration
                    # the live cond doesn't match.
                    self._duration_s = new_geom["duration_s"]
                    self._playable_s = min(self._duration_s, window_s)
                    # Emerged-generation labeling, as in handle_set_prompt:
                    # the resized bundle gets the next cond epoch.
                    self._cond_epoch += 1
                    self._cond_history.append(
                        (self._cond.cond_bundle, self._cond_epoch, self._tags_a),
                    )
                    del self._cond_history[:-4]
                    # Old-geometry render cache cannot be sliced into the
                    # new window.
                    self._rendered_for = None
                    self._rendered_48k = None
                    self._rendered_streams = None
                    # Rebuild the ring at the new schedule/geometry — this
                    # also structurally drops every in-flight old-geometry
                    # slot (their latents have the wrong shape for the new
                    # window and must never emerge).
                    self.pipeline = self._build_pipeline(self._steps)
                self._source_latent_btc = latent_btc
                # The waveform is retained alongside the latent so an
                # extension's next re-decoration sees a source view whose two
                # halves describe the same audio. Dropping it here would leave
                # the previous upload's waveform paired with the new anchor.
                self._source_waveform = waveform
                self._source_sample_rate = int(sample_rate)
                self._latent_history.clear()
                if new_geom is None and self._extension_runtime is not None:
                    # Same geometry, new source: an extension may condition
                    # on the source, so re-decorate against the new anchor.
                    # Rebuilding both captures (rather than editing their
                    # bundles) is what keeps in-flight slots finishing on the
                    # conditioning they were submitted with. (The resize
                    # branch above already did this for its fresh captures
                    # and bumped the epoch.)
                    view = self._source_view(
                        latent_bct=latent_bct, audio=(int(sample_rate), waveform),
                    )
                    old_a, old_b = self._cond, self._cond_b
                    self._cond = self._decorate(old_a, view, text=self._tags_a)
                    self._cond_b = (
                        self._cond if old_b is old_a
                        else self._decorate(old_b, view, text=self._tags_b)
                    )
                    self._active_bundle = self._blend_bundles(self._blend)
                    self._cond_epoch += 1
                    self._cond_history.append(
                        (self._cond.cond_bundle, self._cond_epoch, self._tags_a),
                    )
                    del self._cond_history[:-4]
                # The cached latent is a cover of the old source. Rendering it
                # at the new source's playhead (gap-fill, DiT-pause reuse)
                # would play the previous song over the new one until the
                # first new-anchor slot emerges; without it the runner writes
                # nothing and the client plays the swapped-in source instead.
                # A layout's carried latent IS this session's own song at
                # the new geometry, so it is rendered until the first new
                # slot lands.
                self._last_result_latent = carried_btc
                self._current_result = None
                if carried_btc is not None:
                    self._rendered_for = None
            if new_geom is not None:
                # Re-assert the D6a preference against the NEW accelerated
                # DiT (LoRA active -> eager module, which is size-agnostic).
                # Still under the conditioner lock, so the adapter's DiT
                # can't be read half-swapped by a LoRA rendezvous.
                self._sync_dit_for_lora()

        if grow is not None or carried_btc is not None:
            logger.info(
                "sa3_swap_grow carried={} latent_frames={}",
                int(carried_btc is not None), int(self._cond.latent_frames),
            )
        if dropped_mirror:
            logger.warning(
                "sa3_refit_mirror_dropped reason=swap_resize (LoRA falls "
                "back to the eager-DiT swap for the rest of the session)"
            )
        if degraded_to_eager:
            # No built engine covers the new latent window, so make_dit
            # handed back the eager module (~5x slower per step). The
            # session runs degraded from here; without this line the only
            # trace is an INFO deep inside make_dit, and "the pod got slow
            # after a swap" is unanswerable from the logs.
            logger.warning(
                "sa3_dit_deaccelerated reason=swap_resize duration_s={:.1f} "
                "latent_frames={} (no TRT engine covers the resized window; "
                "the session falls back to the eager DiT)",
                self._duration_s, int(self._cond.latent_frames),
            )
        logger.info(
            "sa3_source_swapped samples={} sample_rate={} encode_ms={:.1f}"
            " resized={}",
            int(waveform.shape[-1]), int(sample_rate), encode_ms,
            new_geom is not None,
        )
        if new_geom is None:
            return None
        playable_44k = min(
            int(round(self._playable_s * SA3_SAMPLE_RATE)),
            int(self._cond.audio_sample_size),
        )
        return delivered_samples(playable_44k)

    def handle_set_prompt_blend(self, value: float) -> None:
        """Crossfade the live conditioning between the A and B captures
        (the session's ``set_prompt_blend`` backend hook). Per-token
        slerp of the T5Gemma cross-attn conditioning — cheap tensor
        math on the command thread, then one GIL-atomic bundle swap;
        in-flight slots finish on their submitted bundle.
        """
        v = max(0.0, min(1.0, float(value)))
        # Blend under the lock: _blend_bundles reads _cond/_cond_b, which a
        # concurrent handle_set_prompt swaps under this same lock. Computing
        # it here (rather than before acquiring) keeps blend and prompt-swap
        # correct even if they ever run off different threads. _control_lock
        # is non-reentrant and _blend_bundles never re-acquires it.
        with self._control_lock:
            self._blend = v
            self._active_bundle = self._blend_bundles(v)

    def _blend_bundles(self, v: float) -> dict:
        """The active cond bundle for blend value ``v``: A verbatim at
        0, B verbatim at 1 (endpoint identity keeps the TRT wrapper's
        id()-keyed staging cache warm on the common path), otherwise a
        NEW dict with the cross-attn conditioning slerped and the token
        masks unioned. Slerp runs in float32 (norm math degrades in
        bf16). Its linear fallback fires only where a side is truly
        zero; SA3 medium pads with a LEARNED vector (model_config.json
        padding_mode "learned", norm 0.48), so pad positions are slerped
        like any token, and the stock DiT attends pad positions anyway
        (the vendor dit.py :414 discards the cond mask), so the unioned
        mask does not gate them there.

        Everything else (padding_mask, cfg/apg scalars, local_add_cond)
        comes from A: both captures share the session's fixed duration,
        which is what those encode.
        """
        a = self._cond.cond_bundle
        b = self._cond_b.cond_bundle
        if b is a or v <= 0.001:
            return a
        if v >= 0.999:
            return b
        hook = getattr(self._extension_runtime, "blend_conditioning", None)
        if hook is not None:
            try:
                out = hook(a, b, v)
            except Exception as exc:
                if not getattr(self, "_blend_hook_warned", False):
                    self._blend_hook_warned = True
                    logger.warning(
                        "sa3_blend_conditioning_failed error={!r}; falling "
                        "back to the core slerp", exc,
                    )
                out = None
            if out is not None:
                return dict(out)
        ca, cb = a["cross_attn_cond"], b["cross_attn_cond"]
        if ca.shape != cb.shape:
            # Both captures are max-length-padded by the conditioner;
            # a shape mismatch means the captures disagree about more
            # than token content — refuse rather than mis-blend.
            raise ValueError(
                f"sa3 prompt blend shape mismatch: A {tuple(ca.shape)} "
                f"vs B {tuple(cb.shape)}"
            )
        blended = dict(a)
        blended["cross_attn_cond"] = slerp(
            ca.float(), cb.float(), v,
        ).to(ca.dtype)
        blended["cross_attn_mask"] = torch.maximum(
            a["cross_attn_mask"], b["cross_attn_mask"],
        )
        return blended

    # ---- produce hooks ---------------------------------------------------------

    def _preservation_strength(self, raw, scalar):
        """Cached CPU [1,T,1] envelope, aligned to playable time, not padding.

        The shared pipeline uploads only on a real change. Keeping validation
        and interpolation on CPU avoids a GPU sync on every params tick.
        """
        try:
            curve = parse_preservation_curve(raw)
        except ValueError:
            curve = getattr(self, "_preservation_valid", None)
        self._preservation_valid = curve
        if curve is None or self._source_latent_btc is None:
            return scalar
        frames = self._source_latent_btc.shape[1]
        duration = self.playable_duration_s()
        key = (curve, scalar, frames, duration)
        if key != getattr(self, "_preservation_cache_key", None):
            positions = torch.arange(frames, dtype=torch.float32) / SA3_LATENT_RATE_HZ
            phase = positions / duration * len(curve)
            lo = phase.floor().long()
            weight = phase - lo
            samples = torch.tensor(curve, dtype=torch.float32)
            envelope = samples[lo % len(curve)] * (1 - weight) + samples[(lo + 1) % len(curve)] * weight
            # Duration conditioning adds a model-only tail. Do not stretch
            # the drawn curve into it or wrap source edits through it.
            envelope = torch.where(positions < duration, envelope, 0.0)
            self._preservation_cache = envelope.clamp_min(scalar).view(1, frames, 1)
            self._preservation_cache_key = key
        return self._preservation_cache

    def _prepare_tick(self, knobs: dict, ctx: TickContext) -> dict:
        # Schedule warp: hot-applied, but cache-coupled — the pipeline
        # caches schedules per denoise value, so a changed alpha must
        # invalidate or already-seen denoise values keep the old warp.
        shift = float(knobs.get("sa3_shift", 1.0))
        if abs(shift - float(self.adapter.shift_alpha)) > 1e-3:
            # Atomic w.r.t. a concurrent prompt swap, which also retargets
            # the schedule builder + invalidates this cache.
            with self._control_lock:
                self.adapter.shift_alpha = shift
                self.pipeline.invalidate_schedule_cache()

        # Per-LoRA live strength (the ACE per-tick convention): iterate
        # the catalog so the active set can change at runtime; strength
        # only flows for ENABLED entries, gated by the shared 0.02
        # slider-delta threshold. Eager mode applies inline (a buffer
        # write, no recompute). Refit-mirror mode instead applies the
        # deltas rebuild_imminent stashed THIS tick, after the runner
        # pre-covered — the D6b.5 route: never a refit unannounced.
        if self._use_lora and self._lora_mgr is not None:
            if self._refit_mirror is not None:
                self._apply_pending_lora_strengths()
            else:
                for desc in self._lora_mgr.list_loras():
                    if desc.state != "enabled":
                        continue
                    try:
                        lora_str = float(
                            knobs.get(f"lora_str_{desc.id}", desc.strength),
                        )
                    except (TypeError, ValueError):
                        continue
                    if abs(lora_str - desc.strength) > 0.02:
                        self.set_lora_strength(desc.id, lora_str)

        self._apply_extension_controls(knobs)

        # Source-lock strength rides the shared override so a strength
        # bump engages the blend on in-flight slots submitted while it
        # was 0 — the ACE runner's exact per-tick convention.
        x0_str = float(knobs.get("x0_target", 0.0))
        preservation = self._preservation_strength(knobs.get("sa3_preservation_curve"), x0_str)
        if self._source_latent_btc is not None:
            self.pipeline.set_shared_curve("x0_target_strength", preservation)

        try:
            fb_depth_raw = float(knobs.get("feedback_depth", 1.0))
        except (TypeError, ValueError):
            fb_depth_raw = 1.0
        return {
            "denoise": float(knobs.get("sa3_denoise", 1.0)),
            "seed": int(knobs.get("seed", self._default_seed)),
            "steps": int(knobs.get("steps_override", self._steps)),
            "shift": shift,
            "x0_target": x0_str,
            "preservation_strength": preservation,
            "feedback": float(knobs.get("feedback", 0.0)),
            "feedback_depth": max(
                1, min(MAX_FEEDBACK_DEPTH, int(round(fb_depth_raw))),
            ),
        }

    def _generate(self, prep: dict):
        self._submit(prep)
        latent = self._tick_pipeline()  # engine-layout [1, T, 256] | None
        if latent is not None:
            # The request this latent was generated from (valid only
            # right after a finishing tick — see StreamPipeline).
            req = getattr(self.pipeline, "last_finished_request", None)
            # A slot submitted before a source swap was initialised from
            # the old anchor and its latent is a cover of the previous
            # source; it must not be rendered into the new one. Every
            # request carries the anchor object it was built against as
            # x0_target, so identity against the live anchor is the test
            # (handle_swap_source replaces the object).
            if req is not None and req.x0_target is not self._source_latent_btc:
                logger.info("sa3_gen_discarded reason=source_swapped")
                return None
            self._emerged_request = req
        return latent

    def _submit(self, prep: dict) -> None:
        """Submit one :class:`SlotRequest` for ``prep`` (the output of
        :meth:`_prepare_tick`): the ring's per-tick request and a one-shot
        version's are this same request."""
        from acestep.engine.stream import SlotRequest

        if prep["steps"] != self._steps:
            # Step-count change: schedules are (steps+1,)-shaped, so
            # the ring buffer rebuilds — the SA3 analog of ACE's
            # rebuild-signature stall, pre-covered via rebuild_imminent.
            self._steps = prep["steps"]
            self.pipeline = self._build_pipeline(self._steps)

        # Feedback delay-tap (the ACE mechanic, verbatim): blend the
        # tapped past latent into the source anchor at slot init. If
        # history is shorter than the requested depth (early ticks),
        # fall back to the oldest available tap rather than disabling
        # feedback. Audible only at sa3_denoise < 1 — at 1.0 slot init
        # is pure noise and source_latents never enters.
        source = self._source_latent_btc
        if (
            prep["feedback"] > 0.0
            and self._latent_history
            and source is not None
        ):
            tap_idx = min(
                prep["feedback_depth"] - 1, len(self._latent_history) - 1,
            )
            fb_latent = self._latent_history[tap_idx]
            method = (
                getattr(self.state, "interp_feedback", "slerp")
                if self.state is not None else "slerp"
            )
            source = INTERPOLATIONS[method](
                source, fb_latent, prep["feedback"],
            )

        # Snapshot the conditioning a prompt swap publishes atomically
        # (active bundle + its latent geometry) so this request can't pair
        # a new bundle with stale frames mid-swap. submit()/tick() below
        # run lock-free.
        with self._control_lock:
            aux_cond = self._active_bundle
            latent_frames = self._cond.latent_frames

        self.pipeline.submit(SlotRequest(
            seed=prep["seed"],
            denoise=prep["denoise"],
            source_latents=source,
            # The morph target stays the clean anchor (not the
            # feedback-blended source), matching ACE: x0_target is a
            # source LOCK, feedback is deliberately upstream of it.
            # Attached whenever an anchor exists so a strength bump via
            # the shared override engages on in-flight slots; the
            # request field carries the live value so a fresh pipeline
            # (steps rebuild) is correct before the next prepare
            # re-establishes the shared override.
            x0_target=self._source_latent_btc,
            x0_target_strength=prep["preservation_strength"],
            aux_cond=aux_cond,
            latent_frames=latent_frames,
            # Deterministic pingpong: identical requests must replay the
            # same trajectory or advancing windows splice different
            # realizations (incoherent audio). See SlotRequest.
            sde_noise_seeded=True,
        ))

    def _tick_pipeline(self):
        """One :meth:`StreamPipeline.tick` (engine-layout ``[1, T, 256]``
        when a slot finished, else None)."""
        # With LoRAs active, wrap the tick in parametrize.cached():
        # without it, every weight ACCESS recomputes W + scaled delta,
        # and the measured overhead is +49% per step at 1 LoRA / +114%
        # at 3; under cached() each parametrized weight is computed once
        # per tick and the 3-LoRA overhead collapses to ~+15% (Phase 0.5
        # entry benchmark — this wrap is a requirement, not a tweak).
        # The cache is scoped to this context and strength changes only
        # land between ticks, so it can never serve a stale weight.
        if self._lora_mgr is not None and self._lora_mgr.has_active_loras:
            import torch.nn.utils.parametrize as parametrize

            with parametrize.cached():
                return self.pipeline.tick()
        return self.pipeline.tick()

    def _cond_meta_for(self, bundle) -> tuple:
        """(epoch, tags) for a request's aux_cond, by identity."""
        # Snapshot under the lock: a concurrent prompt swap does a
        # non-atomic append + truncate on this list.
        with self._control_lock:
            history = tuple(self._cond_history)
        for b, epoch, tags in history:
            if b is bundle:
                return epoch, tags
        return None, None

    def _after_produce(self, prep: dict, result_latent, is_fresh: bool) -> None:
        self.last_denoise = prep["denoise"]
        self._last_prep = prep
        if is_fresh:
            # appendleft so latent_history[0] is the most recent;
            # tap_idx = depth-1 reads "N ticks back" (ACE convention).
            self._latent_history.appendleft(result_latent.detach().clone())
            # Pin the decode RNG to the seed of the request that produced
            # this latent (the emerged request survives DiT-pause "reuse"
            # ticks, so the pairing holds there too). prep carries the
            # same int in production; it covers non-int request seeds.
            req_seed = getattr(self._emerged_request, "seed", None)
            self._decode_seed = (
                int(req_seed) if isinstance(req_seed, int)
                else int(prep["seed"])
            )
        if not is_fresh or self.state is None:
            return
        req = self._emerged_request
        if req is None:
            return
        # Stamp the EMERGED request's params (what this latent was
        # actually generated with) before the runner renders + publishes
        # this tick's slice, so the accompanying params echo describes
        # the audio it rides with. The plain knob keys stamped by
        # on_fresh_generation reflect prepare-time values instead (the
        # ACE-shaped convention) and stay as-is.
        epoch, tags = self._cond_meta_for(req.aux_cond)
        p = self.state.params
        p["gen_sa3_denoise"] = round(float(req.denoise), 4)
        if req.seed is not None and not isinstance(req.seed, list):
            p["gen_seed"] = int(req.seed)
        p["gen_cond_epoch"] = epoch
        p["gen_prompt"] = tags
        marker = (p["gen_sa3_denoise"], epoch)
        if marker != self._emerged_marker:
            self._emerged_marker = marker
            logger.info(
                "sa3_gen_emerged denoise={} cond_epoch={} tags={!r}",
                p["gen_sa3_denoise"], epoch, tags,
            )

    # ---- rendering -------------------------------------------------------------

    def _stream_slices(self, latent_bct: torch.Tensor) -> list:
        """SA3-native per-stream views ``[1, C, L]`` of a stacked latent."""
        n = self._n_streams
        total = int(latent_bct.shape[-1])
        if total % n:
            raise ValueError(
                f"stacked latent length {total} is not a multiple of "
                f"n_streams={n}"
            )
        L = total // n
        return [latent_bct[..., i * L:(i + 1) * L] for i in range(n)]

    def _mix_streams(self, streams):
        """``[n, N, C]`` per-stream audio -> ``[N, C]`` via the layout's
        mix (default: sum), clamped to the delivery range. A layout that
        delivers streams gets them side by side instead: ``[N, n * C]``,
        stream ``k`` at channels ``[k * C, (k + 1) * C)``."""
        if self._layout.deliver_streams:
            n, N, C = streams.shape
            out = np.concatenate(list(streams), axis=1).astype(
                np.float32, copy=False,
            )
            expected = (N, n * C)
        else:
            mix = self._layout.mix
            out = mix(streams) if mix is not None else streams.sum(axis=0)
            out = np.asarray(out, dtype=np.float32)
            expected = streams.shape[1:]
        if out.shape != expected:
            raise ValueError(
                f"stream mix returned {out.shape}, expected {expected}"
            )
        return np.clip(out, -1.0, 1.0)

    def delivery_channels(self) -> int:
        """Channel count of the delivered audio: one stereo pair, or one
        pair per stream when the layout delivers streams side by side."""
        if self._layout is not None and self._layout.deliver_streams:
            return int(self._layout.n_streams) * 2
        return 2

    def source_delivered(self) -> bool:
        """Whether the client plays the uploaded source until renders
        replace it. False under a layout that delivers its streams side
        by side or declares ``source_delivered = False``: the upload is
        the model's input only and the client buffer starts silent."""
        layout = self._layout
        if layout is None:
            return True
        return not layout.deliver_streams and bool(layout.source_delivered)

    def _stream_render(self, index: int, part: torch.Tensor):
        """The layout's own whole-window render of stream ``index``
        (``StreamLayout.render_stream``) as float32 ``[N, C]``, or None
        when the layout has none and the stream is decoded as usual."""
        hook = self._layout.render_stream if self._layout is not None else None
        if hook is None:
            return None
        audio = hook(index, part)
        if audio is None:
            return None
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 2:
            raise ValueError(
                f"render_stream({index}) returned shape {audio.shape}, "
                "expected [N, channels]"
            )
        return audio

    def _rendered_stream_audio(self, latent_btc: torch.Tensor):
        """Per-stream full decode + delivery resample ``[n, N, C]``,
        cached per latent identity (a re-mix is then just a sum)."""
        if self._rendered_for is latent_btc and self._rendered_streams is not None:
            return self._rendered_streams
        import torchaudio

        t0 = time.perf_counter()
        streams = []
        for i, part in enumerate(self._stream_slices(latent_btc.movedim(1, 2))):
            own_audio = self._stream_render(i, part)
            if own_audio is not None:
                streams.append(np.clip(own_audio, -1.0, 1.0))
                continue
            audio_ct = self.codec.decode_full(part, decode_seed=self._decode_seed)
            audio_48 = torchaudio.functional.resample(
                audio_ct.float(), SA3_SAMPLE_RATE, DELIVERY_SAMPLE_RATE,
            )
            streams.append(audio_48.clamp(-1, 1).cpu().numpy().T)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.last_dec_ms += (time.perf_counter() - t0) * 1000
        if len({a.shape for a in streams}) != 1:
            raise ValueError(
                "per-stream renders differ in shape: "
                f"{[a.shape for a in streams]} (render_stream must return "
                "the stream's full-decode length at the delivery rate)"
            )
        self._rendered_streams = np.stack(streams).astype(np.float32, copy=False)
        self._rendered_for = latent_btc
        return self._rendered_streams

    def _rendered_audio(self, latent_btc: torch.Tensor):
        """Full decode + delivery resample, cached per latent identity."""
        if self._layout is not None:
            return self._mix_streams(self._rendered_stream_audio(latent_btc))
        if self._rendered_for is latent_btc and self._rendered_48k is not None:
            return self._rendered_48k
        import torchaudio

        t0 = time.perf_counter()
        audio_ct = self.codec.decode_full(
            latent_btc.movedim(1, 2), decode_seed=self._decode_seed,
        )
        # The decode boundary (round_3 decision 2): one whole-window
        # resample per generation, so window slices share one filter
        # pass and seams can't come from per-slice resampling.
        audio_48 = torchaudio.functional.resample(
            audio_ct.float(), SA3_SAMPLE_RATE, DELIVERY_SAMPLE_RATE,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.last_dec_ms += (time.perf_counter() - t0) * 1000
        self._rendered_48k = audio_48.clamp(-1, 1).cpu().numpy().T  # [N, C]
        self._rendered_for = latent_btc
        return self._rendered_48k

    def render_window(self, t_start_s: float):
        decode_src = (
            self._current_result if self._current_result is not None
            else self._last_result_latent
        )
        if decode_src is None:
            return None
        if self._windowed_codec:
            return self._render_window_via_codec(decode_src, t_start_s)
        audio = self._rendered_audio(decode_src)
        n = int(round(self.vae_window * DELIVERY_SAMPLE_RATE))
        start = int(round(t_start_s * DELIVERY_SAMPLE_RATE))
        start = max(0, min(start, max(0, audio.shape[0] - n)))
        return AudioChunk(pcm=audio[start:start + n], start_sample=start)

    def _render_window_via_codec(self, latent_btc: torch.Tensor, t_start_s: float):
        """Windowed-codec render (SAME-L / medium): decode ONLY a small
        latent window around the target, then resample that window.

        44.1k↔48k bookkeeping uses the exact 147:160 ratio. The decode
        request carries a 588-sample (= 640 at 48 k) guard margin on
        each side so the resampler's filter edges land outside the kept
        slice; the runner's 25 ms crossfade against the live buffer
        covers the (deterministic) window seams, exactly as it does for
        ACE's windowed VAE decode.
        """
        import torchaudio

        n48 = int(round(self.vae_window * DELIVERY_SAMPLE_RATE))
        dur48 = int(round((self.playable_duration_s() or 0.0) * DELIVERY_SAMPLE_RATE))
        start48 = clamp_window_start(
            int(round(t_start_s * DELIVERY_SAMPLE_RATE)), n48, dur48,
        )
        lo44, total44, lead48 = window_decode_span(start48, n48)

        if self._layout is not None:
            return self._render_stream_windows(
                latent_btc, start48, n48, lo44, lead48, total44,
            )

        t0 = time.perf_counter()
        audio_ct = self.codec.decode_window(
            latent_btc.movedim(1, 2), lo44, total44,
        )
        audio48 = torchaudio.functional.resample(
            audio_ct.float(), SA3_SAMPLE_RATE, DELIVERY_SAMPLE_RATE,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.last_dec_ms += (time.perf_counter() - t0) * 1000

        pcm48 = audio48[:, lead48:lead48 + n48]
        if pcm48.shape[-1] < n48:
            pcm48 = torch.nn.functional.pad(pcm48, (0, n48 - pcm48.shape[-1]))
        pcm = pcm48.clamp(-1, 1).cpu().numpy().T  # [N, C]
        return AudioChunk(pcm=pcm, start_sample=start48)

    def _render_stream_windows(self, latent_btc, start48, n48, lo44, lead48, total44):
        """:meth:`_render_window_via_codec` under a stream layout: the same
        window geometry, decoded once PER STREAM (a decoder's receptive
        field must never straddle a stream boundary), then mixed."""
        t0 = time.perf_counter()
        streams = self._render_stream_audio(
            latent_btc, lo44, total44, start48=start48, n48=n48, lead48=lead48,
            decode_seed=self._decode_seed,
        )
        streams = streams.cpu().numpy()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.last_dec_ms += (time.perf_counter() - t0) * 1000
        pcm = self._mix_streams(streams.astype(np.float32, copy=False))
        return AudioChunk(pcm=pcm, start_sample=start48)

    def _render_stream_audio(
        self, latent_btc: torch.Tensor, start44: int, n44: int, *,
        start48: int, n48: int, lead48: int = 0, streams=None,
        decode_seed=None, context_sec=None,
    ) -> torch.Tensor:
        """THE per-stream audio producer of a stacked latent: the ring's
        window (``render_window``) and a one-shot version (the whole song)
        are both this call. Returns float32 ``[S, n48, C]`` in [-1, 1] at
        the delivery rate, one row per stream of ``streams`` (default all).

        A stream the layout renders itself (``render_stream``, a held take)
        is that render's ``[start48, start48 + n48)``. Every other stream is
        ``codec.decode_window(part, start44, n44)`` at 44.1 kHz (a codec
        without ``decode_window`` decodes the whole stream and crops),
        clamped, then ONE delivery resample for all of them, kept from
        ``lead48`` (the guard margin before ``start48``) for ``n48``.
        ``decode_seed`` pins the decode RNG of a codec that takes it.
        ``context_sec`` (the one-shot's windows) is handed to
        ``decode_window`` as its decode context per side; None (the ring,
        and the whole-song one-shot) calls it exactly as before."""
        import torchaudio

        parts = self._stream_slices(latent_btc.movedim(1, 2))
        window_kw = {} if context_sec is None else {"context_sec": float(context_sec)}
        index = tuple(range(len(parts))) if streams is None else tuple(streams)
        rows: list = [None] * len(index)
        decoded, decoded_at = [], []
        window = getattr(self.codec, "decode_window", None)
        for j, k in enumerate(index):
            own_audio = self._stream_render(k, parts[k])
            if own_audio is not None:
                pcm = own_audio[start48:start48 + n48]
                if pcm.shape[0] < n48:
                    pcm = np.pad(pcm, ((0, n48 - pcm.shape[0]), (0, 0)))
                rows[j] = torch.from_numpy(np.clip(pcm, -1.0, 1.0))
                continue
            if window is not None:
                audio_ct = window(parts[k], int(start44), int(n44), **window_kw)
            else:
                full = self.codec.decode_full(parts[k], decode_seed=decode_seed)
                audio_ct = full[:, int(start44):int(start44) + int(n44)]
            decoded.append(audio_ct.float().clamp(-1.0, 1.0))
            decoded_at.append(j)
        if decoded:
            audio48 = torchaudio.functional.resample(
                torch.stack(decoded), SA3_SAMPLE_RATE, DELIVERY_SAMPLE_RATE,
            )[..., lead48:lead48 + n48]
            if audio48.shape[-1] < n48:
                audio48 = torch.nn.functional.pad(
                    audio48, (0, n48 - audio48.shape[-1]),
                )
            audio48 = audio48.clamp(-1.0, 1.0).transpose(1, 2)    # [D, n48, C]
            for j, row in zip(decoded_at, audio48.unbind(0)):
                rows[j] = row
        device = next(
            (r.device for r in rows if r.device.type != "cpu"), torch.device("cpu"),
        )
        return torch.stack([r.to(device=device, dtype=torch.float32) for r in rows])

    def render_full(self):
        if self._current_result is None:
            return None
        return AudioChunk(
            pcm=self._rendered_audio(self._current_result), start_sample=0,
        )

    # ---- one-shot renders (Capabilities.oneshot) -------------------------------

    def _layout_render_decode(self):
        """The layout's ``render_decode`` (a value, or a no-argument
        callable read per request), or None without a layout or a value."""
        layout = self._layout
        value = getattr(layout, "render_decode", None) if layout is not None else None
        return value() if callable(value) else value

    def render_decode_mode(self) -> str:
        """The one-shot's decode: the layout's ``render_decode`` when it
        gives one, else the codec's (a codec whose engines cannot hold a
        whole song says "windows"), else "song". Anything else is refused
        loudly."""
        value = self._layout_render_decode()
        if value is None:
            value = getattr(self.codec, "render_decode", None)
        mode = "song" if value is None else str(value).strip().lower()
        if mode not in RENDER_DECODE_MODES:
            from acestep.streaming.oneshot import OneshotError

            raise OneshotError(
                f"render_decode must be one of {', '.join(RENDER_DECODE_MODES)}, "
                f"got {value!r}"
            )
        return mode

    def render_oneshot(self, request, *, store=None, emit=None):
        """Whole renders of a render-only session: per version, the ring's
        own generation (:meth:`_prepare_tick` + the ring's SlotRequest on a
        depth-1 StreamPipeline, ticked to completion), the ring's per-stream
        audio producer (:meth:`_render_stream_audio`) over the whole song,
        int16 at the delivery rate. ``request`` is an
        :class:`~acestep.streaming.oneshot.OneshotRequest`; returns an
        :class:`~acestep.streaming.oneshot.OneshotResult`. Each version's
        latent is kept in ``store`` (default the process store) by id.

        A redo (``request.redo``) re-denoises streams ``redo.streams`` of a
        held version, every other stream given from the held latent (the
        layout's ``hold_streams``), and returns those streams only
        (ascending), under a new id for the new version. The held version
        is kept version ``redo.id`` or the client's ``redo.latent`` (float16
        ``[n_streams, C, L]``). A stream whose ``redo.denoise`` is below 1.0
        is adjusted from its own held slice; that needs a layout whose
        ``hold_streams`` takes ``denoise``.

        ``request.return_latents``: every version's full latent comes back
        as float16 ``[V, n_streams, C, L]`` in ``latents``.

        ``emit`` (the session's bus publish) with :meth:`render_decode_mode`
        "windows" on a plain render: each version is denoised, then decoded
        in the ring's windows in song order (:meth:`_emit_oneshot_windows`),
        each window published as an :class:`OneshotSlice` as its streams
        land and the version closed by an :class:`OneshotDone`; the result
        then carries no PCM (``delivered``). A redo, or no ``emit``, takes
        the whole-song path, except where "windows" is the codec's own (no
        layout value): that is refused with an ``OneshotError``.

        Session-thread only (the runner's, or a render-only session's)."""
        from acestep.streaming.oneshot import KEPT, OneshotError, OneshotResult, to_int16

        store = KEPT if store is None else store
        layout = self._layout
        n = self._n_streams
        redo = request.redo
        held_latent = None    # SA3-native [1, C, n * L] (CPU or device)
        hold_kw = {}
        with self._control_lock:
            frames = int(self._cond.latent_frames)
        if redo is not None:
            if layout is None or getattr(layout, "hold_streams", None) is None:
                raise OneshotError("this session's model cannot redo a stream")
            for k in redo.streams:
                if not 0 <= int(k) < n:
                    raise OneshotError(
                        f"redo.stream must be in 0..{n - 1}, got {k}"
                    )
            if redo.latent is not None:
                held_latent = self._held_from_client(redo.latent, frames)
            else:
                kept = store.get(redo.id)
                if kept.n_streams != n or int(kept.latent.shape[-1]) != frames:
                    raise OneshotError(
                        f"kept version {redo.id!r} has another geometry "
                        f"({kept.n_streams} streams, {int(kept.latent.shape[-1])} "
                        f"frames; this session: {n}, {frames}): redo on a "
                        "session of the same length"
                    )
                held_latent = kept.latent
            per_stem = dict(zip((int(k) for k in redo.streams), redo.denoise))
            stem_denoise = tuple(float(per_stem.get(k, 0.0)) for k in range(n))
            held = tuple(1 if d < 1.0 else 0 for d in stem_denoise)
            if any(per_stem[k] < 1.0 for k in per_stem):
                try:
                    params = inspect.signature(layout.hold_streams).parameters
                except (TypeError, ValueError):
                    params = {}
                if "denoise" not in params:
                    raise OneshotError("this model cannot adjust a stem")
                hold_kw = {"denoise": stem_denoise}
        base = dict(self.read_knobs())
        base.update(request.knobs or {})
        seeds = tuple(int(s) for s in request.seeds)
        version_controls = (
            getattr(layout, "version_controls", None) if layout is not None else None
        )

        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        if emit is not None and redo is None and self.render_decode_mode() == "windows":
            return self._oneshot_windows(
                request, store, base, seeds, version_controls, frames, emit, sync,
            )
        if (
            self._layout_render_decode() is None
            and getattr(self.codec, "render_decode", None) == "windows"
        ):
            # The codec's engines cannot hold a whole song: the whole-song
            # path would decode it eagerly. Refused, never run.
            raise OneshotError(
                f"this session's codec ({type(self.codec).__name__}) decodes a "
                "one-shot only in windows, which needs the session's slice "
                "publisher (emit); the whole-song decode would run off the engine"
            )
        t0 = time.perf_counter()
        # Denoise = the ring: one SlotRequest per version on a depth-1
        # StreamPipeline, ticked to completion (the DiT is batch 1 under a
        # layout; batching was measured dead, 306 vs 2 x 146 ms).
        self._oneshot_pipeline_ready()
        latents = []          # engine layout [1, T, C] per version
        for seed in seeds:
            controls = dict(base)
            if version_controls is not None:
                controls.update(version_controls(int(seed)))
            controls["seed"] = float(seed)
            if redo is None:
                latents.append(self._oneshot_latent(controls))
                continue
            kept_dev = held_latent.to(
                device=self.adapter._device, dtype=self.adapter._dtype,
            )
            layout.hold_streams(kept_dev, held, **hold_kw)
            try:
                latents.append(self._oneshot_latent(controls))
            finally:
                layout.hold_streams(None, None)
        sync()
        t1 = time.perf_counter()
        dit_obj = self.adapter.dit
        describe = getattr(dit_obj, "describe", None)
        dit_label = describe() if callable(describe) else type(dit_obj).__name__

        # Decode = the ring's producer over the whole song: every stream (a
        # redo: its streams) of every version, at the delivery rate.
        streams = (
            tuple(sorted(int(k) for k in redo.streams))
            if redo is not None else tuple(range(n))
        )
        whole44 = (frames // n) * SA3_SAMPLES_PER_LATENT
        whole48 = -(-whole44 * DELIVERY_SAMPLE_RATE // SA3_SAMPLE_RATE)
        total = int(round(float(self.playable_duration_s() or 0.0) * DELIVERY_SAMPLE_RATE))
        if total <= 0 or total > whole48:
            total = whole48
        audio48 = torch.stack([
            self._render_stream_audio(
                lat, 0, whole44, start48=0, n48=total, streams=streams,
                decode_seed=int(seed),
            )
            for seed, lat in zip(seeds, latents)
        ])                                                         # [V, S, N, C]
        sync()
        t2 = time.perf_counter()

        # Interleave the channels on the device before the one copy to the
        # host: the CPU transpose of the int16 block (230 MB at 2:00, two
        # versions) was the pack time.
        pcm = to_int16(audio48.contiguous())                       # [V, S, N, C]
        ids = tuple(
            store.put(lat.movedim(1, 2), n_streams=n, seed=int(seed))
            for seed, lat in zip(seeds, latents)
        )
        all_latents = None
        if getattr(request, "return_latents", False):
            # [1, T, C] engine layout -> [n, C, L] per version, float16 CPU.
            all_latents = np.stack([
                torch.stack(self._stream_slices(lat.movedim(1, 2)), dim=0)[:, 0]
                .to(device="cpu", dtype=torch.float16).numpy()
                for lat in latents
            ])
        t3 = time.perf_counter()
        return OneshotResult(
            pcm=pcm,
            sample_rate=DELIVERY_SAMPLE_RATE,
            ids=ids,
            seeds=seeds,
            streams=streams,
            ms={
                "generate": round((t1 - t0) * 1000.0, 1),
                "decode": round((t2 - t1) * 1000.0, 1),
                "pack": round((t3 - t2) * 1000.0, 1),
            },
            seconds=total / DELIVERY_SAMPLE_RATE,
            redo_of=redo.id if redo is not None else None,
            dit=dit_label,
            latents=all_latents,
            latent_header={
                "n_streams": n,
                "channels": int(getattr(self.adapter, "latent_channels", 256)),
                "frames": frames // n,
                "seconds": total / DELIVERY_SAMPLE_RATE,
            },
        )

    def _oneshot_windows(
        self, request, store, base, seeds, version_controls, frames, emit, sync,
    ):
        """:meth:`render_oneshot` under ``render_decode`` "windows": per
        version, the ring's denoise, its kept id, then its windows
        (:meth:`_emit_oneshot_windows`) before the next version denoises.
        Returns an ``OneshotResult`` without PCM (``delivered``): every
        byte went out on ``emit``."""
        from acestep.streaming.oneshot import OneshotError, OneshotResult

        if getattr(self.codec, "decode_window", None) is None:
            raise OneshotError(
                "render_decode windows needs a windowed codec (decode_window); "
                f"this session's is {type(self.codec).__name__}"
            )
        n = self._n_streams
        mix = getattr(request, "mix", None)
        if mix is not None and len(mix) != n:
            raise OneshotError(f"mix has {len(mix)} weights, this session has {n} streams")
        whole44 = (frames // n) * SA3_SAMPLES_PER_LATENT
        whole48 = -(-whole44 * DELIVERY_SAMPLE_RATE // SA3_SAMPLE_RATE)
        total = int(round(float(self.playable_duration_s() or 0.0) * DELIVERY_SAMPLE_RATE))
        if total <= 0 or total > whole48:
            total = whole48
        header = {
            "n_streams": n,
            "channels": int(getattr(self.adapter, "latent_channels", 256)),
            "frames": frames // n,
            "seconds": total / DELIVERY_SAMPLE_RATE,
        }
        self._oneshot_pipeline_ready()
        ids, gen_ms, dec_ms, pack_ms = [], 0.0, 0.0, 0.0
        for seed in seeds:
            controls = dict(base)
            if version_controls is not None:
                controls.update(version_controls(int(seed)))
            controls["seed"] = float(seed)
            t0 = time.perf_counter()
            lat = self._oneshot_latent(controls)
            sync()
            t1 = time.perf_counter()
            vid = store.put(lat.movedim(1, 2), n_streams=n, seed=int(seed))
            ids.append(vid)
            ms = self._emit_oneshot_windows(
                request, vid, int(seed), lat, total, header, emit, sync,
                generate_ms=(t1 - t0) * 1000.0,
            )
            gen_ms += (t1 - t0) * 1000.0
            dec_ms += ms["decode"]
            pack_ms += ms["pack"]
        dit_obj = self.adapter.dit
        describe = getattr(dit_obj, "describe", None)
        return OneshotResult(
            pcm=None,
            sample_rate=DELIVERY_SAMPLE_RATE,
            ids=tuple(ids),
            seeds=tuple(seeds),
            streams=tuple(range(n)),
            ms={
                "generate": round(gen_ms, 1),
                "decode": round(dec_ms, 1),
                "pack": round(pack_ms, 1),
            },
            seconds=total / DELIVERY_SAMPLE_RATE,
            dit=describe() if callable(describe) else type(dit_obj).__name__,
            latent_header=header,
            delivered=True,
        )

    def _emit_oneshot_windows(
        self, request, vid, seed, lat, total, header, emit, sync, *, generate_ms,
    ) -> dict:
        """One version's windowed decode: :func:`oneshot_window_plan` over
        the song (kept ONESHOT_WINDOW_S, the ring's clamp), each window the
        ring's per-stream producer (:meth:`_render_stream_audio` with the
        guard margins of :func:`window_decode_span`, decode context
        ONESHOT_WINDOW_CONTEXT_S per side), its streams side by side as the
        ring's channels (stream ``k`` on ``2k, 2k + 1``), float16, published
        as an :class:`OneshotSlice` the moment it lands. Then one
        :class:`OneshotDone` carrying the sha256 of the assembled song
        (:func:`~acestep.streaming.oneshot.oneshot_pcm_sha256`). Returns the
        version's ms (generate, first_slice, decode, pack, windows_wall).

        With ``request.mix``: :meth:`_emit_oneshot_mix_first` instead."""
        from acestep.streaming.events import OneshotDone, OneshotSlice
        from acestep.streaming.oneshot import oneshot_pcm_sha256

        n = self._n_streams
        ch = 2 * n
        n48 = int(round(ONESHOT_WINDOW_S * DELIVERY_SAMPLE_RATE))
        plan = oneshot_window_plan(total, n48)
        mix = getattr(request, "mix", None)
        if mix is not None:
            return self._emit_oneshot_mix_first(
                request, vid, seed, lat, total, header, emit, sync, plan, mix,
                generate_ms=generate_ms,
            )
        song = np.zeros((total, ch), dtype=np.float16)
        t1 = time.perf_counter()
        first_ms = None
        pack_s = 0.0
        for index, (start48, kept) in enumerate(plan):
            lo44, total44, lead48 = window_decode_span(start48, n48)
            audio = self._render_stream_audio(
                lat, lo44, total44, start48=start48, n48=n48, lead48=lead48,
                decode_seed=int(seed), context_sec=ONESHOT_WINDOW_CONTEXT_S,
            )                                                      # [S, n48, 2]
            tp = time.perf_counter()
            pcm = np.ascontiguousarray(
                audio[:, :kept].permute(1, 0, 2).reshape(kept, ch)
                .to(torch.float16).cpu().numpy()
            )
            song[start48:start48 + kept] = pcm
            pack_s += time.perf_counter() - tp
            sl = OneshotSlice(
                request_id=request.request_id,
                version=vid,
                seed=int(seed),
                index=index,
                count=len(plan),
                start_frame=int(start48),
                frames=int(kept),
                channels=ch,
                sample_rate=DELIVERY_SAMPLE_RATE,
                pcm=pcm,
            )
            emit(sl)
            if first_ms is None:
                first_ms = (time.perf_counter() - t1) * 1000.0
        sync()
        t2 = time.perf_counter()
        return self._finish_oneshot_version(
            request, vid, seed, lat, total, header, emit, plan, song,
            generate_ms=generate_ms, first_ms=first_ms, t1=t1, t2=t2, pack_s=pack_s,
        )

    def _emit_oneshot_mix_first(
        self, request, vid, seed, lat, total, header, emit, sync, plan, mix, *, generate_ms,
    ) -> dict:
        """One version for a client that plays the mix as it comes (the
        request's ``mix`` weights): the whole song decoded at once (the
        whole-song producer :meth:`render_oneshot` uses: about half the
        windowed decode's time, and the peaks need every sample before the
        first slice anyway), then the mix (the streams summed at the weights,
        stereo, float16) as ``OneshotSlice(mix=True)`` over the window plan,
        the first carrying the version's peaks, then the streams over the same
        plan as the windowed path sends them. The mix is a fifth of a window's
        bytes: on a slow link the first audio is in that much sooner."""
        from acestep.streaming.events import OneshotSlice

        n = self._n_streams
        ch = 2 * n
        whole44 = (int(header["frames"])) * SA3_SAMPLES_PER_LATENT
        t1 = time.perf_counter()
        audio = self._render_stream_audio(
            lat, 0, whole44, start48=0, n48=total, decode_seed=int(seed),
        )                                                          # [S, N, 2]
        a16 = audio.to(torch.float16)
        weights = torch.tensor(mix, dtype=torch.float32, device=a16.device).view(n, 1, 1)
        mixed = (a16.float() * weights).sum(0)                     # [N, 2], not clamped
        peaks = {
            "mix": float(mixed.abs().amax()),
            "streams": [float(v) for v in a16.float().abs().amax(dim=(1, 2)).cpu()],
        }
        sync()
        tp = time.perf_counter()
        mix16 = mixed.to(torch.float16).cpu().numpy()
        song = np.ascontiguousarray(a16.permute(1, 0, 2).reshape(total, ch).cpu().numpy())
        pack_s = time.perf_counter() - tp
        first_ms = None

        def slice_of(index, start48, kept, pcm, channels, **extra):
            return OneshotSlice(
                request_id=request.request_id, version=vid, seed=int(seed),
                index=index, count=len(plan), start_frame=int(start48),
                frames=int(kept), channels=channels,
                sample_rate=DELIVERY_SAMPLE_RATE, pcm=pcm, **extra,
            )

        for index, (start48, kept) in enumerate(plan):
            emit(slice_of(index, start48, kept, mix16[start48:start48 + kept], 2, mix=True,
                          peaks=peaks if index == 0 else None))
            if first_ms is None:
                first_ms = (time.perf_counter() - t1) * 1000.0
        for index, (start48, kept) in enumerate(plan):
            emit(slice_of(index, start48, kept, song[start48:start48 + kept], ch))
        t2 = time.perf_counter()
        return self._finish_oneshot_version(
            request, vid, seed, lat, total, header, emit, plan, song,
            generate_ms=generate_ms, first_ms=first_ms, t1=t1, t2=t2, pack_s=pack_s,
        )

    def _finish_oneshot_version(
        self, request, vid, seed, lat, total, header, emit, plan, song, *,
        generate_ms, first_ms, t1, t2, pack_s,
    ) -> dict:
        """A progressively sent version's end: the assembled song's sha256,
        its latents when asked, one OneshotDone, the log line. Returns the
        version's ms (generate, first_slice, decode, pack, windows_wall)."""
        from acestep.streaming.events import OneshotDone
        from acestep.streaming.oneshot import oneshot_pcm_sha256

        n = self._n_streams
        ch = 2 * n
        sha = oneshot_pcm_sha256(song, n)
        latents = None
        if getattr(request, "return_latents", False):
            latents = np.stack([
                torch.stack(self._stream_slices(lat.movedim(1, 2)), dim=0)[:, 0]
                .to(device="cpu", dtype=torch.float16).numpy()
            ])                                                     # [1, S, C, L]
        t3 = time.perf_counter()
        ms = {
            "generate": round(generate_ms, 1),
            "first_slice": round(first_ms or 0.0, 1),
            "decode": round((t2 - t1 - pack_s) * 1000.0, 1),
            "pack": round((pack_s + (t3 - t2)) * 1000.0, 1),
            "windows_wall": round((t2 - t1) * 1000.0, 1),
        }
        emit(OneshotDone(
            request_id=request.request_id,
            version=vid,
            seed=int(seed),
            frames=int(total),
            channels=ch,
            sample_rate=DELIVERY_SAMPLE_RATE,
            windows=len(plan),
            sha256=sha,
            ms=ms,
            latent_header=dict(header),
            latents=latents,
        ))
        logger.info(
            "oneshot_windows id={} version={} windows={} generate_ms={:.0f} "
            "first_slice_ms={:.1f} decode_ms={:.0f} wall_ms={:.0f}",
            request.request_id, vid, len(plan), generate_ms, ms["first_slice"],
            ms["decode"], ms["windows_wall"],
        )
        return ms

    def _held_from_client(self, latent, frames: int) -> torch.Tensor:
        """A client's held latent (float16 ``[n_streams, C, L]``) as the
        SA3-native ``[1, C, n_streams * L]`` a kept latent is, on the CPU,
        after the geometry and finiteness checks (no GPU work)."""
        from acestep.streaming.oneshot import OneshotError

        n = self._n_streams
        C = int(getattr(self.adapter, "latent_channels", 256))
        L = frames // n
        t = torch.as_tensor(np.asarray(latent))
        if tuple(t.shape) != (n, C, L):
            raise OneshotError(
                f"redo.latent is {list(t.shape)}, this session needs "
                f"[{n}, {C}, {L}] (n_streams, channels, frames)"
            )
        if not bool(torch.isfinite(t).all()):
            raise OneshotError("redo.latent has non-finite values")
        return torch.cat(list(t.unbind(0)), dim=-1).unsqueeze(0)

    def _oneshot_pipeline_ready(self) -> None:
        """A one-shot runs on the session's own StreamPipeline at depth 1
        (one slot: a version is ticked to completion before the next is
        submitted). A pipeline that still holds a slot or a request (a
        render that raised mid-denoise) is rebuilt empty."""
        if self._depth != 1:
            self._depth = 1
            self.pipeline.set_depth(1)
        pipe = self.pipeline
        if pipe.active_slots or pipe._queue:
            self.pipeline = self._build_pipeline(self._steps)

    @torch.no_grad()
    def _oneshot_latent(self, knobs: dict) -> torch.Tensor:
        """One version: :meth:`_prepare_tick` applies ``knobs`` (schedule
        warp, LoRA strengths, the extension's controls, the x0 lock), the
        ring's own request is submitted, and the pipeline is ticked until
        it returns that slot's latent (engine layout ``[1, T, C]``). Not
        ``pipeline.flush()``: its bound (depth * 2 ticks) assumes depth ==
        steps."""
        # Under the refit mirror a LoRA strength change is stashed by
        # ``rebuild_imminent``, the runner's announcement point; a
        # render-only session has no runner, so the one-shot detects it
        # here and ``_prepare_tick`` applies it before the request exists.
        self._detect_pending_lora_strengths(knobs)
        prep = self._prepare_tick(knobs, None)
        try:
            self._submit(prep)
            for _ in range(int(prep["steps"]) + 2):
                latent = self._tick_pipeline()
                if latent is not None:
                    return latent
        except BaseException:
            self.pipeline = self._build_pipeline(self._steps)
            raise
        self.pipeline = self._build_pipeline(self._steps)
        raise RuntimeError(
            f"one-shot: no latent after {int(prep['steps']) + 2} ticks"
        )

    # ---- teardown ----------------------------------------------------------------

    def close(self) -> None:
        """Session teardown (called by StreamingSession.close). The SA3
        torch model is process-cached and shared with every later
        session, so the LoRA manager must strip every parametrization
        this session installed — the next session gets a pristine model
        (plan D4 teardown; bitwise-validated by Phase 0.5 check 4)."""
        if self._lora_mgr is not None:
            try:
                with self._conditioner_lock:
                    self._lora_mgr.close()
            except Exception as exc:
                logger.warning("sa3_lora_teardown_raised error={}", exc)
        # The refit mirror holds an IRefitter over the exclusively-owned
        # engine; dropping both with the session IS the base-weight
        # rollback (the mutated engine can never reach another session
        # because refittable engines are never process-cached).
        self._refit_mirror = None
        self._pending_lora_strengths.clear()
        # Give back every hold this session has on the PyTorch parts; the
        # last holder's release sends a part back to system memory.
        self._release_lora_hold()
        if self._holds_torch_dit:
            self._holds_torch_dit = False
            self._torch_dit.release()
        # The session's DiT may hold PyTorch parts of its own.
        if not self._dit_session_released:
            self._dit_session_released = True
            self._release_session_dit(self._dit_accel)
        codec_close = getattr(self.codec, "close", None)
        if callable(codec_close):
            codec_close()

    # ---- bookkeeping -------------------------------------------------------------

    def on_fresh_generation(self, knobs: dict) -> None:
        if self.state is None:
            return
        p = self.state.params
        p["num_gens"] = p.get("num_gens", 0) + 1
        p["tick_ms"] = self.last_tick_ms
        p["dec_ms"] = self.last_dec_ms
        prep = getattr(self, "_last_prep", None)
        if prep:
            p["sa3_denoise"] = round(prep["denoise"], 2)
            p["seed"] = prep["seed"]
            p["steps_override"] = prep["steps"]
            p["sa3_shift"] = round(prep["shift"], 2)
            p["x0_target"] = round(prep["x0_target"], 2)
            p["feedback"] = round(prep["feedback"], 2)
            p["feedback_depth"] = prep["feedback_depth"]
        # The installed extension's operator status, for pages that read
        # it from the params telemetry.
        status = getattr(self._extension_runtime, "status", None)
        if callable(status):
            try:
                p["extension"] = dict(status())
            except Exception as exc:
                logger.warning("sa3_extension_status_raised error={}", exc)
        p["_prompt"] = getattr(self.state, "prompt_text", "")
