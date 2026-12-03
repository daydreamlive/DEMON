"""StreamingSession: the transport-agnostic streaming generative session.

The session class owns:

- **Per-connect setup** (:meth:`create`): TRT profile resolve, ``Session``
  build, LoRA catalog + prewarm, BPM/key/source resolve, optional stem
  extraction, two-conditioning cache, stream build, audio engine + knob
  state + ``SessionState`` construction.
- **Operations** (typed methods like :meth:`set_prompt`, :meth:`enable_lora`,
  :meth:`swap_source`, etc.). Each takes plain Python value objects (no
  bytes, no in-process tensors across the API boundary except where the
  underlying engine API requires it). Two operations are origin-aware:
  :meth:`set_knobs` and :meth:`set_prompt_blend` echo instead of applying
  when ``origin=CommandOrigin.EXTERNAL``, so the primary transport's UI
  layer keeps owning its smoothing tweens.
- **Runner lifecycle** (:meth:`run`): construct the PipelineRunner, drive
  it until ``state.running`` flips False, tear down GPU state, close
  the event bus.
- **Event bus** (``self.bus``): typed events the runner thread and the
  operation methods publish. Transport adapters subscribe and serialize.

The session knows nothing about JSON, WebSockets, ``send_lock``, zstd
contexts, or ``client_mirror`` deltas. Init failures raise typed
exceptions (:class:`UnsupportedTrtCheckpointError`,
:class:`StemExtractFailedError`, ``EngineNotBuiltError`` re-raised from
``acestep.paths``); adapters translate them to the wire's error frames.

Thread model: operations are typically called on a dispatcher thread
inside the adapter, while ``run()`` drives the runner thread. State
mutations that need atomicity take ``state._lock``; single-field
reads/writes rely on CPython GIL atomicity. GPU-bound ops that must
serialize with ticks (``enable_lora``/``disable_lora``/``set_depth``/
``swap_source``) post to ``state.pending_*`` and drain inside
``apply_pending`` which the runner calls from ``before_tick``.
"""

from __future__ import annotations

from collections.abc import Callable

import functools
import itertools
import inspect
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import asdict

import numpy as np
import torch

from acestep.audio_clips import audio_clip_stems
from acestep.engine.obs import logger
from acestep.engine.session import PreparedSource, Session
from acestep.engine.trt.profile_manager import (
    TRTProfileLoadError,
    TRTProfileManager,
)
from acestep.fixtures import KNOWN_FIXTURES, audio_fixture
from acestep.lora_metadata import load_lora_metadata
from acestep.nodes.interpolation import INTERP_METHOD_NAMES
from acestep.nodes.types import Audio, Latent
from acestep.paths import (
    EngineNotBuiltError,
    available_dreamvae_decode_engine,
    checkpoint_scale,
    checkpoints_dir,
    dreamvae_decode_engine_name,
    max_profile_duration_s,
    smallest_fitting_profile_duration_s,
)

from acestep.engine.canvas import SourceCanvas
from acestep.streaming.audio_engine import AudioEngine
from acestep.streaming.commands import CommandOrigin
from acestep.streaming.config import SessionConfig
from acestep.streaming.encode import blend_for_strength, encode_cond_pair
from acestep.steering import CapacityError, EmptyError
from acestep.streaming.events import (
    AnalysisState,
    AudioReady,
    AudioWriteFailed,
    AudioWritten,
    BounceFailed,
    BounceReady,
    CommandFailed,
    DepthApplied,
    EventBus,
    OneshotFailed,
    OneshotReady,
    LoraCatalogUpdate,
    ManualSlotCount,
    ParamsEcho,
    PromptApplied,
    PromptBlendEcho,
    ResultLatent,
    SessionError,
    StructureCleared,
    StructureFailed,
    StructureSet,
    SwapFailed,
    SwapReady,
    TimbreCleared,
    TimbreFailed,
    TimbreSet,
)
from acestep.streaming.knobs import (
    KNOB_SCHEMA_VERSION,
    KnobState,
    catalog_from_specs,
    coerce_knob_values,
    knob_specs,
    lora_strength_spec,
)
from acestep.streaming.families import DEFAULT_FAMILY, get_family, make_backend
from acestep.streaming.generator_backend import UnsupportedOperation
from acestep.streaming.pipeline_runner import (
    PipelineRunner,
    ReportStalenessEstimator,
)
from acestep.streaming.source import (
    _normalize_bpm_override,
    _normalize_time_signature,
    _resolve_bpm_key_source,
    _try_load_sidecar,
    SAMPLE_RATE,
)
from acestep.streaming.state import SessionState
from acestep.streaming.stems import (
    extract_upload_stems,
    normalize_stem_source_mode,
    resolve_upload_stem_source_mode,
    stems_pending,
    wait_for_pending_stems,
)


_RENDER_ANCHOR_UNSET = object()


# ---------------------------------------------------------------------------
# Pipeline depth bounds + idle pause threshold
# ---------------------------------------------------------------------------

# Hard floor for the StreamPipeline ring buffer. <1 makes the buffer
# empty and nothing ticks. The TRT cap is read from the loaded engine;
# the eager / compile cap is fixed.
MIN_PIPELINE_DEPTH = 1
EAGER_MAX_PIPELINE_DEPTH = 4

# Live-switchable interpolation. Each of the four blend paths can walk a
# straight average ("linear") or the per-frame geodesic ("slerp"); the
# dispatcher flips them via set_interp_method so an operator can A/B the
# two without restarting the session. ``prompt``/``timbre`` drive the
# cached conditioning recompute; ``structure``/``feedback`` are read live
# by the runner each tick. The method names are owned by
# acestep.nodes.interpolation (one source of truth shared with the
# ConditioningBlend / LatentBlend nodes).
INTERP_PATHS = ("prompt", "timbre", "structure", "feedback")
INTERP_METHODS = INTERP_METHOD_NAMES

# Idle GPU pause threshold. After this many seconds with no incoming
# WS or control-bus message, the runner stops invoking the DiT each
# tick. The audio engine keeps serving from its existing buffer (which
# the walk_window LoRA designs to loop cleanly at walk_window_s), so
# audio continues uninterrupted while the GPU idles. Any incoming
# message resets the timer immediately; the next loop iteration
# resumes a normal tick. Set to 0 to disable the pause entirely.
IDLE_PAUSE_S = float(os.environ.get("DEMON_IDLE_PAUSE_S", "20"))
# How long a ``bounce`` may wait for a generation that started after
# the request before it is answered with ``bounce_failed``.
BOUNCE_TIMEOUT_S = 30.0

# Sample-count alignment quantum for the source waveform. The vae_encode
# graph builds latents in 5-frame groups at 48 kHz / 25 fps; sources
# must be trimmed to a multiple of this length or the encoder rejects.
_SAMPLES_PER_FRAME = 1920
_POOL = _SAMPLES_PER_FRAME * 5

# --- add_lora: fetching a LoRA onto a running pod --------------------
#
# A LoRA id becomes a FILENAME under loras_dir() and, later, a knob name
# (lora_str_<id>), so it is restricted to the charset both can carry.
# This is the only sanitizer between a WS message and a path we write.
_LORA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# A LoRA for this checkpoint is ~170 MB; the cap is generous enough for a
# rank-128 adapter and small enough that a wrong URL can't fill the pod's
# disk out from under the engine.
_LORA_MAX_BYTES = int(os.environ.get("DEMON_LORA_MAX_BYTES", 512 * 1024 * 1024))
_LORA_FETCH_TIMEOUT_S = float(os.environ.get("DEMON_LORA_FETCH_TIMEOUT_S", "300"))

# Hosts the pod will fetch a LoRA from. The WS is reachable by whoever
# holds a session, so an unrestricted fetch would make the pod a
# general-purpose HTTP client sitting inside our network — the classic
# SSRF shape. Default to the artifact hosts we actually serve LoRAs from;
# override for a dev pod with DEMON_LORA_URL_HOSTS (comma-separated).
_LORA_URL_HOSTS = tuple(
    h.strip().lower()
    for h in os.environ.get(
        "DEMON_LORA_URL_HOSTS",
        # The orchestrator serves LoRAs trained in the Studio; Tigris
        # serves ones the user uploaded from their own machine (presigned
        # PUT from the plugin, presigned GET for us).
        "rtmg-orchestrator.fly.dev,music.daydream.live,daydream.live,"
        "fly.storage.tigris.dev",
    ).split(",")
    if h.strip()
)


def _sanitize_lora_id(raw: str) -> str | None:
    """The id a fetched LoRA is stored and addressed under, or None when
    it isn't safe to use as a filename."""
    lid = str(raw or "").strip()
    if not _LORA_ID_RE.match(lid):
        return None
    return lid


def _lora_url_allowed(url: str) -> bool:
    """https, and a host we publish LoRAs from.

    Both halves matter: plain http would let anything on the path swap the
    weights the pod is about to load, and an unrestricted host turns
    `add_lora` into "make this pod GET an arbitrary URL for me"."""
    try:
        u = urllib.parse.urlparse(str(url))
    except Exception:
        return False
    if u.scheme != "https" or not u.hostname:
        return False
    host = u.hostname.lower()
    return any(
        host == allowed or host.endswith("." + allowed)
        for allowed in _LORA_URL_HOSTS
    )


def _compute_max_pipeline_depth(diffusion_engine) -> int:
    """Largest ``pipeline_depth`` the loaded backend can serve."""
    trt_engine = getattr(diffusion_engine, "_trt_engine", None)
    if trt_engine is None:
        return EAGER_MAX_PIPELINE_DEPTH
    try:
        _, _, max_shape = trt_engine.get_tensor_profile_shape(
            "hidden_states", 0,
        )
        return max(MIN_PIPELINE_DEPTH, int(max_shape[0]))
    except Exception as exc:
        logger.warning(
            "trt_batch_cap_unreadable error={!r} fallback={}",
            exc, EAGER_MAX_PIPELINE_DEPTH,
        )
        return EAGER_MAX_PIPELINE_DEPTH


def _cleanup_create_resource(name: str, close_fn: Callable[[], None]) -> None:
    """Run a startup cleanup callback without masking the original failure."""
    try:
        close_fn()
    except Exception as exc:
        logger.warning(
            "streaming_create_cleanup_raised resource={} error={}",
            name, exc,
        )


def resolve_lora_reference(requested: str, entries) -> str | None:
    """Resolve a client LoRA reference to a canonical catalog id.

    ``entries`` is an iterable of ``(lora_id, display_name, compatible)``
    triples covering the FULL catalog. An exact id match wins outright
    (even on an incompatible entry — exact-id clients keep today's
    behavior, including today's engine-side failure). Otherwise the
    reference is looked up case-insensitively against each entry's
    filename stem (its id) and sidecar display name, restricted to the
    COMPATIBLE subset — so a scale-agnostic reference like "Ambient",
    shared by ``ambient-v1`` (2B) and ``ambient-xl-v1`` (5B), resolves
    to the variant the active engine can actually load. Mirrors the
    demo webapp's ``buildLoraAliasMap`` (last write wins on the
    degenerate same-name collision). Returns ``None`` on a miss.
    """
    entries = list(entries)
    if any(requested == lid for lid, _, _ in entries):
        return requested
    aliases: dict = {}
    for lid, name, compatible in entries:
        if not compatible:
            continue
        aliases[lid.lower()] = lid
        if name:
            aliases[str(name).lower()] = lid
    return aliases.get(requested.lower())


# ---------------------------------------------------------------------------
# Typed init-time errors
# ---------------------------------------------------------------------------


class UnsupportedTrtCheckpointError(Exception):
    """``checkpoint`` cannot be served by any registered TRT engine
    profile family."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class StemExtractFailedError(Exception):
    """Mel-Band RoFormer stem extraction failed for an upload whose
    ``stem_source_mode`` selected one of the stems as the source."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


# ---------------------------------------------------------------------------
# Upload stem extraction + selection
# ---------------------------------------------------------------------------


def extract_and_select_upload_stem(
    waveform: torch.Tensor,
    *,
    session: Session,
    source: PreparedSource,
    source_mode: str | None,
    fixture_name: str | None = None,
    log_context: str = "",
    should_abort=None,
) -> tuple[dict[str, torch.Tensor] | None, str | None, PreparedSource, torch.Tensor]:
    """Run Mel-Band RoFormer and (when requested) substitute the chosen
    stem as the inference source. Returns ``(stems, error, source, wf)``.

    Reused by initial setup AND by the swap path inside the session, so
    cache lookup / encode fallback / rollback semantics stay in one
    place.

    ``should_abort`` (optional zero-arg callable) lets a stopping
    session cut the pending-stems wait short (see
    :func:`wait_for_pending_stems`); the abort maps to a normal
    stem-extraction error, which the swap path turns into SwapFailed.
    """
    if source_mode is None:
        return None, None, source, waveform

    logger.info(
        "stems_extract_start source_mode={} context={}",
        source_mode, log_context or None,
    )
    try:
        upload_stems = (
            audio_clip_stems(
                fixture_name,
                waveform=waveform,
                sample_rate=SAMPLE_RATE,
            )
            if fixture_name else None
        )
        if upload_stems is None and stems_pending(fixture_name):
            # The upload path is ripping this track's stems on a
            # background thread (see ws_adapter._handle_upload_track).
            if source_mode == "full":
                # Stems are overlay-only here: proceed WITHOUT them so
                # the swap (and audio) lands immediately. The client's
                # overlays arrive via the pushed ``stem_assets`` frame
                # when the background rip completes.
                logger.info(
                    "stems_pending_deferred fixture_name={} context={}",
                    fixture_name, log_context or None,
                )
                return None, None, source, waveform
            # The selected stem IS the inference source: wait for the
            # in-flight rip instead of starting a duplicate separation.
            logger.info(
                "stems_pending_wait fixture_name={} source_mode={} context={}",
                fixture_name, source_mode, log_context or None,
            )
            finished = wait_for_pending_stems(
                fixture_name, should_abort=should_abort,
            )
            logger.info(
                "stems_pending_wait_done fixture_name={} finished={}",
                fixture_name, finished,
            )
            if not finished:
                # Whether the wait was aborted (session stopping) or
                # timed out (rip slow/hung, still holding _INFER_LOCK),
                # falling through would start a DUPLICATE inline
                # separation — first blocking on _INFER_LOCK behind the
                # very rip we just gave up waiting for. Fail the swap
                # instead; the client can re-swap once the rip lands.
                aborted = should_abort is not None and should_abort()
                return (
                    None,
                    (
                        "session stopping; aborted wait for background stems"
                        if aborted
                        else "timed out waiting for the in-flight background stem rip"
                    ),
                    source,
                    waveform,
                )
            upload_stems = audio_clip_stems(
                fixture_name,
                waveform=waveform,
                sample_rate=SAMPLE_RATE,
            )
        if upload_stems is not None:
            logger.info(
                "stems_cache_hit fixture_name={} source_mode={} context={}",
                fixture_name, source_mode, log_context or None,
            )
        else:
            upload_stems = extract_upload_stems(
                waveform=waveform,
                device=session.handler.device,
                backend_sample_rate=SAMPLE_RATE,
                # Park this session's eager modules while the RoFormer
                # runs (restored before the prepare_source below needs
                # them back). Safe here: at create the runner doesn't
                # exist yet, and at swap WE ARE the runner thread.
                model_context=session.handler,
            )
        if source_mode == "full":
            return upload_stems, None, source, waveform

        selected_wf = upload_stems[source_mode]
        sc = _try_load_sidecar(
            fixture_name,
            samples=int(selected_wf.shape[-1]),
            source_mode=source_mode,
        )
        if sc is not None:
            device = session.handler.device
            dtype = session.handler.dtype
            selected_source = PreparedSource(
                latent=Latent(tensor=sc.latent.to(device, dtype).contiguous()),
                context_latent=Latent(
                    tensor=sc.context_latent.to(device, dtype).contiguous(),
                ),
            )
            logger.info(
                "stem_source_sidecar_hit fixture_name={} source_mode={} context={}",
                fixture_name, source_mode, log_context or None,
            )
        else:
            selected_audio = Audio(waveform=selected_wf, sample_rate=SAMPLE_RATE)
            logger.info(
                "stem_prepare_source source_mode={} context={}",
                source_mode, log_context or None,
            )
            selected_source = session.prepare_source(selected_audio)
        return upload_stems, None, selected_source, selected_wf
    except Exception as exc:
        logger.exception(
            "stem_extract_failed context={} error={}",
            log_context or None, exc,
        )
        return None, str(exc), source, waveform


# ---------------------------------------------------------------------------
# Capability gate
# ---------------------------------------------------------------------------


def requires_capability(capability: str, command: str):
    """Gate a session operation on the backend's capability mask.

    ``capability`` is the :class:`~acestep.streaming.generator_backend.
    Capabilities` field the operation needs; ``command`` is the wire
    command name carrying the matching ``requires`` tag in the
    wire-contract registry (``demos/realtime_motion_graph_web/
    protocol.py``). The drift guard in ``tests/unit/test_wire_contract``
    AST-parses these decorators and asserts the mapping matches the
    registry's tagged commands exactly, so a tagged command can't ship
    without defined failure behavior (and vice versa).

    On an unsupported backend the wrapped operation does NOT run; the
    session maps the :class:`UnsupportedOperation` to a typed
    :class:`CommandFailed` event instead (plan §3.4 — loud failure,
    never a silent no-op). ``UnsupportedOperation`` raised from inside
    the operation (a future backend's own control method) maps the
    same way.
    """
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            try:
                self._require_capability(capability, command)
                return fn(self, *args, **kwargs)
            except UnsupportedOperation as exc:
                logger.warning(
                    "command_unsupported command={} requires={} backend={}",
                    command, exc.capability, self.backend.name,
                )
                self.bus.publish(CommandFailed(
                    command=command,
                    requires=exc.capability,
                    error=str(exc),
                ))
                return None
        return wrapper
    return deco


# ---------------------------------------------------------------------------
# StreamingSession
# ---------------------------------------------------------------------------


class StreamingSession:
    """Transport-agnostic streaming generative session.

    Construct with :meth:`create`. Drive with :meth:`run`. Operate via
    typed methods (:meth:`set_prompt`, :meth:`enable_lora`, ...).

    Threading model (today):

    - LoRA enable/disable, depth retune, and source swap queue onto
      ``state.pending_*`` and drain inside ``apply_pending`` which the
      runner calls from ``before_tick``. Cheap from any thread.
    - Conditioning, timbre, structure, and prompt-blend mutations run
      ``encode_cond_pair`` / ``encode_audio`` on the caller thread and
      serialize against each other and against the source-swap commit
      via ``state._lock``. Two transports calling these concurrently
      will block one until the other returns. The swap's setup work
      (TRT profile resolve, ``prepare_source``, stem extract) runs
      unlocked; only the commit phase that writes the new track's
      fields holds the lock.
    - ``set_knobs`` and ``set_prompt_blend`` echo without mutating when
      ``origin=CommandOrigin.EXTERNAL``.

    A future restructure will route every mutating method through one
    typed-command lane so non-GPU work doesn't have to block on inline
    encodes; see the PR description for the deferred follow-up.
    """

    def __init__(
        self,
        *,
        session_id: str,
        checkpoint: str,
        config: SessionConfig,
        # None for families whose generation lives behind the backend
        # seam without the ACE engine stack (e.g. mrt2's sidecar).
        engine_session: Session | None,
        stream,
        state: SessionState,
        audio_eng: AudioEngine,
        canvas: SourceCanvas | None,
        virtual_knobs: KnobState,
        engine_obj,
        profile_mgr: TRTProfileManager | None,
        cond_negative,
        initial_buffer: np.ndarray,
        initial_upload_stems: dict[str, torch.Tensor] | None,
        initial_stem_error: str | None,
        initial_stem_source_mode: str | None,
        initial_enable_ids: list,
        lora_strengths_init: dict,
        lora_available: bool,
        max_pipeline_depth: int,
        max_seconds: float,
        walk_window: bool,
        walk_window_s: float,
        vae_window: float,
        crop_seconds: float,
        use_sde: bool,
        use_lora: bool,
        k1_name: str,
        backend_init: dict | None = None,
    ):
        self.session_id = session_id
        self.checkpoint = checkpoint
        self.config = config

        # The acestep engine handle. Named ``engine_session`` on the
        # constructor (because ``self`` is already a session) but kept
        # accessible as ``self.session`` for callers that previously
        # used ``session.session.handler.device``.
        self.session = engine_session

        self.stream = stream
        self.state = state
        self.audio_eng = audio_eng
        # Staleness estimator for client playhead reports (params channel
        # ``client_time`` stamps). Only ever touched from set_knobs.
        self._report_staleness = ReportStalenessEstimator()
        # Sample-exact audio mirror of the source latent, the substrate
        # for write_audio. Replaced wholesale (with a source_epoch bump)
        # by every swap; never mutated by playback. None for families
        # that gate write_audio/swap off (e.g. sa3), the same way
        # ``stream``/``engine_session`` are None there.
        self.canvas = canvas
        self.virtual_knobs = virtual_knobs
        self.engine_obj = engine_obj
        self.profile_mgr = profile_mgr
        self.cond_negative = cond_negative

        # Init artifacts the adapter consumes once for the wire ``ready``
        # frame + binary follow-up + optional stem payload.
        self.initial_buffer = initial_buffer
        self.initial_upload_stems = initial_upload_stems
        self.initial_stem_error = initial_stem_error
        self.initial_stem_source_mode = initial_stem_source_mode

        self.initial_enable_ids = initial_enable_ids
        self.lora_strengths_init = lora_strengths_init
        self.lora_available = lora_available

        self.max_pipeline_depth = max_pipeline_depth
        self.max_seconds = max_seconds
        self.walk_window = walk_window
        self.walk_window_s = walk_window_s
        self.vae_window = vae_window
        self.crop_seconds = crop_seconds
        self.use_sde = use_sde
        self.use_lora = use_lora
        self.k1_name = k1_name

        self.pool = _POOL

        # Runner cell. The runner is constructed inside ``run()`` and
        # stored here so the structure-override helpers can call
        # ``runner.mark_hint_dirty()`` / ``_rebuild_silence_latent()``
        # mid-stream. Preserves the ``runner_holder[0]`` pattern from
        # the pre-refactor code.
        self.runner_holder: list = [None]

        # Event bus: typed events the runner thread and operation
        # methods publish; transport adapters subscribe and serialize.
        self.bus = EventBus()
        # Ids this session fetched via add_lora. close() wipes exactly
        # these — never the baked catalog, which it must not touch.
        self._fetched_loras: set[str] = set()
        # Queued bounce requests: [request_id, mark | None, deadline].
        # Appended by the dispatch thread, serviced on the runner thread
        # (_service_bounces, inside before_tick).
        self._bounces: list = []
        # Queued result_latent tokens, answered on the session thread
        # (_service_result_latents, inside before_tick).
        self._result_latents: list = []
        # Queued one-shot requests (OneshotRequest), served on the session
        # thread (_service_oneshots): inside before_tick on a ring session,
        # by the render-only loop otherwise. The event wakes that loop.
        self._oneshots: list = []
        self._oneshot_wake = threading.Event()

        self._init_analysis()

        # Set at the end of close(), after GPU state is released. A
        # preempting connection (ws_adapter's single-active-session
        # policy) waits on this before creating its own session so the
        # two model stacks never need VRAM simultaneously.
        self.closed = threading.Event()

        # Per-family construction payload (plan §3.5). The ACE path
        # passes None (its factory reads ordinary session attributes);
        # a per-family create path (acestep.streaming.sa3_session)
        # stashes whatever its registry factory additionally needs —
        # the loaded family context, precomputed conditioning, the
        # encoded source anchor. Must be set BEFORE make_backend below.
        self.backend_init = backend_init

        # The session's GeneratorBackend, selected by SessionConfig.backend
        # via the family registry. Constructed here (not in run()) so the
        # contract surface — capabilities()/geometry()/knob_specs() — is
        # readable for the wire ``ready`` frame and the session snapshot
        # before the runner starts, and so an unknown family fails at
        # session create (config-time, per families.make_backend).
        self.backend = make_backend(
            getattr(config, "backend", DEFAULT_FAMILY) or DEFAULT_FAMILY, self,
        )

        # Cached {name: KnobSpec} map for hot-path validation in set_knobs.
        # knob_specs() rebuilds 34 dataclasses, so we never call it per tick;
        # rebuilt only when the LoRA set changes (see _apply_lora_pending)
        # or a manual steering slot is added/popped.
        # Reassigned wholesale (atomic ref swap), so set_knobs can read it
        # without a lock from the dispatch thread.
        self._rebuild_knob_specs(self.initial_enable_ids)

        # The backend's manifest can extend the shared registry set the
        # KnobState was seeded from (today: the activation-steering
        # knobs, present only when the checkpoint has a vector bundle).
        # Seed any such knob so snapshot ``knob_values`` stays complete
        # from t=0 — add_knob is a no-op for already-seeded names.
        for spec in self._knob_specs_by_name.values():
            self.virtual_knobs.add_knob(spec)

    def _init_analysis(self) -> None:
        """Analysis-tap bookkeeping (see :meth:`set_analysis_tap`).

        ``_analysis_submitter`` is the process-wide analysis host, bound
        lazily on the first enable so a session that never enables a tap
        never imports it; tests inject a stub here."""
        self._analysis_taps: dict = {}
        self._analysis_lock = threading.Lock()
        self._analysis_closed = False
        self._analysis_submitter = None
        # Session-wide monotonic ``analysis_update.seq`` (next() on an
        # itertools.count is atomic under the GIL).
        self._analysis_seq = itertools.count(1)

    def _rebuild_knob_specs(self, lora_ids: list) -> None:
        # Backend-owned manifest: which specs the LoRA set expands to is
        # family knowledge behind the seam; the session only tracks the
        # enabled-id list.
        self._knob_specs_by_name = {
            s.name: s for s in self.backend.knob_specs(list(lora_ids or []))
        }

    def _require_capability(self, capability: str, command: str) -> None:
        """Raise :class:`UnsupportedOperation` when the backend's
        capability mask doesn't include ``capability``. The single
        check behind :func:`requires_capability`."""
        if not getattr(self.backend.capabilities(), capability):
            raise UnsupportedOperation(
                capability,
                f"backend {self.backend.name!r} does not support "
                f"{command!r} (requires capability {capability!r})",
            )

    def _enabled_lora_ids(self) -> list:
        # Backend facade (D2): the catalog lives behind the backend —
        # ACE delegates to its engine_obj, SA3 to its parametrization
        # manager. list_loras() is [] when no manager exists.
        if not self.use_lora:
            return []
        return [d.id for d in self.backend.list_loras() if d.state == "enabled"]

    # ---- Snapshot / catalog helpers -------------------------------------

    def geometry_payload(self) -> dict:
        """Wire-shaped geometry block (plan §3.2), declared by the
        backend. Replaces deriving sample rate / latent cadence from
        client-side constants; ``duration_s`` is null for endless
        streams (reserved v2 ``append`` shape)."""
        g = self.backend.geometry()
        return {
            "sample_rate": g.sample_rate,
            "channels": g.channels,
            "chunk_rate_hz": g.chunk_rate_hz,
            "duration_s": g.duration_s,
        }

    def capabilities_payload(self) -> dict:
        """Wire-shaped capability mask (plan §3.1), declared by the
        backend. Consumed by client panel gating and the session's own
        capability gate (:func:`requires_capability`)."""
        caps = asdict(self.backend.capabilities())
        # One-shot renders run on render-only sessions only: a ring session
        # never advertises them (its pipeline and knobs belong to the ring).
        if not self.render_only():
            caps["oneshot"] = False
            if "oneshot_redo" in caps:
                caps["oneshot_redo"] = False
        return caps

    def knob_manifest_payload(self) -> dict:
        """The per-session knob manifest (plan §3.3): the same
        ``{version, knobs}`` envelope ``GET /api/knobs`` serves, but
        projected from this session's LIVE spec map — backend-owned,
        SDE-mode-resolved, including the enabled ``lora_str_<id>``
        knobs. ``/api/knobs`` stays for the replay server and static
        tooling; this is the gated per-session truth."""
        return {
            "version": KNOB_SCHEMA_VERSION,
            "knobs": catalog_from_specs(self._knob_specs_by_name.values()),
        }

    def steering_payload(self) -> dict:
        """Wire-shaped activation-steering block, shared by the ``ready``
        frame and the snapshot. ``steering_available`` mirrors the
        backend's ``steering`` capability bit; the count/cap fields drive
        the client's manual-slot row rendering and +/- enablement."""
        ctl = getattr(self.backend, "steering", None)
        if ctl is None:
            return {
                "manual_slot_count": 0,
                "manual_slot_cap": 0,
                "steering_available": False,
            }
        return {
            "manual_slot_count": ctl.slot_count,
            "manual_slot_cap": ctl.slot_cap,
            "steering_available": bool(ctl.is_loaded),
        }

    def lora_catalog_payload(self) -> list:
        """Wire-shaped LoRA catalog for the active engine. Empty list
        when LoRA isn't available on this backend."""
        if not self.lora_available:
            return []
        out = []
        for d in self.backend.list_loras():
            # ``metadata`` is the full normalized record from the
            # LoRA's ``<stem>.metadata.json`` sidecar (falling back to
            # a synthesized record from ``.trigger.txt``, or a sparse
            # one with id/name only when neither exists).
            metadata = load_lora_metadata(d.path).to_wire()
            out.append({
                "id": d.id,
                "name": metadata.get("name") or d.name,
                "path": d.path,
                "state": d.state,
                "strength": d.strength,
                "materialized_bytes": d.materialized_bytes,
                "metadata": metadata,
                # Backend verdict: can this engine actually load the
                # entry? Advisory — the full catalog still ships so
                # clients can show incompatible rows greyed instead of
                # hidden (the demo's show_incompatible_loras toggle).
                "compatible": bool(self.backend.lora_compatible(metadata)),
            })
        return out

    def _resolve_lora_id(self, requested: str) -> str:
        """Map a client LoRA reference (exact id, or a case-insensitive
        stem/display-name alias) to the canonical catalog id via
        :func:`resolve_lora_reference`. Falls through to the original
        string on a miss so downstream behavior (engine-side
        enable/disable failure logs) is unchanged for ids that never
        existed."""
        if not self.lora_available:
            return requested
        entries = []
        for d in self.backend.list_loras():
            metadata = load_lora_metadata(d.path).to_wire()
            entries.append((
                d.id,
                metadata.get("name") or d.name,
                self.backend.lora_compatible(metadata),
            ))
        resolved = resolve_lora_reference(requested, entries)
        if resolved is None:
            return requested
        if resolved != requested:
            logger.info(
                "lora_alias_resolved requested={} id={}", requested, resolved,
            )
        return resolved

    def snapshot(self) -> dict:
        """JSON-serialisable snapshot of the session's current state.

        Shape matches the demo's previous ``snapshot_session`` closure
        so the HTTP control bus returns the same ``GET /sessions/<id>``
        body it did before the refactor.
        """
        state = self.state
        return {
            "id": self.session_id,
            "prompt": state.prompt_text,
            "prompt_b": state.prompt_text_b,
            "prompt_blend": state.prompt_blend,
            "duration": state.duration,
            "bpm": state.bpm,
            "key": state.key,
            "time_signature": state.time_signature,
            "fixture_name": self.config.fixture_name,
            "timbre_name": state.timbre_name,
            "timbre_strength": state.timbre_strength,
            "structure_name": state.struct_name,
            "interp_prompt": state.interp_prompt,
            "interp_timbre": state.interp_timbre,
            "interp_structure": state.interp_structure,
            "interp_feedback": state.interp_feedback,
            "lora_catalog": self.lora_catalog_payload(),
            "knob_values": self.virtual_knobs.get_all_values(),
            "channels": state.n_channels,
            "sample_rate": SAMPLE_RATE,
            # One of the two inputs that determine this session's knob
            # universe (see knob_specs; the other is the enabled-LoRA set
            # in lora_catalog). Lets transport adapters (the MCP server's
            # schema validation) reproduce the knob set without sniffing
            # knob names out of knob_values.
            "sde": self.use_sde,
            # Phase-2 contract surface, mirroring the wire ``ready``
            # frame (plan §3.1–3.3). The manifest here tracks the LIVE
            # knob universe (runtime LoRA toggles included), unlike the
            # ready frame's session-start copy.
            "geometry": self.geometry_payload(),
            "capabilities": self.capabilities_payload(),
            "knob_manifest": self.knob_manifest_payload(),
            # Activation-steering surface (count drives manual-slot row
            # rendering; available=False hides the steering tiles).
            **self.steering_payload(),
        }

    # ---- Runner lifecycle ----------------------------------------------

    def run_until(self, seconds: float) -> None:
        """Drive the runner for up to ``seconds`` wall-clock seconds,
        then tear down. Used by the startup warmup to pay one-time
        engine costs before real traffic arrives.

        A daemon watchdog thread flips ``state.running`` to False after
        the deadline; :meth:`run` then observes and exits via its
        normal teardown path. Failures inside the runner still raise
        through ``run`` and the watchdog will be reaped by process
        exit (daemon=True)."""
        import threading

        def _watchdog():
            time.sleep(float(seconds))
            self.state.running = False

        threading.Thread(
            target=_watchdog, name="streaming-run-until-watchdog",
            daemon=True,
        ).start()
        self.run()

    def run(self) -> None:
        """Construct the PipelineRunner, drive it until
        ``state.running`` flips False, and tear down GPU state + the
        event bus.
        """
        try:
            if self.render_only():
                try:
                    self._run_render_only()
                except Exception as exc:
                    logger.opt(exception=True).error("render_only_error error={}", exc)
                    try:
                        self.bus.publish(SessionError(
                            code="pipeline_error",
                            message=f"Session stopped: {type(exc).__name__}: {exc}",
                        ))
                    except Exception:
                        pass
                return
            if getattr(self.config, "render_only", False):
                logger.warning(
                    "render_only_unsupported backend={} (running the ring)",
                    self.backend.name,
                )
            # Runner construction stays inside the try so a setup
            # failure still reaches the finally's close(), but it is
            # NOT inside the run() swallow-path below: constructor
            # errors propagate to the caller (warmup must see them).
            backend = self.backend
            runner = PipelineRunner(
                backend, self.audio_eng,
                state=self.state,
                # The backend clamps vae_window to the Session's effective
                # post-engine-profile value; the runner's slice scheduling
                # must match the slice length the backend actually renders.
                vae_window=backend.vae_window,
                idle_threshold_s=IDLE_PAUSE_S,
                on_audio_ready=self._on_audio_ready,
                before_tick=self.apply_pending,
                lead_floor_s=self.config.lead_floor_s,
                lead_ceiling_s=self.config.lead_ceiling_s,
                lead_release_tau_s=self.config.lead_release_tau_s,
                emit_trim=self.config.slice_emit_trim,
            )
            self.runner_holder[0] = runner
            logger.info("pipeline_running")
            try:
                runner.run()
            except Exception as exc:
                logger.opt(exception=True).error("pipeline_error error={}", exc)
                # Surface the failure to transports BEFORE close() tears
                # the bus down: without this the client sees a frozen UI
                # (no slices, no error) when generation dies post-ready.
                # Subscription drainers deliver already-queued events
                # after bus.close(), so publish-then-close is safe.
                try:
                    self.bus.publish(SessionError(
                        code="pipeline_error",
                        message=(
                            f"Generation stopped: {type(exc).__name__}: {exc}"
                        ),
                    ))
                except Exception:
                    pass
        finally:
            self.close()

    def _drop_fetched_loras(self) -> None:
        """Remove every LoRA this session fetched, from the catalog and disk.

        Never raises: this runs on the teardown path, and a session that
        fails to clean up must still finish closing rather than leaving the
        engine half-destroyed.
        """
        ids = list(getattr(self, "_fetched_loras", ()))
        if not ids:
            return
        from acestep.paths import user_loras_dir

        for lid in ids:
            try:
                self.engine_obj.remove_lora(lid)
            except Exception as exc:
                logger.warning("user_lora_unregister_failed id={} error={}", lid, exc)
            try:
                (user_loras_dir() / f"{lid}.safetensors").unlink(missing_ok=True)
            except Exception as exc:
                logger.warning("user_lora_unlink_failed id={} error={}", lid, exc)
        logger.info("user_loras_dropped count={}", len(ids))
        self._fetched_loras.clear()

    def close(self) -> None:
        """Tear down GPU state even when a session exits before ``run``."""
        # Order matters: stream.close() drops the StreamPipeline's
        # references into the engine before session.close()
        # actually destroys the engine + ModelContext.
        # session.close() ends with gc.collect() + cuda.empty_cache().
        self.state.running = False
        # Queued one-shots die with the session (they hold request knobs
        # and, for a client-held redo, a latent array).
        queued = getattr(self, "_oneshots", None)
        if queued:
            with self.state._lock:
                queued.clear()
        # Drop anything this session fetched. A pool pod is handed to a
        # stranger next: without this their catalog would list the previous
        # user's styles by name, under "Catalog" where they read as stock,
        # and the weights would load. Files and registrations both, because
        # either one alone still leaks.
        self._drop_fetched_loras()
        # Analysis taps publish on the bus and hold a write listener on
        # the audio engine: stop them while both still exist.
        self._close_analysis_taps()
        try:
            self.bus.close()
        except Exception as exc:
            logger.warning("bus_close_raised error={}", exc)
        try:
            self.audio_eng.stop()
        except Exception as exc:
            logger.warning("audio_engine_stop_raised error={}", exc)
        # Backend-owned resources first (e.g. the MRT2 sidecar
        # socket); families without a close() have nothing to do.
        close = getattr(self.backend, "close", None)
        if close is not None:
            try:
                close()
            except Exception as exc:
                logger.warning("backend_close_raised error={}", exc)
        if self.stream is not None:
            try:
                self.stream.close()
            except Exception as exc:
                logger.warning("stream_close_raised error={}", exc)
        if self.session is not None:
            try:
                self.session.close()
            except Exception as exc:
                logger.warning("session_close_raised error={}", exc)
        # Last: signal waiters (preempting connections) that this
        # session's GPU state is gone.
        self.closed.set()

    def _on_audio_ready(self, wav_np, win_start=None, win_end=None):
        """Runner callback. Mutates ``audio_eng`` for full-buffer
        decodes (mirroring the pre-refactor on_audio_ready), then
        publishes a single :class:`AudioReady` event.

        Two call shapes:
          * Windowed (``win_start is not None``): ``wav_np`` is the
            patched window region. The runner has already written it
            into ``audio_eng`` via ``patch_window``, so we skip
            ``audio_eng.swap`` (eliminates the full-buffer
            ``self.current.copy()`` that used to fire on every
            windowed decode — ~23 MB / call at 60 s buffer).
          * Full-buffer (``win_start is None``): ``wav_np`` is the
            whole new buffer and we route it through
            ``audio_eng.swap`` for the global crossfade.

        The audio array passed in the event is the same numpy array
        the runner produced; subscribers must treat it as immutable.
        """
        state = self.state
        if win_start is not None:
            ss = int(win_start)
            se = ss + len(wav_np)
        else:
            self.audio_eng.swap(wav_np)
            ss = 0
            se = len(wav_np)

        params_snapshot = dict(state.params)
        self.bus.publish(AudioReady(
            audio=wav_np,
            start_sample=ss,
            num_samples=int(se - ss),
            channels=state.n_channels,
            tick_ms=float(params_snapshot.get("tick_ms", 0) or 0),
            dec_ms=float(params_snapshot.get("dec_ms", 0) or 0),
            num_gens=int(params_snapshot.get("num_gens", 0) or 0),
            params=params_snapshot,
            published_wall_s=time.monotonic(),
        ))

    # ---- Pending drain (runs inside before_tick) -----------------------

    def apply_pending(self) -> None:
        """Drain LoRA, swap, and depth pending queues. Called by the
        runner from ``before_tick`` so GPU mutations serialize with
        the streaming pipeline."""
        self._apply_lora_pending()
        self._apply_swap_if_pending()
        self._apply_depth_pending()
        self._service_bounces()
        self._service_result_latents()
        self._service_oneshots()

    def _service_oneshots(self) -> None:
        """Answer queued ``oneshot`` requests, one at a time, in order
        (session thread: the runner's before_tick or the render-only
        loop). Each is a whole render outside the ring
        (``backend.render_oneshot``); the answer is :class:`OneshotReady`
        or :class:`OneshotFailed` on the bus."""
        if not self._oneshots:
            return
        from acestep.streaming.oneshot import OneshotError

        state = self.state
        state.last_activity_ts = time.monotonic()
        while True:
            with state._lock:
                if not self._oneshots:
                    return
                req = self._oneshots.pop(0)
            t0 = time.perf_counter()
            try:
                if self._oneshot_takes_emit():
                    # render_decode "windows": the backend publishes the
                    # version's slices and its OneshotDone as they land.
                    res = self.backend.render_oneshot(req, emit=self.bus.publish)
                else:
                    res = self.backend.render_oneshot(req)
            except OneshotError as exc:
                logger.info("oneshot_failed id={} error={}", req.request_id, exc)
                self.bus.publish(OneshotFailed(req.request_id, str(exc)))
                continue
            except Exception as exc:  # noqa: BLE001 - one bad render never ends the session
                logger.opt(exception=True).error(
                    "oneshot_failed id={} error={!r}", req.request_id, exc,
                )
                self.bus.publish(OneshotFailed(
                    req.request_id, f"{type(exc).__name__}: {exc}",
                ))
                continue
            ms = res.ms
            if getattr(res, "delivered", False):
                logger.info(
                    "oneshot_delivered id={} versions={} seconds={:.1f} generate_ms={:.0f} "
                    "decode_ms={:.0f} pack_ms={:.0f} total_ms={:.0f} dit={}",
                    req.request_id, len(res.seeds), res.seconds, ms["generate"],
                    ms["decode"], ms["pack"], (time.perf_counter() - t0) * 1000.0,
                    getattr(res, "dit", "") or "?",
                )
                continue
            if req.redo is not None:
                logger.info(
                    "oneshot_redo id={} of={} streams={} denoise={} seed={} seconds={:.1f} "
                    "generate_ms={:.0f} decode_ms={:.0f} pack_ms={:.0f} new={} dit={}",
                    req.request_id,
                    req.redo.id if req.redo.id is not None else "client",
                    list(req.redo.streams), list(req.redo.denoise), req.redo.seed,
                    res.seconds, ms["generate"], ms["decode"], ms["pack"], res.ids[0],
                    getattr(res, "dit", "") or "?",
                )
            else:
                logger.info(
                    "oneshot_generate id={} versions={} seconds={:.1f} ms={:.0f} dit={}",
                    req.request_id, len(res.seeds), res.seconds, ms["generate"],
                    getattr(res, "dit", "") or "?",
                )
                logger.info(
                    "oneshot_decode id={} versions={} streams={} ms={:.0f}",
                    req.request_id, len(res.seeds), len(res.streams), ms["decode"],
                )
                logger.info(
                    "oneshot_pack id={} bytes={} ms={:.0f}",
                    req.request_id, int(res.pcm.nbytes), ms["pack"],
                )
            self.bus.publish(OneshotReady(
                request_id=req.request_id,
                pcm=res.pcm,
                sample_rate=int(res.sample_rate),
                ids=tuple(res.ids),
                seeds=tuple(res.seeds),
                streams=tuple(res.streams),
                ms={**ms, "total": round((time.perf_counter() - t0) * 1000.0, 1)},
                redo_of=res.redo_of,
                latents=getattr(res, "latents", None),
                latent_header=getattr(res, "latent_header", None),
            ))

    def _oneshot_takes_emit(self) -> bool:
        """The backend's ``render_oneshot`` accepts ``emit=`` (it can answer
        progressively); checked once per backend object."""
        backend = self.backend
        cached = getattr(self, "_oneshot_emit_for", None)
        if cached is not None and cached[0] is backend:
            return cached[1]
        try:
            params = inspect.signature(backend.render_oneshot).parameters
            takes = "emit" in params
        except (TypeError, ValueError):
            takes = False
        self._oneshot_emit_for = (backend, takes)
        return takes

    def _service_bounces(self) -> None:
        """Answer queued ``bounce`` requests (runner thread).

        A request takes its freshness mark here, once nothing queued
        before it is still pending — every earlier command has then been
        applied (the dispatcher handles commands in order; the ones that
        touch the GPU drain just above). It is answered with the first
        generation whose denoising began after the mark, so a staggered
        pipeline's in-flight slots (started before the changes) never
        satisfy it. The full-window render runs here, serialized with
        the hot loop.
        """
        if not self._bounces:
            return
        state = self.state
        now = time.monotonic()
        # Keep generating while someone waits (the idle pause would
        # otherwise freeze the pipeline on its cached result).
        state.last_activity_ts = now
        with state._lock:
            settled = not (
                state.pending_register or state.pending_enable
                or state.pending_disable or state.pending_depth is not None
                or state.swap_pending.get("waveform") is not None
            )
            reqs = list(self._bounces)
        chunk = None
        for req in reqs:
            request_id, mark, deadline = req
            if mark is None and settled:
                req[1] = mark = self.backend.bounce_mark()
            if mark is not None and self.backend.bounce_ready(mark):
                if chunk is None:
                    t0 = time.perf_counter()
                    chunk = self.backend.render_bounce()
                    logger.info(
                        "bounce_rendered id={} ok={} ms={:.0f}",
                        request_id, chunk is not None,
                        (time.perf_counter() - t0) * 1000,
                    )
                if chunk is None:
                    event = BounceFailed(
                        request_id=request_id,
                        error="this session has no fixed window to bounce",
                    )
                else:
                    event = BounceReady(
                        request_id=request_id,
                        audio=chunk.pcm,
                        sample_rate=self.backend.geometry().sample_rate,
                        num_gens=int(state.params.get("num_gens", 0) or 0),
                    )
            elif now >= deadline:
                event = BounceFailed(
                    request_id=request_id,
                    error=(
                        "no fresh generation within "
                        f"{BOUNCE_TIMEOUT_S:.0f}s"
                    ),
                )
            else:
                continue
            with state._lock:
                self._bounces.remove(req)
            self.bus.publish(event)

    def _apply_lora_pending(self) -> None:
        if not self.lora_available:
            return
        state = self.state
        with state._lock:
            local_register = state.pending_register[:]
            local_disable = state.pending_disable[:]
            local_enable = state.pending_enable[:]
            state.pending_register.clear()
            state.pending_disable.clear()
            state.pending_enable.clear()
        # Registration first, and in the same drain as the enables: a
        # client that fetches a LoRA and immediately enables it queues
        # both before the next tick, and enable_lora on an unregistered
        # id raises. Registering here is cheap — it records a path, and
        # the weights are materialized inside enable_lora.
        for path in local_register:
            try:
                # Through the backend, not engine_obj: engine_obj is ACE's
                # diffusion engine and is None for SA3, whose LoRA library
                # lives behind SA3Backend. The enable/disable calls below
                # already go through the backend seam; this one was missed,
                # so every runtime-fetched Style on an SA3 session failed to
                # register with 'NoneType' object has no attribute
                # 'register_lora' — and a Style that never registers can
                # never be enabled.
                lid = self.backend.register_lora(str(path))
                logger.info("lora_registered id={} path={}", lid, path)
            except Exception as e:
                logger.exception(
                    "lora_register_failed path={} error={}", path, e,
                )
        if not local_disable and not local_enable:
            if local_register:
                # Nothing to refit, but the catalog gained an entry and
                # the client is waiting to see it before enabling.
                self.bus.publish(
                    LoraCatalogUpdate(catalog=self.lora_catalog_payload()),
                )
            return
        for lid in local_disable:
            try:
                self.backend.disable_lora(lid)
                self.virtual_knobs.remove_knob(lora_strength_spec(lid).name)
                logger.info("lora_disabled id={}", lid)
            except Exception as e:
                logger.exception("lora_disable_failed id={} error={}", lid, e)
        for lid, strength in local_enable:
            try:
                self.backend.enable_lora(lid, strength=strength)
                logger.info(
                    "lora_enabled id={} strength={}",
                    lid, strength,
                )
                # Allocate a knob slot so set_lora_strength can be
                # driven by the client's params dict. The knob's shape
                # comes from the registry (lora_strength_spec), never
                # re-declared here; only the default is overridden to
                # the strength we just enabled at (the spec is a fresh
                # instance, so mutating it is safe), so the runner's
                # slider-delta check (set_lora_strength only when the
                # new value differs by > 0.02) doesn't fire a
                # redundant refit on tick 1.
                spec = lora_strength_spec(lid)
                if strength is not None:
                    spec.default = float(strength)
                self.virtual_knobs.add_knob(spec)
            except Exception as e:
                logger.exception("lora_enable_failed id={} error={}", lid, e)
        # Publish the refreshed catalog. No automatic re-encode here.
        # With WYSIWYG prompts the trigger word lives in the visible
        # promptA/promptB text; the client's visible-prepend logic
        # mutates the prompt on toggle and sends a normal
        # prompt-update message.
        # The LoRA set changed, so the lora_str_<id> knob universe did too —
        # refresh the cached validation spec map (atomic ref swap; set_knobs
        # reads it lock-free from the dispatch thread).
        self._rebuild_knob_specs(self._enabled_lora_ids())
        self.bus.publish(LoraCatalogUpdate(catalog=self.lora_catalog_payload()))

    def _apply_depth_pending(self) -> None:
        state = self.state
        with state._lock:
            target = state.pending_depth
            state.pending_depth = None
        if target is None or target == state.current_depth:
            return
        pipe = self.stream.pipeline
        if pipe is None:
            # First tick hasn't built the pipeline yet — re-queue and
            # try again next iteration.
            with state._lock:
                if state.pending_depth is None:
                    state.pending_depth = target
            return
        try:
            pipe.set_depth(target)
            state.current_depth = pipe.depth
            logger.info("pipeline_depth_applied depth={}", pipe.depth)
        except Exception as exc:
            logger.exception(
                "set_depth_failed target={} error={}", target, exc,
            )
            return
        self.bus.publish(DepthApplied(value=state.current_depth))

    def _apply_swap_if_pending(self) -> None:
        state = self.state
        with state._lock:
            new_wf = state.swap_pending.get("waveform")
            tags = state.swap_pending.get("tags")
            requested_key = state.swap_pending.get("key")
            requested_bpm = state.swap_pending.get("bpm")
            requested_time_sig = state.swap_pending.get("time_signature")
            new_fixture_name = state.swap_pending.get("fixture_name")
            new_stem_source_mode = resolve_upload_stem_source_mode(
                new_fixture_name,
                state.swap_pending.get("stem_source_mode"),
                known_fixtures=KNOWN_FIXTURES,
            )
            new_duration_s = state.swap_pending.get("duration_s")
            new_keep = state.swap_pending.get("keep")
            new_grow = state.swap_pending.get("grow")
            new_latent = state.swap_pending.get("latent")
            if new_wf is None:
                return
            state.swap_pending["waveform"] = None
            state.swap_pending["tags"] = None
            state.swap_pending["bpm"] = None
            state.swap_pending["key"] = None
            state.swap_pending["time_signature"] = None
            state.swap_pending["fixture_name"] = None
            state.swap_pending["stem_source_mode"] = None
            state.swap_pending["duration_s"] = None
            state.swap_pending["keep"] = None
            state.swap_pending["grow"] = None
            state.swap_pending["latent"] = None

        # Backend control hook (universal op, family-specific
        # implementation, the handle_set_prompt convention): a backend
        # that owns its source anchor (SA3 SAME-encodes a replacement
        # latent at fixed geometry) defines ``handle_swap_source`` and
        # the ACE prepare_source body below never runs. The ACE backend
        # defines no hook — byte-identical path.
        handle = getattr(self.backend, "handle_swap_source", None)
        if handle is not None:
            self._apply_swap_backend_owned(
                handle, new_wf, new_fixture_name, new_duration_s, new_keep,
                new_grow, new_latent,
            )
            return
        # The upload may carry more than two channels (only a stream
        # layout's encode_source reads them); the body below is stereo.
        if new_wf.shape[0] > 2:
            new_wf = new_wf[:2]
        if new_duration_s:
            # The ACE body below re-derives its geometry from the new
            # source unconditionally, so a resize request has nothing to
            # ask for — but say so rather than dropping the field on the
            # floor (the backend-owned path logs the same way when the
            # capability is off).
            logger.info(
                "swap_duration_ignored backend={} reason=geometry_follows_source",
                self.backend.name,
            )

        # Initialized to None so the finally below can None-guard
        # cleanly in the (rare) case an exception fires between the
        # start of the try and the contextualize bind.
        _swap_ctx = None
        try:
            # Cap at the same ceiling the initial upload used so swaps
            # take advantage of every built engine profile, not a
            # stale 60 s default.
            new_wf = new_wf[:, :int(self.max_seconds * SAMPLE_RATE)]
            rem = new_wf.shape[-1] % self.pool
            if rem:
                new_wf = new_wf[:, :new_wf.shape[-1] - rem]
            new_audio_duration_s = new_wf.shape[1] / SAMPLE_RATE
            # Bind the *new* track on top of the session-scoped
            # binding so any error during the swap body (VAE encode,
            # profile mgmt, prepare_source) carries the track the user
            # *tried* to swap to. Scoped to the swap body only.
            _swap_ctx = logger.contextualize(
                fixture_name=new_fixture_name or None,
                audio_duration_s=round(new_audio_duration_s, 2),
            )
            _swap_ctx.__enter__()
            logger.info(
                "source_swap_start duration_s={:.1f} channels={} "
                "fixture_name={} tags={!r}",
                new_audio_duration_s, new_wf.shape[0],
                new_fixture_name, tags,
            )

            # Profile swap (no-op when the new duration fits the same
            # profile currently loaded). Must run BEFORE prepare_source:
            # VAE-encode is the first GPU consumer and needs the new
            # vae_encode engine bound to its cache.
            #
            # Walk mode pins decoder + vae_decode at walk_window_s
            # while sizing vae_encode to the full new source.
            if self.profile_mgr is not None:
                try:
                    if self.walk_window:
                        self.profile_mgr.ensure_walk_profile(
                            walk_window_s=self.walk_window_s,
                            source_duration_s=new_audio_duration_s,
                        )
                    else:
                        self.profile_mgr.ensure_profile(new_audio_duration_s)
                except EngineNotBuiltError as exc:
                    logger.error(
                        "source_swap_aborted reason=engine_not_built error={}",
                        exc,
                    )
                    self.bus.publish(SwapFailed(
                        error=str(exc), build_command=exc.build_command,
                    ))
                    return
                except TRTProfileLoadError as exc:
                    # Workspace-alloc OOM (or other load failure) during
                    # the profile swap. Profile manager has already
                    # cleared its loaded state; the prior engines were
                    # evicted before the load failed, so this session
                    # cannot continue on this pod. Publish SwapFailed so
                    # the client sees an actionable message instead of
                    # the pipeline crashing on the next tick with a
                    # bare ``'NoneType' object has no attribute 'decode'``.
                    logger.error(
                        "source_swap_aborted reason=trt_load_failed "
                        "component={} engine={} error={}",
                        exc.component, exc.engine_path, exc.cause,
                    )
                    self.bus.publish(SwapFailed(
                        error=(
                            f"GPU memory pressure prevented loading the "
                            f"{exc.component} engine for this source "
                            f"duration. Try a shorter source clip."
                        ),
                    ))
                    return

            new_audio_in = Audio(waveform=new_wf, sample_rate=SAMPLE_RATE)
            new_source, new_bpm, new_key, new_time_sig = (
                _resolve_bpm_key_source(
                    self.session,
                    audio_in=new_audio_in,
                    fixture_name=new_fixture_name,
                    samples=int(new_wf.shape[1]),
                    bpm_override=requested_bpm,
                    key_override=requested_key,
                    time_signature_override=requested_time_sig,
                )
            )
            new_upload_stems, new_stem_error, new_source, new_wf = (
                extract_and_select_upload_stem(
                    new_wf,
                    session=self.session,
                    source=new_source,
                    source_mode=new_stem_source_mode,
                    fixture_name=new_fixture_name,
                    log_context="swap",
                    # We ARE the runner thread: a preempting connection
                    # flips running=False and waits only 45 s for
                    # teardown, so the pending-stems wait (300 s) must
                    # be interruptible or the preemptor builds a second
                    # stack next to this still-resident one.
                    should_abort=lambda: not self.state.running,
                )
            )
            if new_stem_error is not None and new_stem_source_mode != "full":
                self.bus.publish(SwapFailed(
                    error=f"Stem extraction failed: {new_stem_error}",
                ))
                return

            # New-source audio mirror, built unlocked like the rest of
            # the setup work; swapped in (with the epoch bump) under the
            # commit lock below.
            new_canvas = SourceCanvas(
                new_wf.to(new_source.latent.tensor.device),
            )

            # Commit phase: every state / stream / audio_eng mutation
            # for the swap lands under ``state._lock`` so a concurrent
            # ``set_prompt`` / timbre / structure call can't half-overwrite
            # the new track's fields. Setup work above runs unlocked so
            # the dispatcher isn't blocked on prepare_source's VAE encode.
            with state._lock:
                # Use the active timbre reference if one is uploaded;
                # otherwise the new playback source's own latent.
                # Override persists across source swaps.
                self.stream.source = new_source
                state.source = new_source
                state.playback_samples = int(new_wf.shape[-1])
                # Retire the old canvas: a write_audio staged against it
                # epoch-checks at commit and discards itself.
                self.canvas = new_canvas
                state.source_epoch += 1
                tl = state.timbre_latent
                refer = tl if tl is not None else new_source.latent
                state.cond_pair = encode_cond_pair(
                    self.session, tags, refer,
                    new_bpm, new_audio_duration_s, new_key, new_time_sig,
                )
                # Carry promptB across the swap so the blend slider keeps
                # its meaning. If B was identical to A pre-swap, keep it
                # mirrored to skip a second encode pass.
                if state.prompt_text_b != state.prompt_text:
                    state.cond_pair_b = encode_cond_pair(
                        self.session, state.prompt_text_b, refer,
                        new_bpm, new_audio_duration_s, new_key, new_time_sig,
                    )
                else:
                    state.cond_pair_b = state.cond_pair
                    state.prompt_text_b = tags
                self.stream.context_latent = new_source.context_latent
                # Re-derive structure override against the new source
                # length. On failure (e.g. VAE engine couldn't fit the
                # new clip), drop the override rather than block the swap.
                if state.struct_audio is not None:
                    try:
                        self._apply_struct_override()
                    except Exception as exc:
                        logger.exception(
                            "swap_struct_override_dropped error={}", exc,
                        )
                        self._clear_struct_override()
                        self.bus.publish(StructureFailed(
                            error=f"dropped after swap: {exc}",
                        ))
                state.bpm = new_bpm
                state.key = new_key
                state.time_signature = new_time_sig
                state.duration = new_audio_duration_s
                state.prompt_text = tags
                self._refresh_conditioning()
                r = self.runner_holder[0]
                if r is not None:
                    # Source latent length may have changed; rebuild
                    # silence so _update_hint_strength's blend operands
                    # match shapes.
                    r._rebuild_silence_latent()
                    # Force a fresh hint blend on the next tick.
                    r.mark_hint_dirty()

                new_src_np = new_wf.numpy().T
                new_n_channels = new_src_np.shape[1] if new_src_np.ndim > 1 else 1
                state.n_channels = new_n_channels
                self.audio_eng.swap(new_src_np)
                self.audio_eng.position = 0
                # A loop band from the previous song is meaningless
                # against the new buffer — drop it.
                self.audio_eng.loop_band = None

            self.bus.publish(SwapReady(
                duration=len(new_src_np) / SAMPLE_RATE,
                sample_rate=SAMPLE_RATE,
                channels=new_n_channels,
                bpm=new_bpm,
                key=new_key,
                time_signature=new_time_sig,
                fixture_name=new_fixture_name,
                initial_buffer=new_src_np,
                stems=new_upload_stems,
                stem_source_mode=new_stem_source_mode if new_upload_stems is not None else None,
                stem_error=new_stem_error if new_upload_stems is None else None,
                source_epoch=state.source_epoch,
            ))
            logger.info(
                "source_swap_complete duration_s={:.1f}",
                len(new_src_np) / SAMPLE_RATE,
            )
        except Exception as exc:
            logger.opt(exception=True).error(
                "source_swap_error error={}", exc,
            )
            self.bus.publish(SwapFailed(error=str(exc)))
        finally:
            # Always pop the swap-scoped contextualize.
            if _swap_ctx is not None:
                try:
                    _swap_ctx.__exit__(None, None, None)
                except Exception:
                    pass

    def _apply_swap_backend_owned(
        self, handle, new_wf, fixture_name, duration_s=None, keep=None,
        grow=None, latent=None,
    ) -> None:
        """Swap for backends that own their source anchor (the
        ``handle_swap_source`` hook — SA3). None of the ACE body
        applies: no TRT profile management, no BPM/key detection or
        conditioning re-encode (the backend owns conditioning; nullable
        metadata per the capability mask), no stem extraction or canvas
        (both capability-gated off). The backend re-encodes its anchor;
        by default at the session's fixed create-time geometry, with the
        client buffer padded/truncated to the UNCHANGED playback length.

        ``duration_s`` — honored only when the backend declares
        ``swap_resize`` — asks the backend to re-derive its render
        geometry for the new source instead (fresh conditioning + DiT +
        pipeline at the new window); the hook then returns the new
        playback length and the session's duration/buffer follow it, so
        ``SwapReady`` carries the RESIZED geometry to the client.
        ``keep`` (the wire's optional per-stream keep) is passed to the
        hook as ``keep=`` only when present; ``grow`` (the wire's optional
        grow field) likewise as ``grow=``, and ``latent`` (the streams the
        swap gives as latents, ``{k: [C, L]}``) as ``latent=``.

        Publishes :class:`SwapReady` / :class:`SwapFailed` like the ACE
        body. Runner thread (before_tick), like everything above."""
        state = self.state
        try:
            resize_s = None
            if duration_s:
                if getattr(self.backend.capabilities(), "swap_resize", False):
                    resize_s = float(duration_s)
                else:
                    logger.info(
                        "swap_duration_ignored backend={} reason=no_swap_resize",
                        self.backend.name,
                    )
            # The truncation ceiling: the session's playable length —
            # lifted to the requested window on a resize, so a LONGER
            # new source isn't pre-cut back to the old geometry before
            # the backend ever sees it (the backend clamps the request
            # to its own caps; the buffer pad/truncate below re-aligns).
            # The ceiling itself is backend-owned (``max_duration_s``,
            # optional like every other family hook here) — this body
            # stays free of family constants.
            cap_s = self.max_seconds
            if resize_s is not None:
                read_cap = getattr(self.backend, "max_duration_s", None)
                ceiling = read_cap() if read_cap is not None else None
                cap_s = max(
                    cap_s, min(resize_s, ceiling) if ceiling else resize_s,
                )
            wf = new_wf[:, : int(cap_s * SAMPLE_RATE)].float()
            if wf.shape[0] == 1:
                # Stereo delivery geometry (sa3_session create parity):
                # upmix a mono upload rather than hand the backend a
                # 1-channel anchor against stereo patches.
                wf = wf.repeat(2, 1)
            logger.info(
                "source_swap_start backend_owned={} duration_s={:.1f} "
                "channels={} fixture_name={} resize_s={}",
                self.backend.name, wf.shape[-1] / SAMPLE_RATE,
                wf.shape[0], fixture_name, resize_s,
            )
            hook_kw = {} if resize_s is None else {"duration_s": resize_s}
            if keep is not None:
                hook_kw["keep"] = keep
            if grow is not None:
                hook_kw["grow"] = grow
            if latent is not None:
                hook_kw["latent"] = latent
            new_playback = handle(wf, SAMPLE_RATE, **hook_kw)

            # Fresh client buffer: the (truncated) new source at the
            # delivery rate, zero-padded out to the session's render
            # geometry — unchanged for a plain swap (the create-time
            # shape, so the wire duration doesn't move), the backend's
            # returned length after a resize.
            # The client buffer is stereo whatever the upload carried
            # (channels past the first two are for the backend's anchor
            # encode only; see SA3Backend.handle_swap_source).
            src_np = wf[:2].cpu().numpy().T.copy()   # [N, C] float32
            with state._lock:
                if new_playback:
                    state.playback_samples = int(new_playback)
                    state.duration = new_playback / SAMPLE_RATE
                    # Later swap truncation follows the new window
                    # (the same role max_seconds plays from create).
                    self.max_seconds = float(
                        self.backend.playable_duration_s()
                        or state.duration,
                    )
                n_play = int(state.playback_samples)
                if src_np.shape[0] < n_play:
                    src_np = np.concatenate([
                        src_np,
                        np.zeros(
                            (n_play - src_np.shape[0], src_np.shape[1]),
                            dtype=src_np.dtype,
                        ),
                    ])
                else:
                    src_np = src_np[:n_play]
                # A backend delivering more than one channel pair (a
                # stream layout's side-by-side delivery), or one that
                # says it never delivers its source (``source_delivered``,
                # a layout of held renders), plays its own renders, never
                # the upload: the upload only conditions the next slots. A plain swap therefore leaves the
                # playing buffer, the playhead and the loop band as they
                # are (the renders replace the audio slot by slot); only
                # a buffer that does not fit the delivery geometry yet (a
                # resize, or a stereo create-time buffer) becomes a silent
                # one at the delivery channel count, which the renders
                # fill.
                geometry = getattr(self.backend, "geometry", None)
                deliver_ch = int(geometry().channels) if geometry else 2
                delivered = getattr(self.backend, "source_delivered", None)
                plays_source = bool(delivered()) if delivered else True
                keep = False
                if deliver_ch > 2 or not plays_source:
                    current = self.audio_eng.current
                    keep = (
                        not new_playback
                        and current is not None
                        and tuple(current.shape) == (n_play, deliver_ch)
                    )
                    if keep:
                        src_np = np.array(current, dtype=np.float32)
                    else:
                        src_np = np.zeros(
                            (src_np.shape[0], deliver_ch), dtype=np.float32,
                        )
                state.n_channels = int(src_np.shape[1])
                # Retire anything staged against the old source (ACE
                # parity; inert for backends without write_audio).
                state.source_epoch += 1
                if not keep:
                    self.audio_eng.swap(src_np)
                    self.audio_eng.position = 0
                    # A loop band from the previous song is meaningless
                    # against the new buffer — drop it.
                    self.audio_eng.loop_band = None

            self.bus.publish(SwapReady(
                duration=len(src_np) / SAMPLE_RATE,
                sample_rate=SAMPLE_RATE,
                channels=int(src_np.shape[1]),
                bpm=state.bpm,
                key=state.key,
                time_signature=state.time_signature,
                fixture_name=fixture_name,
                initial_buffer=src_np,
                source_epoch=state.source_epoch,
                kept=keep,
            ))
            logger.info(
                "source_swap_complete backend_owned duration_s={:.1f}",
                len(src_np) / SAMPLE_RATE,
            )
        except Exception as exc:
            logger.opt(exception=True).error(
                "source_swap_error backend_owned error={}", exc,
            )
            self.bus.publish(SwapFailed(error=str(exc)))

    # ---- Internal helpers ----------------------------------------------

    def _active_refer_latent(self):
        tl = self.state.timbre_latent
        return tl if tl is not None else self.state.source.latent

    def _refresh_conditioning(self):
        """Recompose ``stream.conditioning`` from the cached A/B pairs,
        current timbre strength, and current prompt blend."""
        state = self.state
        if state.cond_pair is None:
            # Families that own their conditioning (backend control
            # hooks) carry no cached pairs; interp-method flips and
            # other incidental callers are no-ops here.
            return
        cs_a, cf_a = state.cond_pair
        ca = blend_for_strength(
            cs_a, cf_a, state.timbre_strength, method=state.interp_timbre,
        )
        pb = state.prompt_blend
        if pb <= 0.001:
            self.stream.conditioning = ca
            return
        cs_b, cf_b = state.cond_pair_b
        cb = blend_for_strength(
            cs_b, cf_b, state.timbre_strength, method=state.interp_timbre,
        )
        if pb >= 0.999:
            self.stream.conditioning = cb
            return
        # The A↔B crossfade defaults to slerp: linear averaging collapses
        # the conditioning norm at the midpoint, so blend≈0.5 of two
        # unrelated prompts is under-conditioned and sounds washed out.
        # Both paths are operator-switchable live (set_interp_method).
        self.stream.conditioning = blend_for_strength(
            ca, cb, pb, method=state.interp_prompt,
        )

    def _load_fixture_waveform(self, name: str) -> torch.Tensor:
        """Read a known fixture WAV from the local HF cache into a
        ``[≤2, N]`` float32 tensor. Used by the ``set_*_fixture``
        fast path so a Library pick doesn't round-trip through the
        client."""
        if name not in KNOWN_FIXTURES:
            raise ValueError(f"unknown fixture: {name}")
        # Lazy import: the byte-upload path doesn't pull soundfile.
        import soundfile as sf

        path = audio_fixture(name)
        audio_data, sr = sf.read(str(path), always_2d=True)
        if sr != SAMPLE_RATE:
            raise ValueError(
                f"fixture {name!r} sample rate {sr}, expected {SAMPLE_RATE}",
            )
        return torch.from_numpy(audio_data.T.copy()).float()[:2]

    def _apply_struct_override(self):
        """(Re)derive the override's context_latent against the
        current playback source length and replace stream.source with
        one that carries it. No-op when no override is active."""
        state = self.state
        if state.struct_audio is None:
            return
        target = state.playback_samples
        wf = state.struct_audio
        if wf.shape[-1] > target:
            wf = wf[:, :target]
        elif wf.shape[-1] < target:
            wf = torch.nn.functional.pad(wf, (0, target - wf.shape[-1]))
        # Sidecar fast path: known fixture + matching sample count =>
        # cached context_latent is exactly what prepare_source would
        # produce. Skips ~500ms of VAE+extract.
        sc = (
            _try_load_sidecar(
                state.struct_name,
                samples=int(wf.shape[-1]),
            )
            if state.struct_name else None
        )
        if sc is not None:
            device = self.session.handler.device
            dtype = self.session.handler.dtype
            state.struct_context = Latent(
                tensor=sc.context_latent.to(device, dtype).contiguous(),
            )
            logger.debug(
                "structure_override_sidecar_hit name={}",
                state.struct_name,
            )
        else:
            audio_in = Audio(waveform=wf, sample_rate=SAMPLE_RATE)
            prepared = self.session.prepare_source(audio_in)
            state.struct_context = prepared.context_latent
        # state.source keeps the unmodified playback PreparedSource so
        # clear can restore it as-is. stream.source carries the
        # overridden context_latent for the runner to read.
        self.stream.source = PreparedSource(
            latent=state.source.latent,
            context_latent=state.struct_context,
        )
        r = self.runner_holder[0]
        if r is not None:
            r.mark_hint_dirty()

    def _clear_struct_override(self):
        state = self.state
        state.struct_audio = None
        state.struct_context = None
        state.struct_name = None
        self.stream.source = state.source
        r = self.runner_holder[0]
        if r is not None:
            r.mark_hint_dirty()

    def _apply_timbre_waveform(self, t_wf: torch.Tensor, name: str) -> float:
        """Mutate timbre state for a new ref. Returns post-truncation
        duration (seconds). Rolls back to prior state and re-raises on
        any failure."""
        state = self.state
        prev_timbre_latent = state.timbre_latent
        prev_timbre_name = state.timbre_name
        prev_cond_pair = state.cond_pair
        prev_cond_pair_b = state.cond_pair_b
        prev_stream_cond = self.stream.conditioning
        try:
            cap = int(state.duration * SAMPLE_RATE)
            t_wf = t_wf[:, :cap]
            rem = t_wf.shape[-1] % self.pool
            if rem:
                t_wf = t_wf[:, :t_wf.shape[-1] - rem]
            if t_wf.shape[-1] < self.pool:
                raise ValueError("timbre clip too short")
            clip_s = t_wf.shape[-1] / SAMPLE_RATE
            sc = _try_load_sidecar(
                name, samples=int(t_wf.shape[-1]),
            )
            if sc is not None:
                device = self.session.handler.device
                dtype = self.session.handler.dtype
                timbre_latent = Latent(
                    tensor=sc.latent.to(device, dtype).contiguous(),
                )
                logger.debug("timbre_sidecar_hit name={}", name)
            else:
                timbre_audio = Audio(
                    waveform=t_wf, sample_rate=SAMPLE_RATE,
                )
                logger.debug(
                    "timbre_vae_encode_start clip_s={:.1f} channels={}",
                    clip_s, t_wf.shape[0],
                )
                timbre_latent = self.session.encode_audio(timbre_audio)
                logger.debug(
                    "timbre_vae_encode_done latent_shape={}",
                    tuple(timbre_latent.tensor.shape),
                )
            state.timbre_latent = timbre_latent
            state.timbre_name = name
            state.cond_pair = encode_cond_pair(
                self.session, state.prompt_text, timbre_latent,
                state.bpm, state.duration, state.key,
                state.time_signature,
            )
            # Re-encode B against the new timbre too.
            if state.prompt_text_b != state.prompt_text:
                state.cond_pair_b = encode_cond_pair(
                    self.session, state.prompt_text_b, timbre_latent,
                    state.bpm, state.duration, state.key,
                    state.time_signature,
                )
            else:
                state.cond_pair_b = state.cond_pair
            self._refresh_conditioning()
            return clip_s
        except Exception:
            state.timbre_latent = prev_timbre_latent
            state.timbre_name = prev_timbre_name
            state.cond_pair = prev_cond_pair
            state.cond_pair_b = prev_cond_pair_b
            self.stream.conditioning = prev_stream_cond
            raise

    def _apply_structure_waveform(self, s_wf: torch.Tensor, name: str) -> tuple[float, float]:
        """Stash a structure-ref waveform and re-derive the override's
        context_latent against the current playback length. Returns
        ``(clip_s, target_s)``. Rolls back on failure."""
        state = self.state
        s_wf = s_wf[:2]
        try:
            state.struct_audio = s_wf
            state.struct_name = name
            clip_s = s_wf.shape[-1] / SAMPLE_RATE
            target_s = state.playback_samples / SAMPLE_RATE
            self._apply_struct_override()
            return clip_s, target_s
        except Exception:
            state.struct_audio = None
            state.struct_context = None
            state.struct_name = None
            self.stream.source = state.source
            raise

    def _apply_ref(
        self,
        kind: str,
        name: str,
        waveform_fn,
        origin_label: str,
    ) -> None:
        """Shared load → apply → publish flow for
        ``set_{timbre,structure}_{source,fixture}``.

        ``waveform_fn`` returns the decoded waveform tensor (varies
        across the four entry points). ``origin_label`` is the log
        label distinguishing source-uploaded vs server-side fixture.
        """
        try:
            wf = waveform_fn()
            if kind == "timbre":
                clip_s = self._apply_timbre_waveform(wf, name)
                self.bus.publish(TimbreSet(name=name, duration=clip_s))
                extra = f"({clip_s:.1f}s)"
            else:
                clip_s, target_s = self._apply_structure_waveform(wf, name)
                self.bus.publish(StructureSet(name=name, duration=clip_s))
                extra = f"({clip_s:.1f}s, fitted to {target_s:.1f}s)"
            logger.info(
                "ref_applied kind={} origin={} name={} detail={}",
                kind, origin_label, name, extra,
            )
        except Exception as exc:
            logger.opt(exception=True).error(
                "ref_apply_failed kind={} origin={} name={} error={}",
                kind, origin_label, name, exc,
            )
            if kind == "timbre":
                self.bus.publish(TimbreFailed(error=str(exc)))
            else:
                self.bus.publish(StructureFailed(error=str(exc)))

    # ---- Public typed operations --------------------------------------
    #
    # Each method is safe to call from any thread. Origin is metadata
    # for log traceability except on the two origin-dependent verbs
    # (:meth:`set_knobs` and :meth:`set_prompt_blend`) where
    # ``CommandOrigin.EXTERNAL`` echoes instead of applying.
    #
    # Activity-ts gating: every method bumps ``state.last_activity_ts``
    # so the idle pause re-arms on any operation. :meth:`set_knobs`
    # additionally gates on the raw-dict differing from the previous
    # one (the 125 Hz heartbeat would otherwise defeat the pause).

    def set_knobs(
        self,
        raw: dict,
        playback_pos: float | None = None,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
        client_time: float | None = None,
        slice_lead_s: float | None = None,
        render_anchor_s=_RENDER_ANCHOR_UNSET,
        render_anchor_queue_s=_RENDER_ANCHOR_UNSET,
        sa3_preservation_curve=_RENDER_ANCHOR_UNSET,
    ) -> None:
        """Apply or echo a knob update. ``raw`` is the unfiltered
        wire dict; values land in ``virtual_knobs`` only on PRIMARY.
        EXTERNAL emits :class:`ParamsEcho` so the primary transport's
        UI tween owns the smoothed sequence.

        ``playback_pos`` is the client's audible playhead, or ``None`` when
        this frame carries no clock. A missing clock leaves the prior position
        untouched.

        ``render_anchor_s`` is sticky three-state placement: omitted retains
        the current anchor, a finite float sets it, and ``None`` clears it.

        ``render_anchor_queue_s`` is the batch counterpart (list of anchor
        seconds): omitted retains the current queue, a list REPLACES it, and
        ``None``/empty clears it. The runner renders queued anchors
        back-to-back whenever the scalar anchor is clear (scalar preempts,
        queue resumes). Setting a non-empty queue bumps the activity clock so
        an idle-paused pipeline wakes up to drain it — unlike the scalar
        anchor, which is re-sent every tick by warming clients and must NOT
        hold the GPU out of its idle pause.

        ``client_time`` is the client's monotonic send stamp (seconds,
        arbitrary origin) when the transport carries one. It feeds the
        report-staleness estimate published to the runner's playhead
        clock alongside ``playback_pos`` — see
        :class:`~acestep.streaming.pipeline_runner.ReportStalenessEstimator`.

        ``slice_lead_s`` is the client's worst observed slice landing
        lead since its previous report (see the wire contract); the
        runner widens its playback lead until these stay positive."""
        state = self.state
        raw = dict(raw or {})
        # The list is a protocol sidecar, not a scalar knob. Keep validation
        # here so WS and direct session callers share the same behavior.
        # Also sanitize the internal key on raw/MCP calls (unknown knobs
        # normally pass through), preventing malformed arrays from entering
        # the render loop or unsupported backends.
        from acestep.streaming.preservation import parse_preservation_curve
        if sa3_preservation_curve is not _RENDER_ANCHOR_UNSET:
            raw["sa3_preservation_curve"] = sa3_preservation_curve
        if "sa3_preservation_curve" in raw:
            value = raw.pop("sa3_preservation_curve")
            if self.backend.capabilities().source_preservation:
                try:
                    raw["sa3_preservation_curve"] = parse_preservation_curve(value)
                except ValueError:
                    pass  # retain the last valid KnobState value
        # Activity gating: only bump on a real change. ``playback_pos``
        # advances every tick but is excluded from the diff because
        # it's a clock, not user input.
        if raw != state.last_params_raw:
            state.last_activity_ts = time.monotonic()
            # Knob→ear latency marker: log the denoise value + the playhead
            # at the instant a real knob change lands, so the lat_decode
            # line for the first slice carrying it can be correlated.
            if os.environ.get("DEMON_LAT_TRACE", "") not in ("", "0"):
                _prev = state.last_params_raw or {}
                _changed = sorted(
                    k for k in set(raw) | set(_prev)
                    if raw.get(k) != _prev.get(k)
                )
                logger.info(
                    "lat_knob origin={} playback_s={:.3f} changed={} "
                    "denoise={}",
                    origin.value,
                    float(playback_pos) if playback_pos is not None else -1.0,
                    _changed,
                    raw.get("denoise"),
                )
            state.last_params_raw = dict(raw)
            logger.debug(
                "params_changed origin={} raw_keys={}",
                origin.value, sorted(raw.keys()),
            )
        if origin is CommandOrigin.EXTERNAL:
            self.bus.publish(ParamsEcho(raw=dict(raw)))
            return
        # Enforce the knob contract on the load-bearing path: clamp numerics
        # to [min,max], coerce ints, drop invalid enum/bool values. Unknown
        # keys (curve specs, the playback clock) pass through untouched.
        # Silent clamp — never reject a 125 Hz tick over one bad value.
        clean, _errors = coerce_knob_values(raw, self._knob_specs_by_name)
        staleness_s = 0.0
        if client_time is not None:
            try:
                staleness_s = self._report_staleness.staleness_s(
                    client_time, time.monotonic(),
                )
            except Exception:
                staleness_s = 0.0
        with state._lock:
            self.virtual_knobs.update(clean)
            try:
                if playback_pos is not None:
                    self.audio_eng.position = int(playback_pos * SAMPLE_RATE) % max(
                        1, len(self.audio_eng.current),
                    )
                    self.audio_eng.position_report_wall_s = time.monotonic()
                if render_anchor_s is not _RENDER_ANCHOR_UNSET:
                    self.audio_eng.render_anchor_s = render_anchor_s
                if render_anchor_queue_s is not _RENDER_ANCHOR_UNSET:
                    queue = list(render_anchor_queue_s or [])
                    self.audio_eng.set_render_anchor_queue(queue)
                    if queue:
                        state.last_activity_ts = time.monotonic()
                    # Rare (one message per prewarm batch) — log for
                    # traceability of the drain the client will confirm.
                    logger.info(
                        "render_anchor_queue_set n={} first={} last={}",
                        len(queue),
                        round(queue[0], 3) if queue else None,
                        round(queue[-1], 3) if queue else None,
                    )
                self.audio_eng.position_staleness_s = staleness_s
                if slice_lead_s is not None:
                    self.audio_eng.observed_slice_lead_s = slice_lead_s
                    self.audio_eng.observed_slice_lead_wall_s = time.monotonic()
            except Exception:
                pass

    @requires_capability("loop_band", "loop_band")
    def set_loop_band(
        self,
        start_sec: float | None,
        end_sec: float | None,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Arm / move / clear the playback loop band. The worklet
        replays only ``[start_sec, end_sec]`` (wrapping end→start);
        the runner wraps its predictive decode target inside the band
        too. Null / degenerate range clears."""
        self.state.last_activity_ts = time.monotonic()
        try:
            if start_sec is None or end_sec is None or float(end_sec) - float(start_sec) <= 0.0:
                self.audio_eng.loop_band = None
            else:
                self.audio_eng.loop_band = (float(start_sec), float(end_sec))
        except (TypeError, ValueError):
            self.audio_eng.loop_band = None

    def set_analysis_tap(
        self,
        tap: str,
        enabled: bool,
        options: dict | None = None,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Enable, re-configure or disable the live analysis tap ``tap``
        (a registered analyzer name, :mod:`acestep.analysis.registry`).

        Enabling an already-enabled tap replaces it (new options, fresh
        ``clear``). Analyzer problems (unknown name, unavailable here, bad
        options, engine refused) never raise: they go out as
        :class:`AnalysisState` with ``error`` set. Applies identically
        from any origin. A no-op once the session is closing."""
        del origin  # not origin-sensitive; accepted for transport symmetry
        tap = str(tap or "")
        with self._analysis_lock:
            if self._analysis_closed:
                return
            existing = self._analysis_taps.pop(tap, None)
            if existing is not None:
                existing.stop(publish=not enabled)
            if not enabled:
                if existing is None:
                    self.bus.publish(AnalysisState(
                        tap=tap, enabled=False, engine="", size="",
                        licence="", mode="off",
                    ))
                return
            new_tap = self._build_analysis_tap(tap, options)
            if new_tap is not None and new_tap.start():
                self._analysis_taps[tap] = new_tap

    def _build_analysis_tap(self, tap: str, options):
        """Validate ``tap`` + ``options`` through the registry and build
        the tap, or publish the user-facing error and return None."""
        from acestep.analysis.registry import get_analyzer
        from acestep.analysis.tap import AnalysisTap

        licence = ""
        try:
            spec = get_analyzer(tap)
            licence = spec.licence
            reason = spec.probe()
            if reason is not None:
                raise ValueError(reason)
            if options is not None and not isinstance(options, dict):
                raise ValueError("options must be an object")
            clean = spec.validate_options(options)
            spec.resolve_size(clean.get("size"))
        except KeyError as exc:
            message = str(exc.args[0]) if exc.args else f"unknown analyzer {tap!r}"
            return self._analysis_error(tap, licence, message)
        except Exception as exc:  # noqa: BLE001 - user-facing, never raised
            return self._analysis_error(tap, licence, str(exc) or type(exc).__name__)
        submitter = self._analysis_submitter
        if submitter is None:
            try:
                from acestep.analysis.host import get_host

                submitter = self._analysis_submitter = get_host()
            except Exception as exc:  # noqa: BLE001
                return self._analysis_error(
                    tap, licence, f"analysis host unavailable: {exc}",
                )
        caps = self.backend.capabilities()
        return AnalysisTap(
            spec=spec,
            options=clean,
            submitter=submitter,
            audio_eng=self.audio_eng,
            bus=self.bus,
            refines_audio=bool(getattr(caps, "refines_audio", True)),
            generates_audio=bool(getattr(caps, "generates_audio", True)),
            # A canvas that is final without being written (a static clip)
            # tells the observer its frontier through this optional hook.
            frontier_fn=getattr(self.backend, "analysis_frontier_s", None),
            source_epoch=int(getattr(self.state, "source_epoch", 0) or 0),
            next_seq=lambda: next(self._analysis_seq),
        )

    def _analysis_error(self, tap: str, licence: str, message: str) -> None:
        logger.warning("analysis_tap_rejected tap={} error={}", tap, message)
        self.bus.publish(AnalysisState(
            tap=tap, enabled=False, engine="", size="", licence=licence,
            mode="off", error=message,
        ))
        return None

    def _close_analysis_taps(self) -> None:
        """Stop every analysis tap (bounded join each); later enables are
        no-ops. Called by :meth:`close` before the bus closes."""
        if not hasattr(self, "_analysis_lock"):
            return  # construction failed before the analysis state existed
        with self._analysis_lock:
            self._analysis_closed = True
            taps = list(self._analysis_taps.values())
            self._analysis_taps.clear()
        for t in taps:
            try:
                t.close()
            except Exception as exc:  # noqa: BLE001 - teardown must not raise
                logger.warning("analysis_tap_close_raised tap={} error={}", t.name, exc)

    def set_prompt(
        self,
        tags: str,
        *,
        tags_b: str | None = None,
        bpm: int | float | str | None = None,
        key: str | None = None,
        time_signature: str | None = None,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Re-encode A (and optionally B) against the active timbre
        reference and refresh the live conditioning. Publishes
        :class:`PromptApplied`."""
        state = self.state
        state.last_activity_ts = time.monotonic()

        # Backend control hook (universal op, family-specific
        # implementation): a backend that owns its own conditioning
        # (SA3 re-runs ``prepare_cond`` and swaps the bundle) defines
        # ``handle_set_prompt`` and the ACE encode path below never
        # runs. The ACE backend defines no hook — byte-identical path.
        handle = getattr(self.backend, "handle_set_prompt", None)
        if handle is not None:
            with state._lock:
                state.prompt_text = tags
                state.prompt_text_b = tags_b if tags_b else tags
            logger.info(
                "prompt_set origin={} tags={!r} tags_b={!r} backend={}",
                origin.value, tags, tags_b, self.backend.name,
            )
            handle(tags, tags_b=tags_b)
            self.bus.publish(PromptApplied(tags=tags))
            return
        with state._lock:
            bpm_override = _normalize_bpm_override(bpm)
            if bpm_override is not None:
                state.bpm = bpm_override
            ts_override = _normalize_time_signature(time_signature)
            if ts_override is not None:
                state.time_signature = ts_override
            refer = self._active_refer_latent()
            key_used = key or state.key
            logger.info(
                "prompt_set origin={} tags={!r} tags_b={!r} bpm={} key={} time_signature={}",
                origin.value, tags, tags_b, state.bpm, key_used,
                state.time_signature,
            )
            state.cond_pair = encode_cond_pair(
                self.session, tags, refer, state.bpm, state.duration,
                key_used, state.time_signature,
            )
            state.prompt_text = tags
            if tags_b and tags_b != tags:
                state.cond_pair_b = encode_cond_pair(
                    self.session, tags_b, refer, state.bpm, state.duration,
                    key_used, state.time_signature,
                )
                state.prompt_text_b = tags_b
            else:
                state.cond_pair_b = state.cond_pair
                state.prompt_text_b = tags
            self._refresh_conditioning()
        self.bus.publish(PromptApplied(tags=tags))

    def set_prompt_blend(
        self,
        value: float,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Crossfade between the cached A/B prompt cond pairs by
        ``value`` ∈ [0, 1]. EXTERNAL emits :class:`PromptBlendEcho`
        only (the primary transport's UI owns the smoothed tween)."""
        self.state.last_activity_ts = time.monotonic()
        v = max(0.0, min(1.0, float(value)))
        if origin is CommandOrigin.EXTERNAL:
            self.bus.publish(PromptBlendEcho(value=v))
            return
        # Backend control hook — same pattern as set_prompt: MRT2 lerps
        # cached style embeddings in its sidecar; ACE recomposes the
        # cached conditioning pairs below.
        handle = getattr(self.backend, "handle_set_prompt_blend", None)
        if handle is not None:
            with self.state._lock:
                self.state.prompt_blend = v
            handle(v)
            logger.debug(
                "prompt_blend_set origin={} value={:.3f} backend={}",
                origin.value, v, self.backend.name,
            )
            return
        with self.state._lock:
            self.state.prompt_blend = v
            self._refresh_conditioning()
        logger.debug("prompt_blend_set origin={} value={:.3f}", origin.value, v)

    def set_interp_method(
        self,
        path: str,
        method: str,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Switch the interpolation path for one of the four live blends
        (``prompt`` / ``timbre`` / ``structure`` / ``feedback``) between
        ``"slerp"`` and ``"linear"``. Applies for both origins (the
        setting is discrete, not a smoothed slider, so there's no UI
        tween to defer to). Unknown ``path``/``method`` are ignored."""
        path = str(path)
        method = str(method)
        if path not in INTERP_PATHS or method not in INTERP_METHODS:
            logger.warning(
                "set_interp_method_ignored path={} method={}", path, method,
            )
            return
        self.state.last_activity_ts = time.monotonic()
        with self.state._lock:
            setattr(self.state, f"interp_{path}", method)
            # prompt/timbre feed the cached conditioning; recompute now so
            # the change is audible without waiting on a slider move.
            if path in ("prompt", "timbre"):
                self._refresh_conditioning()
        if path == "structure":
            # The runner only rebuilds the hint blend when it's marked
            # dirty or the strength slider moves; flipping the method has
            # to force a rebuild or the change wouldn't land until the
            # next slider touch.
            r = self.runner_holder[0]
            if r is not None:
                r.mark_hint_dirty()
        logger.info(
            "set_interp_method origin={} path={} method={}",
            origin.value, path, method,
        )

    @requires_capability("depth", "set_depth")
    def set_depth(
        self,
        value: int,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Stage a pipeline-depth retune. The runner applies it inside
        ``before_tick`` and publishes :class:`DepthApplied` with the
        clamped value."""
        self.state.last_activity_ts = time.monotonic()
        v = max(MIN_PIPELINE_DEPTH, min(int(value), self.max_pipeline_depth))
        with self.state._lock:
            self.state.pending_depth = v
        logger.info(
            "set_depth_requested origin={} value={}", origin.value, v,
        )

    @requires_capability("lora", "enable_lora")
    def enable_lora(
        self,
        lora_id: str,
        strength: float | None = None,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Stage a LoRA enable. The atomic-strength contract holds:
        the next refit lands at ``strength`` in one shot (no
        first-window-without-LoRA artifact).

        ``lora_id`` may be an exact catalog id or a case-insensitive
        stem/display-name alias; the enable is staged (and later echoed
        by ``lora_enabled`` and the catalog broadcast) under the
        canonical id."""
        self.state.last_activity_ts = time.monotonic()
        lora_id = self._resolve_lora_id(str(lora_id))
        with self.state._lock:
            self.state.pending_enable.append((lora_id, strength))
        logger.info(
            "enable_lora_requested origin={} id={} strength={}",
            origin.value, lora_id, strength,
        )

    @requires_capability("lora", "add_lora")
    def add_lora(
        self,
        url: str,
        lora_id: str,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Fetch a LoRA over HTTP into the library and register it.

        The engine's catalog is built by ``register_library()`` at engine
        init, so a LoRA that did not exist at boot can never be enabled —
        this is the way in for one trained after the pod started.

        Downloads on a worker thread: a ~170 MB fetch must not sit in the
        dispatch path, let alone the tick. The finished file is queued
        onto ``pending_register`` and picked up by the next
        ``before_tick`` drain, so the catalog mutation still serializes
        with the streaming pipeline like every other LoRA change.

        Returns immediately. The client learns it worked by seeing the id
        appear in ``lora_catalog``.
        """
        lid = _sanitize_lora_id(lora_id)
        if not lid:
            logger.warning("add_lora_rejected reason=bad_id id={!r}", lora_id)
            return
        if not _lora_url_allowed(url):
            logger.warning(
                "add_lora_rejected reason=host_not_allowed id={} url={!r}",
                lid, url,
            )
            return
        self.state.last_activity_ts = time.monotonic()
        logger.info(
            "add_lora_requested origin={} id={} url={}",
            origin.value, lid, url,
        )
        threading.Thread(
            target=self._fetch_lora_blocking,
            args=(str(url), lid),
            name=f"lora-fetch-{lid}",
            daemon=True,
        ).start()

    def _fetch_lora_blocking(self, url: str, lora_id: str) -> None:
        """Worker body for :meth:`add_lora`. Never raises into the thread
        runner — a failed fetch is logged and the client simply never sees
        the id appear."""
        from acestep.paths import user_loras_dir

        # Isolated from the baked catalog: this pod goes to someone else
        # next, and close() wipes exactly what this session fetched.
        dest = user_loras_dir() / f"{lora_id}.safetensors"
        if dest.exists():
            # Already on disk from an earlier session. Re-register rather
            # than re-download: register_lora is idempotent, and this is
            # the common case for someone reloading their own LoRA.
            logger.info("lora_fetch_skipped id={} reason=already_present", lora_id)
            with self.state._lock:
                self.state.pending_register.append(str(dest))
                self._fetched_loras.add(lora_id)
            return
        # Download to a temp sibling and rename, so a dropped connection
        # can't leave a truncated .safetensors that the next scan would
        # happily register and the engine would fail to parse.
        tmp = dest.with_suffix(".safetensors.partial")
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            written = 0
            req = urllib.request.Request(url, headers={"User-Agent": "demon-pod"})
            with urllib.request.urlopen(req, timeout=_LORA_FETCH_TIMEOUT_S) as r:
                declared = int(r.headers.get("Content-Length") or 0)
                if declared > _LORA_MAX_BYTES:
                    raise ValueError(
                        f"LoRA is {declared} bytes; cap is {_LORA_MAX_BYTES}"
                    )
                with open(tmp, "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        written += len(chunk)
                        # Enforce the cap even when the server lied about
                        # (or omitted) Content-Length.
                        if written > _LORA_MAX_BYTES:
                            raise ValueError("LoRA exceeded the size cap mid-stream")
                        f.write(chunk)
            if written == 0:
                raise ValueError("empty response")
            tmp.rename(dest)
            logger.info(
                "lora_fetched id={} bytes={} in={:.1f}s",
                lora_id, written, time.monotonic() - t0,
            )
            with self.state._lock:
                self.state.pending_register.append(str(dest))
                self._fetched_loras.add(lora_id)
        except Exception as e:
            logger.warning("lora_fetch_failed id={} error={}", lora_id, e)
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    @requires_capability("lora", "disable_lora")
    def disable_lora(
        self,
        lora_id: str,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Same alias resolution as :meth:`enable_lora` — a client that
        enabled by alias must be able to disable by the same name."""
        self.state.last_activity_ts = time.monotonic()
        lora_id = self._resolve_lora_id(str(lora_id))
        with self.state._lock:
            self.state.pending_disable.append(lora_id)
        logger.info(
            "disable_lora_requested origin={} id={}",
            origin.value, lora_id,
        )

    def bounce(
        self,
        request_id: str,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Queue a full-window render reflecting every command sent
        before this one. Answered on the bus with :class:`BounceReady`
        or :class:`BounceFailed` (unsupported backend, timeout). Read
        only: generation is not interrupted."""
        state = self.state
        state.last_activity_ts = time.monotonic()
        if not self.backend.capabilities().bounce:
            self.bus.publish(BounceFailed(
                request_id=request_id,
                error=f"backend {self.backend.name!r} cannot bounce",
            ))
            return
        with state._lock:
            self._bounces.append(
                [request_id, None, time.monotonic() + BOUNCE_TIMEOUT_S],
            )
        logger.info("bounce_requested origin={} id={}", origin.value, request_id)

    def result_latent(
        self,
        token: str,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Queue a ``result_latent`` request: the latent the backend is
        rendering now, copied on the session thread (where no slot can
        land mid-copy) after every command sent before it. Answered on the
        bus with :class:`ResultLatent`; at once, ``ok`` False, when the
        backend has no ``result_latent``. Read only: it does not count as
        activity (an idle-paused session is not woken to answer; the runner
        loop still runs ``before_tick`` while paused)."""
        state = self.state
        if not getattr(self.backend.capabilities(), "result_latent", False):
            self.bus.publish(ResultLatent(
                token=token, ok=False,
                message=f"backend {self.backend.name!r} has no result latent",
                latent=None,
                source_epoch=int(getattr(state, "source_epoch", 0) or 0),
            ))
            return
        with state._lock:
            self._result_latents.append(token)
        logger.info("result_latent_requested origin={} token={}", origin.value, token)

    def _service_result_latents(self) -> None:
        """Answer queued ``result_latent`` requests (session thread, after
        the pending swap of this tick): one copy of the backend's
        ``result_latent()`` serves every request queued."""
        if not self._result_latents:
            return
        state = self.state
        with state._lock:
            tokens = list(self._result_latents)
            self._result_latents.clear()
        latent = self.backend.result_latent()
        epoch = int(getattr(state, "source_epoch", 0) or 0)
        for token in tokens:
            self.bus.publish(ResultLatent(
                token=token, ok=latent is not None,
                message="" if latent is not None else (
                    "no latent rendered yet (none since the session or the "
                    "last swap began)"
                ),
                latent=latent, source_epoch=epoch,
            ))
        logger.info(
            "result_latent_answered n={} shape={} source_epoch={}",
            len(tokens), None if latent is None else tuple(latent.shape), epoch,
        )

    def call_extension_tool(
        self,
        name: str,
        args: dict,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> dict:
        """Apply one call of the model extension's tool ``name`` now.

        Applies identically from both origins: a tool is a discrete call,
        not a knob snapshot, so an EXTERNAL (control bus) call is applied,
        not echoed. Runs on the dispatch thread and returns the answer
        ``{"ok", "message", "state"}``; the caller sends it back as
        ``tool_result``. A backend without extension tools refuses.
        """
        self.state.last_activity_ts = time.monotonic()
        call = getattr(self.backend, "call_extension_tool", None)
        if not callable(call):
            result = {
                "ok": False,
                "message": (
                    f"backend {self.backend.name!r} has no extension tools"
                ),
                "state": None,
            }
        else:
            result = call(name, args)
        logger.info(
            "extension_tool origin={} name={} ok={} message={}",
            origin.value, name, result.get("ok"), result.get("message"),
        )
        return result

    def oneshot(
        self,
        data: dict,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
        latent: bytes | None = None,
    ) -> None:
        """Queue a one-shot render (the wire ``oneshot`` frame as a dict):
        N whole versions of the window, or a redo of streams of a held
        version. ``latent`` is the binary frame that followed a header with
        ``redo.latent`` (raw float16, the shape the header declares).
        Answered on the bus with :class:`OneshotReady` or
        :class:`OneshotFailed`. Served after every command sent before it
        (same session thread as the pending drains)."""
        from dataclasses import replace

        from acestep.streaming.oneshot import (
            QUEUE_MAX,
            OneshotError,
            clamp_knobs,
            latent_from_bytes,
            parse_request,
        )

        state = self.state
        state.last_activity_ts = time.monotonic()
        request_id = str((data or {}).get("request_id") or "")
        if not self.backend.capabilities().oneshot:
            self.bus.publish(OneshotFailed(
                request_id, f"backend {self.backend.name!r} cannot render one-shot",
            ))
            return
        if not self.render_only():
            self.bus.publish(OneshotFailed(
                request_id,
                "oneshot needs a render_only session (this session runs the "
                "live ring); open one with config.render_only",
            ))
            return
        try:
            req = parse_request(data or {})
            req = replace(req, knobs=clamp_knobs(req.knobs, self._knob_specs_by_name))
            if req.redo is not None and req.redo.latent_shape is not None:
                req = replace(req, redo=latent_from_bytes(req.redo, latent))
        except OneshotError as exc:
            self.bus.publish(OneshotFailed(request_id, str(exc)))
            return
        with state._lock:
            full = len(self._oneshots) >= QUEUE_MAX
            if not full:
                self._oneshots.append(req)
        if full:
            logger.info("oneshot_refused id={} reason=queue_full", req.request_id)
            self.bus.publish(OneshotFailed(
                request_id,
                f"{QUEUE_MAX} one-shot requests are already queued; retry after an answer",
                reason="queue_full",
            ))
            return
        self._oneshot_wake.set()
        logger.info(
            "oneshot_requested origin={} id={} versions={} redo={}",
            origin.value, req.request_id, req.versions,
            (req.redo.id or "client") if req.redo is not None else None,
        )

    def render_only(self) -> bool:
        """This session runs no ring: config.render_only on a backend that
        renders one-shot."""
        return bool(getattr(self.config, "render_only", False)) and bool(
            self.backend.capabilities().oneshot
        )

    def _run_render_only(self) -> None:
        """The render-only session loop: no PipelineRunner, no ticks. Drain
        the pending queues (LoRA, depth, swap) and serve one-shot requests
        until ``state.running`` flips False."""
        logger.info("render_only_running")
        while self.state.running:
            self._oneshot_wake.wait(0.05)
            self._oneshot_wake.clear()
            self.apply_pending()

    @requires_capability("steering", "manual_slot_add")
    def manual_slot_add(
        self,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Allocate the next manual steering slot (LIFO).

        The controller is the primary write; KnobState and the cached
        spec map mirror it so the four ``man_*_<N>`` knobs validate and
        snapshot from the moment the slot exists. No GPU work, so it
        applies inline (no pending queue). Publishes
        :class:`ManualSlotCount` on success AND refusal — the client's
        +/- UI resyncs from the echo either way.
        """
        self.state.last_activity_ts = time.monotonic()
        ctl = self.backend.steering
        try:
            new_slot = ctl.add_slot()
        except CapacityError:
            logger.info(
                "manual_slot_add_refused origin={} cap={}",
                origin.value, ctl.slot_cap,
            )
        else:
            self._rebuild_knob_specs(self._enabled_lora_ids())
            names = ctl.knob_names(new_slot)
            for name in (names.src, names.layer, names.step, names.alpha):
                spec = self._knob_specs_by_name.get(name)
                if spec is not None:
                    self.virtual_knobs.add_knob(spec)
            logger.info(
                "manual_slot_added origin={} slot={}", origin.value, new_slot,
            )
        self.bus.publish(ManualSlotCount(count=ctl.slot_count))

    @requires_capability("steering", "manual_slot_pop")
    def manual_slot_pop(
        self,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Remove the highest-numbered manual steering slot (LIFO;
        interior deletion is not supported). Refusal on an empty
        registry still publishes :class:`ManualSlotCount`."""
        self.state.last_activity_ts = time.monotonic()
        ctl = self.backend.steering
        try:
            popped = ctl.pop_slot()
        except EmptyError:
            logger.info("manual_slot_pop_refused origin={}", origin.value)
        else:
            names = ctl.knob_names(popped)
            for name in (names.src, names.layer, names.step, names.alpha):
                self.virtual_knobs.remove_knob(name)
            self._rebuild_knob_specs(self._enabled_lora_ids())
            logger.info(
                "manual_slot_popped origin={} slot={}", origin.value, popped,
            )
        self.bus.publish(ManualSlotCount(count=ctl.slot_count))

    @requires_capability("timbre", "set_timbre_strength")
    def set_timbre_strength(
        self,
        value: float,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Lerp the cached ``(cond_silence, cond_full)`` pair's encoder
        hidden states by ``value`` ∈ [0, 1]."""
        self.state.last_activity_ts = time.monotonic()
        v = max(0.0, min(1.0, float(value)))
        with self.state._lock:
            self.state.timbre_strength = v
            self._refresh_conditioning()
        logger.debug(
            "timbre_strength_set origin={} value={:.3f}",
            origin.value, v,
        )

    @requires_capability("timbre", "set_timbre_source")
    def set_timbre_source(
        self,
        audio: Audio,
        name: str,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Upload a clip as the active timbre reference. VAE-encodes
        (or hits the fixture sidecar) and replaces cond_full."""
        self.state.last_activity_ts = time.monotonic()
        logger.info("set_timbre_source_recv origin={} name={}", origin.value, name)
        with self.state._lock:
            self._apply_ref(
                "timbre", name,
                lambda: audio.waveform[:2],
                "source",
            )

    @requires_capability("timbre", "set_timbre_fixture")
    def set_timbre_fixture(
        self,
        name: str,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Pick a known fixture as the active timbre reference. Loads
        from the pod's local cache; same apply path as upload."""
        self.state.last_activity_ts = time.monotonic()
        logger.info("set_timbre_fixture origin={} name={}", origin.value, name)
        with self.state._lock:
            self._apply_ref(
                "timbre", name,
                lambda: self._load_fixture_waveform(name),
                "fixture",
            )

    @requires_capability("timbre", "clear_timbre_source")
    def clear_timbre_source(
        self,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Drop the active timbre reference; fall back to self-timbre
        (encode against the playback source's own latent)."""
        state = self.state
        state.last_activity_ts = time.monotonic()
        with state._lock:
            state.timbre_latent = None
            state.timbre_name = None
            refer = state.source.latent
            state.cond_pair = encode_cond_pair(
                self.session, state.prompt_text, refer,
                state.bpm, state.duration, state.key,
                state.time_signature,
            )
            if state.prompt_text_b != state.prompt_text:
                state.cond_pair_b = encode_cond_pair(
                    self.session, state.prompt_text_b, refer,
                    state.bpm, state.duration, state.key,
                    state.time_signature,
                )
            else:
                state.cond_pair_b = state.cond_pair
            self._refresh_conditioning()
        self.bus.publish(TimbreCleared())
        logger.info("timbre_cleared origin={}", origin.value)

    @requires_capability("structure", "set_structure_source")
    def set_structure_source(
        self,
        audio: Audio,
        name: str,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Upload a clip as the active structure (semantic-hint)
        reference. Server pads/trims to match playback length and
        re-derives the override's context_latent."""
        self.state.last_activity_ts = time.monotonic()
        logger.info(
            "set_structure_source_recv origin={} name={}",
            origin.value, name,
        )
        with self.state._lock:
            self._apply_ref(
                "structure", name,
                lambda: audio.waveform,
                "source",
            )

    @requires_capability("structure", "set_structure_fixture")
    def set_structure_fixture(
        self,
        name: str,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Pick a known fixture as the active structure reference."""
        self.state.last_activity_ts = time.monotonic()
        logger.info(
            "set_structure_fixture origin={} name={}", origin.value, name,
        )
        with self.state._lock:
            self._apply_ref(
                "structure", name,
                lambda: self._load_fixture_waveform(name),
                "fixture",
            )

    @requires_capability("structure", "clear_structure_source")
    def clear_structure_source(
        self,
        *,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Drop the active structure reference; restore the playback
        source's own context_latent."""
        self.state.last_activity_ts = time.monotonic()
        with self.state._lock:
            self._clear_struct_override()
        self.bus.publish(StructureCleared())
        logger.info("structure_cleared origin={}", origin.value)

    @requires_capability("swap", "swap_source")
    def swap_source(
        self,
        audio: Audio,
        *,
        tags: str | None = None,
        bpm: int | float | str | None = None,
        key: str | None = None,
        time_signature: str | None = None,
        fixture_name: str | None = None,
        stem_source_mode: str | None = None,
        duration_s: float | int | None = None,
        keep: Mapping | None = None,
        grow: Mapping | None = None,
        latent: Mapping | None = None,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Stage a source swap. The runner applies it inside
        ``before_tick``; publishes :class:`SwapReady` or
        :class:`SwapFailed` when the swap completes.

        ``duration_s`` is the opt-in swap-resize request (wire field of
        the same name): a backend declaring ``swap_resize`` re-derives
        its render geometry for the new source instead of
        padding/truncating it into the session-create window. Ignored —
        loudly — when the backend doesn't declare the capability, so a
        legacy pod and a new client stay compatible in both directions.

        ``keep`` (wire field of the same name) is an opaque per-stream keep
        mapping for a stream layout (e.g. ``{"drums": [[s0, e0], [s1, e1]]}``),
        handed to the backend's swap hook; the layout validates it.

        ``grow`` (wire field of the same name) is an opaque mapping handed to
        the backend's swap hook exactly like ``keep`` (e.g. ``{"from_s":
        16.0}``: the session grows in place from that point); the layout
        validates it.

        ``latent`` (wire field of the same name, read from its binary
        frame) is ``{stream: [C, L]}``: those streams take the latent as
        their input as it is, with no encode. Handed to the backend's swap
        hook as ``latent=``. A backend without ``swap_latent`` refuses the
        whole swap here (:class:`SwapFailed`, nothing staged).
        """
        state = self.state
        state.last_activity_ts = time.monotonic()
        if latent is not None and not getattr(
            self.backend.capabilities(), "swap_latent", False,
        ):
            logger.info(
                "swap_refused origin={} reason=no_swap_latent backend={}",
                origin.value, self.backend.name,
            )
            self.bus.publish(SwapFailed(error=(
                f"backend {self.backend.name!r} takes no latent in a swap; "
                "send the streams as audio"
            )))
            return
        # Placement belongs to the old source's coordinate space. Clear as
        # soon as a swap is requested, before the runner can consume it again.
        # The queued anchors reference the same stale coordinates — drop both.
        self.audio_eng.render_anchor_s = None
        self.audio_eng.set_render_anchor_queue([])
        effective_tags = tags or state.prompt_text
        with state._lock:
            state.swap_pending["waveform"] = audio.waveform
            state.swap_pending["tags"] = effective_tags
            state.swap_pending["bpm"] = _normalize_bpm_override(bpm)
            state.swap_pending["key"] = key
            state.swap_pending["time_signature"] = _normalize_time_signature(
                time_signature,
            )
            state.swap_pending["fixture_name"] = fixture_name
            state.swap_pending["stem_source_mode"] = normalize_stem_source_mode(
                stem_source_mode,
            )
            try:
                dur = float(duration_s) if duration_s is not None else None
            except (TypeError, ValueError):
                dur = None
            state.swap_pending["duration_s"] = dur if dur and dur > 0 else None
            state.swap_pending["keep"] = dict(keep) if isinstance(keep, Mapping) else None
            state.swap_pending["grow"] = dict(grow) if isinstance(grow, Mapping) else None
            state.swap_pending["latent"] = (
                dict(latent) if isinstance(latent, Mapping) else None
            )

    @requires_capability("write_audio", "write_audio")
    def write_audio(
        self,
        audio: Audio,
        *,
        at_s: float = 0.0,
        mix: str = "replace",
        repeat: str = "none",
        source_epoch: int | None = None,
        refresh_timbre: bool = False,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Write audio onto the live source — the "play into the model"
        path, distinct from :meth:`swap_source`.

        Unlike a swap, this does NOT restart the song, reset the
        playhead, run BPM/key detection, or re-run ``prepare_source``.
        The audio lands on the session's :class:`~acestep.engine.canvas.
        SourceCanvas` (the sample-exact mirror of the source audio) at
        ``at_s``; the dirty span is re-encoded with true context pulled
        from the mirror and committed into the live source latent in
        place, so the edit emerges within a few ticks. Clients ship ONLY
        the changed audio — no context margins, no frame math, no full-
        loop re-uploads; placement is plain seconds.

        * ``mix="replace"`` overwrites (declicked against the existing
          audio); ``mix="sum"`` overdubs on top.
        * ``repeat="fill"`` treats the buffer as one period of a loop
          and lays it across the whole canvas, phase-anchored at
          ``at_s`` — sample-exact in the audio domain, so any bar
          length works (the 25 fps latent grid never quantizes the
          period).
        * ``source_epoch`` (from ``ready`` / ``swap_ready``) pins the
          write to the canvas generation it was computed against; a
          mismatch is rejected instead of splicing into the wrong
          source. Omit to write against whatever is live.

        Locking: the GPU re-encode is STAGED outside ``state._lock``
        (the runner takes that lock every tick — an encode under it
        stalls the tick loop) and committed under it as one tensor copy,
        re-validating the epoch so a concurrent swap discards the stale
        block instead of racing it.

        The structure (semantic hint) is refreshed from the committed
        latent (~free); the conditioning's self-timbre reference is
        refreshed only when ``refresh_timbre`` is set (the expensive
        optional, ~+50 ms per prompt) and only in self-timbre mode (an
        explicit timbre override is left untouched).
        """
        state = self.state
        state.last_activity_ts = time.monotonic()
        logger.info(
            "write_audio_recv origin={} at_s={} mix={} repeat={} "
            "source_epoch={} refresh_timbre={} buffer_s={:.2f}",
            origin.value, at_s, mix, repeat, source_epoch, refresh_timbre,
            audio.waveform.shape[-1] / SAMPLE_RATE,
        )
        try:
            # Phase 1 (locked, cheap): validate the epoch and land the
            # audio on the mirror.
            with state._lock:
                epoch = state.source_epoch
                canvas = self.canvas
                if source_epoch is not None and source_epoch != epoch:
                    logger.warning(
                        "write_audio_stale_epoch sent={} current={}",
                        source_epoch, epoch,
                    )
                    self.bus.publish(AudioWriteFailed(error=(
                        f"stale source_epoch {source_epoch} (current "
                        f"{epoch}); re-read it from ready/swap_ready"
                    )))
                    return
                f0, f1 = canvas.write(
                    audio.waveform, at_s=at_s, mix=mix, repeat=repeat,
                )

            # Phase 2 (unlocked): GPU re-encode of the dirty span, with
            # context read from the mirror.
            staged, e0, e1 = self.stream.stage_source_frames(canvas, f0, f1)

            # Phase 3 (locked, one tensor copy): commit unless the
            # source swapped out from under the encode.
            with state._lock:
                if state.source_epoch != epoch:
                    logger.info("write_audio_discarded reason=source_swapped")
                    self.bus.publish(AudioWriteFailed(error=(
                        "source swapped during the write; re-send against "
                        "the new source_epoch"
                    )))
                    return
                self.stream.commit_source_frames(staged, e0, e1)

            # Structure hint derives from the source latent — refresh it
            # from the committed result (unlocked GPU read; reference
            # swapped under the lock). When no structure override is
            # active, ``state.source`` is the same PreparedSource the
            # runner reads via ``stream.source.context_latent``; when an
            # override IS active the runner keeps reading the override
            # and this only keeps ``state.source`` fresh for a later
            # clear.
            ctx = self.session.extract_hints(self.stream.source.latent)
            with state._lock:
                if state.source_epoch == epoch:
                    state.source.context_latent = ctx
                    r = self.runner_holder[0]
                    if r is not None:
                        r.mark_hint_dirty()

            # Self-timbre conditioning anchors on the source latent, so
            # it goes stale on a write. Refresh only on request and only
            # when there's no explicit timbre override; encode unlocked
            # (snapshot in, epoch-checked assign out).
            if refresh_timbre and state.timbre_latent is None:
                with state._lock:
                    prompt_a = state.prompt_text
                    prompt_b = state.prompt_text_b
                    bpm, dur = state.bpm, state.duration
                    key, tsig = state.key, state.time_signature
                refer = self.stream.source.latent
                cp = encode_cond_pair(
                    self.session, prompt_a, refer, bpm, dur, key, tsig,
                )
                cp_b = cp if prompt_b == prompt_a else encode_cond_pair(
                    self.session, prompt_b, refer, bpm, dur, key, tsig,
                )
                with state._lock:
                    if state.source_epoch == epoch:
                        state.cond_pair = cp
                        state.cond_pair_b = cp_b
                        self._refresh_conditioning()

            self.bus.publish(AudioWritten(
                start_s=e0 / 25.0, end_s=e1 / 25.0, source_epoch=epoch,
            ))
            logger.info(
                "write_audio_applied span_frames=({},{}) span_s=({:.2f},{:.2f})",
                e0, e1, e0 / 25.0, e1 / 25.0,
            )
        except Exception as exc:
            logger.opt(exception=True).error(
                "write_audio_failed origin={} error={}", origin.value, exc,
            )
            self.bus.publish(AudioWriteFailed(error=str(exc)))

    @requires_capability("audio_in", "audio_in")
    def audio_in(
        self,
        audio: Audio,
        *,
        seq: int,
        start_s: float | None = None,
        origin: CommandOrigin = CommandOrigin.PRIMARY,
    ) -> None:
        """Append one client PCM frame (48 kHz) at the canvas write
        frontier: the live microphone path of a family whose canvas the
        client feeds (``live_input``). ``seq`` is the client's frame
        counter and ``start_s`` the frame's position on its stream clock;
        the backend places the frame, fills short gaps with silence and
        starts a new take when the stream breaks or the canvas is full
        (see ``LiveInputBackend.append_input``). Applied on the caller's
        thread; acked by ``audio_in_ack``. Applies identically from any
        origin."""
        del origin  # not origin-sensitive; accepted for transport symmetry
        self.state.last_activity_ts = time.monotonic()
        wf = audio.waveform
        pcm = wf.detach().cpu().numpy().T if hasattr(wf, "detach") else np.asarray(wf).T
        self.backend.append_input(pcm, seq=int(seq), start_s=start_s)

    # ---- Constructor ---------------------------------------------------

    @classmethod
    def create(
        cls,
        *,
        audio: Audio,
        config: SessionConfig,
        checkpoint: str,
        decoder_backend: str = "tensorrt",
        vae_backend: str = "tensorrt",
        offload_text_encoder: bool = False,
        checkpoint_dir: str | None = None,
        model_extension=None,
        companion: bool = False,
        session_id: str,
    ) -> "StreamingSession":
        """Build a ready-to-run session for one connection.

        Raises:
            UnsupportedTrtCheckpointError: ``checkpoint`` isn't in any
                registered TRT profile family.
            EngineNotBuiltError: a required TRT engine (decoder,
                vae_encode, vae_decode, or walk-window decoder) isn't
                built on disk for the picked source duration.
            StemExtractFailedError: stem extraction failed for an
                upload whose ``stem_source_mode`` selected a stem.
        """
        # Every family owns its create path (FamilySpec.create_session):
        # TRT profiles, model load, conditioning encode and the rest are
        # family decisions, so nothing family-shaped lives here. ACE's
        # creator is acestep.streaming.ace_session; SA3's is
        # acestep.streaming.sa3_session. An unknown family fails loudly
        # at create, never with a silent fallback.
        family = getattr(config, "backend", DEFAULT_FAMILY) or DEFAULT_FAMILY
        spec = get_family(family)
        if spec.create_session is None:
            raise ValueError(
                f"backend family {family!r} declares no create_session"
            )
        return spec.create_session(
            cls,
            audio=audio,
            config=config,
            checkpoint=checkpoint,
            session_id=session_id,
            decoder_backend=decoder_backend,
            vae_backend=vae_backend,
            offload_text_encoder=offload_text_encoder,
            # Operator-supplied checkpoint directory overriding the
            # family's catalog location (FamilySpec.accepts_checkpoint_dir).
            checkpoint_dir=checkpoint_dir,
            model_extension=model_extension,
            # A --companion-checkpoint entry: its model loads beside the
            # main one instead of replacing it (sa3_session.get_sa3_context).
            companion=companion,
        )
