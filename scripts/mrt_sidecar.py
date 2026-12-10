#!/usr/bin/env python
"""Magenta RealTime generation sidecar for the DEMON ``mrt`` backend family.

Runs NEXT TO the JAX model, not inside the DEMON server process: JAX has
no CUDA on native Windows, so this script lives in the Magenta RT venv
(WSL: ``~/.venvs/mrt3``, magenta-rt 3.0.0) or on a Linux pod, and serves
frames to :class:`acestep.streaming.mrt.backend.MRTBackend` over the tiny
TCP protocol in ``acestep/streaming/mrt/protocol.py``.

That protocol module is loaded BY FILE PATH (spec_from_file_location),
never via ``import acestep``; the acestep package import would pull
torch, which this venv deliberately does not have.

Usage (from the repo root, inside the Magenta RT venv):

    python scripts/mrt_sidecar.py --model=mrt2_small     # text-to-music
    python scripts/mrt_sidecar.py --model=mrt3_base      # accompaniment

The model is loaded and JIT-warmed once at startup; connections are then
served one at a time, with fresh model state per connection.

* MRT2 models (``meta.mode`` "t2m"): credit-paced. The loop generates
  only while the backend has granted frames, so the faster-than-real-time
  model never runs ahead of the backend's configured lead (for an
  append-only model, audio generated ahead of need is latency).
* MRT3 models (``meta.mode`` "a2a"): one model step per input frame
  (``MSG_AUDIO_IN``), one output frame per step, in order. The step
  encoder primes on the first frame of a connection and again after any
  gap in ``in_frame_index`` (no output for that frame; the model state
  carries on). A session with no track sends ``credit`` instead and the
  model free-runs with the input masked.

The recurrent state persists across prompt/knob changes (one evolving
stream, conditioned live) and is reset only when a new connection arrives.
"""

import os

# JAX otherwise claims most of the card at import.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import queue  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

# ---------------------------------------------------------------------------
# Protocol module, loaded by file path (NOT ``import acestep``: no torch
# in this venv; see module docstring).
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PROTO_PATH = _REPO_ROOT / "acestep" / "streaming" / "mrt" / "protocol.py"
_spec = importlib.util.spec_from_file_location("mrt_protocol", _PROTO_PATH)
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)

_T0 = time.monotonic()


def log(msg: str) -> None:
    print(f"[mrt-sidecar +{time.monotonic() - _T0:9.2f}s] {msg}", flush=True)


def is_a2a_model(name: str) -> bool:
    return name.startswith("mrt3")


T2M_DEFAULTS = {
    "temperature": 1.3, "top_k": 40,
    "cfg_musiccoca": 3.0, "cfg_notes": 1.0, "cfg_drums": 1.0,
}
A2A_DEFAULTS = {
    "temperature": 1.0, "top_k": 30,
    "cfg_musiccoca": 1.4, "cfg_audio": 0.6, "cfg_role": 3.6,
    "role": "bass",
}
_KNOB_FIELDS = ("temperature", "top_k", "cfg_musiccoca", "cfg_notes",
                "cfg_drums", "cfg_audio", "cfg_role", "role")


class Conditioning:
    """Live conditioning shared between the socket reader and the
    generation loop. The reader thread writes; the generation loop
    snapshots before each chunk (t2m) or step batch (a2a).

    ``embed(text) -> embedding`` and ``finish(embedding) -> style`` are
    model-specific: MRT2 conditions on the embedding itself (the system
    tokenizes it); MRT3 embeds through the text-to-audio mapper and
    conditions on tokens with the upper RVQ levels masked."""

    def __init__(self, embed, finish, defaults: dict):
        self._embed_fn = embed
        self._finish = finish
        self._lock = threading.Lock()
        self._embed_cache: dict = {}
        self.tags = ""
        self.tags_b = None
        self.blend = 0.0
        self.knobs = dict(defaults)
        self._style = None
        self._style_dirty = True

    def _embed(self, tags: str):
        emb = self._embed_cache.get(tags)
        if emb is None:
            emb = self._embed_fn(tags)
            if len(self._embed_cache) > 256:
                self._embed_cache.clear()
            self._embed_cache[tags] = emb
        return emb

    def set_prompt(self, tags: str, tags_b) -> None:
        with self._lock:
            self.tags = tags or ""
            self.tags_b = tags_b if tags_b else None
            self._style_dirty = True

    def set_blend(self, value: float) -> None:
        with self._lock:
            self.blend = max(0.0, min(1.0, float(value)))
            self._style_dirty = True

    def set_knobs(self, update: dict) -> None:
        with self._lock:
            self.knobs.update(update)

    def snapshot(self):
        """(style | None, knobs dict). The style is recomputed only when
        tags/blend moved; embeddings are cached per tags string so blend
        sweeps cost a lerp, not a MusicCoCa forward."""
        with self._lock:
            tags, tags_b, blend = self.tags, self.tags_b, self.blend
            knobs = dict(self.knobs)
            dirty = self._style_dirty
            self._style_dirty = False
        if dirty:
            emb_a = self._embed(tags) if tags else None
            if tags_b and blend > 0.0 and emb_a is not None:
                emb_b = self._embed(tags_b)
                emb = (1.0 - blend) * emb_a + blend * emb_b
            elif tags_b and blend > 0.0:
                emb = self._embed(tags_b) if blend >= 0.999 else None
            else:
                emb = emb_a
            self._style = None if emb is None else self._finish(emb)
        return self._style, knobs


class Engine:
    """The loaded model behind one of the two modes."""

    def __init__(self, model: str, chunk_frames: int, fused_step: bool):
        self.model = model
        self.a2a = is_a2a_model(model)
        self.chunk_frames = chunk_frames
        if self.a2a:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import mrt_a2a_jax

            self.mod = mrt_a2a_jax
            self.stepper = mrt_a2a_jax.A2AStepper(size=model, fused_step=fused_step)
            self.defaults = dict(A2A_DEFAULTS)
            self.roles = list(mrt_a2a_jax.ROLE_NAMES)
            self.anticipation_frames = mrt_a2a_jax.PCM_ANTICIPATION_FRAMES
        else:
            from magenta_rt import MagentaRTJax

            self.mrt = MagentaRTJax(size=model)
            self.defaults = dict(T2M_DEFAULTS)

    def meta(self) -> dict:
        m = {
            "type": "meta",
            "sample_rate": mp.SAMPLE_RATE,
            "channels": mp.CHANNELS,
            "frame_samples": mp.FRAME_SAMPLES,
            "model": self.model,
            "mode": "a2a" if self.a2a else "t2m",
        }
        if self.a2a:
            m.update({
                "roles": self.roles,
                "anticipation_frames": self.anticipation_frames,
                "primed_after_frames": 1,
            })
        return m

    def conditioning(self) -> Conditioning:
        if self.a2a:
            st = self.stepper
            return Conditioning(st.embed_text, st.tokens_from_embedding, self.defaults)
        style_model = self.mrt._style_model
        return Conditioning(
            lambda t: style_model.embed_batch_text([t])[0], lambda e: e, self.defaults,
        )

    def warmup(self) -> None:
        # The first MusicCoCa text embed initializes its TFLite runtime
        # (about a second on CPU); paid here, not on a session's first
        # frames, where it would put the a2a frontier behind the playhead.
        t0 = time.monotonic()
        emb = self.conditioning()._embed("warmup")
        if self.a2a:
            self.stepper.tokens_from_embedding(emb)
        log(f"style model warm in {time.monotonic() - t0:.1f}s")
        if self.a2a:
            st = self.stepper
            silence = np.zeros((mp.FRAME_SAMPLES, mp.CHANNELS), np.float32)
            st.reset()
            for _ in range(4):
                st.step(silence)
            st.step(None)
            st.reset()
        else:
            self.mrt.generate(frames=self.chunk_frames, state=None)

    # ---- t2m ----
    def t2m_generate(self, style, knobs: dict, n: int, state):
        from magenta_rt.config import MUSICCOCA

        cond = {MUSICCOCA.key: style} if style is not None else {}
        wav, state = self.mrt.generate(
            conditioning=cond,
            cfg_scales={
                "musiccoca": float(knobs["cfg_musiccoca"]),
                "notes": float(knobs["cfg_notes"]),
                "drums": float(knobs["cfg_drums"]),
            },
            temperature=float(knobs["temperature"]),
            top_k=int(knobs["top_k"]),
            frames=n,
            state=state,
        )
        return np.asarray(wav.samples, dtype=np.float32), state

    # ---- a2a ----
    def a2a_step(self, pcm_frame, style, knobs: dict):
        """One frame in (None = masked input), one frame out (None while
        the step encoder primes)."""
        role = knobs.get("role", "bass")
        if role not in self.roles:
            role = None  # "auto" or unknown: role masked
        return self.stepper.step(
            pcm_frame,
            style_tokens=style,
            role=role,
            cfg={
                "musiccoca": float(knobs["cfg_musiccoca"]),
                "audio": float(knobs["cfg_audio"]),
                "role": float(knobs["cfg_role"]),
            },
            temperature=float(knobs["temperature"]),
            top_k=int(knobs["top_k"]),
        )


def _pin(pcm: np.ndarray, n: int) -> np.ndarray:
    """Exactly n * FRAME_SAMPLES stereo float32 samples (the backend's
    accounting leans on the header invariant)."""
    if pcm.ndim == 1:
        pcm = pcm.reshape(-1, 1).repeat(mp.CHANNELS, axis=1)
    pcm = np.ascontiguousarray(pcm[:, : mp.CHANNELS], dtype=np.float32)
    want = n * mp.FRAME_SAMPLES
    if pcm.shape[0] != want:
        log(f"unexpected chunk length {pcm.shape[0]} != {want}; pinning")
        if pcm.shape[0] > want:
            pcm = pcm[:want]
        else:
            pcm = np.vstack([pcm, np.zeros((want - pcm.shape[0], mp.CHANNELS), np.float32)])
    return pcm


def serve_one(conn, eng: Engine) -> None:
    """Serve one backend connection until it drops."""
    conn.settimeout(None)
    ctrl: "queue.Queue" = queue.Queue()
    # a2a input frames: (in_frame_index, [FRAME_SAMPLES, CHANNELS] pcm)
    inputs: deque = deque()
    in_lock = threading.Lock()
    wake = threading.Event()
    alive = [True]
    last_rx = [time.monotonic()]

    def _reader():
        try:
            while True:
                kind, payload = mp.recv_msg(conn)
                last_rx[0] = time.monotonic()
                if kind == mp.MSG_JSON:
                    ctrl.put(mp.unpack_json(payload))
                elif kind == mp.MSG_AUDIO_IN:
                    idx, n, raw = mp.unpack_audio(payload)
                    pcm = np.frombuffer(raw, dtype=np.float32).reshape(
                        n, mp.FRAME_SAMPLES, mp.CHANNELS)
                    with in_lock:
                        for k in range(n):
                            inputs.append((idx + k, pcm[k]))
                wake.set()
        except (ConnectionError, OSError, ValueError):
            alive[0] = False
            ctrl.put(None)
            wake.set()

    cond = eng.conditioning()
    credit = 0
    frame_index = 0  # emitted output frames, this connection
    state = None  # t2m: fresh recurrent state per connection
    if eng.a2a:
        eng.stepper.reset()  # a2a: fresh model state, encoder primes again
    expect_in = None  # next contiguous in_frame_index
    send_lock = threading.Lock()
    # rt_x bookkeeping: model seconds of audio vs wall seconds stepping
    stat_frames, stat_gen_s = 0, 0.0

    def _send(data: bytes) -> bool:
        try:
            with send_lock:
                conn.sendall(data)
            return True
        except (ConnectionError, OSError):
            alive[0] = False
            return False

    threading.Thread(target=_reader, daemon=True).start()

    while alive[0]:
        silent_s = time.monotonic() - last_rx[0]
        if silent_s > mp.PEER_IDLE_DROP_S:
            log(f"backend silent for {silent_s:.1f}s; dropping the connection")
            return
        with in_lock:
            have_input = bool(inputs)
        if credit <= 0 and not have_input:
            wake.wait(0.05)
        wake.clear()

        # ---- control messages ----
        while True:
            try:
                msg = ctrl.get_nowait()
            except queue.Empty:
                break
            if msg is None:
                return
            mtype = msg.get("type")
            if mtype == "hello":
                _send(mp.pack_json(eng.meta()))
            elif mtype == "prompt":
                cond.set_prompt(msg.get("tags", ""), msg.get("tags_b"))
                t0 = time.monotonic()
                cond.snapshot()  # embed now, before the next frames are due
                log(f"prompt tags={msg.get('tags')!r} tags_b={msg.get('tags_b')!r} "
                    f"embedded in {(time.monotonic() - t0) * 1000:.0f}ms")
            elif mtype == "blend":
                cond.set_blend(msg.get("value", 0.0))
            elif mtype == "knobs":
                update = {k: v for k, v in msg.items() if k in _KNOB_FIELDS}
                cond.set_knobs(update)
                log(f"knobs {update}")
            elif mtype == "credit":
                credit += int(msg.get("frames", 0))
            elif mtype == "ping":
                _send(mp.pack_json({"type": "pong", "t": msg.get("t")}))
        if not alive[0]:
            return

        # ---- a2a: step input frames, emit in chunks of chunk_frames ----
        if eng.a2a and (have_input or inputs):
            with in_lock:
                batch = [inputs.popleft() for _ in range(min(len(inputs), eng.chunk_frames))]
            style, knobs = cond.snapshot()
            outs = []
            t0 = time.monotonic()
            for pos, (idx, pcm) in enumerate(batch):
                if expect_in is not None and idx != expect_in:
                    eng.stepper.reprime()
                    log(f"input gap: index {idx} after {expect_in - 1}; step encoder re-primed")
                expect_in = idx + 1
                try:
                    out = eng.a2a_step(pcm, style, knobs)
                except Exception as exc:  # surface, don't die mid-connection
                    log(f"step failed: {exc!r}")
                    # Outputs owed for this batch that will not come: the
                    # ones already stepped (discarded) plus the rest.
                    dropped = len(outs) + (len(batch) - pos)
                    _send(mp.pack_json({"type": "err", "message": str(exc),
                                        "dropped_credit": dropped}))
                    outs = []
                    break
                if out is not None:
                    outs.append(out)
            gen_s = time.monotonic() - t0
            if outs:
                n = len(outs)
                if not _send(mp.pack_audio(frame_index, n, _pin(np.concatenate(outs), n).tobytes())):
                    return
                frame_index += n
                stat_frames += n
                stat_gen_s += gen_s
            if stat_frames >= 250:
                log(f"a2a frames_out={frame_index} rt_x="
                    f"{stat_frames * mp.FRAME_SECONDS / max(stat_gen_s, 1e-9):.2f}")
                stat_frames, stat_gen_s = 0, 0.0
            continue

        if credit <= 0:
            continue

        # ---- credit: t2m, or a2a with the input masked (no track) ----
        n = min(credit, eng.chunk_frames)
        style, knobs = cond.snapshot()
        t0 = time.monotonic()
        try:
            if eng.a2a:
                pcm = np.concatenate([eng.a2a_step(None, style, knobs) for _ in range(n)])
            else:
                pcm, state = eng.t2m_generate(style, knobs, n, state)
        except Exception as exc:
            log(f"generate failed: {exc!r}")
            _send(mp.pack_json({"type": "err", "message": str(exc), "dropped_credit": credit}))
            credit = 0
            continue
        gen_s = time.monotonic() - t0
        if not _send(mp.pack_audio(frame_index, n, _pin(pcm, n).tobytes())):
            return
        frame_index += n
        credit -= n
        stat_frames += n
        stat_gen_s += gen_s
        if stat_frames >= 250:
            log(f"frontier={frame_index * mp.FRAME_SECONDS:.1f}s chunk={n}f "
                f"gen={gen_s * 1000:.0f}ms "
                f"rt_x={stat_frames * mp.FRAME_SECONDS / max(stat_gen_s, 1e-9):.2f}")
            stat_frames, stat_gen_s = 0, 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default=mp.DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=mp.DEFAULT_PORT)
    ap.add_argument("--model", default="mrt2_small",
                    help="mrt2_small / mrt2_base (text-to-music) or mrt3_base "
                         "(accompaniment of a track).")
    ap.add_argument("--chunk-frames", type=int, default=2,
                    help="Frames per emitted chunk (2 = 80 ms; smaller = "
                         "lower control latency, more per-call overhead).")
    ap.add_argument("--fused-step", action="store_true",
                    help="MRT3: fuse the step encoder into the model step "
                         "(measured no faster on a 5090; off by default).")
    args = ap.parse_args()

    log(f"loading {args.model} (JAX) …")
    t0 = time.monotonic()
    eng = Engine(args.model, args.chunk_frames, args.fused_step)
    log(f"loaded in {time.monotonic() - t0:.1f}s; warmup (JIT compile) …")
    t0 = time.monotonic()
    eng.warmup()
    log(f"warm in {time.monotonic() - t0:.1f}s; mode={'a2a' if eng.a2a else 't2m'}; "
        f"serving on {args.host}:{args.port}")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        log(f"backend connected from {addr}")
        try:
            serve_one(conn, eng)
        except Exception as exc:
            log(f"connection error: {exc!r}")
        finally:
            try:
                conn.close()
            except OSError:
                pass
            log("backend disconnected")


if __name__ == "__main__":
    sys.exit(main())
