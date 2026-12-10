"""MRT backend family: frame protocol + append-only frontier semantics.

Covers the pieces that don't need the sidecar (or a GPU):

* protocol framing round-trips over a real socketpair,
* the rolling-window emission contract (overlap head, wrap-seam clamp,
  start_sample placement) with an injected fake sidecar client,
* credit pacing and knob forwarding,
* the family's declared contract surface (capabilities / geometry /
  knob universe registration; the homonym guard in
  test_knob_homonyms.py picks the universe up automatically).

The live path (real sidecar in the Magenta RT venv, WS session end-to-end)
is exercised manually; see scripts/mrt_sidecar.py.
"""

import socket
import time

import numpy as np
import pytest

from acestep.streaming.generator_backend import Capabilities, TickContext
from acestep.streaming.knobs import KnobState
from acestep.streaming.mrt import protocol as mp
from acestep.streaming.mrt.backend import (
    WINDOW_S,
    WINDOW_SAMPLES,
    XFADE,
    MRTBackend,
    mrt_knob_specs,
)


# ---------------------------------------------------------------------------
# Protocol framing
# ---------------------------------------------------------------------------


def test_protocol_json_roundtrip():
    a, b = socket.socketpair()
    try:
        msg = {"type": "knobs", "temperature": 1.7, "top_k": 64}
        a.sendall(mp.pack_json(msg))
        kind, payload = mp.recv_msg(b)
        assert kind == mp.MSG_JSON
        assert mp.unpack_json(payload) == msg
    finally:
        a.close()
        b.close()


def test_protocol_audio_roundtrip():
    a, b = socket.socketpair()
    try:
        pcm = np.arange(2 * mp.FRAME_SAMPLES * mp.CHANNELS, dtype=np.float32)
        a.sendall(mp.pack_audio(123, 2, pcm.tobytes()))
        kind, payload = mp.recv_msg(b)
        assert kind == mp.MSG_AUDIO
        idx, n, raw = mp.unpack_audio(payload)
        assert (idx, n) == (123, 2)
        out = np.frombuffer(raw, dtype=np.float32)
        np.testing.assert_array_equal(out, pcm)
    finally:
        a.close()
        b.close()


def test_protocol_rejects_corrupt_length():
    a, b = socket.socketpair()
    try:
        a.sendall(b"\xff\xff\xff\xff")
        with pytest.raises(ConnectionError):
            mp.recv_msg(b)
    finally:
        a.close()
        b.close()


# ---------------------------------------------------------------------------
# Backend with a fake sidecar client
# ---------------------------------------------------------------------------


class FakeClient:
    """Stands in for SidecarClient: records control sends, lets tests
    feed audio frames directly."""

    def __init__(self):
        self.sent: list = []
        self.lost = False
        self.last_rx_ts = time.monotonic()
        self.frames_received = 0
        self.meta = {"type": "meta", "model": "fake"}
        self.closed = False
        self.credit_dropped = 0
        self._audio: list = []

    def send_json(self, obj):
        self.sent.append(obj)

    def pop_audio(self):
        out, self._audio = self._audio, []
        return out

    def pop_credit_dropped(self):
        n, self.credit_dropped = self.credit_dropped, 0
        return n

    def close(self):
        self.closed = True

    # test helper
    def feed_frames(self, num_frames: int, value: float = 0.5):
        arr = np.full(
            (num_frames * mp.FRAME_SAMPLES, mp.CHANNELS), value, np.float32,
        )
        self._audio.append(arr)
        self.frames_received += num_frames
        self.last_rx_ts = time.monotonic()


class _State:
    prompt_text = "test prompt"
    prompt_text_b = "test prompt b"

    def __init__(self):
        self.params = {}


def make_backend():
    client = FakeClient()
    backend = MRTBackend(
        config=None,
        state=_State(),
        midi_knobs=KnobState(mrt_knob_specs(client.meta["model"])),
        client=client,
    )
    return backend, client


def _ctx(playhead_s=0.0):
    return TickContext(playhead_s=playhead_s, buffer_duration_s=WINDOW_S)


def test_constructor_sends_initial_prompt():
    backend, client = make_backend()
    prompts = [m for m in client.sent if m["type"] == "prompt"]
    assert prompts and prompts[0]["tags"] == "test prompt"
    assert prompts[0]["tags_b"] == "test prompt b"


def test_contract_surface():
    backend, _ = make_backend()
    assert backend.capabilities() == Capabilities()  # everything False
    g = backend.geometry()
    assert (g.sample_rate, g.channels) == (mp.SAMPLE_RATE, mp.CHANNELS)
    assert g.chunk_rate_hz == pytest.approx(25.0)
    assert g.duration_s == WINDOW_S
    assert backend.playable_duration_s() == WINDOW_S
    assert backend.vae_window > 0
    assert not backend.has_renderable_state()
    assert backend.render_full() is None
    names = {s.name for s in backend.knob_specs()}
    assert all(n.startswith("mrt_") for n in names)


def test_produce_grants_credit_for_the_lead():
    backend, client = make_backend()
    knobs = backend.read_knobs()
    backend.sync_source(_ctx(0.0))
    fresh = backend.produce(knobs, _ctx(0.0), "generate")
    assert fresh is False  # nothing fed yet
    credits = [m for m in client.sent if m["type"] == "credit"]
    assert len(credits) == 1
    # default mrt_lead = 0.75 s -> ceil(0.75 * 48000 / 1920) = 19 frames
    assert credits[0]["frames"] == 19
    # No double-grant while the first is outstanding.
    backend.produce(knobs, _ctx(0.0), "generate")
    assert len([m for m in client.sent if m["type"] == "credit"]) == 1


def test_emission_overlap_and_placement():
    backend, client = make_backend()
    knobs = backend.read_knobs()

    client.feed_frames(5, value=0.25)
    backend.sync_source(_ctx(0.0))
    assert backend.produce(knobs, _ctx(0.0), "generate") is True

    chunk1 = backend.render_window(0.0)
    assert chunk1 is not None
    assert chunk1.start_sample == 0  # first chunk: no overlap head
    assert chunk1.pcm.shape == (5 * mp.FRAME_SAMPLES, mp.CHANNELS)
    assert backend.has_renderable_state()

    # Second batch: chunk must re-emit the previous XFADE samples at
    # its head so the runner's leading-edge crossfade blends identical
    # audio.
    client.feed_frames(3, value=0.75)
    assert backend.produce(knobs, _ctx(0.0), "generate") is True
    chunk2 = backend.render_window(0.0)
    assert chunk2.start_sample == 5 * mp.FRAME_SAMPLES - XFADE
    assert chunk2.pcm.shape[0] == 3 * mp.FRAME_SAMPLES + XFADE
    np.testing.assert_array_equal(
        chunk2.pcm[:XFADE],
        np.full((XFADE, mp.CHANNELS), 0.25, np.float32),
    )
    np.testing.assert_array_equal(
        chunk2.pcm[XFADE:],
        np.full((3 * mp.FRAME_SAMPLES, mp.CHANNELS), 0.75, np.float32),
    )

    # Runner mutates chunks in place (crossfade); the backend's tail
    # copy must be unaffected.
    chunk2.pcm[:] = -1.0
    client.feed_frames(1, value=0.5)
    backend.produce(knobs, _ctx(0.0), "generate")
    chunk3 = backend.render_window(0.0)
    np.testing.assert_array_equal(
        chunk3.pcm[:XFADE],
        np.full((XFADE, mp.CHANNELS), 0.75, np.float32),
    )


def test_emission_clamps_at_window_wrap():
    backend, client = make_backend()
    knobs = backend.read_knobs()

    # Park the frontier just shy of the window seam.
    short = 1000
    backend._abs_written = WINDOW_SAMPLES - short
    backend._tail = np.full((XFADE, mp.CHANNELS), 0.1, np.float32)

    client.feed_frames(2, value=0.9)  # 3840 samples > room
    backend.sync_source(_ctx(0.0))
    backend.produce(knobs, _ctx(0.0), "generate")

    pre = backend.render_window(0.0)
    # Clamped at the seam: overlap head + exactly `short` new samples.
    assert pre.start_sample == WINDOW_SAMPLES - short - XFADE
    assert pre.pcm.shape[0] == short + XFADE
    assert pre.start_sample + pre.pcm.shape[0] == WINDOW_SAMPLES

    post = backend.render_window(0.0)
    # Remainder lands at the window start, overlap skipped across the
    # seam (it would wrap backwards).
    assert post.start_sample == 0
    assert post.pcm.shape[0] == 2 * mp.FRAME_SAMPLES - short
    assert backend.render_window(0.0) is None  # drained


def test_knob_changes_forward_once():
    backend, client = make_backend()
    state = backend.midi_knobs
    backend.sync_source(_ctx(0.0))
    backend.produce(backend.read_knobs(), _ctx(0.0), "generate")
    baseline = [m for m in client.sent if m["type"] == "knobs"]
    assert len(baseline) == 1  # initial defaults forwarded once

    state.update({"mrt_temperature": 2.0})
    backend.produce(backend.read_knobs(), _ctx(0.0), "generate")
    backend.produce(backend.read_knobs(), _ctx(0.0), "generate")
    updates = [m for m in client.sent if m["type"] == "knobs"][1:]
    assert updates == [{"type": "knobs", "temperature": 2.0}]


def test_prompt_hooks_forward_to_sidecar():
    backend, client = make_backend()
    backend.handle_set_prompt("acid techno", tags_b="lofi house")
    backend.handle_set_prompt_blend(0.4)
    assert {"type": "prompt", "tags": "acid techno", "tags_b": "lofi house"} in client.sent
    assert {"type": "blend", "value": 0.4} in client.sent


def test_family_is_registered():
    from acestep.streaming.families import FAMILY_SPECS, get_family

    spec = FAMILY_SPECS["mrt"]
    assert get_family("mrt") is spec
    assert callable(spec.create_session) and callable(spec.preflight)
    assert spec.warmup_policy == "none"
    assert spec.prompt_policy == "acestep"
    assert spec.text_only.default_duration_s == WINDOW_S
    assert spec.text_only.max_duration_s == WINDOW_S
    assert spec.text_only.duration_field is None
    assert spec.shutdown is not None
    assert spec.supports_extensions is False
    universe = spec.knob_universe()
    assert {s.name for s in universe} == {s.name for s in mrt_knob_specs()}


def test_checkpoint_alias_boots_the_family():
    from acestep.streaming.families import resolve_checkpoint

    assert resolve_checkpoint("mrt-sidecar") == ("mrt", "mrt")


# ---------------------------------------------------------------------------
# Seam conformance (no sidecar process, no GPU)
# ---------------------------------------------------------------------------


def test_backend_satisfies_the_generator_backend_protocol():
    from acestep.streaming.generator_backend import GeneratorBackend

    backend, _ = make_backend()
    assert isinstance(backend, GeneratorBackend)
    assert backend.max_duration_s() == WINDOW_S
    assert backend.has_pending_refit() is False
    assert backend.rebuild_imminent({}) is False


def test_lora_facade_is_off():
    from acestep.streaming.generator_backend import UnsupportedOperation

    backend, _ = make_backend()
    assert backend.capabilities().lora is False
    assert backend.lora_available() is False
    assert backend.list_loras() == []
    assert backend.lora_compatible({}) is False
    for call in (
        lambda: backend.register_lora("x.safetensors"),
        lambda: backend.prewarm_lora("x"),
        lambda: backend.enable_lora("x", 1.0),
        lambda: backend.disable_lora("x"),
        lambda: backend.set_lora_strength("x", 0.5),
    ):
        with pytest.raises(UnsupportedOperation):
            call()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_preflight_reports_a_missing_sidecar(monkeypatch):
    from acestep.streaming.families import get_family
    from acestep.streaming.preflight import PreflightRequest

    monkeypatch.setenv("DEMON_MRT_SIDECAR", f"127.0.0.1:{_free_port()}")
    res = get_family("mrt").preflight(PreflightRequest(model_id="mrt"))
    assert not res.ok
    assert "not running" in res.title


def test_preflight_passes_when_the_sidecar_listens(monkeypatch):
    from acestep.streaming.families import get_family
    from acestep.streaming.preflight import PreflightRequest

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    try:
        monkeypatch.setenv("DEMON_MRT_SIDECAR", f"127.0.0.1:{srv.getsockname()[1]}")
        res = get_family("mrt").preflight(PreflightRequest(model_id="mrt"))
        assert res.ok, res
    finally:
        srv.close()


class _FakeSidecar:
    """A one-connection TCP server speaking the real protocol: answers
    hello with meta and records every control message."""

    def __init__(self):
        import threading

        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.received: list = []
        self.conn = None
        self._t = threading.Thread(target=self._serve, daemon=True)
        self._t.start()

    def _serve(self):
        try:
            self.conn, _ = self.srv.accept()
            while True:
                kind, payload = mp.recv_msg(self.conn)
                msg = mp.unpack_json(payload)
                self.received.append(msg)
                if msg.get("type") == "hello":
                    self.conn.sendall(mp.pack_json({
                        "type": "meta", "sample_rate": mp.SAMPLE_RATE,
                        "channels": mp.CHANNELS,
                        "frame_samples": mp.FRAME_SAMPLES,
                    }))
        except (ConnectionError, OSError):
            pass

    def close(self):
        for s in (self.conn, self.srv):
            try:
                if s is not None:
                    s.close()
            except OSError:
                pass


def test_create_session_through_the_family_seam(monkeypatch):
    """The family create path builds a StreamingSession with canvas=None
    and an MRTBackend connected over TCP; close() closes the link."""
    from acestep.streaming.config import SessionConfig
    from acestep.streaming.families import get_family
    from acestep.streaming.mrt.backend import close_open_clients
    from acestep.streaming.session import StreamingSession

    side = _FakeSidecar()
    monkeypatch.setenv("DEMON_MRT_SIDECAR", f"127.0.0.1:{side.port}")
    try:
        cfg = SessionConfig.from_dict({"backend": "mrt", "prompt": "lofi"})
        ss = get_family("mrt").create_session(
            StreamingSession, audio=None, config=cfg, checkpoint="mrt",
            session_id="t-mrt", decoder_backend="eager", vae_backend="eager",
            offload_text_encoder=False, checkpoint_dir=None,
            model_extension=None,
        )
        try:
            assert ss.canvas is None
            assert ss.session is None and ss.stream is None
            assert isinstance(ss.backend, MRTBackend)
            assert ss.lora_available is False
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not any(
                m.get("type") == "prompt" for m in side.received
            ):
                time.sleep(0.01)
            prompts = [m for m in side.received if m.get("type") == "prompt"]
            assert prompts and prompts[0]["tags"] == "lofi"
        finally:
            ss.close()
        assert ss.backend.client.lost
        assert close_open_clients() == 0
    finally:
        side.close()


@pytest.mark.parametrize("raw", ["foo", "localhost:", "host:notaport", "h:70000"])
def test_malformed_sidecar_address_is_named_not_raised_bare(monkeypatch, raw):
    from acestep.streaming.families import get_family
    from acestep.streaming.preflight import PreflightRequest

    from acestep.streaming.mrt.backend import connect_sidecar

    monkeypatch.setenv("DEMON_MRT_SIDECAR", raw)
    res = get_family("mrt").preflight(PreflightRequest(model_id="mrt"))
    assert not res.ok and res.title == "MRT sidecar address invalid"
    assert "DEMON_MRT_SIDECAR" in res.lines[0] and "host:port" in res.lines[0]
    with pytest.raises(RuntimeError, match="DEMON_MRT_SIDECAR.*host:port"):
        connect_sidecar()


def test_sidecar_address_parses_host_and_port():
    assert mp.parse_sidecar_address("10.0.0.5:9000") == ("10.0.0.5", 9000)
    assert mp.parse_sidecar_address(":9000") == (mp.DEFAULT_HOST, 9000)


# ---------------------------------------------------------------------------
# Runner write path with an append-only backend
# ---------------------------------------------------------------------------


class _RunnerState(_State):
    running = True
    last_activity_ts = float("inf")  # never idle-pause


@pytest.mark.parametrize("playhead_s", [0.0, 59.0])
def test_runner_writes_append_only_chunks_verbatim(monkeypatch, playhead_s):
    """Driving the real PipelineRunner with the MRT backend, the buffer
    must equal the fed PCM sample for sample: no edge crossfades toward
    stale buffer content (every chunk seam), and no wrap-spill second
    render that pops the next chunk and writes it at sample 0 (a
    playhead near the window end makes the runner's spill fire)."""
    import threading

    from acestep.streaming.audio_engine import AudioEngine
    from acestep.streaming.pipeline_runner import PipelineRunner

    backend, client = make_backend()
    state = _RunnerState()
    backend.state = state
    # Frontier one full lap in (wrapped position 0): ahead of either
    # playhead, so the underrun re-anchor stays out of the picture.
    backend._abs_written = WINDOW_SAMPLES
    total_start = WINDOW_SAMPLES
    stale = np.full((WINDOW_SAMPLES, mp.CHANNELS), -0.5, np.float32)
    eng = AudioEngine(stale.copy(), mp.SAMPLE_RATE)

    # A ramp makes every sample unique, so any blend or misplacement shows.
    total = 200 * mp.FRAME_SAMPLES  # 8 s, several 1.5 s emissions
    ramp = (np.arange(total, dtype=np.float32) / total).reshape(-1, 1)
    ramp = np.repeat(ramp, mp.CHANNELS, axis=1)
    for i in range(0, total, 2 * mp.FRAME_SAMPLES):  # 80 ms sidecar chunks
        client._audio.append(ramp[i:i + 2 * mp.FRAME_SAMPLES])
    client.frames_received = 200

    runner = PipelineRunner(
        backend, eng, state=state, vae_window=backend.vae_window,
    )
    monkeypatch.setattr(runner, "_playhead_seconds_now", lambda: playhead_s)
    t = threading.Thread(target=runner.run, daemon=True)
    t.start()
    deadline = time.monotonic() + 10.0
    while (
        backend._abs_written < total_start + total
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    state.running = False
    t.join(5.0)
    eng.stop()

    assert backend._abs_written == total_start + total
    np.testing.assert_array_equal(eng.current[:total], ramp)
    np.testing.assert_array_equal(eng.current[total:], stale[total:])


# ---------------------------------------------------------------------------
# Sidecar link lifecycle
# ---------------------------------------------------------------------------


def test_client_close_shuts_the_socket_down_so_the_sidecar_sees_eof():
    """close() must shutdown(SHUT_RDWR) before close(): on Linux a bare
    close() from another thread while the reader is blocked in recv()
    sends no FIN, and the one-session sidecar keeps serving a dead peer."""
    from acestep.streaming.mrt.backend import SidecarClient

    side = _FakeSidecar()
    try:
        client = SidecarClient("127.0.0.1", side.port)
        calls = []
        real = client._sock

        class _Spy:
            def shutdown(self, how):
                calls.append(("shutdown", how))
                return real.shutdown(how)

            def close(self):
                calls.append(("close",))
                return real.close()

            def __getattr__(self, name):
                return getattr(real, name)

        client._sock = _Spy()
        client.close()
        assert calls[0] == ("shutdown", socket.SHUT_RDWR)
        assert ("close",) in calls
        client._reader.join(2.0)
        assert not client._reader.is_alive()
        side._t.join(2.0)
        assert not side._t.is_alive()  # the sidecar side saw EOF
    finally:
        side.close()


def test_client_heartbeat_runs_without_runner_ticks(monkeypatch):
    """Pings come from the client's own thread (the runner stops calling
    produce() during the idle pause), and a sidecar that stops answering
    flips the link to lost with a reason."""
    from acestep.streaming.mrt import backend as mb

    monkeypatch.setattr(mb, "PING_EVERY_S", 0.05)
    monkeypatch.setattr(mb, "LOST_AFTER_S", 0.3)
    side = _FakeSidecar()  # records pings, never answers them
    try:
        client = mb.SidecarClient("127.0.0.1", side.port)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not client.lost:
            time.sleep(0.02)
        assert any(m.get("type") == "ping" for m in side.received)
        assert client.lost
        assert "liveness" in (client.lost_reason or "")
        client.close()
    finally:
        side.close()


def _load_sidecar_module():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "mrt_sidecar.py"
    spec = importlib.util.spec_from_file_location("mrt_sidecar_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sidecar_drops_a_backend_that_goes_silent(monkeypatch):
    """A backend that vanished without a FIN must not hold the
    one-session sidecar forever."""
    import threading
    from types import SimpleNamespace

    sc = _load_sidecar_module()
    monkeypatch.setattr(sc.mp, "PEER_IDLE_DROP_S", 0.3)
    a, b = socket.socketpair()
    try:
        # A t2m engine stand-in: serve_one(conn, eng) needs only meta()
        # and conditioning() before the idle drop.
        eng = SimpleNamespace(
            a2a=False,
            meta=lambda: {
                "type": "meta", "sample_rate": mp.SAMPLE_RATE,
                "channels": mp.CHANNELS, "frame_samples": mp.FRAME_SAMPLES,
                "model": "fake", "mode": "t2m",
            },
            conditioning=lambda: sc.Conditioning(
                lambda text: None, lambda emb: emb, dict(sc.T2M_DEFAULTS),
            ),
        )
        t = threading.Thread(target=sc.serve_one, args=(a, eng), daemon=True)
        t.start()
        b.sendall(mp.pack_json({"type": "hello"}))
        b.settimeout(5.0)  # a broken serve_one fails here, never hangs
        kind, payload = mp.recv_msg(b)
        assert mp.unpack_json(payload)["type"] == "meta"
        # Now go silent without closing.
        t.join(3.0)
        assert not t.is_alive()
    finally:
        a.close()
        b.close()


def test_produce_raises_once_the_link_is_lost():
    backend, client = make_backend()
    client.lost = True
    client.lost_reason = "reader error=EOF"
    with pytest.raises(RuntimeError, match="reader error=EOF"):
        backend.produce(backend.read_knobs(), _ctx(0.0), "generate")


def test_sidecar_loss_ends_the_session_with_an_error(monkeypatch):
    """A sidecar that goes away mid-session must reach the client as a
    SessionError and stop the session, not loop stale audio forever."""
    import threading

    from acestep.streaming.config import SessionConfig
    from acestep.streaming.events import SessionError
    from acestep.streaming.families import get_family
    from acestep.streaming.session import StreamingSession

    side = _FakeSidecar()
    monkeypatch.setenv("DEMON_MRT_SIDECAR", f"127.0.0.1:{side.port}")
    try:
        cfg = SessionConfig.from_dict({"backend": "mrt", "prompt": "lofi"})
        ss = get_family("mrt").create_session(
            StreamingSession, audio=None, config=cfg, checkpoint="mrt",
            session_id="t-mrt-loss", decoder_backend="eager",
            vae_backend="eager", offload_text_encoder=False,
            checkpoint_dir=None, model_extension=None,
        )
        errors = []
        ss.bus.subscribe(
            lambda ev: errors.append(ev) if isinstance(ev, SessionError) else None,
        )
        ss.state.running = True
        t = threading.Thread(target=ss.run, daemon=True)
        t.start()
        time.sleep(0.2)
        side.close()  # the sidecar process dies: EOF on the client link
        t.join(5.0)
        assert not t.is_alive(), "session kept running after the link died"
        assert ss.closed.is_set()
        deadline = time.monotonic() + 2.0
        while not errors and time.monotonic() < deadline:
            time.sleep(0.01)
        assert errors and "mrt sidecar link lost" in errors[0].message
    finally:
        side.close()


def test_credit_dropped_by_a_sidecar_error_is_refunded():
    backend, client = make_backend()
    knobs = backend.read_knobs()
    backend.produce(knobs, _ctx(0.0), "generate")
    credits = [m for m in client.sent if m["type"] == "credit"]
    assert [c["frames"] for c in credits] == [19]
    # The sidecar's generate failed and discarded all 19 frames.
    client.credit_dropped = 19
    backend.produce(knobs, _ctx(0.0), "generate")
    credits = [m for m in client.sent if m["type"] == "credit"]
    assert [c["frames"] for c in credits] == [19, 19]


def test_client_records_credit_dropped_from_the_sidecar_err():
    from acestep.streaming.mrt.backend import SidecarClient

    side = _FakeSidecar()
    try:
        client = SidecarClient("127.0.0.1", side.port)
        side.conn.sendall(mp.pack_json({
            "type": "err", "message": "oom", "dropped_credit": 7,
        }))
        deadline = time.monotonic() + 2.0
        while client.credit_dropped == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.pop_credit_dropped() == 7
        assert client.credit_dropped == 0
        client.close()
    finally:
        side.close()


def test_frontier_reanchors_ahead_of_the_playhead_after_an_underrun():
    backend, client = make_backend()
    knobs = backend.read_knobs()
    backend._abs_written = 1 * mp.SAMPLE_RATE  # frontier at 1 s
    backend._tail = np.full((XFADE, mp.CHANNELS), 0.1, np.float32)
    backend.sync_source(_ctx(5.0))  # the listener is already at 5 s
    client.feed_frames(2, value=0.3)
    backend.produce(knobs, _ctx(5.0), "generate")
    chunk = backend.render_window(0.0)
    lead = int(0.75 * mp.SAMPLE_RATE)
    assert chunk.start_sample == 5 * mp.SAMPLE_RATE + lead
    assert chunk.pcm.shape[0] == 2 * mp.FRAME_SAMPLES  # no stale head
    assert backend.underruns == 1


# ---------------------------------------------------------------------------
# MRT3: knob bank per model, protocol additions
# ---------------------------------------------------------------------------


def test_knob_bank_follows_the_sidecar_model():
    m2 = {s.name: s for s in mrt_knob_specs("mrt2_small")}
    m3 = {s.name: s for s in mrt_knob_specs("mrt3_base")}
    universe = {s.name for s in mrt_knob_specs()}
    assert set(m2) == {
        "mrt_temperature", "mrt_top_k", "mrt_cfg_musiccoca",
        "mrt_cfg_notes", "mrt_cfg_drums", "mrt_lead",
    }
    assert set(m3) == {
        "mrt_temperature", "mrt_top_k", "mrt_cfg_musiccoca",
        "mrt_cfg_audio", "mrt_cfg_role", "mrt_role", "mrt_input_level",
        "mrt_lead",
    }
    assert universe == set(m2) | set(m3)
    # Upstream's recommended MRT3 settings and token ranges.
    assert m3["mrt_temperature"].default == 1.0
    assert m3["mrt_top_k"].default == 30
    c = m3["mrt_cfg_musiccoca"]
    assert (c.default, c.min_val, c.max_val) == (1.4, -1.0, 4.0)
    c = m3["mrt_cfg_audio"]
    assert (c.default, c.min_val, c.max_val) == (0.6, 0.0, 2.0)
    c = m3["mrt_cfg_role"]
    assert (c.default, c.min_val, c.max_val) == (3.6, -1.0, 4.0)
    role = m3["mrt_role"]
    assert role.type == "enum" and role.default == "bass"
    assert role.options == ("auto",) + mp.MRT3_ROLES
    lvl = m3["mrt_input_level"]
    assert (lvl.default, lvl.min_val, lvl.max_val) == (1.0, 0.0, 1.0)
    # The lead means the same under both models.
    assert m2["mrt_lead"] == m3["mrt_lead"]
    assert all(s.group == "mrt" for s in m3.values())


def test_protocol_audio_in_roundtrip_and_cap():
    a, b = socket.socketpair()
    try:
        pcm = np.arange(3 * mp.FRAME_SAMPLES * mp.CHANNELS, dtype=np.float32)
        a.sendall(mp.pack_audio_in(41, 3, pcm.tobytes()))
        kind, payload = mp.recv_msg(b)
        assert kind == mp.MSG_AUDIO_IN
        idx, n, raw = mp.unpack_audio(payload)
        assert (idx, n) == (41, 3)
        np.testing.assert_array_equal(np.frombuffer(raw, np.float32), pcm)
    finally:
        a.close()
        b.close()
    full = mp.pack_audio_in(
        0, mp.MAX_AUDIO_IN_FRAMES,
        bytes(mp.MAX_AUDIO_IN_FRAMES * mp.FRAME_SAMPLES * mp.CHANNELS * 4),
    )
    assert len(full) - 5 <= mp.MAX_PAYLOAD
    with pytest.raises(ValueError):
        mp.pack_audio_in(0, mp.MAX_AUDIO_IN_FRAMES + 1, b"")


# ---------------------------------------------------------------------------
# MRT3 a2a with a fake sidecar
# ---------------------------------------------------------------------------

A = 6  # anticipation frames the fake sidecar reports (PCM terms)
FS = mp.FRAME_SAMPLES


class FakeA2AClient(FakeClient):
    """An identity 'model' with the real a2a wire rules: one output
    frame per input frame, in order; the first frame of a connection
    and the first frame after a gap in in_frame_index is a priming
    frame and yields nothing. Outputs stay in flight until ``step``."""

    def __init__(self):
        super().__init__()
        self.meta = {
            "type": "meta", "model": "mrt3_base", "mode": "a2a",
            "roles": list(mp.MRT3_ROLES), "anticipation_frames": A,
            "primed_after_frames": 1,
        }
        self.audio_in: list = []   # (in_frame_index, num_frames)
        self.primed: list = []     # priming frames' PCM
        self._next_idx = None
        self._inflight: list = []

    def send_audio_in(self, in_frame_index, pcm):
        n = pcm.shape[0] // FS
        self.audio_in.append((in_frame_index, n))
        frames = [pcm[i * FS:(i + 1) * FS].copy() for i in range(n)]
        if self._next_idx != in_frame_index:
            self.primed.append(frames.pop(0))
        self._next_idx = in_frame_index + n
        self._inflight.extend(frames)

    def step(self, n=None):
        n = len(self._inflight) if n is None else n
        out, self._inflight = self._inflight[:n], self._inflight[n:]
        if out:
            self._audio.append(np.concatenate(out))
            self.frames_received += len(out)


def _track(frames: int) -> np.ndarray:
    """Every frame holds its own index (+1, so frame 0 is not silence):
    any misplacement shows."""
    vals = np.repeat(np.arange(1, frames + 1, dtype=np.float32), FS)
    return np.repeat(vals[:, None], mp.CHANNELS, axis=1)


def make_a2a_backend(frames=150, level=0.0):
    client = FakeA2AClient()
    specs = mrt_knob_specs("mrt3_base")
    knobs = KnobState(specs)
    knobs.update({"mrt_input_level": level})
    backend = MRTBackend(
        config=None, state=_State(), midi_knobs=knobs, client=client,
        source=_track(frames),
    )
    return backend, client


def _ctx_w(playhead_s, window_s):
    return TickContext(playhead_s=playhead_s, buffer_duration_s=window_s)


def _tick(backend, playhead_s):
    ctx = _ctx_w(playhead_s, backend.window_samples / mp.SAMPLE_RATE)
    backend.sync_source(ctx)
    backend.produce(backend.read_knobs(), ctx, "generate")


def _drain_chunks(backend):
    """Render every pending chunk into {abs output frame: value} (the
    overlap head is skipped; it re-emits already placed samples)."""
    out = {}
    while True:
        before = backend._abs_written
        chunk = backend.render_window(0.0)
        if chunk is None:
            return out
        new = backend._abs_written - before
        body = chunk.pcm[chunk.pcm.shape[0] - new:]
        for k in range(0, new, FS):
            out[(before + k) // FS] = float(body[k, 0])


LEAD_S = 0.75
F0 = -(-int(LEAD_S * mp.SAMPLE_RATE) // FS)  # start anchor at playhead 0: frame 19
T1 = F0 * FS / mp.SAMPLE_RATE                # playhead at which the feed first tops up


def test_a2a_session_shape_and_start_anchor():
    backend, client = make_a2a_backend(frames=150)
    assert backend.a2a
    assert backend.geometry().duration_s == pytest.approx(150 * FS / mp.SAMPLE_RATE)
    assert backend.playable_duration_s() == pytest.approx(6.0)
    assert {s.name for s in backend.knob_specs()} == {
        s.name for s in mrt_knob_specs("mrt3_base")
    }
    # Stream start is an anchor, not an underrun: the frontier and the
    # feed start one lead ahead; lap 1 up to there is the bare track.
    _tick(backend, 0.0)
    assert backend.underruns == 0
    assert backend._abs_written == F0 * FS
    assert client.audio_in == []
    assert not [m for m in client.sent if m["type"] == "credit"]
    # The playhead moves one lead on: 19 frames plus one priming frame.
    _tick(backend, T1)
    assert client.audio_in == [(0, F0 + 1)]
    assert backend.in_frames_sent == F0
    assert float(client.primed[0][0, 0]) == ((F0 - A - 1) % 150) + 1
    assert backend.underruns == 0


def test_a2a_input_frames_sent_equal_received_plus_outstanding():
    backend, client = make_a2a_backend()
    _tick(backend, 0.0)
    _tick(backend, T1)
    client.step(7)
    _tick(backend, T1)
    assert backend.in_frames_sent == backend._out_rx + backend.outstanding_frames
    assert backend.outstanding_frames == F0 - 7
    assert len(client.audio_in) == 1
    client.step()
    _tick(backend, T1 + 0.5)  # the playhead moved: top up
    assert backend.in_frames_sent == backend._out_rx + backend.outstanding_frames
    target = int((T1 + 0.5) * mp.SAMPLE_RATE) + int(LEAD_S * mp.SAMPLE_RATE)
    assert backend.in_frames_sent == -(-target // FS) - F0
    # Continuous run: the top-up carries the next index, no new priming.
    (i0, n0), (i1, n1) = client.audio_in
    assert i1 == i0 + n0 and len(client.primed) == 1


def test_a2a_output_lands_at_input_position_plus_anticipation():
    W = 150
    backend, client = make_a2a_backend(frames=W, level=0.0)
    placed = {}
    for t in range(0, 80):
        _tick(backend, t * 0.04)
        client.step()
        _tick(backend, t * 0.04)
        placed.update(_drain_chunks(backend))
    assert len(placed) > 50 and min(placed) == F0
    for f, val in placed.items():
        # Output frame F is the model's answer to track frame F - A.
        assert val == ((f - A) % W) + 1, (f, val)
    assert backend.underruns == 0


def test_a2a_wraps_the_track_and_never_spans_the_seam():
    W = 100  # 4 s
    backend, client = make_a2a_backend(frames=W, level=0.0)
    starts = []
    t = 0.0
    while backend._abs_written < 2 * W * FS + 10 * FS:
        _tick(backend, t % (W * FS / mp.SAMPLE_RATE))
        client.step()
        _tick(backend, t % (W * FS / mp.SAMPLE_RATE))
        while True:
            before = backend._abs_written
            chunk = backend.render_window(0.0)
            if chunk is None:
                break
            new = backend._abs_written - before
            starts.append((chunk.start_sample, chunk.pcm.shape[0]))
            assert chunk.start_sample + chunk.pcm.shape[0] <= W * FS
            body = chunk.pcm[chunk.pcm.shape[0] - new:]
            for k in range(0, new, FS):
                f = (before + k) // FS
                assert float(body[k, 0]) == ((f - A) % W) + 1
        t += 0.04
    assert backend.underruns == 0
    assert any(s == 0 for s, _ in starts[1:])  # it wrapped


def test_a2a_mix_level_adds_the_pristine_track():
    W = 150
    backend, client = make_a2a_backend(frames=W, level=0.5)
    _tick(backend, 0.0)
    _tick(backend, T1)
    client.step()
    _tick(backend, T1)
    before = backend._abs_written
    chunk = backend.render_window(0.0)
    assert before == F0 * FS
    for k in range(0, chunk.pcm.shape[0], FS):
        f = (before + k) // FS
        part = ((f - A) % W) + 1
        track = (f % W) + 1
        assert chunk.pcm[k, 0] == pytest.approx(part + 0.5 * track)
    # Level to zero: the part alone on the next chunk.
    backend.midi_knobs.update({"mrt_input_level": 0.0})
    _tick(backend, T1 + 0.5)
    client.step()
    _tick(backend, T1 + 0.5)
    placed = _drain_chunks(backend)
    assert placed and all(v == ((f - A) % W) + 1 for f, v in placed.items())


def test_a2a_reanchor_discards_in_flight_and_reprimes():
    W = 150
    backend, client = make_a2a_backend(frames=W, level=0.0)
    _tick(backend, 0.0)
    _tick(backend, T1)
    client.step(5)
    _tick(backend, T1)
    _drain_chunks(backend)
    assert backend._abs_written == (F0 + 5) * FS
    # The listener jumps to 3 s; 14 frames are still in flight for the
    # old position. Behind, but within the grace: no re-anchor yet.
    _tick(backend, 3.0)
    assert backend.underruns == 0
    # Still behind past A2A_LATE_GRACE_S of playhead: re-anchor.
    _tick(backend, 3.3)
    assert backend.underruns == 1
    f0 = -(-(int(3.3 * mp.SAMPLE_RATE) + int(LEAD_S * mp.SAMPLE_RATE)) // FS)
    assert backend._abs_written == f0 * FS
    _tick(backend, 3.5)
    # A gap in the wire index tells the sidecar to re-prime.
    (i0, n0), (i1, n1) = client.audio_in[0], client.audio_in[-1]
    assert i1 > i0 + n0 and len(client.primed) == 2
    assert float(client.primed[1][0, 0]) == ((f0 - A - 1) % W) + 1
    client.step()
    _tick(backend, 3.5)
    placed = _drain_chunks(backend)
    assert placed and min(placed) == f0
    assert all(v == ((f - A) % W) + 1 for f, v in placed.items())
    assert backend.in_frames_sent == (
        backend._out_rx + backend.outstanding_frames + backend._discard_frames
    )


def test_a2a_frames_dropped_by_the_sidecar_reanchor_at_the_frontier():
    W = 150
    backend, client = make_a2a_backend(frames=W, level=0.0)
    _tick(backend, 0.0)
    _tick(backend, T1)
    client.step(4)
    client._inflight = client._inflight[3:]  # the sidecar lost 3 steps
    client.credit_dropped = 3
    _tick(backend, T1)
    assert backend.underruns == 0
    _tick(backend, T1 + 0.2)
    client.step()
    _tick(backend, T1 + 0.2)
    placed = _drain_chunks(backend)
    assert placed and all(v == ((f - A) % W) + 1 for f, v in placed.items())
    assert len(client.primed) == 2


def _run_at_rate(backend, client, rate, seconds, dt=0.02):
    """Drive the backend like the runner for ``seconds`` of playhead,
    with the fake sidecar producing ``rate`` x real time. Returns the
    ``mrt_frontier_lead_s`` echo per tick and, for every re-anchor, the
    echo of the tick before it."""
    window_s = backend.window_samples / mp.SAMPLE_RATE
    acc = 0.0
    leads, before_reanchor = [], []
    last = None
    t = 0.0
    while t < seconds:
        prev = backend.underruns
        _tick(backend, t % window_s)
        if backend.underruns > prev:
            before_reanchor.append(last)
        _drain_chunks(backend)
        backend.on_fresh_generation(backend.read_knobs())
        last = backend.state.params["mrt_frontier_lead_s"]
        leads.append((t, last))
        acc += rate * dt / mp.FRAME_SECONDS
        k = int(acc)
        acc -= k
        if k:
            client.step(k)
        t += dt
    return leads, before_reanchor


def test_a2a_slow_sidecar_is_seen_and_reanchors():
    """0.8x real time: the written frontier falls behind the listener;
    the echo goes negative and the stream re-anchors, repeatedly. A
    slow sidecar must never pass as healthy."""
    backend, client = make_a2a_backend(frames=150)
    leads, before = _run_at_rate(backend, client, 0.8, 20.0)
    assert backend.underruns >= 2
    assert len(before) == backend.underruns
    assert all(lead is not None and lead < 0 for lead in before), before
    assert min(lead for _, lead in leads) < 0


def test_a2a_fast_sidecar_never_reanchors_and_holds_the_lead():
    backend, client = make_a2a_backend(frames=150)
    leads, _ = _run_at_rate(backend, client, 1.5, 20.0)
    assert backend.underruns == 0  # the start anchor is not counted
    assert all(lead >= 0 for t, lead in leads if t >= 1.0)
    tail = [lead for t, lead in leads if t >= 15.0]
    assert LEAD_S - 0.15 <= sum(tail) / len(tail) <= LEAD_S + 0.05


def test_t2m_echoes_the_frontier_lead():
    backend, client = make_backend()
    backend.sync_source(_ctx(0.0))
    client.feed_frames(10)
    backend.produce(backend.read_knobs(), _ctx(0.0), "generate")
    backend.on_fresh_generation(backend.read_knobs())
    assert backend.state.params["mrt_frontier_lead_s"] == pytest.approx(
        10 * FS / mp.SAMPLE_RATE, abs=1e-3,
    )



def test_a2a_forwards_mrt3_knobs_and_role_as_a_name():
    backend, client = make_a2a_backend()
    _tick(backend, 0.0)
    first = [m for m in client.sent if m["type"] == "knobs"][0]
    assert first == {
        "type": "knobs", "temperature": 1.0, "top_k": 30,
        "cfg_musiccoca": 1.4, "cfg_audio": 0.6, "cfg_role": 3.6,
        "role": "bass",
    }
    backend.midi_knobs.update({"mrt_role": "drums", "mrt_cfg_notes": 2.0})
    _tick(backend, 0.0)
    assert [m for m in client.sent if m["type"] == "knobs"][1] == {
        "type": "knobs", "role": "drums",
    }
    backend.on_fresh_generation(backend.read_knobs())
    assert backend.state.params["mrt_role"] == "drums"


def test_mrt3_model_without_a_track_runs_on_credit():
    client = FakeA2AClient()
    backend = MRTBackend(
        config=None, state=_State(),
        midi_knobs=KnobState(mrt_knob_specs("mrt3_base")), client=client,
    )
    assert not backend.a2a
    assert backend.geometry().duration_s == WINDOW_S
    _tick(backend, 0.0)
    assert [m["frames"] for m in client.sent if m["type"] == "credit"] == [19]
    assert client.audio_in == []


def test_t2m_model_sends_no_mrt3_knobs_and_no_audio_in():
    backend, client = make_backend()
    backend.midi_knobs.update({"mrt_cfg_audio": 1.0, "mrt_role": "drums"})
    backend.sync_source(_ctx(0.0))
    backend.produce(backend.read_knobs(), _ctx(0.0), "generate")
    knobs = [m for m in client.sent if m["type"] == "knobs"][0]
    assert set(knobs) == {
        "type", "temperature", "top_k", "cfg_musiccoca", "cfg_notes", "cfg_drums",
    }
    assert not backend.a2a


def test_a2a_track_must_be_whole_frames_and_needs_an_a2a_sidecar():
    with pytest.raises(ValueError, match="whole number"):
        MRTBackend(
            config=None, state=_State(), midi_knobs=KnobState([]),
            client=FakeA2AClient(), source=np.zeros((FS + 1, 2), np.float32),
        )
    t2m = FakeClient()
    with pytest.raises(RuntimeError, match="does not take a track"):
        MRTBackend(
            config=None, state=_State(), midi_knobs=KnobState([]),
            client=t2m, source=_track(100),
        )
    assert t2m.closed  # the handed-over link is closed on a failed build


# ---------------------------------------------------------------------------
# Upload -> track
# ---------------------------------------------------------------------------


class _Upload:
    def __init__(self, wf):
        self.waveform = wf


class _Cfg:
    text_only = False


def test_track_from_upload_rules():
    import torch

    from acestep.streaming.mrt.backend import track_from_upload

    sr = mp.SAMPLE_RATE
    assert track_from_upload(None, _Cfg()) is None
    # The page's no-file stub is all zeros.
    assert track_from_upload(_Upload(torch.zeros(2, 9600)), _Cfg()) is None
    tcfg = _Cfg()
    tcfg.text_only = True
    assert track_from_upload(_Upload(torch.ones(2, 10 * sr)), tcfg) is None
    with pytest.raises(RuntimeError, match="at least 4 s"):
        track_from_upload(_Upload(torch.ones(2, 3 * sr)), _Cfg())
    mono = track_from_upload(_Upload(torch.ones(1, 5 * sr + 77)), _Cfg())
    assert mono.shape == (5 * sr, 2)  # stereo, cut to whole frames
    long = track_from_upload(_Upload(torch.ones(2, 250 * sr)), _Cfg())
    assert long.shape == (240 * sr, 2)


# ---------------------------------------------------------------------------
# a2a over real TCP: create path through the family seam
# ---------------------------------------------------------------------------


class _FakeA2ASidecar(_FakeSidecar):
    """Real-protocol MRT3 sidecar stand-in: a2a meta, records audio_in
    headers, answers nothing else."""

    def __init__(self):
        self.audio_in: list = []
        super().__init__()

    def _serve(self):
        try:
            self.conn, _ = self.srv.accept()
            while True:
                kind, payload = mp.recv_msg(self.conn)
                if kind == mp.MSG_AUDIO_IN:
                    idx, n, raw = mp.unpack_audio(payload)
                    assert len(raw) == n * FS * mp.CHANNELS * 4
                    self.audio_in.append((idx, n))
                    continue
                msg = mp.unpack_json(payload)
                self.received.append(msg)
                if msg.get("type") == "hello":
                    self.conn.sendall(mp.pack_json({
                        "type": "meta", "sample_rate": mp.SAMPLE_RATE,
                        "channels": mp.CHANNELS,
                        "frame_samples": mp.FRAME_SAMPLES,
                        "model": "mrt3_base", "mode": "a2a",
                        "roles": list(mp.MRT3_ROLES),
                        "anticipation_frames": A, "primed_after_frames": 1,
                    }))
        except (ConnectionError, OSError):
            pass


def test_create_a2a_session_with_a_track(monkeypatch):
    import torch

    from acestep.streaming.config import SessionConfig
    from acestep.streaming.families import get_family
    from acestep.streaming.session import StreamingSession

    side = _FakeA2ASidecar()
    monkeypatch.setenv("DEMON_MRT_SIDECAR", f"127.0.0.1:{side.port}")
    sr = mp.SAMPLE_RATE
    wf = torch.linspace(-0.5, 0.5, 6 * sr + 100).repeat(2, 1)
    try:
        cfg = SessionConfig.from_dict({"backend": "mrt", "prompt": "funk"})
        ss = get_family("mrt").create_session(
            StreamingSession, audio=_Upload(wf), config=cfg, checkpoint="mrt",
            session_id="t-mrt3", decoder_backend="eager", vae_backend="eager",
            offload_text_encoder=False, checkpoint_dir=None,
            model_extension=None,
        )
        try:
            be = ss.backend
            assert isinstance(be, MRTBackend) and be.a2a
            assert be.window_samples == 6 * sr
            assert be.geometry().duration_s == pytest.approx(6.0)
            assert ss.state.playback_samples == 6 * sr
            # The canvas starts as the track alone.
            np.testing.assert_array_equal(
                ss.audio_eng.current[:, 0], wf[0, :6 * sr].numpy(),
            )
            assert "mrt_role" in ss._knob_specs_by_name
            assert "mrt_cfg_notes" not in ss._knob_specs_by_name
            # 30 frames in one call -> two messages (25 + 5), consecutive.
            be.client.send_audio_in(10, np.zeros((30 * FS, 2), np.float32))
            deadline = time.monotonic() + 2.0
            while len(side.audio_in) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert side.audio_in == [(10, 25), (35, 5)]
        finally:
            ss.close()
        assert ss.backend.client.lost
    finally:
        side.close()


def test_create_closes_the_link_when_the_track_is_refused(monkeypatch):
    import torch

    from acestep.streaming.config import SessionConfig
    from acestep.streaming.families import get_family
    from acestep.streaming.mrt.backend import close_open_clients
    from acestep.streaming.session import StreamingSession

    side = _FakeA2ASidecar()
    monkeypatch.setenv("DEMON_MRT_SIDECAR", f"127.0.0.1:{side.port}")
    try:
        cfg = SessionConfig.from_dict({"backend": "mrt", "prompt": "funk"})
        with pytest.raises(RuntimeError, match="at least 4 s"):
            get_family("mrt").create_session(
                StreamingSession, audio=_Upload(torch.ones(2, 48000)),
                config=cfg, checkpoint="mrt", session_id="t-mrt3-short",
                decoder_backend="eager", vae_backend="eager",
                offload_text_encoder=False, checkpoint_dir=None,
                model_extension=None,
            )
        assert close_open_clients() == 0
    finally:
        side.close()
