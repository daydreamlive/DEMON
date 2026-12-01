"""The loop reaches the client whole on the way into the VAE pause.

A transport may shed windowed slices under back-pressure
(``_windowed_slice_drop_reason``), and nothing renders them again once
the runner pauses at ``buffer_full``. On the way into that pause the
runner sends the loop once as one whole-buffer slice: not windowed, so
never shed, and delta-coded against what the client was sent.
"""

from types import SimpleNamespace

import numpy as np

from acestep.streaming.audio_engine import AudioEngine
from acestep.streaming.events import AudioReady
from acestep.streaming.generator_backend import LeadProfile
from acestep.streaming.pipeline_runner import PipelineRunner, SAMPLE_RATE
from acestep.streaming.session import StreamingSession
from demos.realtime_motion_graph_web.audio_codec import SliceCodec
from demos.realtime_motion_graph_web.ws_adapter import _windowed_slice_drop_reason


class _Backend:
    name = "fake"

    def __init__(self, refines=True):
        self._refines = refines

    def capabilities(self):
        return SimpleNamespace(refines_audio=self._refines)

    def playable_duration_s(self):
        return 1.0

    def lead_profile(self):
        return LeadProfile()

    def has_pending_refit(self):
        return False

    def has_renderable_state(self):
        return True


class _State:
    running = True
    params = {}
    last_activity_ts = 0.0


def _run_into_vae_pause(refines=True):
    """Run the loop from a DiT pause one lap old: its first turn enters the
    VAE pause; the next stops the loop."""
    current = np.random.default_rng(0).uniform(-0.5, 0.5, (SAMPLE_RATE, 2)).astype(np.float32)
    eng = AudioEngine(current, SAMPLE_RATE)
    calls = []
    state = _State()
    turns = []

    def before_tick():
        turns.append(1)
        if len(turns) > 1:
            state.running = False

    runner = PipelineRunner(
        _Backend(refines), eng, state=state, vae_window=0.36,
        on_audio_ready=lambda wav, s=None, e=None: calls.append((wav.copy(), s, e)),
        before_tick=before_tick, idle_threshold_s=1.0,
    )
    runner._dit_paused = True
    runner._dit_paused_at_wall_s = -1e9
    runner.run()
    assert runner._vae_paused
    return eng, calls


def test_vae_pause_sends_the_whole_loop_once():
    eng, calls = _run_into_vae_pause()
    whole = [c for c in calls if c[1] == 0 and c[2] == len(eng.current)]
    assert len(whole) == 1, calls
    np.testing.assert_array_equal(whole[0][0], eng.current)


def test_an_append_only_backend_sends_nothing_more():
    # Append-only families never shed (ws_adapter), and their frames are final.
    _, calls = _run_into_vae_pause(refines=False)
    assert calls == []


def test_the_whole_loop_is_patched_not_swapped_and_never_shed():
    # Through the session's callback: a windowed call (win_start given), so
    # no audio_eng.swap; the event spans the whole buffer, which the wire
    # serializer does not treat as windowed (num_samples == len(mirror)).
    n = 4800
    current = np.ones((n, 2), dtype=np.float32)
    swapped = []
    published = []
    fake = SimpleNamespace(
        state=SimpleNamespace(params={}, n_channels=2),
        audio_eng=SimpleNamespace(swap=swapped.append),
        bus=SimpleNamespace(publish=published.append),
    )
    StreamingSession._on_audio_ready(fake, current.copy(), 0, n)
    assert swapped == []
    (ev,) = published
    assert isinstance(ev, AudioReady)
    assert (ev.start_sample, ev.num_samples) == (0, n)
    codec = SliceCodec(np.zeros((n, 2), dtype=np.float32))
    assert not ev.num_samples < len(codec.mirror)
    # A 3 s windowed slice of about 2.4 MB in flight against the default
    # 256 KiB window is shed; the whole-buffer slice is not subject to it.
    assert _windowed_slice_drop_reason(
        acked=0, sent=2_400_000, window_bytes=256 * 1024, age_s=0.0, max_age_s=2.0,
    ) is not None


def test_the_codec_sends_only_what_the_client_is_missing():
    # Delta-coded against the mirror: a region the client already holds is
    # all zeros in the delta, and the mirror ends equal to the buffer.
    n = 4800
    current = np.full((n, 2), 0.25, dtype=np.float32)
    mirror = current.copy()
    mirror[1000:1500] = 0.0  # a shed region the client never got
    codec = SliceCodec(mirror)
    frame = codec.encode(current, start_sample=0, channels=2, tick_ms=0.0, dec_ms=0.0, num_gens=0)
    assert frame is not None
    np.testing.assert_allclose(codec.mirror, current, atol=1e-3)
