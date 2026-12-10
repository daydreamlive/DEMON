#!/usr/bin/env python
"""Live smoke test for the MRT backend against a running sidecar.

Drives MRTBackend exactly the way PipelineRunner does (sync_source ->
read_knobs -> produce -> render_window), with a simulated real-time
playhead: a prompt change at half time, a temperature move at 80%, and,
with a track on an MRT3 sidecar, a role switch to drums at 60%. Writes
the assembled rolling-window audio to ``out/mrt_live_check.wav`` and
prints frontier/latency stats.

Run on the Windows side (repo venv) with the sidecar already up in the
Magenta RT venv:

    (WSL)  source ~/.venvs/mrt3/bin/activate && \\
           python /mnt/c/<repo>/scripts/mrt_sidecar.py --model=mrt2_small
    (Win)  .venv/Scripts/python.exe scripts/mrt_live_check.py

MRT3 accompaniment smoke (sidecar started with ``--model=mrt3_base``):

    .venv/Scripts/python.exe scripts/mrt_live_check.py --source=loop.wav --seconds=30
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from acestep.streaming.generator_backend import TickContext  # noqa: E402
from acestep.streaming.knobs import KnobState  # noqa: E402
from acestep.streaming.mrt import protocol as mp  # noqa: E402
from acestep.streaming.mrt.backend import (  # noqa: E402
    MAX_TRACK_S,
    MRTBackend,
    connect_sidecar,
    mrt_knob_specs,
)


class _State:
    prompt_text = "warm analog synthwave, steady beat"
    prompt_text_b = ""

    def __init__(self):
        self.params = {}


def load_track(path: str) -> np.ndarray:
    """[W, 2] float32 at 48 kHz, cut to whole frames and MAX_TRACK_S."""
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != mp.SAMPLE_RATE:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, mp.SAMPLE_RATE)
        x = resample_poly(x, mp.SAMPLE_RATE // g, sr // g, axis=0).astype(np.float32)
    x = x[: int(MAX_TRACK_S * mp.SAMPLE_RATE)]
    n = x.shape[0] // mp.FRAME_SAMPLES
    return np.ascontiguousarray(x[: n * mp.FRAME_SAMPLES])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--source", default=None,
                    help="Track to accompany (MRT3 sidecar only).")
    ap.add_argument("--out", default=None, help="Output wav path.")
    args = ap.parse_args()
    run_s = args.seconds

    # Session create order: the link first; its meta picks the knob bank.
    client = connect_sidecar()
    model = (client.meta or {}).get("model", "")
    print(f"sidecar meta: {client.meta}")
    specs = mrt_knob_specs(model)
    knobs = KnobState(specs)
    lead_target = next((float(s.default) for s in specs if s.name == "mrt_lead"), float("nan"))
    source = load_track(args.source) if args.source else None
    backend = MRTBackend(
        config=None, state=_State(), midi_knobs=knobs, client=client, source=source,
    )
    a2a = source is not None
    window_samples = backend._window_samples
    window_s = window_samples / mp.SAMPLE_RATE

    buf = np.zeros((window_samples, mp.CHANNELS), dtype=np.float32)
    t_start = time.monotonic()
    first_audio_s = None
    writes = 0
    prompt_changed = temp_changed = role_changed = False
    min_lead_after_1s = None
    leads = []

    while True:
        wall = time.monotonic() - t_start
        if wall >= run_s:
            break
        playhead_s = wall % window_s  # simulated real-time playback
        ctx = TickContext(playhead_s=playhead_s, buffer_duration_s=window_s)

        if wall > 0.5 * run_s and not prompt_changed:
            prompt_changed = True
            text = "funky slap bass" if a2a else "aggressive drum and bass, fast breaks"
            print(f"[{wall:5.2f}s] prompt -> {text!r}")
            backend.handle_set_prompt(text)
        if a2a and wall > 0.6 * run_s and not role_changed:
            role_changed = True
            print(f"[{wall:5.2f}s] mrt_role -> 'drums'")
            knobs.update({"mrt_role": "drums"})
        if wall > 0.8 * run_s and not temp_changed:
            temp_changed = True
            print(f"[{wall:5.2f}s] mrt_temperature -> 1.6")
            knobs.update({"mrt_temperature": 1.6})

        backend.sync_source(ctx)
        raw = backend.read_knobs()
        fresh = backend.produce(raw, ctx, "generate")
        lead = backend._frontier_lead_s
        if wall > 1.0:
            min_lead_after_1s = lead if min_lead_after_1s is None else min(min_lead_after_1s, lead)
            leads.append(lead)
        if not fresh:
            continue
        chunk = backend.render_window(playhead_s)
        while chunk is not None:
            s, e = chunk.start_sample, chunk.start_sample + chunk.pcm.shape[0]
            buf[s:e] = chunk.pcm
            writes += 1
            if first_audio_s is None and np.abs(chunk.pcm).max() > 1e-4:
                first_audio_s = wall
                print(f"[{wall:5.2f}s] first non-silent audio "
                      f"(frontier {backend._abs_written / mp.SAMPLE_RATE:.2f}s)")
            chunk = backend.render_window(playhead_s)
        backend.on_fresh_generation(raw)

    frontier_s = backend._abs_written / mp.SAMPLE_RATE
    lead_s = frontier_s - (time.monotonic() - t_start)
    mean_lead = float(np.mean(leads)) if leads else float("nan")
    min_lead = min_lead_after_1s if min_lead_after_1s is not None else float("nan")
    print(f"done: model={model} mode={'a2a' if a2a else 't2m'} wall={run_s:.1f}s "
          f"frontier={frontier_s:.2f}s lead={lead_s:+.2f}s "
          f"frontier_lead after 1s: min={min_lead:+.3f}s mean={mean_lead:+.3f}s "
          f"(mrt_lead {lead_target:.2f}s) underrun_reanchors={backend.underruns} "
          f"writes={writes} sidecar_lost={backend.client.lost}")
    print(f"params echo: {backend.state.params}")

    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parent.parent / "out" / "mrt_live_check.wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    n_out = min(int(frontier_s * mp.SAMPLE_RATE), window_samples)
    try:
        import soundfile as sf

        sf.write(str(out), buf[:n_out], mp.SAMPLE_RATE)
    except ImportError:
        from scipy.io import wavfile

        wavfile.write(str(out), mp.SAMPLE_RATE, (buf[:n_out] * 32767).astype(np.int16))
    print(f"wrote {out}")

    # Evaluate BEFORE close(): close marks the client lost by design.
    ok = (
        backend.client.lost is False
        and first_audio_s is not None
        and abs(lead_s) < 2.0
        and min_lead_after_1s is not None and min_lead_after_1s >= 0.0
        # t2m logs one start-of-stream re-anchor (known, pre-existing);
        # a2a anchors its start without counting it, so any is a fault.
        and (backend.underruns == 0 or not a2a)
    )
    backend.close()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
