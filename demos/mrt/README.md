# /mrt: Magenta RealTime demo

A plain 2D canvas draws 64 spectrum bars from the live Magenta RealTime stream;
their colour moves from cool (prompt A) to warm (prompt B) with the blend slider.
No third-party dependencies: one JS module on /sdk/demon-client.js, like /sa3.

Prerequisites: the MRT sidecar running in a Linux/WSL venv with `magenta_rt` + JAX
(`python scripts/mrt_sidecar.py --model=mrt2_small` for Magenta RealTime 2, or
`--model=mrt3_base` for Magenta RealTime 3; listens on 127.0.0.1:7531 after its JIT
warmup; override with `DEMON_MRT_SIDECAR=host:port`). See docs/FAMILIES.md.

Server:

    python -u -m demos.realtime_motion_graph_web.server --port 1318 --checkpoint mrt-sidecar

Open http://localhost:1318/mrt/. With an MRT3 sidecar, drop a track (or pick one) under
Track, then press Start: you hear the track loop, and the model's part (bass by default)
joins in time over it. Pick a role, move the guidance sliders, change the prompt, and
pull `input level` to zero to hear the part alone. With no track, Start opens a
text-only session (an MRT2 model always ignores the track). The status line shows
connecting, then waiting for first audio, then playing with the seconds buffered ahead.
Audio is append-only: changes are heard after roughly `mrt_lead` seconds (0.75 s
default) plus, for MRT3, the model's 2 s attention window.

Controls come from the session's knob manifest (`mrt_` prefix only): sliders for
numeric knobs, a select for enum knobs (`mrt_role`). MRT2: `mrt_temperature`,
`mrt_top_k`, `mrt_cfg_musiccoca`, `mrt_cfg_notes`, `mrt_cfg_drums`, `mrt_lead`. MRT3:
`mrt_temperature`, `mrt_top_k`, `mrt_cfg_musiccoca`, `mrt_cfg_audio`, `mrt_cfg_role`,
`mrt_role`, `mrt_input_level`, `mrt_lead`. A new track is a new session.
