"""Magenta RealTime 3 audio-to-audio stepping on the JAX backend.

A port of upstream's MLX A2A driving recipe (`magenta_rt/mlx/system.py`,
`MagentaRTSystemA2AMlxfn`) to `magenta_rt.MagentaRTJax`: a JAX step encoder
(SpectroStream encoder + RVQ, one 40 ms frame per step) and a per-frame
stepper that conditions the model on style, input-audio and role tokens.

Standalone: no `acestep` import (same rule as the sidecar).
"""

from __future__ import annotations

import dataclasses
import logging
import time

import flax.traverse_util as ftu
import jax
import jax.numpy as jnp
import numpy as np
import sequence_layers.jax as sl
from safetensors.numpy import load_file

from magenta_rt import paths
from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE, ROLE_NAMES
from magenta_rt.jax import spectrostream
from magenta_rt.jax import system as jsys

log = logging.getLogger("mrt_a2a_jax")

SAMPLE_RATE = 48_000
FRAME_SAMPLES = 1920
N_INPUT_CODES = INPUT_SPECTROSTREAM.rvq_truncation_level  # 8
STYLE_RVQ_LEVELS = 6  # upstream masks style levels 6..11
# G2, token terms: the output of a step belongs 7 frames after the frame
# whose TOKENS that step consumed (measured on precomputed whole-clip tokens,
# 4 of 5 clips; upstream states 8).
TOKEN_ANTICIPATION_FRAMES = 7
# The step encoder returns the tokens of the PREVIOUS PCM frame.
ENCODER_DELAY_FRAMES = 1
# PCM terms (what the protocol's meta.anticipation_frames carries): the
# output of a step belongs this many frames after the PCM frame pushed in
# that step.
PCM_ANTICIPATION_FRAMES = TOKEN_ANTICIPATION_FRAMES - ENCODER_DELAY_FRAMES
DEFAULT_CFG = {"musiccoca": 1.4, "audio": 0.6, "role": 3.6}
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_K = 30

# ---------------------------------------------------------------------------
# Upstream's STFT Lambda declares a mono (481,) input spec; sequence-layers
# 0.3 validates it strictly and rejects a stereo [b, t, 2] waveform even
# though `slice_and_bitcast` handles the stereo case. Same layers, with the
# strict spec check off.
# ---------------------------------------------------------------------------
_orig_stft_config = spectrostream.spectrostream_stft_config


def _stft_config_stereo(*args, **kwargs):
    cfg = _orig_stft_config(*args, **kwargs)
    layers = [
        dataclasses.replace(l, validate_input_spec=False)
        if isinstance(l, sl.Lambda.Config) else l
        for l in cfg.layers
    ]
    return dataclasses.replace(cfg, layers=layers)


if getattr(spectrostream.spectrostream_stft_config, "__name__", "") != "_stft_config_stereo":
    spectrostream.spectrostream_stft_config = _stft_config_stereo


def _rngs():
    return {"params": jax.random.PRNGKey(42), "random": jax.random.PRNGKey(0)}



def _hp_apply(mod, *args, **kwargs):
    """Apply the SpectroStream encoder at full float32 matmul precision.
    At JAX's default GPU precision (TF32) the RVQ argmin flips on near-ties
    and the step and whole-clip encoders disagree on ~0.5% of tokens
    (G1: 99.41% on acoustic_folk); at 'highest' they agree 100%."""
    with jax.default_matmul_precision("highest"):
        return mod.apply(*args, **kwargs)


class StepEncoder:
    """SpectroStream encoder + quantizer, stepped one 1920-sample frame at a time.

    Each step returns the input tokens of the PREVIOUS frame (one-frame
    delay); the first output of a stream is stale and is discarded.
    """

    def __init__(self, n_codes: int = N_INPUT_CODES):
        cfg = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
            encoded_truncation_level=n_codes
        )
        self.n_codes = n_codes
        self.mod = mod = cfg.make()
        enc = load_file(str(paths.resolve_encoder_weights()))
        q = load_file(str(paths.spectrostream_dir() / "quantizer.safetensors"))
        flat = {tuple(k.split("/")): v for k, v in enc.items()}
        (qk,) = list(q.keys())
        flat[("params", "quantizer", "embedding")] = q[qk]
        self.params = jax.device_put(ftu.unflatten_dict(flat))
        spec = jax.ShapeDtypeStruct([2], jnp.float32)

        @jax.jit
        def _init(params):
            return _hp_apply(mod, 
                params,
                method=lambda m: m.waveform_to_codes_layer.get_initial_state(
                    1, spec, training=False),
            )

        def step_fn(params, pcm, state):
            x = sl.Sequence(pcm[None], jnp.ones((1, pcm.shape[0]), jnp.bool_))
            y, state = _hp_apply(mod, 
                params, x, state,
                method=lambda m, x, s: m.waveform_to_codes_layer.step(x, s, training=False),
            )
            return y.values[0, 0, :n_codes], state

        @jax.jit
        def _whole(params, pcm):
            x = sl.Sequence(pcm[None], jnp.ones((1, pcm.shape[0]), jnp.bool_))
            y = _hp_apply(mod, params, x, method=lambda m, x: m.waveform_to_codes(x, training=False))
            return y.values[0, :, :n_codes]

        self._init = _init
        self.step_fn = step_fn
        self._step = jax.jit(step_fn, donate_argnums=(2,))
        self._whole = _whole

    def init_state(self):
        return self._init(self.params)

    def step(self, pcm, state):
        return self._step(self.params, jnp.asarray(pcm, jnp.float32), state)

    def encode_whole(self, pcm: np.ndarray) -> np.ndarray:
        return np.asarray(self._whole(self.params, jnp.asarray(pcm, jnp.float32)))

    def encode_stepwise(self, pcm: np.ndarray) -> np.ndarray:
        """[n_frames, n_codes], aligned like `encode_whole` (one trailing
        silent frame flushes the last frame; the first stale output dropped)."""
        n = pcm.shape[0] // FRAME_SAMPLES
        st = self.init_state()
        out = []
        for i in range(n + 1):
            chunk = (pcm[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES] if i < n
                     else np.zeros((FRAME_SAMPLES, 2), np.float32))
            c, st = self.step(chunk, st)
            out.append(np.asarray(c))
        return np.stack(out[1:])


def cast_depthformer_bf16(params):
    """>=2-D float32 depthformer weights to bfloat16 once (the graph's
    compute dtype). 1-D params and the SpectroStream decoder stay float32."""
    flat = ftu.flatten_dict(params)
    out = {k: (v.astype(jnp.bfloat16)
               if "soundstream" not in k and v.dtype == jnp.float32 and v.ndim >= 2 else v)
           for k, v in flat.items()}
    del flat
    return ftu.unflatten_dict(out)


class A2AStepper:
    """One MRT3 a2a stream: one input frame in, one output frame out.

    `step(pcm)` returns None for the first frame of a stream (step-encoder
    priming), then one [1920, 2] float32 frame per call. The step that
    receives PCM frame q consumes the tokens of frame q-1, so its output
    belongs PCM_ANTICIPATION_FRAMES (= TOKEN_ANTICIPATION_FRAMES -
    ENCODER_DELAY_FRAMES) frames after the PCM frame pushed in that step.
    """

    def __init__(
        self,
        size: str = "mrt3_base",
        bf16_weights: bool = True,
        fused_step: bool = False,
        style_model=None,
    ):
        t0 = time.time()
        self.system = mrt = jsys.MagentaRTSystem(
            size=size, style_model=style_model,
            temperature=DEFAULT_TEMPERATURE, top_k=DEFAULT_TOP_K,
            cfg_scales=dict(DEFAULT_CFG),
        )
        if bf16_weights:
            mrt._params = cast_depthformer_bf16(mrt._params)
            mrt._jit_streaming_step = None
            mrt._compile()
        self.bf16_weights = bf16_weights
        self.fused_step = fused_step
        self.encoder = StepEncoder()
        self._sampler = mrt._sampler
        offsets, start, a = [], 0, None
        for c in mrt._model.input_configs:
            if c.key == INPUT_SPECTROSTREAM.key:
                a = (start, start + c.rvq_truncation_level)
            offsets += [c.token_offset] * c.rvq_truncation_level
            start += c.rvq_truncation_level
        self._offsets = jnp.asarray(np.array(offsets, np.int32))
        self._audio_slice = a
        self._build_fns()
        self._cond_key = None
        self._static = None
        self._constants = None
        self.reset()
        log.info("A2AStepper ready in %.1fs (bf16=%s fused=%s)", time.time() - t0,
                 bf16_weights, fused_step)

    # ---------------- compiled functions ----------------
    def _build_fns(self):
        sampler, enc = self._sampler, self.encoder
        a0, a1 = self._audio_slice
        offsets = self._offsets

        def model_step(params, cond, constants, state):
            x = sl.Sequence.from_values((cond + offsets).reshape(1, 1, -1))
            out, state, _ = sampler.apply(
                params, x=x, state=state, constants=constants, training=False,
                rngs=_rngs(), method=sampler.step_with_emits)
            return out.values[0], state

        def fused(enc_params, params, pcm, enc_state, static, constants, state):
            codes, enc_state = enc.step_fn(enc_params, pcm, enc_state)
            cond = static.at[a0:a1].set(codes.astype(jnp.int32))
            out, state = model_step(params, cond, constants, state)
            return out, enc_state, state

        def tokens_step(params, codes, static, constants, state):
            cond = static.at[a0:a1].set(codes.astype(jnp.int32))
            return model_step(params, cond, constants, state)

        self._fused = jax.jit(fused, donate_argnums=(3, 6))
        self._tokens_step = jax.jit(tokens_step, donate_argnums=(4,))

    # ---------------- conditioning ----------------
    def embed_text(self, prompt: str) -> np.ndarray:
        """MusicCoCa text embedding mapped to audio space (upstream's A2A usage)."""
        return self.system.embed_style(prompt, use_mapper=True)

    def tokens_from_embedding(self, emb: np.ndarray) -> list[int]:
        toks = [int(t) for t in self.system.tokenize_style(emb)]
        n = MUSICCOCA.rvq_truncation_level
        toks = (toks + [-1] * n)[:n]
        toks[STYLE_RVQ_LEVELS:] = [-1] * (n - STYLE_RVQ_LEVELS)
        return toks

    def style_tokens(self, prompt: str) -> list[int]:
        emb = self.embed_text(prompt)
        toks = [int(t) for t in self.system.tokenize_style(emb)]
        n = MUSICCOCA.rvq_truncation_level
        toks = (toks + [-1] * n)[:n]
        toks[STYLE_RVQ_LEVELS:] = [-1] * (n - STYLE_RVQ_LEVELS)
        return toks

    def _ensure_cond(self, style, role, cfg, temperature, top_k):
        cfg = dict(DEFAULT_CFG, **(cfg or {}))
        key = (tuple(style) if style is not None else None, role,
               tuple(sorted(cfg.items())), float(temperature), int(top_k))
        if key == self._cond_key:
            return
        vals = []
        n_style = MUSICCOCA.rvq_truncation_level
        for c in self.system._model.input_configs:
            if c.key == MUSICCOCA.key:
                vals += list(style) if style is not None else [-1] * n_style
            elif c.key == INPUT_SPECTROSTREAM.key:
                vals += [-1] * c.rvq_truncation_level
            elif c.key == ROLE.key:
                vals += [-1] if role in (None, "auto") else [ROLE_NAMES.index(role)]
            elif c.cfg_scale_keys:
                for sk in c.cfg_scale_keys:
                    vals.append(jsys.discretize_cfg(cfg[sk], c.step, c.codebook_size - 1, c.cfg_min))
            else:
                vals += [-1] * c.rvq_truncation_level
        self._static = jnp.asarray(np.array(vals, np.int32))
        self._constants = {
            "temperature": jnp.array([float(temperature)]),
            "top_k": jnp.array([int(top_k)], dtype=jnp.int32),
        }
        self._cond_key = key

    # ---------------- stream ----------------
    def reset(self):
        mrt = self.system
        self._state = mrt._jit_init_state(mrt._params, {})
        self._enc_state = self.encoder.init_state()
        self._primed = False
        self.frames_out = 0

    def reprime(self):
        """Restart the step encoder (input timeline jumped); the model state
        carries on. The next input frame yields no output."""
        self._enc_state = self.encoder.init_state()
        self._primed = False

    def step(self, pcm_frame, style_tokens=None, role="bass", cfg=None,
             temperature=DEFAULT_TEMPERATURE, top_k=DEFAULT_TOP_K):
        """pcm_frame: [1920, 2] float32 (None = masked input). Returns a
        [1920, 2] float32 frame, or None for the priming frame."""
        self._ensure_cond(style_tokens, role, cfg, temperature, top_k)
        params = self.system._params
        if pcm_frame is None:
            codes = jnp.full((N_INPUT_CODES,), -1, jnp.int32)
            out, self._state = self._tokens_step(params, codes, self._static,
                                                 self._constants, self._state)
        elif not self._primed:
            _, self._enc_state = self.encoder.step(pcm_frame, self._enc_state)
            self._primed = True
            return None
        elif self.fused_step:
            out, self._enc_state, self._state = self._fused(
                self.encoder.params, params, jnp.asarray(pcm_frame, jnp.float32),
                self._enc_state, self._static, self._constants, self._state)
        else:
            codes, self._enc_state = self.encoder.step(pcm_frame, self._enc_state)
            out, self._state = self._tokens_step(params, codes, self._static,
                                                 self._constants, self._state)
        self.frames_out += 1
        return np.asarray(out).astype(np.float32) / 32768.0

    def step_tokens(self, codes, style_tokens=None, role="bass", cfg=None,
                    temperature=DEFAULT_TEMPERATURE, top_k=DEFAULT_TOP_K):
        """Step on precomputed input tokens ([8] ints, -1 = masked)."""
        self._ensure_cond(style_tokens, role, cfg, temperature, top_k)
        out, self._state = self._tokens_step(
            self.system._params, jnp.asarray(np.asarray(codes, np.int32)),
            self._static, self._constants, self._state)
        self.frames_out += 1
        return np.asarray(out).astype(np.float32) / 32768.0
