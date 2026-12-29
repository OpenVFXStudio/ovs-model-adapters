# The part between the two lines "the makers' code" is from ACE Music's own package: Copyright of its makers,
# https://github.com/ACE-Music/ACE-Music-V1-Flash
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
#
# Changed: taken from the package `acemusic` 0.3.3 (commit 9354d79f0c4bb25ceb14e4a96ebf69d5f9c74c3c), only what making a
# whole song with PyTorch needs. Left out: vLLM, MLX, C++ and MUSA, torch.compile and Triton, the 4-bit encoders and the
# low-memory modes, the draft model, LoRA, covers, several songs at once, pausing and streaming, the service. The language
# of the lyrics, when the plan names none, is told by a few lines of our own instead of the package py3langid. One token of
# the language model runs as one captured job for the card (`CapturedStep`, ours).
"""ACE Music v1 Flash for OVS: a song or instrumental music from a description and, if wanted, lyrics.

Model card: https://huggingface.co/ACE-Music/ACE-Music-V1-Flash. The weights have a licence of their own (ACE Music v1
Flash Community License Agreement). The makers' evaluated settings: two passes of the loop, the midpoint sampler with 16
steps, no guidance; the whole song is rendered at once after the last music token, the decoder in float32.
"""
import os
import time
import inspect
import json
import math
import numpy as np
import re
import secrets
import torch
import torch.nn as nn
import warnings
import wave
import yaml
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from safetensors import safe_open
from scipy.signal import resample_poly
from scipy.signal import sosfilt
from tempfile import NamedTemporaryFile
from time import perf_counter
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.parametrize import remove_parametrizations
from transformers import AutoTokenizer
from transformers import Qwen3_5TextConfig
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from typing import Any
from typing import Optional
from typing import Protocol

from ovs_engine.util import model_dir

REPO = "ACE-Music/ACE-Music-V1-Flash"
_STATE = {}


class Log:
    """The makers' log lines, as OVS shows them."""

    def info(self, text, *values):
        print("[ace-music] " + text.format(*values), flush=True)

    debug = warning = info


log = Log()


# ==== the makers' code ====

# ---- acemusic/audio_output.py ----

RATE = 48000


BLOCK = RATE * 4


HOP = RATE // 10


TARGET_LUFS = -16.0


K_WEIGHT = np.array(
    [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
        [1, -2, 1, 1, -1.99004745483398, 0.99007225036621],
    ]
)


_phase = np.arange(-135, 136) * (0.95 / 4)


FIR = (np.sinc(_phase) * np.cos(np.clip(_phase, -32, 32) * np.pi / 64) ** 2 * (0.95 / 4)).astype(np.float32)


CONTEXT = 70  # Combined lookahead of the two resamplers, in original samples.


MAX_PCM = 32.0


MAX_GAP = RATE // 10


def _listening_samples(audio, start, end):
    """Bridge isolated corrupt samples without changing the recording or the other channel."""
    samples = audio[start:end]
    if np.all(np.abs(samples) <= MAX_PCM):
        return samples

    # Look past both ends of a request so a seek or block boundary never becomes
    # an interpolation endpoint. Only the damaged path needs the extra context.
    left = max(0, start - MAX_GAP - 1)
    right = min(len(audio), end + MAX_GAP + 1)
    context = audio[left:right]
    result = samples.copy()
    for channel in range(samples.shape[1]):
        signal = context[:, channel]
        # The inverted comparison also catches NaN and infinities.
        invalid = ~(np.abs(signal) <= MAX_PCM)
        edges = np.flatnonzero(np.diff(invalid, prepend=False, append=False))
        for first, stop in edges.reshape(-1, 2):
            begin = max(start, left + first)
            finish = min(end, left + stop)
            if begin >= finish:
                continue
            if stop - first > MAX_GAP or (first == 0 and stop == len(signal)):
                raise ValueError(
                    f"Corrupt decoder PCM at {(left + first) / RATE:.4f}–{(left + stop) / RATE:.4f} s "
                    f"(channel {channel + 1})"
                )
            before = signal[first - 1] if first else 0.0
            after = signal[stop] if stop < len(signal) else 0.0
            result[begin - start : finish - start, channel] = np.interp(
                np.arange(begin, finish), [left + first - 1, left + stop], [before, after]
            )
    return result


def track_gain(audio):
    """Gate overlapping 400 ms K-weighted blocks and return one stereo gain."""
    if not len(audio):
        return 1.0
    energies = []
    state = np.zeros((2, 2, 2))
    for start in range(0, len(audio), BLOCK):
        samples = _listening_samples(audio, start, min(start + BLOCK, len(audio)))
        filtered, state = sosfilt(K_WEIGHT, samples, axis=0, zi=state)
        power = np.square(filtered).sum(axis=1)
        if len(audio) < 4 * HOP:
            power = np.pad(power, (0, 4 * HOP - len(power)))
        hops = len(power) // HOP
        energies.extend(power[: hops * HOP].reshape(hops, HOP).mean(axis=1))
    blocks = np.convolve(energies, np.full(4, 0.25), mode="valid")
    audible = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if not audible.size:
        return 1.0
    gated = audible[audible >= audible.mean() * 0.1]
    loudness = -0.691 + 10 * np.log10(gated.mean())
    return float(10 ** ((TARGET_LUFS - loudness) / 20))


def soft_clip(audio):
    """Apply the audition's oversampled exponential knee, then bound output samples."""
    if not len(audio):
        return audio
    up = resample_poly(audio, 4, 1, axis=0, window=FIR)
    threshold = 10 ** (-0.01 / 20)
    knee = 10 ** (-2 / 20)
    room = threshold - knee
    mag = np.abs(up)
    above = mag > knee
    up[above] = np.sign(up[above]) * (threshold - room * np.exp(-(mag[above] - knee) / room))
    return resample_poly(up, 1, 4, axis=0, window=FIR).clip(-1, 1)


def processed_range(audio, start, end, gain):
    """Include both filter tails so separate output ranges share a continuous waveform."""
    left = max(0, start - CONTEXT)
    samples = _listening_samples(audio, left, min(len(audio), end + CONTEXT)) * np.float32(gain)
    return soft_clip(samples)[start - left : end - left]


def write_wav(audio, destination, gain=None):
    """Publish a complete 24-bit listening WAV atomically and return its applied gain.

    A stem passes its song's gain, so exported stems keep the balance of the exported song.
    """
    gain = track_gain(audio) if gain is None else gain
    destination = Path(destination)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with wave.open(str(path), "wb") as output:
            output.setparams((2, 3, RATE, 0, "NONE", "not compressed"))
            for start in range(0, len(audio), BLOCK):
                chunk = processed_range(audio, start, min(start + BLOCK, len(audio)), gain)
                ints = np.rint(chunk * 8388608).clip(-8388608, 8388607).astype("<i4")
                output.writeframesraw(ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
    return gain


# ---- acemusic/host/accelerator.py ----

GPU_DEVICE_TYPES = ("cuda", "musa")


def is_gpu_type(kind: str) -> bool:
    """Whether a ``torch.device.type`` string names a GPU this project runs on.

    ``torchada`` normalizes ``torch.device("cuda")`` to type ``"musa"`` on a MUSA build,
    so code that branches on ``"cuda"`` must ask this instead. The helper imports nothing
    from torch and is safe to call before the framework is loaded.
    """
    return kind in GPU_DEVICE_TYPES


def gpu_api(kind: str):
    """The ``torch`` module that drives a GPU of this ``torch.device.type``.

    Intel GPUs (``"xpu"``) have their own ``torch.xpu`` and Moore Threads GPUs
    (``"musa"``) use ``torch.musa`` directly when available (working both with and
    without ``torchada``).
    """
    import torch

    if kind == "xpu":
        return torch.xpu
    if kind == "musa" and hasattr(torch, "musa"):
        return torch.musa
    return torch.cuda


# ---- acemusic/backend/pytorch/audio_decoder_model.py ----

def istft_center_true(
    X: torch.Tensor, n_fft: int, hop_length: int, win_length: int, window: torch.Tensor, original_length: int
) -> torch.Tensor:
    """Reconstruct audio from the centered complex spectrogram.

    ``torch.istft(center=True)`` trims ``n_fft // 2`` from the head after
    overlap-add.  Requesting ``length = original_length + hop_length // 2``
    makes the trimmed output start exactly at the original sample 0; the
    trailing ``hop_length // 2`` padding samples are then dropped manually.

    Args:
        X: Complex STFT tensor of shape ``(B, n_fft // 2 + 1, T)``.
        n_fft: FFT size (must match the forward call).
        hop_length: Hop size (must match the forward call).
        win_length: Window length (must match the forward call).
        window: Window tensor (must match the forward call).
        original_length: Length in samples of the original signal.

    Returns:
        Reconstructed waveform of shape ``(B, original_length)``.
    """
    pad_right = hop_length // 2
    istft_length = original_length + pad_right
    wav = torch.istft(
        X,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        length=istft_length,
        onesided=True,
    )
    return wav[:, :original_length]


class SnakeBeta2d(nn.Module):
    """Frequency-bound SnakeBeta activation for spectrogram tensors ``[B, C, T, F]``.

    ``alpha`` / ``beta`` are learned per frequency bin (shared across channels
    by default), so each STFT bin — which maps to a fixed physical frequency —
    receives its own periodic-inductive bias.  Parameters are stored in
    log-scale for unconditional positivity.

    ``alpha`` is initialised from a log-frequency prior (higher bins start with
    a higher periodic response frequency); ``beta`` starts at zero (log-scale).
    """

    def __init__(
        self,
        in_channels: int,
        num_freq_bins: int | None = None,
        alpha: float = 1.0,
        alpha_trainable: bool = True,
        alpha_logscale: bool = True,
        shared_across_channels: bool = True,
    ):
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.shared = shared_across_channels
        self.eps = 1e-9
        self.num_freq_bins = num_freq_bins
        self.in_channels = in_channels
        self.alpha_trainable = alpha_trainable
        self._initialize_params(num_freq_bins)

    def freq_aware_init(self, num_freq_bins: int, sample_rate: int) -> torch.Tensor:
        """Log-frequency prior for ``alpha`` (log-scale)."""
        freqs = torch.linspace(0, sample_rate / 2, num_freq_bins + 1)
        freqs = freqs[:-1]  # drop the Nyquist bin to match the STFT layout
        return torch.log(freqs / freqs.mean() + 1e-6)

    def _initialize_params(self, num_freq_bins: int) -> None:
        param_shape = (num_freq_bins,) if self.shared else (self.in_channels, num_freq_bins)
        if self.alpha_logscale:
            self.alpha = nn.Parameter(self.freq_aware_init(num_freq_bins, 48000) * 1.0)
            self.beta = nn.Parameter(torch.zeros(*param_shape) * 1.0)
        else:
            self.alpha = nn.Parameter(torch.ones(*param_shape) * 1.0)
            self.beta = nn.Parameter(torch.ones(*param_shape) * 1.0)
        self.alpha.requires_grad = self.alpha_trainable
        self.beta.requires_grad = self.alpha_trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The learned parameters belong to frequency bins, the last axis of [B, C, T, F],
        # so they broadcast where they are and no data has to be transposed.
        shape = (1, 1, 1, -1) if self.shared else (1, -1, 1, -1)
        a = self.alpha.view(shape)
        b = self.beta.view(shape)
        if self.alpha_logscale:
            a, b = torch.exp(a), torch.exp(b)
        # sin, its square, the scaling and the residual all run in place on the one
        # full-size tensor the activation needs: five temporaries would cost five times
        # the activation memory of the last decoder stages.
        y = x * a
        torch.sin(y, out=y)
        y.mul_(y).mul_(1.0 / (b + self.eps)).add_(x)
        return y


class SnakeBeta1d(nn.Module):
    """Per-channel SnakeBeta activation for 1-D feature maps ``[B, C, T]``.

    ``alpha`` / ``beta`` are learned per channel and stored in log-scale.
    """

    def __init__(self, in_features: int, alpha: float = 1.0, alpha_trainable: bool = True, alpha_logscale: bool = True):
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        if self.alpha_logscale:
            self.alpha = nn.Parameter(torch.zeros(in_features) * alpha)
            self.beta = nn.Parameter(torch.zeros(in_features) * alpha)
        else:
            self.alpha = nn.Parameter(torch.ones(in_features) * alpha)
            self.beta = nn.Parameter(torch.ones(in_features) * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable
        self.no_div_by_zero = 1e-9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.view(1, -1, 1)
        beta = self.beta.view(1, -1, 1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
            beta = torch.exp(beta)
        # One in-place tensor instead of five elementwise results.
        y = x * alpha
        torch.sin(y, out=y)
        y.mul_(y).mul_(1.0 / (beta + self.no_div_by_zero)).add_(x)
        return y


def _make_act(act_fn: str, out_channels: int, num_freq_bins: int | None):
    if act_fn == "snake":
        return SnakeBeta2d(out_channels, num_freq_bins=num_freq_bins)
    if act_fn == "silu":
        return nn.SiLU()
    if act_fn == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation {act_fn}")


class DecoderBlock(nn.Module):
    """Non-causal residual decoder block with symmetric padding.

    A 3x3 feature conv followed by a transposed conv that upsamples
    frequency/time, with a nearest-upsampled, projected shortcut.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride=(1, 1),
        num_freq_bins: int | None = None,
        act_fn: str = "snake",
    ):
        super().__init__()
        self.act = _make_act(act_fn, out_channels, num_freq_bins)
        time_stride, freq_stride = stride

        self.conv1 = weight_norm(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))

        def get_kernel_and_padding(s):
            k = max(3, 2 * s)
            pad = (k - s) // 2
            return k, pad

        kernel_size_t, padding_t = get_kernel_and_padding(time_stride)
        kernel_size_f, padding_f = get_kernel_and_padding(freq_stride)
        self.transposed_conv = weight_norm(
            nn.ConvTranspose2d(
                out_channels,
                out_channels,
                kernel_size=(kernel_size_t, kernel_size_f),
                padding=(padding_t, padding_f),
                stride=stride,
            )
        )

        self.has_shortcut = (in_channels != out_channels) or (time_stride != 1) or (freq_stride != 1)
        self.stride = (time_stride, freq_stride)
        if self.has_shortcut:
            self.projection = weight_norm(nn.Conv2d(in_channels, out_channels, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A 1x1 convolution works on single pixels, so projecting at the input resolution
        # and repeating the result is the same as repeating the input and then projecting,
        # but it runs on a quarter (or a sixteenth) of the pixels and holds a smaller tensor
        # while the convolutions below run.
        shortcut = self.projection(x) if self.has_shortcut else x
        if self.stride != (1, 1):
            shortcut = F.interpolate(shortcut, scale_factor=self.stride, mode="nearest")

        # conv1 pads with zeros itself; F.pad would copy the whole activation first.
        x = self.conv1(self.act(x))
        x = self.transposed_conv(self.act(x))

        # Guard against off-by-one size drift from the transposed conv.
        if x.shape[2] != shortcut.shape[2] or x.shape[3] != shortcut.shape[3]:
            start_t = (x.shape[2] - shortcut.shape[2]) // 2
            start_f = (x.shape[3] - shortcut.shape[3]) // 2
            x = x[:, :, start_t : start_t + shortcut.shape[2], start_f : start_f + shortcut.shape[3]]
        return x + shortcut


class Bottleneck1D(nn.Module):
    """1-D residual bottleneck: two 1x1 convs with SnakeBeta1d activations."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        intermediate_channels = max(in_channels, out_channels)
        self.act = SnakeBeta1d(in_channels)
        self.conv1 = weight_norm(nn.Conv1d(in_channels, intermediate_channels, kernel_size=1))
        self.act2 = SnakeBeta1d(intermediate_channels)
        self.conv2 = weight_norm(nn.Conv1d(intermediate_channels, out_channels, kernel_size=1))
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        x = self.act(x)
        x = self.conv1(x)
        x = self.act2(x)
        x = self.conv2(x)
        return x + shortcut


def _tiled_output_conv(conv: nn.Conv2d, z: torch.Tensor, tile_rows: int = 32) -> torch.Tensor:
    """Limit the 7x7 head's convolution workspace without changing its zero padding."""
    rows = z.shape[2]
    tiles = []
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        # Three real rows on either side keep interior seams out of the retained
        # output. Only the true edges of the song see the convolution's padding.
        left, right = max(0, start - 3), min(rows, end + 3)
        result = conv(z[:, :, left:right, :].contiguous())
        tiles.append(result[:, :, start - left : end - left, :])
    return torch.cat(tiles, dim=2)


class SpecDecoder(nn.Module):
    """Predict the left and right complex spectra from the shared audio latent."""

    def __init__(self, C0: int = 32, D: int = 128, n_fft: int = 4096, act_fn: str = "snake"):
        super().__init__()
        self.C0 = C0
        self.D = D
        self.raw_num_freq_bins = n_fft // 2
        self.act_fn = act_fn

        self.bottleneck_block = Bottleneck1D(D, 64 * C0)
        self.pre_split_block = DecoderBlock(
            8 * C0, 16 * C0, stride=(1, 1), num_freq_bins=self.raw_num_freq_bins // 256, act_fn=act_fn
        )

        rb = self.raw_num_freq_bins
        # Each stage lists its input/output channel multipliers, stride and
        # input frequency divisor. The seven stages mirror the encoder.
        decoder_specs = [
            (8, 8, (2, 2), 256),
            (8, 4, (2, 2), 128),
            (4, 4, (1, 2), 64),
            (4, 4, (1, 2), 32),
            (4, 2, (1, 4), 16),
            (2, 2, (1, 2), 4),
            (2, 1, (1, 2), 2),
        ]
        self.decoder_stream = nn.ModuleList(
            [
                DecoderBlock(im * C0, om * C0, stride=st, num_freq_bins=rb // fd, act_fn=act_fn)
                for im, om, st, fd in decoder_specs
            ]
        )

        self.output_conv = weight_norm(nn.Conv2d(C0, 2, kernel_size=(7, 7), padding=3))

    def forward(self, embedding: torch.Tensor):
        z = self.bottleneck_block(embedding)  # (B, 64*C0, T)
        B, _, T_out = z.shape
        # Split the bottleneck's channels into 8 frequency bins; reshaping the contiguous
        # output straight into that layout avoids the copy the permute-then-reshape pair made.
        z = z.reshape(B, 8 * self.C0, 8, T_out).permute(0, 1, 3, 2)  # (B, 8*C0, T, 8)
        z = self.pre_split_block(z)  # (B, 16*C0, T, 8)

        z_left, z_right = torch.chunk(z, 2, dim=1)  # each a view of (B, 8*C0, T, 8)
        # The two channels are independent, so one branch runs at a time: running them
        # together would hold both at full resolution, which is the peak of the whole model.
        return self._branch(z_left), self._branch(z_right)

    def _branch(self, z: torch.Tensor) -> torch.Tensor:
        """Take one stereo channel's spectrum through the shared decoder stages."""
        for block in self.decoder_stream:
            z = block(z)
        # The 7x7 head pads with zeros itself, which keeps the time and frequency sizes
        # and avoids copying the activation at full resolution first.
        # On ROCm a full-resolution 7x7 convolution can request several GiB of
        # temporary storage (#56). Leave other backends on their original path.
        if torch.version.hip is not None and z.is_cuda and z.shape[2] > 32:
            return _tiled_output_conv(self.output_conv, z)
        return self.output_conv(z)


# ---- acemusic/backend/pytorch/audio_decoder.py ----

class _FoldedSnake(nn.Module):
    """Apply the alpha and inverse-beta factors stored in the portable weight bundle."""

    def __init__(self, snake):
        super().__init__()
        self.register_buffer("alpha", torch.empty_like(snake.alpha))
        self.register_buffer("inverse_beta", torch.empty_like(snake.beta))
        self.shape = (1, -1, 1) if isinstance(snake, SnakeBeta1d) else (1, 1, 1, -1)

    def forward(self, x):
        alpha = self.alpha.view(self.shape)
        inverse_beta = self.inverse_beta.view(self.shape)
        # One in-place tensor instead of four elementwise results.
        y = x * alpha
        torch.sin(y, out=y)
        y.mul_(y).mul_(inverse_beta).add_(x)
        return y


def _load_folded(model, path):
    """Undo the bundle's convolution axis permutation without requantizing weights."""
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        state = {name: weights.get_tensor(name) for name in weights.keys()}
    for name, module in list(model.named_modules()):
        if isinstance(module, (SnakeBeta1d, SnakeBeta2d)):
            model.set_submodule(name, _FoldedSnake(module))
        elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            remove_parametrizations(module, "weight", leave_parametrized=True)
            key = name + ".weight"
            value = state[key]
            if value.ndim == 2:
                value = value.reshape(module.weight.shape)
            elif isinstance(module, nn.ConvTranspose2d):
                value = value.permute(3, 0, 1, 2)
            else:
                value = value.permute(0, 3, 1, 2)
            state[key] = value.contiguous()
    model.load_state_dict(state, assign=True)


def _overlap_add(frames, length):
    """Sum a standard decoder chunk in the same order as torch.istft(center=True)."""
    size = 4096 + (frames.shape[1] - 1) * 480
    summed = torch.ops.aten.unfold_backward(frames, [frames.shape[0], size], 1, 4096, 480)
    return summed[:, 2048 : 2048 + length]


def _cuda_istft(spectrum, window, envelope):
    frames = torch.fft.irfft(spectrum.transpose(1, 2), n=4096)
    return _overlap_add(frames * window, envelope.shape[1]) / envelope


class AceMusicFlashAudioDecoder:
    """Native stereo decoder with the streaming player's chunk ownership convention.

    Pass the distributed decoder directory (config.json and weights.safetensors).
    """

    def __init__(self, assets: Path, device):
        assets = Path(assets)
        self.device = torch.device(device)
        config = json.loads((assets / "config.json").read_text())

        # Build shapes without allocating or initializing a second full decoder.
        with torch.device("meta"):
            self.model = SpecDecoder(C0=config["width"])
        _load_folded(self.model, assets / "weights.safetensors")
        self.window = torch.hann_window(config.get("fft_size", 4096)).to(self.device)
        self.model.requires_grad_(False).train(False)
        self.model.to(self.device)
        self.chunk = config.get("chunk_frames", 128)
        self.overlap = config.get("chunk_overlap", 32)
        self.samples_per_latent = config.get("samples_per_latent", 1920)
        self._envelope = None

    def _istft(self, spectrum, length):
        # Only full-size CUDA chunks reuse the same Hann overlap. Leave short songs,
        # nonstandard configs and other accelerators on the reference implementation.
        if (
            self.window.device.type != "cuda"
            or not torch.version.cuda
            or self.window.shape != (4096,)
            or self.window.dtype != torch.float32
            or length != 128 * 1920
            or spectrum.shape != (2, 2049, 512)
            or self._envelope is False
            or not hasattr(torch.ops.aten, "unfold_backward")
        ):
            return istft_center_true(spectrum, 4096, 480, 4096, self.window, length)

        if self._envelope is None:
            # Check once against the actual CUDA build before reusing the envelope.
            reference = istft_center_true(spectrum, 4096, 480, 4096, self.window, length)
            try:
                envelope = _overlap_add(self.window.square().expand(1, 512, -1), length)
                candidate = _cuda_istft(spectrum, self.window, envelope)
                self._envelope = envelope if torch.equal(candidate, reference) else False
            except (NotImplementedError, TypeError):
                self._envelope = False
            return reference
        return _cuda_istft(spectrum, self.window, self._envelope)

    @torch.inference_mode()
    def _decode_chunk(self, latent):
        """Run the trained spectral head and the same centered inverse STFT as the reference."""
        features = latent.T.unsqueeze(0)
        left, right = self.model(features)
        stereo = torch.cat((left, right), dim=0).float()
        spectrum = torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2)
        spectrum = F.pad(spectrum, (0, 0, 0, 1))  # the head omits the Nyquist bin
        waveforms = self._istft(spectrum, len(latent) * self.samples_per_latent)
        return waveforms.transpose(0, 1).contiguous()

    def iter_pcm(self, latent, *, start_sample=0):
        """Yield stable consecutive [samples, 2] tensors starting at a window-local offset."""
        latent = torch.as_tensor(latent, device=self.device, dtype=torch.float32)
        total = len(latent)
        spl = self.samples_per_latent
        if not 0 <= start_sample <= total * spl:
            raise ValueError("start_sample outside latent window")
        if start_sample == total * spl:
            return
        last = max(0, total - self.chunk)
        starts = list(range(0, last, self.chunk - self.overlap)) + [last]
        position = start_sample
        for start in starts:
            end = min(total, start + self.chunk)
            stable_end = end if start == last else end - self.overlap // 2
            if stable_end * spl <= position:
                continue
            # Once published, earlier samples remain owned by their original chunk,
            # including when the last chunk is aligned to the end of a short tail.
            audio = self._decode_chunk(latent[start:end])
            yield audio[position - start * spl : (stable_end - start) * spl]
            position = stable_end * spl

    def decode(self, latent, *, start_sample=0):
        """Render the requested suffix as one contiguous [samples, 2] tensor."""
        pieces = list(self.iter_pcm(latent, start_sample=start_sample))
        return torch.cat(pieces) if pieces else self.window.new_empty((0, 2))


# ---- acemusic/lm/conditions.py ----

MUSIC_TOKEN_TASK_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"


CAPTION_PROMPT = """# Instruction
{}

# Caption
{}

# Metas
{}<|endoftext|>
"""


LYRIC_PROMPT = """# Languages
{}

# Lyric
{}<|endoftext|>
"""


@dataclass(frozen=True)
class Condition:
    caption: str
    lyrics: str
    duration_seconds: float
    bpm: Any = None
    timesignature: Any = None
    keyscale: Any = None
    vocal_language: Any = None
    caption_source: str = "cot"


_WRITING = (
    ("ko", "[\uac00-\ud7a3]"), ("ja", "[\u3040-\u30ff]"), ("zh", "[\u4e00-\u9fff]"), ("th", "[\u0e00-\u0e7f]"),
    ("he", "[\u0590-\u05ff]"), ("el", "[\u0370-\u03ff]"), ("hi", "[\u0900-\u097f]"), ("bn", "[\u0980-\u09ff]"),
    ("pa", "[\u0a00-\u0a7f]"), ("ta", "[\u0b80-\u0bff]"), ("te", "[\u0c00-\u0c7f]"), ("ur", "[\u0679\u0688\u0691\u06ba\u06d2]"),
    ("fa", "[\u067e\u0686\u0698\u06af]"), ("ar", "[\u0600-\u06ff]"), ("uk", "[\u0456\u0457\u0454\u0491]"), ("ru", "[\u0400-\u04ff]"),
)


_SMALL_WORDS = {
    "en": "the and you i my is in to me it of we your on with don't i'm",
    "es": "el la que y de en un una mi no te con por los tu es yo me",
    "pt": "o a que e de em um uma meu minha não te com por os você eu é",
    "fr": "le la les et je tu un une des mon ma dans que pas est c'est nous",
    "de": "der die das und ich du ein eine mein nicht ist in mit wir den dich",
    "it": "il la che e di in un una mio mia non ti con per gli sono è io",
    "nl": "de het een en ik je van niet mijn is met wij dat jij",
    "sv": "och jag du en ett det är inte min med vi på att som",
    "pl": "i w nie na się że to jest ja ty mój z do jak",
    "tr": "bir ve ben sen bu da ne için gibi çok benim seni",
    "id": "dan yang aku kau di ini itu tak kamu ku dengan untuk",
    "vi": "và em anh là của không trong một những người đã cho",
}


def _written_in(words: str) -> str:
    for language, letters in _WRITING:
        if len(re.findall(letters, words)) >= (1 if language in ("ur", "fa", "uk") else 2):
            return language
    found = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", words.lower())
    counts = {language: sum(word in small.split() for word in found) for language, small in _SMALL_WORDS.items()}
    return max(counts, key=counts.get)


def dit_language(planned: Any, lyrics: str) -> str:
    """The DiT's language line, written as in training: always one language code.

    Training gave the language of the lyrics, or "zxx" for an instrumental, and never "N/A".
    The language model's plan often leaves the language out or writes "unknown". So lyrics
    with no words outside [section] tags are "zxx"; otherwise the plan's first code; when the
    plan has none, the lyrics' language as its letters and small words tell
    it. Romanized lyrics (Japanese in romaji, for example) cannot be told apart.
    """
    words = re.sub(r"\[[^\]]*\]", " ", lyrics or "").strip()
    if not words:
        return "zxx"
    first = str(planned or "").split(",")[0].strip()
    if first and first not in ("unknown", "und", "zxx", "None", "none", "null", "N/A"):
        return first
    return _written_in(words)


def _meta_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    text = str(value).strip()
    return "N/A" if text in {"", "-1", "None", "none", "null", "N/A"} else text


def format_condition(condition: Condition) -> tuple[str, str]:
    timesignature = _meta_text(condition.timesignature)
    if timesignature != "N/A":
        timesignature = timesignature.replace("time signature", "").strip() or "N/A"
    metadata = (
        f"- bpm: {_meta_text(condition.bpm)}\n"
        f"- timesignature: {timesignature}\n"
        f"- keyscale: {_meta_text(condition.keyscale)}\n"
        f"- duration: {math.ceil(condition.duration_seconds)} seconds\n"
    )
    prompt_text = CAPTION_PROMPT.format(
        MUSIC_TOKEN_TASK_INSTRUCTION,
        condition.caption,
        metadata,
    )
    lyric_text = LYRIC_PROMPT.format(
        dit_language(condition.vocal_language, condition.lyrics),
        condition.lyrics,
    )
    return prompt_text, lyric_text


# ---- acemusic/backend/pytorch/dit_model.py ----

class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self._freqs = None

    def freqs(self, device: torch.device, max_period: int = 10000) -> torch.Tensor:
        """Cached sinusoidal frequencies on ``device`` (same CPU-computed bits as the reference)."""
        cached = self._freqs
        if cached is not None and cached.device == device and max_period == 10000:
            return cached
        half = self.frequency_embedding_size // 2
        computed = torch.exp(
            -torch.log(torch.tensor(max_period)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=device)
        if max_period == 10000 and not torch.compiler.is_compiling():
            self._freqs = computed
        return computed

    @staticmethod
    def timestep_embedding(
        t: torch.Tensor, dim: int, max_period: int = 10000, freqs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        half = dim // 2
        if freqs is None:
            freqs = torch.exp(
                -torch.log(torch.tensor(max_period)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
            ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [N] or [N, T] — values in [0, 1] for GRN signal ratio.
        Returns:
            [..., hidden_dim] embedding.
        """
        # Flatten leading dims so we can run the sinusoid uniformly
        original_shape = t.shape
        t_flat = t.reshape(-1)
        t_freq = self.timestep_embedding(t_flat, self.frequency_embedding_size, freqs=self.freqs(t_flat.device))
        t_freq = t_freq.to(dtype=self.mlp[0].weight.dtype)
        t_emb = self.mlp(t_freq)
        # Restore leading dims
        return t_emb.reshape(*original_shape, -1)


class FlowText2Music(nn.Module):
    """The in-context timestep, final-norm, patch-one path used by Flash."""

    def __init__(self, hidden, text_width, state):
        super().__init__()
        self.target_proj = nn.Linear(128, hidden)
        self.src_proj = nn.Linear(128, hidden)
        self.proj_in = nn.Conv1d(4 * hidden, hidden, 1)
        self.proj_out = nn.ConvTranspose1d(hidden, hidden, 1)
        self.prompt_proj = nn.Linear(text_width, hidden)
        self.lyric_proj = nn.Linear(text_width, hidden)
        self.flow_head = nn.Linear(hidden, 128)
        self.t_embed = TimestepEmbedding(hidden)
        self.embeddings = nn.Module()
        for name in ("mask_embed", "time_embed", "ace_music_token_embed"):
            size, width = state[f"embeddings.{name}.weight"].shape
            setattr(self.embeddings, name, nn.Embedding(size, width))
        music_width = self.embeddings.ace_music_token_embed.embedding_dim
        self.embeddings.ace_music_token_proj = nn.Linear(music_width, hidden, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, hidden))

    def prepare_window(self, source, chunk_mask, music_tokens, prompt, lyric):
        """Precompute the ODE-invariant projections, embeddings, RoPE and reverse index once per window."""
        dtype = self.proj_in.weight.dtype
        length = len(source)
        device = source.device
        pos = torch.arange(length, device=device)
        # Each call starts at the training silence prefix. Time IDs mark every fifth frame.
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        src_emb = self.src_proj(source.to(dtype))
        mask_emb = self.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks)
        static_tail = torch.cat([src_emb, mask_emb, time_emb], dim=-1)
        music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))

        prompt_h = self.prompt_proj(prompt)
        lyric_h = self.lyric_proj(lyric)
        vocal = self.vocal_ref_encoder.null_token.to(prompt_h.dtype)
        prefix_h = torch.cat([prompt_h, lyric_h, vocal], dim=1)
        total_len = prefix_h.shape[1] + 1 + length
        positions = self.transformer.positions(total_len, prefix_h.dtype)
        reverse = torch.arange(total_len - 1, -1, -1, device=device, dtype=torch.long)
        self.t_embed.freqs(device)
        return prefix_h, static_tail, music_h, positions, reverse

    def forward(self, value, source, chunk_mask, music_tokens, time, prompt, lyric, *, prepared=None):
        """Run the forward at one ODE time on one song, including its padded tail."""
        if prepared is None:
            prepared = self.prepare_window(source, chunk_mask, music_tokens, prompt, lyric)
        prefix_h, static_tail, music_h, positions, reverse = prepared
        dtype = self.proj_in.weight.dtype
        length = value.shape[0]
        target_emb = self.target_proj(value.to(dtype))
        audio_4d_flat = torch.cat([target_emb, static_tail], dim=-1)
        # These are the patch_size == 1 branches of the native patchifier and depatchifier.
        audio_h = F.linear(audio_4d_flat, self.proj_in.weight[:, :, 0], self.proj_in.bias) + music_h
        time_h = self.t_embed(time).unsqueeze(1)
        # Single-sample packing and extraction avoid two .item() GPU-CPU sync stalls per ODE step
        # and are bit-identical to pack_per_sample_flat_audio_optional_t / extract_audio_segments_flat.
        packed = torch.cat([prefix_h, time_h, audio_h.unsqueeze(0)], dim=1)
        hidden = self.transformer(packed, positions, reverse=reverse, audio_start=packed.shape[1] - length)
        audio_out = hidden[0, -length:]
        depatched = F.linear(audio_out, self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
        return self.flow_head(depatched)


# ---- acemusic/backend/pytorch/dit_noise.py ----

def seeded_noise(frames, seed):
    """Apply Threefry2x32 to MLX's split counter, then its uniform-to-normal transform."""
    # DiT latents have 128 channels, so the two counter halves are equally sized.
    half = frames * 128 // 2
    key_hi = (seed >> 32) & 0xFFFFFFFF
    key_lo = seed & 0xFFFFFFFF
    keys = (key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDA)
    left = np.arange(half, dtype=np.uint32) + np.uint32(key_hi)
    right = np.arange(half, 2 * half, dtype=np.uint32) + np.uint32(key_lo)
    rotations = ((13, 15, 26, 6), (17, 29, 16, 24))
    for block in range(5):
        for shift in rotations[block % 2]:
            left += right
            right = left ^ ((right << shift) | (right >> (32 - shift)))
        left += np.uint32(keys[(block + 1) % 3])
        right += np.uint32((keys[(block + 2) % 3] + block + 1) & 0xFFFFFFFF)

    # These rounded endpoints match mlx.random.normal with a float32 output.
    uniform = np.concatenate((left, right)).astype(np.float32) * np.float32(2.0**-32)
    upper = np.nextafter(np.float32(1.0), np.float32(0.0))
    np.minimum(uniform, upper, out=uniform)
    uniform *= 2
    uniform -= upper
    normal = torch.from_numpy(uniform).erfinv_().mul_(2**0.5)
    return normal.reshape(frames, 128)


# ---- acemusic/solver.py ----

DEFAULT_SAMPLER = "midpoint"


def evaluations(sampler, steps):
    """A midpoint interval uses two model calls. AB3 only doubles the first."""
    return 2 * steps if sampler == "midpoint" else steps + int(sampler == "ab3")


def default_steps(sampler):
    """AB3's midpoint adds one model evaluation to its 15 solver intervals."""
    return {"ab3": 15, "euler50": 50}.get(sampler, 16)


# ---- acemusic/backend/pytorch/dit_sampling.py ----

FLOW_SAMPLERS = ("euler", "ab3", "midpoint")


def euler_times(steps: int, shift: float) -> Tensor:
    """Euler node times fp32 [steps + 1] from t = 1 down to t = 0.

    ``u = linspace(1, 0, steps + 1)``; ``t = shift * u / (1 + (shift - 1) * u)``.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    u = torch.linspace(1.0, 0.0, steps + 1)
    return (shift * u / (1 + (shift - 1) * u)).to(torch.float32)


def euler_sample(predict: Callable[[Tensor, Tensor, float], Tensor], noise: Tensor, times: Tensor) -> Tensor:
    """Integrate the flow ODE from ``times[0]`` (= 1) to ``times[-1]`` (= 0).

    The state is the pair ``(x0, eps)`` whose model input is
    ``(1 - t) * x0 + t * eps``; ``predict`` returns the velocity. ``noise`` is
    fp32 ``[S, D]`` and is the state at ``times[0]``. ``predict`` is called once
    per interval, ``len(times) - 1`` times. Returns the state at the last time,
    ``[S, D]``; it does not modify ``noise``.
    """
    x0 = torch.zeros_like(noise)
    eps = noise
    for index in range(len(times) - 1):
        time = float(times[index])
        velocity = predict(x0, eps, time)
        state = (1 - time) * x0 + time * eps
        x0 = state - time * velocity
        eps = state + (1 - time) * velocity
    return x0


def adams_bashforth_weights(nodes: list[float], start: float, end: float) -> list[float]:
    """Weights ``w_j`` of the polynomial extrapolation over ``[end, start]``.

    ``(start - end) * sum_j w_j f_j`` integrates the polynomial through
    ``(nodes_j, f_j)``; ``nodes`` are newest first. Two-point Gauss-Legendre
    quadrature of the Lagrange basis, exact for the at most quadratic bases
    used here. Equal spacing gives ``1``; ``3/2, -1/2``; ``23/12, -16/12, 5/12``.
    """

    middle, half = (start + end) / 2, (start - end) / 2
    points = (middle - half / math.sqrt(3), middle + half / math.sqrt(3))

    def basis(index: int, x: float) -> float:
        value = 1.0
        for other, node in enumerate(nodes):
            if other != index:
                value *= (x - node) / (nodes[index] - node)
        return value

    return [sum(basis(index, x) for x in points) / 2 for index in range(len(nodes))]


def _check_flow_sampler(sampler: str, steps: int) -> None:
    """Reject an unknown sampler or fewer steps than the method needs."""
    if sampler not in FLOW_SAMPLERS:
        raise ValueError(f"unknown flow sampler {sampler!r}, expected one of {FLOW_SAMPLERS}")
    if sampler == "ab3" and steps < 2:
        raise ValueError(f"the {sampler} sampler needs steps >= 2, got {steps}")


def ab3_sample(predict: Callable[[Tensor, Tensor, float], Tensor], noise: Tensor, times: Tensor) -> Tensor:
    """Integrate the flow ODE from ``times[0]`` to ``times[-1]`` with AB3.

    Third-order Adams-Bashforth with an explicit-midpoint start, on the grid
    ``times`` (``euler_times(steps - 1, shift)``: ``len(times) - 1`` intervals,
    2 forwards in the first and 1 in each later one). Step 0 takes one midpoint
    step to seed the history, step 1 is AB2, later steps are AB3 with the
    variable-step weights of :func:`adams_bashforth_weights`. The state is the
    ``(x0, eps)`` pair of :func:`euler_sample`, kept in float32; velocities are
    cast to float32 before use and the weighted sum is formed there too. The
    product rounds its state to the model dtype once per step; this keeps
    float32. Returns the state at ``times[-1]``, ``[S, D]``.
    """

    if len(times) < 2:
        raise ValueError("the ab3 sampler needs at least two grid nodes")
    x0 = torch.zeros_like(noise)
    eps = noise
    history: list[tuple[float, Tensor]] = []
    for index in range(len(times) - 1):
        time = float(times[index])
        step = time - float(times[index + 1])
        state = (1 - time) * x0 + time * eps
        velocity = predict(x0, eps, time).to(torch.float32)
        history = [(time, velocity), *history[:2]]
        if index == 0:
            # The midpoint pair evaluates to ``state - (step / 2) * velocity``.
            half = (state - time * velocity, state + (1 - time) * velocity)
            increment = predict(*half, time - step / 2).to(torch.float32)
        else:
            weights = adams_bashforth_weights([node for node, _ in history], time, time - step)
            increment = sum(weight * value for weight, (_, value) in zip(weights, history, strict=True))
        x0 = state - time * increment
        eps = state + (1 - time) * increment
    return x0


def flow_sample(
    sampler: str,
    predict: Callable[[Tensor, Tensor, float], Tensor],
    noise: Tensor,
    steps: int,
    shift: float,
) -> Tensor:
    """Sample one chunk's flow ODE with exactly ``steps`` network forwards.

    ``sampler`` is one of :data:`FLOW_SAMPLERS`; ``predict`` is called once per
    network forward, in order of decreasing time.
    ``noise`` is fp32 ``[S, D]`` and is the state at t = 1. Returns the state at
    t = 0, ``[S, D]``; it does not modify ``noise``.
    """

    _check_flow_sampler(sampler, steps)
    if sampler == "midpoint":
        if steps % 2:
            raise ValueError("midpoint requires an even number of forward passes")
        times = euler_times(steps // 2, shift).tolist()
        x0, eps = torch.zeros_like(noise), noise
        for start, end in zip(times, times[1:]):
            state = (1 - start) * x0 + start * eps
            first = predict(x0, eps, start).float()
            # Reconstruct the half step from the same state pair as AB3 startup.
            middle = predict(state - start * first, state + (1 - start) * first, (start + end) / 2).float()
            x0, eps = state - start * middle, state + (1 - start) * middle
        return x0
    if sampler == "euler":
        return euler_sample(predict, noise, euler_times(steps, shift))
    return ab3_sample(predict, noise, euler_times(steps - 1, shift))


# ---- acemusic/dit_refiner.py ----

MISSING_REFINER = (
    "The DiT weights have no refiner (layers 18-23); without it the audio sounds wrong. "
    "Install the model again."
)


# ---- acemusic/backend/pytorch/dit_tower.py ----

def _implementation(function):
    """The function a Transformers hub-kernel wrapper actually calls."""
    try:
        nonlocals = inspect.getclosurevars(function).nonlocals
    except TypeError:
        return function
    return nonlocals.get("implementation", function)


def kernel_name(function):
    """Name the kernel that runs, e.g. `fla.ops...chunk_gated_delta_rule`, not the wrapper."""
    implementation = _implementation(function)
    # A Transformers hub kernel resolves to a `Func` object rather than a plain function,
    # and reading `__name__` on it reaches nn.Module.__getattr__, which raises. Naming the
    # kernel is only for the `gdn_backend` and `conv_backend` metrics, so fall back to the
    # type instead of failing the whole DiT load.
    name = getattr(implementation, "__name__", None) or type(implementation).__name__
    module = getattr(implementation, "__module__", None) or "?"
    return f"{module}.{name}"


def load_kernels(device):
    """Use the upstream GDN kernels for the requested execution device.

    A device without a fused kernel keeps the reference recurrence.
    """
    if is_gpu_type(device.type):
        return qwen.causal_conv1d_fn, getattr(qwen, "chunk_gated_delta_rule", None) or qwen.torch_chunk_gated_delta_rule
    return None, qwen.torch_chunk_gated_delta_rule


def _load_refiner_buffers(layers, state, bidirectional):
    """Bind the complete refiner to the existing native layers."""
    fields = {
        "refiner_key": ((16, 2048), torch.bfloat16),
        "refiner_value": ((16, 2048), torch.bfloat16),
        "refiner_scale": ((), torch.float32),
    }
    present = {key for key in state if key.rsplit(".", 1)[-1] in fields}
    if not present:
        if bidirectional:
            raise ValueError(MISSING_REFINER)
        return False
    expected = {f"layers.{i}.{name}" for i in range(18, 24) for name in fields}
    if not bidirectional or len(layers) != 24 or present != expected:
        raise ValueError("Expected refiner buffers only on DiT layers 18 through 23")
    for index in range(18, 24):
        for name, (shape, dtype) in fields.items():
            tensor = state[f"layers.{index}.{name}"]
            if tensor.shape != shape or tensor.dtype != dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid refiner buffer layers.{index}.{name}")
            layers[index].register_buffer(name, tensor)
    return True


def _gdn_with_query(mixer, hidden):
    """Return native full-sequence GDN output and recover its post-convolution query."""
    output = mixer(hidden)
    # The upstream GDN exposes only its output. Recover the query channels alone,
    # leaving the recurrence, gates, output projection and kernel dispatch to Transformers.
    width = mixer.key_dim
    projected = F.linear(hidden, mixer.in_proj_qkv.weight[:width]).transpose(1, 2)
    conv = mixer.conv1d
    bias = None if conv.bias is None else conv.bias[:width]
    kernel = getattr(mixer, "causal_conv1d_fn", qwen.causal_conv1d_fn)
    if kernel is None:
        q = F.conv1d(projected, conv.weight[:width], bias, padding=conv.padding, groups=width)
        q = F.silu(q[..., :hidden.shape[1]])
    else:
        q = kernel(projected, conv.weight[:width, 0], bias, activation=mixer.activation)
    return output, q.transpose(1, 2).reshape(*hidden.shape[:2], -1, mixer.head_k_dim)


def _attention_with_query(mixer, hidden, positions, mask):
    """Keep the native attention dispatch and recover the rotated query for the audio read."""
    output, _ = mixer(hidden, position_embeddings=positions, attention_mask=mask)
    projected = mixer.q_proj(hidden).reshape(*hidden.shape[:2], -1, 2 * mixer.head_dim)
    query = mixer.q_norm(projected[..., :mixer.head_dim]).transpose(1, 2)
    query, _ = qwen.apply_rotary_pos_emb(query, query, *positions)
    return output, query.transpose(1, 2)


_FLASH_ATTENTION = None


_FLASH_ATTENTION_KNOWN = False


def _flash_attention():
    """``flash_attn.flash_attn_func`` when the package is installed, else None.

    Resolved once and cached: this is read for every refiner layer of every sampling step.
    ``importlib`` keeps the import out of the module's static imports, since the package is
    absent on the devices that run SDPA (Metal, Moore Threads without it, the CPU).
    """
    global _FLASH_ATTENTION, _FLASH_ATTENTION_KNOWN
    if not _FLASH_ATTENTION_KNOWN:
        _FLASH_ATTENTION_KNOWN = True
        if find_spec("flash_attn") is not None:
            import importlib

            _FLASH_ATTENTION = getattr(importlib.import_module("flash_attn"), "flash_attn_func", None)
    return _FLASH_ATTENTION


def _refiner_attention(query, keys, values, attention):
    """Attend the audio rows to the learned refiner rows, on the backbone's own kernel.

    The main layers let Transformers pick the implementation once, when the tower is built:
    FlashAttention 2 when it is installed, SDPA otherwise. This read uses the same one, so a
    card that runs the backbone on a fused kernel runs the refiner on it too.

    The query here is a slice of a transposed projection, so it and the broadcast rows are
    made contiguous first: fused kernels validate strides and reject a sliced view (muDNN's
    flash SDPA fails with "Validate q stride"). The refiner rows are expanded to the batch
    for the same reason, rather than left to broadcast.

    ``query`` is ``[batch, heads, rows, dim]``; the returned tensor has that shape.
    """
    batch = query.shape[0]
    flash = _flash_attention() if attention == "flash_attention_2" else None
    if flash is not None:
        # flash_attn_func reads [batch, length, heads, dim] with one batch per input.
        key_rows = keys.unsqueeze(0).expand(batch, -1, -1, -1).transpose(1, 2).contiguous()
        value_rows = values.unsqueeze(0).expand(batch, -1, -1, -1).transpose(1, 2).contiguous()
        attended = flash(query.transpose(1, 2).contiguous(), key_rows, value_rows)
        return attended.transpose(1, 2)
    return F.scaled_dot_product_attention(
        query.contiguous(),
        keys.unsqueeze(0).expand(batch, -1, -1, -1).contiguous(),
        values.unsqueeze(0).expand(batch, -1, -1, -1).contiguous(),
    )


def _refiner_layer(layer, hidden, positions, mask, reverse, audio_start, attention):
    """Read the refiner on audio rows after the mixer, before the first residual."""
    normalized = layer.input_layernorm(hidden)
    if hasattr(layer, "self_attn"):
        mixed, query = _attention_with_query(layer.self_attn, normalized, positions, mask)
    else:
        scan = normalized if reverse is None else normalized[:, reverse]
        mixed, query = _gdn_with_query(layer.linear_attn, scan)
        if reverse is not None:
            mixed, query = mixed[:, reverse], query[:, reverse]

    heads, width = query.shape[-2:]
    keys = layer.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1)
    values = layer.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1)
    audio_q = query[:, audio_start:].transpose(1, 2)
    update = _refiner_attention(audio_q, keys, values, attention)
    update = update.transpose(1, 2).flatten(2)
    audio = mixed[:, audio_start:] + (layer.refiner_scale * update).to(mixed.dtype)
    residual = hidden + torch.cat((mixed[:, :audio_start], audio), dim=1)
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


class Tower(nn.Module):
    """Load the checkpoint into Qwen3.5 decoder layers and apply the trained audio directions."""

    def __init__(self, spec, state, norm, device, *, bidirectional, kernels):
        super().__init__()
        # FlashAttention 2 is used on CUDA/ROCm when installed; MUSA and other devices use SDPA.
        attention = "flash_attention_2" if device.type == "cuda" and find_spec("flash_attn") else "sdpa"
        config = Qwen3_5TextConfig.from_dict(dict(spec), attn_implementation=attention)
        # The refiner read below attends on this same implementation.
        self.attention = getattr(config, "_attn_implementation", attention)
        self.bidirectional = bidirectional
        with torch.device("meta"):
            self.layers = nn.ModuleList(
                qwen.Qwen3_5DecoderLayer(config, index) for index in range(config.num_hidden_layers)
            )
            self.norm = qwen.Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
            for layer in self.layers:
                if hasattr(layer, "self_attn"):
                    layer.self_attn.is_causal = not bidirectional
                else:
                    gdn = layer.linear_attn
                    # Older Transformers versions expose kernels on each layer.
                    # Newer releases dispatch inside the upstream forward.
                    if hasattr(gdn, "chunk_gated_delta_rule"):
                        gdn.causal_conv1d_fn, gdn.chunk_gated_delta_rule = kernels
                    # The trained layer applies the unfused Qwen gate norm after the recurrence.
                    gdn.norm = qwen.Qwen3_5RMSNormGated(gdn.head_v_dim, eps=config.rms_norm_eps)

        self.has_refiner = _load_refiner_buffers(self.layers, state, bidirectional)
        self.load_state_dict({**state, "norm.weight": norm}, assign=True, strict=True)
        with torch.device(device):
            self.rotary = qwen.Qwen3_5TextRotaryEmbedding(config)
        self.requires_grad_(False)
        self.train(False)

    def positions(self, length, dtype):
        """Use the same position on all three Qwen rotary axes for a single song."""
        device = self.rotary.inv_freq.device
        ids = torch.arange(length, device=device)[None, :]
        return self.rotary(torch.empty(0, device=device, dtype=dtype), ids)

    def forward(self, hidden, positions, mask=None, reverse=None, audio_start=None):
        """Alternate GDN scan direction on the backbone and leave the text encoders causal."""
        if self.has_refiner and audio_start is None:
            raise ValueError("Refiner DiT layers require the native audio start position")
        for index, layer in enumerate(self.layers):
            if self.has_refiner and index >= 18:
                direction = reverse if index % 2 and hasattr(layer, "linear_attn") else None
                hidden = _refiner_layer(layer, hidden, positions, mask, direction, audio_start, self.attention)
            elif hasattr(layer, "self_attn"):
                hidden = layer(hidden, position_embeddings=positions, attention_mask=mask)
            elif self.bidirectional and index % 2:
                # Only GDN mixes positions here. The residual, norms and MLP are
                # position-wise, so running the entire layer in scan order is equivalent.
                # The involution reverses valid rows and leaves padding in its original place.
                hidden = layer(hidden[:, reverse], position_embeddings=positions)[:, reverse]
            else:
                hidden = layer(hidden, position_embeddings=positions)
        return self.norm(hidden)


# ---- acemusic/backend/pytorch/dit.py ----

def map_tensors(path):
    """Map a safetensors file read-only and return zero-copy tensors.

    On Windows, safetensors' PyTorch loader slices a ``torch.UntypedStorage``
    file mapping, and reading such a slice of a file above 4 GiB is an access
    violation (torch 2.14, safetensors 0.8). A read-only NumPy mapping has no
    such limit and does not charge the whole file to the commit limit.

    Each tensor has a mapping of its own, so freeing a tensor (once it has been
    copied to the GPU, say) unmaps its pages. With one mapping for the whole file,
    any tensor still alive (the host-side embedding tables) kept every page read
    during loading in the process's working set.
    """
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(length))
    header.pop("__metadata__", None)
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}
    tensors = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the mapping is read-only by design
        for name, entry in header.items():
            begin, end = (8 + length + offset for offset in entry["data_offsets"])
            dtype = dtypes[entry["dtype"]]
            if end == begin:
                # A zero-length mapping would map the whole file on Windows.
                tensors[name] = torch.empty(entry["shape"], dtype=dtype)
                continue
            data = np.memmap(path, dtype=np.uint8, mode="r", offset=begin, shape=(end - begin,))
            tensors[name] = torch.from_numpy(data).view(dtype).reshape(entry["shape"])
    return tensors


class AceMusicFlashDiT:
    """Encode text conditions and predict a whole song or one streaming window."""

    def __init__(self, assets: Path, device):
        assets = Path(assets)
        self.device = torch.device(device)
        config = json.loads((assets / "config.json").read_text())
        if config["patch_size"] != 1:
            raise ValueError("Flash requires a Patch1 DiT checkpoint")
        self.settings = config["sampler"]
        self.patch = 1
        self.tokenizer = AutoTokenizer.from_pretrained(assets / "tokenizer", local_files_only=True)
        kernels = load_kernels(self.device)
        self.gdn_backend = kernel_name(kernels[1])
        self.conv_backend = kernel_name(kernels[0]) if kernels[0] is not None else None
        self.text_cache = {"prompt": OrderedDict(), "lyric": OrderedDict()}

        if os.name == "nt":
            tensors = map_tensors(assets / "weights.safetensors")
        else:
            with safe_open(str(assets / "weights.safetensors"), framework="pt", device="cpu") as archive:
                tensors = {key: archive.get_tensor(key) for key in archive.keys()}

        def load_tower(prefix, norm, spec, *, bidirectional):
            state = {
                key.removeprefix(prefix): tensors.pop(key).to(self.device) for key in tuple(tensors) if key.startswith(prefix)
            }
            return Tower(
                spec,
                state,
                tensors.pop(norm).to(self.device),
                self.device,
                bidirectional=bidirectional,
                kernels=kernels,
            )

        self.encoders = {}
        for name, prefix in (("prompt", "prompt_encoder"), ("lyric", "lyrics_encoder")):
            tower = load_tower(
                f"{prefix}.transformer.",
                f"{prefix}.norm.weight",
                config["text_tower"],
                bidirectional=False,
            )
            # The table stays on the host in every mode: it costs 485 MiB per encoder and a
            # song looks up a few hundred rows, so a lookup uploads those rows instead.
            embedding = nn.Embedding.from_pretrained(tensors.pop(f"{prefix}.embed_tokens.weight"))
            self.encoders[name] = (embedding, tower)

        backbone = load_tower(
            "model.transformer.",
            "model.final_norm.weight",
            config["tower"],
            bidirectional=True,
        )
        # The empty-text embeddings serve guidance; generation here runs at guidance scale one.
        for key in ("prompt_null_emb", "lyrics_null_emb"):
            tensors.pop(key)
        self.silence = tensors.pop("silence_latents")[0].to(self.device)
        state = {key.removeprefix("model."): value for key, value in tensors.items()}
        with torch.device("meta"):
            model = FlowText2Music(config["tower"]["hidden_size"], config["text_tower"]["hidden_size"], state)
        model.load_state_dict(state, strict=True, assign=True)
        model.transformer = backbone
        self.model = model.to(self.device).train(False).requires_grad_(False)

    def _sync(self):
        if is_gpu_type(self.device.type) or self.device.type == "xpu":
            gpu_api(self.device.type).synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def _conditions(self, request):
        """Tokenize and encode caption and lyrics with their respective causal towers."""
        texts = format_condition(Condition(**request))
        hidden = []
        hits = {}
        for name, text, limit in zip(("prompt", "lyric"), texts, (512, 2048)):
            cache = self.text_cache[name]
            hits[name] = text in cache
            if not hits[name]:
                embed, tower = self.encoders[name]
                ids = self.tokenizer(
                    text, add_special_tokens=False, truncation=True, max_length=limit, return_tensors="pt"
                ).input_ids.to(embed.weight.device)
                tokens = embed(ids).to(self.device)
                encoded = tower(tokens, tower.positions(ids.shape[1], tokens.dtype))
                if not torch.isfinite(encoded).all():
                    raise RuntimeError(f"The {name} encoder produced a condition that is not finite")
                cache[text] = encoded
                if len(cache) > 8:
                    cache.popitem(last=False)
            cache.move_to_end(text)
            hidden.append(cache[text])
        return hidden, hits

    @torch.inference_mode()
    def generate(
        self,
        music_tokens,
        condition,
        *,
        seed,
        steps=16,
        sampler=DEFAULT_SAMPLER,
    ):
        """Denoise a single music-token sequence. Session steps count solver intervals."""
        started = perf_counter()
        device = self.device
        frames = len(music_tokens)
        (prompt, lyric), hits = self._conditions(condition)
        self._sync()
        condition_seconds = perf_counter() - started

        # The full-song recipe repeats the final token and inserts one silence row for odd lengths.
        padded = frames + frames % 2
        source = self.silence.repeat(math.ceil(padded / len(self.silence)), 1)[:padded]
        codes = torch.as_tensor(music_tokens, dtype=torch.long, device=device)
        codes = torch.cat((codes, codes[-1:].expand(padded - frames)))
        noise = seeded_noise(frames, seed).to(device)
        initial = torch.cat((noise, source[frames:]))
        mask = torch.arange(padded, device=device) < frames
        chunk_mask = mask.long()
        window = self.model.prepare_window(source, chunk_mask, codes, prompt, lyric)

        def velocity(x0, eps, raw_t):
            state = (1 - raw_t) * x0 + raw_t * eps
            value = torch.where(mask[:, None], state, source)
            time = torch.tensor([raw_t], device=device)
            return self.model(value, source, chunk_mask, codes, time, prompt, lyric, prepared=window).float()

        nfe = evaluations(sampler, steps)
        native_sampler = "euler" if sampler in ("euler16", "euler50") else sampler
        shift = self.settings["shift"]
        result = flow_sample(native_sampler, velocity, initial, nfe, shift)[:frames]
        self._sync()
        return result, {
            "frames": frames,
            "model_frames": padded,
            "steps": steps,
            "nfe": nfe,
            "sampler": sampler,
            "condition_cache_hit": all(hits.values()),
            "condition_seconds": condition_seconds,
            "seconds": perf_counter() - started,
            "gdn_backend": self.gdn_backend,
            "conv_backend": self.conv_backend,
            "shift": shift,
            "guidance": "none",
        }


# ---- acemusic/lm/loop_config.py ----

def loop_depth():
    """The weights use two core visits."""
    return 2


def ortho_epsilon(directory):
    """The projection epsilon of orthogonal injection, or None when the config selects additive injection."""
    path = Path(directory) / "config.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if config.get("injection") != "orthoinj":
        return None
    epsilon = float(config["ortho_eps"])
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f"Expected a positive finite ortho_eps in {path}")
    return epsilon


# ---- acemusic/backend/pytorch/loop_boundary.py ----

def inject(state, decay, write, epsilon):
    """For orthogonal injection, remove the retained state's component along the first write."""
    retained = state * decay
    if epsilon is not None:
        value, anchor = retained.float(), write.float()
        coefficient = (value * anchor).sum(dim=-1, keepdim=True) / (
            anchor.square().sum(dim=-1, keepdim=True) + epsilon
        )
        retained = (value - coefficient * anchor).to(retained.dtype)
    return retained + write


# ---- acemusic/lm/contract.py ----

def usable_caption(value: Any) -> str | None:
    """Accept text conditions only; missing CoT captions are optional metadata."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and text.casefold() not in {"n/a", "none", "null"} else None


SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"


MUSIC_TOKEN_RATE_HZ = 25


MUSIC_TOKEN_VOCAB = 32_768


MIN_AUTOMATIC_DURATION_SECONDS = 30


MAX_DURATION_SECONDS = 600


MAX_CODE_NEW_TOKENS = MAX_DURATION_SECONDS * MUSIC_TOKEN_RATE_HZ


DEFAULT_MAX_CODE_NEW_TOKENS = MAX_CODE_NEW_TOKENS


COT_RETRY_SEED_STRIDE = 1_000_003


class TokenizerLike(Protocol):
    eos_token_id: int | None

    def convert_tokens_to_ids(self, token: str) -> int | None: ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str: ...


_BIDI_AND_BOM_STRIP = "\ufeff\u200b\u200c\u200d\u200e\u200f\u061c\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"


def _strip_line_marks(line: str) -> str:
    return line.strip().strip(_BIDI_AND_BOM_STRIP).strip()


def is_instrumental_lyric(value: Any) -> bool:
    text = str(value or "")
    if not _strip_line_marks(text):
        return True
    for line in text.splitlines():
        stripped = _strip_line_marks(line)
        if not stripped:
            continue
        if re.fullmatch(r"\[\s*\*\s*\]", stripped):
            continue
        if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", stripped):
            continue
        return False
    return True


def prepare_user_prompt(caption: str, lyrics: str, *, strict: bool = False) -> str:
    caption = caption.lstrip("\ufeff").strip()
    if not caption:
        raise ValueError("LM caption cannot be empty")
    normalized_lyrics = lyrics.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    normalized_lyrics = "\n".join(line.strip() for line in normalized_lyrics.splitlines())
    if is_instrumental_lyric(normalized_lyrics):
        normalized_lyrics = "[Instrumental]"
    prompt = f"# Caption\n{caption}\n\n# Lyric\n{normalized_lyrics}\n"
    # The prompt is cut at 4096 characters; strict callers refuse to lose lyrics that way.
    if strict and len(prompt) > 4096:
        raise ValueError("The description and lyrics must fit 4096 characters with their headings")
    return prompt[:4096]


def plan_language_text(language: str) -> str:
    """One language code as the plan's YAML reads it back: "no" must stay a string, not False."""
    return yaml.safe_dump({"language": language}, allow_unicode=True).removeprefix("language: ").rstrip("\n")


def build_chat_prompt(user_prompt: str, *, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Serialize without the tokenizer's default completed empty think block.

    The training template (Swift qwen3_5) strips trailing whitespace from the system message, so the
    trained prompt reads "...conditions:<|im_end|>"; the system prompt is stripped here the same way.
    """

    return (
        f"<|im_start|>system\n{system_prompt.rstrip()}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def validate_music_tokenizer(tokenizer: TokenizerLike) -> tuple[int, int]:
    first = tokenizer.convert_tokens_to_ids("<|00000|>")
    last = tokenizer.convert_tokens_to_ids("<|32767|>")
    if first is None or last is None:
        raise ValueError(
            f"checkpoint tokenizer does not expose the complete music-token range: first={first} last={last}"
        )
    first = int(first)
    last = int(last)
    if last - first + 1 != MUSIC_TOKEN_VOCAB:
        raise ValueError(f"music-token range is not 32768 contiguous IDs: first={first} last={last}")
    for raw in (0, 1, 17, 1024, 32767):
        token_id = tokenizer.convert_tokens_to_ids(f"<|{raw:05d}|>")
        if token_id != first + raw:
            raise ValueError(f"music token <|{raw:05d}|> is not contiguous: id={token_id}")
    return first, last


def stop_token_ids(tokenizer: TokenizerLike) -> frozenset[int]:
    values = (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"))
    return frozenset(int(value) for value in values if value is not None and int(value) >= 0)


def cot_stop_token_ids(tokenizer: TokenizerLike) -> frozenset[int]:
    """Stop the planning pass at the same ``</think>`` boundary as the HF producer."""

    marker_ids = tokenizer.encode("</think>", add_special_tokens=False)
    marker_id = tokenizer.convert_tokens_to_ids("</think>")
    if len(marker_ids) != 1 or marker_id is None or marker_ids[0] != int(marker_id):
        raise ValueError(
            "checkpoint tokenizer must encode </think> as one exact special token: "
            f"encoded={marker_ids} converted={marker_id}"
        )
    return stop_token_ids(tokenizer) | {int(marker_id)}


def extract_cot(text: str) -> tuple[str, bool]:
    marker = "</think>"
    if marker in text:
        return text.split(marker, 1)[0] + marker, True
    return text, False


def parse_cot_metadata(cot_text: str) -> dict[str, Any]:
    body = cot_text.replace("<think>", "").replace("</think>", "").strip()
    try:
        parsed = yaml.safe_load(body)
    except Exception as error:
        raise ValueError(f"CoT is not valid YAML: {error}") from error
    if not isinstance(parsed, dict):
        raise TypeError(f"CoT YAML must be a mapping, got {type(parsed).__name__}")
    result: dict[str, Any] = {}
    for key in ("caption", "bpm", "keyscale", "timesignature", "duration", "language"):
        value = parsed.get(key)
        if key == "caption":
            value = usable_caption(value)
        if value in (None, "", "N/A"):
            continue
        if key == "timesignature":
            value = str(value)
        result[key] = value
    return result


def code_generation_budget(
    duration_seconds: float,
    *,
    configured_max: int = MAX_CODE_NEW_TOKENS,
) -> int:
    """Exact decode ceiling: no tail allowance and no extra stop-token slot."""

    if not math.isfinite(duration_seconds) or not 0 < duration_seconds <= MAX_DURATION_SECONDS:
        raise ValueError(f"duration_seconds must be finite and in (0, {MAX_DURATION_SECONDS}]")
    budget = math.floor(duration_seconds * MUSIC_TOKEN_RATE_HZ)
    if budget < 2:
        raise ValueError("duration_seconds must allow at least one music-token pair")
    if budget > configured_max:
        raise ValueError(f"duration requires {budget} tokens, exceeds configured_max={configured_max}")
    return budget


def inferred_duration_seconds(cot_metadata: dict[str, Any], *, units_per_second: int) -> float:
    """Decode checkpoint-owned duration units, including the old double-duration bug."""

    if units_per_second not in (1, 2):
        raise ValueError("cot_duration_units_per_second must be 1 or 2")
    value = cot_metadata.get("duration")
    if isinstance(value, bool):
        raise TypeError("CoT duration must be a finite number")
    try:
        duration = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("CoT duration must be a finite number") from error
    if not math.isfinite(duration):
        raise ValueError("CoT duration must be a finite number")
    return duration // 2 if units_per_second == 2 else duration


def automatic_code_generation_budget(
    cot_metadata: dict[str, Any],
    *,
    units_per_second: int = 1,
    configured_max: int = DEFAULT_MAX_CODE_NEW_TOKENS,
) -> tuple[int, float]:
    """Return the music-token ceiling and, separately, the duration used to condition the model."""

    duration = inferred_duration_seconds(cot_metadata, units_per_second=units_per_second)
    ceiling = min(MAX_DURATION_SECONDS, configured_max / MUSIC_TOKEN_RATE_HZ)
    resolved = max(MIN_AUTOMATIC_DURATION_SECONDS, min(duration, ceiling))
    return code_generation_budget(ceiling, configured_max=configured_max), resolved


def replace_cot_field(cot_text: str, key: str, value: str) -> str:
    """Change only one YAML value of the plan, or add the field when the plan has none.

    Preserve caption wrapping, key order, whitespace, and the trained think boundary.
    """

    start = cot_text.index("<think>") + len("<think>")
    end = cot_text.index("</think>", start)
    body = cot_text[start:end]
    try:
        node = yaml.compose(body)
    except yaml.YAMLError as error:
        # A ValueError, so the plan stage retries as it does for any malformed plan.
        raise ValueError(f"CoT is not valid YAML: {error}") from error
    if not isinstance(node, yaml.MappingNode):
        raise TypeError("CoT YAML must be a mapping")
    matches = [(k, v) for k, v in node.value if k.value == key]
    if len(matches) > 1:
        raise ValueError(f"CoT YAML has duplicate {key} fields")
    if matches:
        # Replace the whole `key: value` span. An empty value has no space after the colon,
        # and a block scalar's span ends with its line break; both must survive the splice.
        name, field = matches[0]
        begin, finish = start + name.start_mark.index, start + field.end_mark.index
        line_break = "\n" if cot_text[begin:finish].endswith("\n") else ""
        return cot_text[:begin] + f"{key}: {value}{line_break}" + cot_text[finish:]
    return cot_text[:end].rstrip() + f"\n{key}: {value}\n" + cot_text[end:]


def replace_cot_caption(cot_text: str, caption: str) -> str:
    """Put a given description in the plan, wrapped as the model writes it (PyYAML's dump)."""

    dumped = yaml.safe_dump({"caption": caption}, allow_unicode=True, sort_keys=False)
    return replace_cot_field(cot_text, "caption", dumped[len("caption: ") :].rstrip("\n"))


def replace_cot_duration(cot_text: str, duration_seconds: float, *, units_per_second: int) -> str:
    """Change only the YAML duration value before encoding the music prefix.

    The null CFG stream remains empty and is never rewritten.
    """

    if units_per_second not in (1, 2):
        raise ValueError("cot_duration_units_per_second must be 1 or 2")
    code_generation_budget(duration_seconds)
    return replace_cot_field(cot_text, "duration", format(duration_seconds * units_per_second, ".15g"))


def cot_retry_seed(actual_seed: int, retry_index: int) -> int:
    if retry_index < 0:
        raise ValueError(f"retry_index must be non-negative, got {retry_index}")
    return actual_seed + retry_index * COT_RETRY_SEED_STRIDE


def raw_music_tokens_from_ids(
    token_ids: list[int],
    *,
    music_token_id_offset: int,
    music_token_id_max: int,
) -> list[int]:
    return [
        token_id - music_token_id_offset
        for token_id in token_ids
        if music_token_id_offset <= token_id <= music_token_id_max
    ]


# ---- acemusic/options.py ----

SAMPLING_DEFAULTS = {
    "plan": {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0},
    "abc": {"temperature": 0.7, "top_k": 30, "top_p": 0.9, "penalty": 1.005, "window": 100},
    "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50},
}


SAMPLING_RANGES = {
    "temperature": (0.05, 2.0),
    "top_k": (1, 1000),
    "top_p": (0.01, 1.0),
    "penalty": (1.0, 2.0),
    "window": (0, 100),
}


def validate_sampling(values: dict) -> dict:
    """Sampling of every stage: the request's values where given, the defaults elsewhere.

    A request names them either nested (``{"sampling": {"music": {"top_k": 50}}}``) or flat, as
    a form posts them (``{"sampling.music.top_k": "50"}``).
    """
    nested = values.get("sampling") or {}
    out = {}
    for stage, defaults in SAMPLING_DEFAULTS.items():
        out[stage] = {}
        for name, default in defaults.items():
            value = (nested.get(stage) or {}).get(name, values.get(f"sampling.{stage}.{name}"))
            value = default if value is None or value == "" else float(value)
            low, high = SAMPLING_RANGES[name]
            if not low <= value <= high:
                raise ValueError(f"sampling {name} must be between {low} and {high}")
            if isinstance(default, int):
                if not float(value).is_integer():
                    raise ValueError(f"sampling {name} must be a whole number")
                value = int(value)
            out[stage][name] = value
    return out


def score_metas(abc: str) -> dict:
    """Key, metre and tempo of an ABC score, written the way the plan writes them.

    The plan spells keys as "B♭ major" or "F# minor", gives the metre as its numerator and the
    tempo in quarter notes per minute. A header the plan has no spelling for is left out.
    """
    metas = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        bpm = float(tempo[3]) * 4 * int(tempo[1]) / int(tempo[2])
        metas["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return metas


def resolve_seed(seed):
    """Draw a missing or negative seed once so the saved inputs are reproducible."""
    return secrets.randbits(32) if seed is None or seed == "" or int(seed) < 0 else int(seed)


def validate_options(values: dict) -> dict:
    """Validate request controls before starting any model."""
    out = {
        "caption": str(values.get("caption") or "").strip(),
        "lyrics": str(values.get("lyrics") or "").strip(),
        "abc": bool(values.get("abc", True)),
        "music": bool(values.get("music", True)),
    }
    if not out["caption"] or len(out["caption"]) + len(out["lyrics"]) > 4096:
        raise ValueError("caption is required and combined text must fit 4096 characters")
    for name in ("duration", "max_duration"):
        value = values.get(name)
        if value is None or value == "":
            out[name] = None
            continue
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0.08:
            raise ValueError(f"{name} must be finite and at least 0.08")
        out[name] = min(seconds, MAX_DURATION_SECONDS)
    # A user can set a shorter ceiling for this song.
    if out["duration"] is not None and out["max_duration"] is not None:
        out["duration"] = min(out["duration"], out["max_duration"])
    bpm = values.get("bpm")
    out["bpm"] = None if bpm is None or bpm == "" else float(bpm)
    if out["bpm"] is not None and not 0.08 <= out["bpm"] <= 300:
        raise ValueError("bpm must be finite and between 0.08 and 300")
    for name in ("keyscale", "timesignature"):
        out[name] = str(values.get(name) or "").strip() or None
        # Each override is placed on one line of the model's plan.
        if out[name] and re.search(r"[\r\n]|</?think>|<\|[^|]*\|>", out[name]):
            raise ValueError(f"{name} must be a single value without model markers")
    # The plan's vocal language, a code such as "en". Only kept when given, like plan_caption.
    language = str(values.get("language") or "").strip().lower()
    if language:
        if not re.fullmatch(r"[a-z]{2,3}", language):
            raise ValueError("language must be a code such as en or ko")
        out["language"] = language
    # A description that replaces the one the model writes in its plan. The DiT is conditioned
    # on the plan's description, and the music tokens follow the plan. Only kept when given, so
    # requests without it keep their stored options unchanged.
    # A boolean only: a string such as "false" must not switch on a change to generation.
    caption_prompt = values.get("plan_caption_prompt", False)
    if caption_prompt is None:
        caption_prompt = False
    if not isinstance(caption_prompt, bool):
        raise ValueError("plan_caption_prompt must be true or false")
    plan_caption = " ".join(str(values.get("plan_caption") or "").split())
    if plan_caption:
        if len(plan_caption) > 2048:
            raise ValueError("plan_caption must fit 2048 characters")
        # The model drops a placeholder caption, and the DiT would fall back to the original.
        if usable_caption(plan_caption) is None:
            raise ValueError("plan_caption must be a description, not a placeholder such as N/A")
        # Model markers would end the plan early or break its YAML.
        if re.search(r"</?think>|<\|[^|]*\|>", plan_caption):
            raise ValueError("plan_caption cannot contain model markers such as </think>")
        out["plan_caption"] = plan_caption
        # Also put it in the model's prompt in place of the caption once the plan is written,
        # so the score and music tokens see only the given description. The whole prompt
        # must fit: past 4096 characters it would lose lyrics without a word.
        if caption_prompt:
            prepare_user_prompt(plan_caption, out["lyrics"], strict=True)
            out["plan_caption_prompt"] = True
    elif caption_prompt:
        raise ValueError("plan_caption_prompt needs plan_caption")
    out["seed"] = resolve_seed(values.get("seed"))
    out["redo"] = int(values.get("redo", 16))
    if out["redo"] not in (12, 16, 32):
        raise ValueError("redo must be 12, 16 or 32")
    out["sampler"] = values.get("sampler", DEFAULT_SAMPLER)
    if out["sampler"] not in ("euler", "euler50", "euler16", "ab3", "midpoint"):
        raise ValueError("unknown sampler")
    raw_steps = float(values.get("steps") or default_steps(out["sampler"]))
    if not 1 <= raw_steps <= 100 or not raw_steps.is_integer():
        raise ValueError("DiT steps must be an integer from 1 to 100")
    out["steps"] = int(raw_steps)
    raw_cfg = values.get("cfg_scale")
    out["cfg_scale"] = 1.0 if raw_cfg in (None, "") else float(raw_cfg)  # evaluated: no guidance
    if not 1 <= out["cfg_scale"] <= 20:
        raise ValueError("DiT guidance scale must be between 1 and 20")
    out["sampling"] = validate_sampling(values)
    return out


# ---- acemusic/lm/stages.py ----

PLAN_FIELDS = ("bpm", "caption", "duration", "keyscale", "language", "timesignature")


class Paused(Exception):
    """A session cancelled its active request."""


REPEAT_LIMIT = 16


REPEAT_LIMIT_UNPENALIZED = 10 * MUSIC_TOKEN_RATE_HZ


REPEAT_RECOVERIES = 3


def repeat_limit(sampling):
    """The run of one id that stops a music stage with the given sampling settings."""
    return REPEAT_LIMIT if sampling["penalty"] > 1 and sampling["window"] > 0 else REPEAT_LIMIT_UNPENALIZED


class RepeatGuard:
    """Stands between a music stage's runtime and its events: holds back the stage's trailing
    run of one id until another id follows it, and stops the stage once the run is too long.

    Holding the run back keeps it from the DiT, so a stage stopped here leaves no rendered
    audio past ``emitted``, the number of ids the coordinator has. The runtime sees the stop
    as a cancel (``exists()``) and raises ``Paused``; a runtime that does not read it (the
    C++ program watches only the cancel file) finishes the stage and the rest is withheld.
    """

    def __init__(self, emit, *, limit, first, last, emitted):
        self.send, self.limit = emit, limit
        self.first, self.last = first, last
        self.emitted = emitted
        self.held = []
        self.tripped = False

    def exists(self):
        return self.tripped

    def __call__(self, event, **fields):
        if event != "delta":
            self.send(event, **fields)
            return
        if self.tripped:
            return
        release = []
        for token in fields["ids"]:
            if self.held and token != self.held[-1]:
                release += self.held
                self.held = []
            self.held.append(token)
            if len(self.held) >= self.limit:
                self.tripped = True
                break
        self.release(release, fields["stage"])

    def release(self, ids, stage):
        if ids:
            self.emitted += len(ids)
            codes = raw_music_tokens_from_ids(
                ids, music_token_id_offset=self.first, music_token_id_max=self.last
            )
            self.send("delta", stage=stage, ids=ids, music_tokens=codes)

    def flush(self, stage):
        """The stage ended by itself: the run it ended on is music like any other."""
        held, self.held = self.held, []
        self.release(held, stage)

    def rewind(self, state):
        """Cut the stage's state back to what was emitted; return the run's id and length."""
        dropped = state["ids"][self.emitted :]
        del state["ids"][self.emitted :]
        codes = sum(self.first <= token <= self.last for token in dropped)
        if codes:
            del state["music_tokens"][-codes:]
        return self.held[-1], len(self.held)


def completed_abc_prefix(text):
    """Recover only through the last emitted measure separator."""
    header = re.search(r"^K:[^\n]*\n", text, re.M)
    if header is None:
        return ""
    body = text[header.end() :]
    # Comments and quoted chord names can contain bar characters.
    excluded = re.compile(r'^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*', re.M)
    notation = excluded.sub(lambda match: " " * len(match[0]), body)
    boundary = None
    for match in re.finditer(r"\|(?:\||\]|:)?|:\|", notation):
        boundary = match.end()
    if boundary is None or not re.search(r"[A-Ga-gzZ]", notation[:boundary]):
        return ""
    return text[: header.end() + boundary]


def given_plan_prefix(text, given):
    """Where the plan written so far departs from the given field values.

    ``text`` is the plan as written (``<think>`` onwards), ``given`` maps plan fields to the
    text of their given value. Returns the plan cut at the first given field that is missing
    or written differently, with that field written as given, for the model to go on from;
    None when every given field reads as given.
    """
    fields = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r"(?m)^([a-z_]+):(.*)$", text)]
    for key in PLAN_FIELDS:
        if key not in given:
            continue
        written = next((f for f in fields if f[1] == key), None)
        if written is not None and written[2] == given[key]:
            continue
        if written is not None:
            cut = written[0]
        else:
            # A missing field goes before the first field that follows it in the plan.
            later = [f[0] for f in fields if f[1] in PLAN_FIELDS and PLAN_FIELDS.index(f[1]) > PLAN_FIELDS.index(key)]
            cut = min(later) if later else text.index("</think>")
        return text[:cut] + f"{key}: {given[key]}\n"
    return None


SCORE_FIELDS = ("bpm", "keyscale", "timesignature")


def plan_following_score(plan, score, given):
    """The plan with the tempo, key and metre its score states, where the request gave none.

    The model writes the plan before the score, and when it chooses these values itself the
    two can disagree (issue #188): a plan in 2 over a score in 4/4, or 176 BPM over Q:1/4=86.
    The music tokens are written after both, the DiT reads the plan's values and the score is
    what is exported, so the score's header decides. A value the request gave stays, since it
    was already written into the plan. Returns None when nothing changes.
    """
    written = parse_cot_metadata(plan)
    followed = plan
    for key, value in score_metas(score).items():
        if key in SCORE_FIELDS and key not in given and str(written.get(key)) != str(value):
            followed = replace_cot_field(followed, key, str(value))
    return None if followed == plan else followed


def completed_metadata(text, parse):
    """Preview only complete YAML fields from the private planning pass."""
    text = text.removeprefix("<think>")
    fields = list(re.finditer(r"(?m)^[a-z][a-z_]*:\s*", text))
    if len(fields) < 2:
        return {}
    try:
        return parse(text[: fields[-1].start()])
    except (ValueError, TypeError):
        return {}


class LMStages:
    """Stage protocol of one generation.

    A runtime subclass loads the model in ``__init__``, sets ``tokenizer``, the music-token id
    range ``first``/``last``, ``think_id`` and ``weight_precision``, and implements ``sample``.
    ``sampling`` holds the running job's sampling per stage (``options.SAMPLING_DEFAULTS``
    with the request's changes); a runtime reads its stage from it.
    """

    sampling = SAMPLING_DEFAULTS
    def encode(self, text: str) -> list[int]:
        """Serialize prompts with no extra tokenizer wrapper."""
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        """Retain stage delimiters when reading generated model IDs."""
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def sample(self, state: dict, *, seed: int, limit: int, cancel, emit):
        """Sample the current stage from ``state["prefix"] + state["ids"]``.

        The runtime appends what it generates to ``state["ids"]`` (and the music codes to
        ``state["music_tokens"]``), reports each addition with ``emit("delta", ...)``, raises ``Paused``
        once ``cancel.exists()``, and returns ``(finish_reason, stop)``.
        """
        raise NotImplementedError

    def run_stages(self, job: dict, emit):
        """Drive the plan, optional ABC and optional music tokens while retaining exact checkpoints."""
        o = job["options"]
        # Songs saved before sampling became adjustable carry none: they used the defaults.
        self.sampling = o.get("sampling") or SAMPLING_DEFAULTS
        seed = o["seed"]
        user = prepare_user_prompt(o["caption"], o["lyrics"])
        chat = build_chat_prompt(user + f"\n\n# Reference\nnone\nuse_abc: {str(o['abc']).lower()}")
        state = {"stage": "plan", "prefix": self.encode(chat), "ids": [], "music_tokens": []}
        # The prompt for every stage after the plan. With plan_caption_prompt the given
        # description stands in for the caption there, so the score and music tokens see
        # only it; the plan itself is still written from the user's caption.
        later_user = user
        if o.get("plan_caption_prompt") and o.get("plan_caption"):
            later_user = prepare_user_prompt(o["plan_caption"], o["lyrics"])
        later_chat = build_chat_prompt(later_user + f"\n\n# Reference\nnone\nuse_abc: {str(o['abc']).lower()}")
        # Recompute on resume as well: older sessions stored the planner's estimate as a limit.
        maximum = o.get("max_duration") or MAX_DURATION_SECONDS
        state["music_limit"] = code_generation_budget(o.get("duration") or maximum)
        state["music_id_range"] = [self.first, self.last]
        emit("checkpoint", state=state)
        # Values the request gives (a cover's score gives tempo, key and metre) are written
        # into the plan as the model writes it, in the plan's field order, so all it writes
        # after a field follows the given value.
        given = {}
        for key in ("bpm", "keyscale", "timesignature", "language"):
            if o.get(key) is not None:
                value = o[key]
                if key == "language":
                    given[key] = plan_language_text(value)
                    continue
                given[key] = str(int(value) if isinstance(value, float) and value.is_integer() else value)
        if o.get("duration"):
            given["duration"] = format(min(o["duration"], maximum), ".15g")
        preview = {}
        preview_lines = 0
        plan_corrections = 0
        generated_tokens = 0
        last_reported = 0.0
        started = perf_counter()
        sampling_active = False
        profiling = o.get("profile_timing", False)
        first_output = None
        first_count = 0

        def stage_event(event, **fields):
            nonlocal preview, preview_lines, generated_tokens, last_reported
            nonlocal first_output, first_count
            if event == "delta":
                # Count accepted model IDs only: no prompt, retained prefix or draft proposals.
                generated_tokens += len(fields.get("ids", ()))
                if profiling and first_output is None and generated_tokens:
                    first_output = perf_counter()
                    first_count = generated_tokens
            if event == "delta" and fields.get("stage") == "plan":
                text = fields.pop("text", "")
                lines = text.count("\n")
                if lines != preview_lines:
                    preview_lines = lines
                    metadata = completed_metadata(text, parse_cot_metadata)
                    if metadata != preview:
                        preview = metadata
                        fields["metadata"] = metadata
            # Measure accepted tokens at the sampler, before the repetition guard
            # buffers the trailing run. The coordinator only sees released tokens.
            if guard is None:
                emit(event, **fields)
            else:
                guard(event, **fields)
            if event == "delta":
                seconds = perf_counter() - started
                if seconds - last_reported >= 0.5:
                    emit("lm_progress", stage=fields["stage"], tokens=generated_tokens, seconds=seconds)
                    last_reported = seconds

        try:
            while True:
                stage = state["stage"]
                if stage == "plan" and not state["ids"] and "bpm" in given:
                    # The tempo is the plan's first field: it is written before the model starts.
                    state["ids"] = self.encode(f"<think>\nbpm: {given['bpm']}\n")
                    emit("checkpoint", state=state)
                started = perf_counter()
                generated_tokens = 0
                first_output = None
                first_count = 0
                last_reported = 0.0
                sampling_active = True
                emit("lm_progress", stage=stage, tokens=0, seconds=0.0)
                limit = {"plan": 1024, "abc": 8192, "music": state.get("music_limit", 0)}[stage]
                log.debug(
                    "stage {}: sampling at most {} tokens from {} in the prefix", stage, limit, len(state["prefix"])
                )
                guard = None
                if stage == "music":
                    guard = RepeatGuard(
                        emit,
                        limit=repeat_limit(self.sampling["music"]),
                        first=self.first,
                        last=self.last,
                        emitted=len(state["ids"]),
                    )
                recoveries = state.get("repeat_recoveries", 0)
                try:
                    reason, stop = self.sample(
                        state,
                        seed=(
                            cot_retry_seed(seed, state.get("attempt", 0))
                            if stage == "plan"
                            # A music stage started again after a stuck run samples anew.
                            else seed + int(stage == "music") + recoveries
                        ),
                        limit=limit,
                        cancel=guard,
                        emit=stage_event,
                    )
                except Paused:
                    if guard is not None and not guard.tripped:
                        guard.flush(stage)
                    if guard is None or not guard.tripped:
                        raise
                if guard is not None and guard.tripped:
                    token, count = guard.rewind(state)
                    message = (
                        f"The language model wrote token {token} {count} times in a row after "
                        f"{len(state['ids'])} music-stage tokens"
                    )
                    log.warning("{}", message)
                    if recoveries >= REPEAT_RECOVERIES:
                        raise RuntimeError(
                            f"{message}, {recoveries + 1} times in this song: try another seed"
                        )
                    state["repeat_recoveries"] = recoveries + 1
                    emit("warning", message=f"{message}; the music stage goes on from before that run")
                    emit("checkpoint", state=state)
                    continue
                if guard is not None:
                    guard.flush(stage)
                ended = perf_counter()
                # Capture the LM's own clock. The coordinator may still be rendering audio
                # when it reads this packet, especially when several songs share a worker.
                timing = (
                    dict(
                        started_at=started,
                        ended_at=ended,
                        first_output_at=first_output,
                        first_output_tokens=first_count,
                    )
                    if profiling
                    else {}
                )
                emit(
                    "stage_end",
                    stage=stage,
                    reason=reason,
                    seconds=ended - started,
                    tokens=generated_tokens,
                    **timing,
                )
                elapsed = ended - started
                log.debug(
                    "stage {} ended ({}): {} tokens in {:.2f} s ({:.1f} tok/s)",
                    stage,
                    reason,
                    generated_tokens,
                    elapsed,
                    generated_tokens / elapsed if elapsed > 0 else 0.0,
                )
                sampling_active = False
                if stage == "plan":
                    if stop == self.think_id and (not state["ids"] or state["ids"][-1] != self.think_id):
                        state["ids"].append(self.think_id)
                    try:
                        plan, complete = extract_cot(self.decode(state["ids"]))
                        if not complete:
                            raise ValueError("The language model did not close the plan")
                        forced = given_plan_prefix(plan, given)
                        if forced is not None:
                            # Each pass fixes at least one field. A runtime that drops
                            # the supplied prefix must not keep the worker busy forever.
                            plan_corrections += 1
                            if plan_corrections > len(given):
                                raise ValueError("The model did not retain the requested plan fields")
                            state["ids"] = self.encode(forced)
                            emit("checkpoint", state=state)
                            continue
                        if o.get("plan_caption"):
                            # The given description stands in the plan; the music tokens and
                            # the DiT follow it in place of the model's own.
                            plan = replace_cot_caption(plan, o["plan_caption"])
                        meta = parse_cot_metadata(plan)
                        if "duration" in given:
                            # The plan holds the requested length as written; the 30-second floor of
                            # the automatic budget applies only when the model chose the length itself.
                            duration = inferred_duration_seconds(meta, units_per_second=1)
                        else:
                            _, duration = automatic_code_generation_budget(meta, units_per_second=1)
                    except (ValueError, TypeError):
                        attempt = state.get("attempt", 0) + 1
                        if attempt >= 5:
                            raise
                        plan_corrections = 0
                        state.update(ids=[], attempt=attempt)
                        preview_lines = 0
                        if preview:
                            preview = {}
                            emit("metadata_preview", metadata={})
                        emit("checkpoint", state=state)
                        emit("retry", stage="plan", attempt=attempt)
                        continue
                    duration = min(duration, maximum)
                    if duration != inferred_duration_seconds(meta, units_per_second=1):
                        # A plan longer than the song may be is shortened to the maximum.
                        plan = replace_cot_duration(plan, duration, units_per_second=1)
                        meta = parse_cot_metadata(plan)
                    condition = {
                        "caption": meta.get("caption") or o["caption"],
                        "lyrics": o["lyrics"],
                        "duration_seconds": duration,
                        "bpm": meta.get("bpm"),
                        "timesignature": meta.get("timesignature"),
                        "keyscale": meta.get("keyscale"),
                        "vocal_language": meta.get("language"),
                        "caption_source": (
                            "given" if o.get("plan_caption") else "cot" if meta.get("caption") else "user_input"
                        ),
                    }
                    state.update(
                        plan=plan,
                        metadata=meta,
                        condition=condition,
                    )
                    emit("metadata", metadata=meta, condition=condition)
                    if not (o["abc"] or o["music"]):
                        break
                    next_stage = "abc" if o["abc"] else "music"
                    suffix = "\n<abc>\n" if o["abc"] else "\n\n"
                    state.update(stage=next_stage, prefix=self.encode(later_chat + plan + suffix), ids=[])
                elif stage == "abc":
                    score = self.decode(state["ids"])
                    if stop == "</abc>" and "</abc>" in score and not score.endswith("</abc>"):
                        score = score[: score.index("</abc>") + len("</abc>")]
                        state["ids"] = self.encode(score)
                    if stop != "</abc>" or not score.endswith("</abc>"):
                        complete = completed_abc_prefix(score)
                        emit(
                            "warning",
                            message="The score was not closed; complete bars were kept"
                            if complete
                            else "The score has no complete bar",
                        )
                        if not complete:
                            if not o["music"]:
                                raise ValueError("The score has no playable bar")
                            without_abc = build_chat_prompt(later_user + "\n\n# Reference\nnone\nuse_abc: false")
                            state.update(
                                stage="music", prefix=self.encode(without_abc + state["plan"] + "\n\n"), ids=[]
                            )
                            emit("checkpoint", state=state)
                            continue
                        score = complete + "\n</abc>"
                        state["ids"] = self.encode(score)
                        emit("abc_final", text=complete)
                    state["abc"] = score.removesuffix("</abc>")
                    state["abc_prompt_ids"] = state["prefix"]
                    state["abc_tokens"] = state["ids"]
                    followed = plan_following_score(state["plan"], state["abc"], given)
                    if followed is not None:
                        meta = parse_cot_metadata(followed)
                        condition = {**state["condition"], **{key: meta.get(key) for key in SCORE_FIELDS}}
                        state.update(plan=followed, metadata=meta, condition=condition)
                        # The DiT condition prepared from the first plan is encoded again.
                        emit("metadata", metadata=meta, condition=condition, source="score")
                    if not o["music"]:
                        break
                    state.update(
                        stage="music", prefix=self.encode(later_chat + state["plan"] + "\n<abc>\n" + score + "\n\n"), ids=[]
                    )
                else:
                    if not state["music_tokens"]:
                        raise ValueError("The language model emitted no music tokens")
                    break
                emit("checkpoint", state=state)
        except Paused:
            if sampling_active:
                emit("lm_progress", stage=stage, tokens=generated_tokens, seconds=perf_counter() - started)
            emit("checkpoint", state=state)
            return {"status": "paused"}
        state["lm_complete"] = True
        emit("checkpoint", state=state)
        return {"status": "complete", "music_frames": len(state["music_tokens"])}


# ---- acemusic/backend/pytorch/lm_transformers.py ----

PREFIX = tuple(range(0, 8))


CORE = tuple(range(8, 16))


SUFFIX = tuple(range(16, 24))


lm_transformers_CONTEXT = 24576


SAMPLES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


_POSITIONS = {}


def logical_layout(depth):
    """The physical layer behind each logical visit, as ``flash_loop.py`` builds it."""
    return (*PREFIX, *(CORE * depth), *SUFFIX)


class LoopInjection(nn.Module):
    """The learned boundary of the loop: projection, step width and decay, and the table."""

    def __init__(self, directory, width, context, dtype):
        super().__init__()
        directory = Path(directory)
        self.ortho_eps = ortho_epsilon(directory)
        weights = directory / "weights.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"the loop's injection weights are missing: {weights}")
        from safetensors.torch import load_file

        saved = load_file(str(weights))
        if set(saved) != {"projection.weight", "log_a", "dt_bias"}:
            raise ValueError(f"unexpected Flash injection parameter names in {weights}: {sorted(saved)}")
        projection, log_a, dt_bias = (saved[name] for name in ("projection.weight", "log_a", "dt_bias"))
        if projection.shape != (width, width) or log_a.shape != (width,) or dt_bias.shape != (width,):
            raise ValueError("the Flash injection dimensions differ from the decoder")
        if not all(torch.isfinite(value).all() for value in saved.values()):
            raise ValueError("the saved Flash injection contains nonfinite weights")
        step = torch.nn.functional.softplus(dt_bias.float())
        self.register_buffer("projection", projection.to(dtype).contiguous())
        self.register_buffer("scale", step.to(dtype))
        self.register_buffer("decay", torch.exp(-step * log_a.float().exp()).to(dtype))
        table = directory / "initial_state.safetensors"
        if table.is_file():
            from safetensors.torch import load_file as load_state

            initial = load_state(str(table))["initial_state"]
        else:
            # The released checkpoint carries no table; the reference builds it from this seed
            # exactly as the vLLM adapter does, so both runtimes start from the same state.
            generator = torch.Generator(device="cpu").manual_seed(42)
            initial = torch.randn(context, width, generator=generator) / math.sqrt(width)
        if initial.shape != (context, width):
            raise ValueError(f"the initial loop state must be ({context}, {width}), not {tuple(initial.shape)}")
        self.register_buffer("initial_state", initial.to(dtype).contiguous())
        self.write = None


class Boundary(nn.Module):
    """A core visit preceded by the loop boundary, as ``flash_loop.Boundary`` does it.

    The first visit writes ``P(hidden) * scale`` and starts from the position table; the
    second reuses that write and only decays the hidden state it was given.
    """

    def __init__(self, layer, loop, *, first):
        super().__init__()
        self.layer = layer
        self.loop = loop
        self.first = first

    def forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None, **kwargs):
        loop = self.loop
        if self.first:
            loop.write = (hidden_states @ loop.projection.T) * loop.scale
            length = hidden_states.shape[1]
            # The first token of this call. The model hands every layer the text positions.
            # (OVS: looked up on the card, so that a captured step can read it.)
            state = loop.initial_state[:length] if position_ids is None else loop.initial_state[position_ids[0]]
            state = state.to(hidden_states.dtype)
        else:
            if loop.write is None:
                raise RuntimeError("the second core visit ran without the first one in the same forward")
            state = hidden_states
        return self.layer(
            inject(state, loop.decay, loop.write, loop.ortho_eps),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )


def _checkpoint_state(checkpoint, device):
    """Every tensor of the checkpoint's top-level safetensors files, on ``device``."""
    from safetensors.torch import load_file

    shards = sorted(Path(checkpoint).glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no model.safetensors in {checkpoint}")
    state = {}
    for shard in shards:
        state.update(load_file(str(shard), device=str(device)))
    return state


def load_looped_model(checkpoint, *, device, dtype):
    """Build the released text checkpoint as a looped ``Qwen3_5ForCausalLM``.

    The checkpoint is the multimodal Qwen3.5 wrapper's text tower (``model.language_model.*``)
    and carries no vision weights, so the text-only causal class is used and the state dict's
    prefix is dropped. The config is passed unchanged apart from the loop's layer layout, which
    keeps Transformers' own attention-backend selection for the device.
    """
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    checkpoint = Path(checkpoint)
    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    options = dict(raw.get("text_config") or raw)
    depth = loop_depth()
    types = options["layer_types"]
    if len(types) != len(PREFIX) + len(CORE) + len(SUFFIX):
        raise ValueError(f"the Flash loop needs the original 24-layer Qwen3.5-2B, not {len(types)} layers")
    layout = logical_layout(depth)
    options["layer_types"] = [types[layer] for layer in layout]
    options["num_hidden_layers"] = len(layout)
    options["dtype"] = dtype
    config = Qwen3_5TextConfig(**options)

    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)

    weights = _checkpoint_state(checkpoint, device)
    prefix = "model.language_model."
    canonical = {physical: layout.index(physical) for physical in layout}
    state, dropped = {}, []

    for name, value in weights.items():
        if name.startswith("model.visual."):
            # A checkpoint saved from the multimodal wrapper: this runtime runs the text tower.
            continue
        if not name.startswith(prefix):
            dropped.append(name)
            continue
        rest = name[len(prefix) :]
        match = re.match(r"layers\.(\d+)\.(.+)$", rest)
        # Only the first visit of a shared core layer is loaded; the second is aliased below.
        key = f"model.layers.{canonical[int(match[1])]}.{match[2]}" if match else f"model.{rest}"
        state[key] = value.to(dtype)
    if dropped:
        raise ValueError(f"the checkpoint holds weights this runtime does not use: {sorted(dropped)[:4]}")
    result = model.load_state_dict(state, strict=False, assign=True)
    unexpected = list(result.unexpected_keys)
    if unexpected:
        raise ValueError(f"the checkpoint keys do not match Qwen3.5: {sorted(unexpected)[:4]}")

    layers = model.model.layers
    for logical, physical in enumerate(layout):
        first = canonical[physical]
        if logical == first:
            continue
        # The same weights, and the same linear modules, at a second cache slot.
        for name, parameter in layers[first].named_parameters():
            module_name, _, leaf = name.rpartition(".")
            layers[logical].get_submodule(module_name).register_parameter(leaf, parameter)
        for name, buffer in layers[first].named_buffers():
            module_name, _, leaf = name.rpartition(".")
            layers[logical].get_submodule(module_name).register_buffer(leaf, buffer)

    # The checkpoint ties the output head to the embedding and stores one table.
    model.lm_head.weight = model.model.embed_tokens.weight
    # The rotary tables are non-persistent buffers, so a meta build leaves them without data.
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    stray = [name for name, tensor in list(model.named_parameters()) + list(model.named_buffers()) if tensor.is_meta]
    if stray:
        raise RuntimeError(f"the checkpoint left these tensors uninitialized: {stray[:4]}")

    loop = LoopInjection(checkpoint / "loop", config.hidden_size, lm_transformers_CONTEXT, dtype)
    # Only the first core layer carries the boundary; the rest of the core is shared as is.
    model.model.layers = nn.ModuleList(
        Boundary(layers[logical], loop, first=logical == canonical[CORE[0]]) if physical == CORE[0] else layers[logical]
        for logical, physical in enumerate(layout)
    )
    model.loop_injection = loop
    model.train(False)
    model.requires_grad_(False)
    return model, config


def penalize(logits, history, penalty, window):
    """The Flash window repetition penalty on one row of logits.

    ``history`` is the stage's generated tokens (the prompt never counts). A token's logit is
    multiplied by ``penalty`` once per occurrence among the last ``window`` of them when it is
    negative, and divided otherwise, as in the MLX sampled round and the vLLM processor.

    The occurrences are counted in Python over the window — at most a hundred and twenty-eight
    integers — and only the tokens that occur are read and written back. Counting on the device
    needed ``torch.unique`` to size its output, and that synchronization cost more than the
    rest of the sampler together; counting over the whole score vector put a transcendental on
    every vocabulary item that was multiplied by one anyway.
    """
    if not window or penalty == 1 or not history:
        return logits
    counts = {}
    for token in history[-window:]:
        counts[token] = counts.get(token, 0) + 1
    return _apply_penalty(logits, list(counts), [float(penalty) ** count for count in counts.values()])


def _apply_penalty(logits, tokens, factors):
    """Scale the listed rows of one row of logits: negative ones up, positive ones down."""
    rows = torch.tensor(tokens, dtype=torch.long, device=logits.device)
    factor = torch.tensor(factors, dtype=torch.float32, device=logits.device)
    # float32 factors, as the reference computes them; the result is promoted to match.
    out = logits if logits.dtype == factor.dtype else logits.to(factor.dtype)
    values = out[rows]
    return out.index_put((rows,), torch.where(values < 0, values * factor, values / factor))


def cache_keyword(forward):
    """The keyword ``forward`` takes its cache under.

    Transformers renamed ``past_key_values`` to ``cache`` in 5.24, and the lock file pins 5.20.
    A keyword the model does not know is swallowed by its ``**kwargs``: the model then builds a
    fresh cache on every call, so each token after the prompt is predicted with no context.
    """
    parameters = inspect.signature(forward).parameters
    if "cache" in parameters:
        return "cache"
    if "past_key_values" in parameters:
        return "past_key_values"
    raise TypeError(f"{forward.__qualname__} takes neither `cache` nor `past_key_values`")


def _positions(size, device):
    """A cached ``arange``: the scored rows of a stage do not change between tokens."""
    key = (size, str(device))
    positions = _POSITIONS.get(key)
    if positions is None:
        positions = torch.arange(size, device=device)
        _POSITIONS[key] = positions
    return positions


def truncate(probs, top_p=1.0, top_k=0):
    """Top-k exactly, renormalize, then top-p, with ties kept by lowest token id.

    The rule of the reference decoder, the same as ``sampled_round.truncate`` and vLLM's
    kernels: of the tokens tied at the cut-off value, the lowest ids fill the places left.

    One stable descending sort answers both cuts, because a stable sort keeps equal values in
    ascending id order — the tie rule itself — so the kept set is a prefix of it. Both cuts
    are then comparisons against the cumulative mass, with no host round trip: a single
    ``int(...)`` here used to stop the device part-way through every token.
    """
    size = probs.numel()
    top_p = 1.0 if top_p is None else float(top_p)
    top_k = int(top_k or 0)
    limit = min(top_k, size) if 0 < top_k else size
    if limit == size and top_p >= 1.0:
        return probs
    values, indices = torch.sort(probs, descending=True, stable=True)
    order = _positions(size, probs.device)
    keep = order < limit
    if top_p < 1.0:
        # The token that crosses the threshold is kept, and so is the first one when the
        # nucleus holds less than the threshold's worth of mass on its own.
        before = torch.cumsum(values, 0) - values
        keep = keep & ((before < top_p * values.sum()) | (order == 0))
    kept = values * keep
    out = torch.zeros_like(probs)
    out[indices] = kept / kept.sum()
    return out


class AceMusicFlashTransformersLM(LMStages):
    """Serve the shared stage protocol from a plain Transformers model."""

    # One request at a time: this runtime runs a single sequence without batching.
    max_batch = 1

    def __init__(self, checkpoint, *, device=None, dtype="bfloat16", context=lm_transformers_CONTEXT):
        from transformers import AutoTokenizer

        self.dtype = SAMPLES[dtype]
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        )
        checkpoint = Path(checkpoint)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, extra_special_tokens={})
        self.first, self.last = validate_music_tokenizer(self.tokenizer)
        self.think_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.text_limit = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.stops = stop_token_ids(self.tokenizer)
        self.cot_stops = cot_stop_token_ids(self.tokenizer)
        self.loop_depth = loop_depth()
        self.context = context
        self.weight_precision = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "FP32"}[self.dtype]
        log.info("building the Flash loop from {} onto {} as {}", checkpoint, self.device, self.weight_precision)
        self.model, self.config = load_looped_model(checkpoint, device=self.device, dtype=self.dtype)
        self.model.to(self.device)
        weights = sum(parameter.numel() * parameter.element_size() for parameter in self.model.parameters())
        log.info(
            "language model ready: {} logical layers over {} physical, {}, {:.2f} GiB of weights on {}, context {}",
            self.config.num_hidden_layers,
            len({*PREFIX, *CORE, *SUFFIX}),
            self.weight_precision,
            weights / 2**30,
            self.device,
            self.context,
        )
        self.cache_keyword = cache_keyword(self.model.forward)
        self.masks = {}
        self.step = None  # OVS: the captured step of one token

    def mask(self, stage):
        """Tokens the stage may emit, as a boolean row of forbidden ids.

        As on MLX and C++: the plan may write any token but a music token (it ends with
        ``</think>``, a control token above the text limit), the ABC stage only text.
        """
        if stage not in self.masks:
            allowed = torch.ones(self.config.vocab_size, dtype=torch.bool)
            if stage == "plan":
                allowed[self.first : self.last + 1] = False
            elif stage == "abc":
                allowed[self.text_limit :] = False
            elif stage == "music":
                allowed[:] = False
                allowed[self.first : self.last + 1] = True
                for token in self.stops:
                    allowed[token] = True
            self.masks[stage] = (~allowed).to(self.device)
        return self.masks[stage]

    def pick(self, logits, stage, recipe, history, generator):
        """One token from the stage distribution: mask, window penalty, top-k, top-p."""
        logits = logits.masked_fill(self.mask(stage), float("-inf"))
        logits = penalize(logits, history, recipe["penalty"], recipe["window"])
        logits = logits / max(float(recipe["temperature"]), 1e-5)
        probs = torch.softmax(logits, dim=-1)
        probs = truncate(probs, top_p=recipe["top_p"], top_k=recipe["top_k"])
        return int(torch.multinomial(probs, 1, generator=generator).item())

    def sample(self, state: dict, *, seed: int, limit: int, cancel, emit):
        """Prefill the stage's prefix once, then decode one token at a time."""
        from transformers import DynamicCache

        stage = state["stage"]
        prefix = state["prefix"] + state["ids"]
        remaining = min(limit - len(state["ids"]), self.context - len(prefix))
        if remaining <= 0:
            return "length", None
        recipe = self.sampling[stage]
        # The penalty window covers the stage's own tokens, including those of a resumed stage.
        history = list(state["ids"])
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        cache = DynamicCache(config=self.config)
        tokens = torch.tensor([prefix], dtype=torch.long, device=self.device)
        cached = {self.cache_keyword: cache, "use_cache": True, "logits_to_keep": 1}
        prefill_started = perf_counter()
        with torch.inference_mode():
            # Only the last position is sampled: the output head is the whole 1 GiB embedding
            # table, so asking for every prompt position would cost `seq * vocab` logits.
            logits = self.model(input_ids=tokens, **cached).logits[0, -1].float()
            prefill = perf_counter() - prefill_started
            log.info(
                "stage {}: prefilled {} tokens in {:.2f} s ({:.1f} tok/s), {} tokens to generate",
                stage,
                len(prefix),
                prefill,
                len(prefix) / prefill if prefill > 0 else 0.0,
                remaining,
            )
            emit("cache", stage=stage, candidate=len(prefix), hit=None, enabled=False)
            fast = self.captured(cache, len(prefix))
            for index in range(remaining):
                if cancel is not None and cancel.exists():
                    raise Paused
                token = self.pick(logits, stage, recipe, history, generator)
                history.append(token)
                state["ids"].append(token)
                if stage == "music":
                    codes = raw_music_tokens_from_ids(
                        [token], music_token_id_offset=self.first, music_token_id_max=self.last
                    )
                    state["music_tokens"].extend(codes)
                    emit("delta", stage=stage, ids=[token], music_tokens=codes)
                    if token in self.stops:
                        return "stop", token
                else:
                    text = self.decode(state["ids"])
                    if stage == "abc":
                        if "</abc>" in text:
                            emit("delta", stage=stage, ids=[token], text=text)
                            return "stop", "</abc>"
                        emit("delta", stage=stage, ids=[token], text=text.removesuffix("</abc>"))
                        if token in self.cot_stops:
                            return "stop", token
                    else:
                        emit("delta", stage=stage, ids=[token], text=text)
                        if token in self.cot_stops:
                            return "stop", token
                if index + 1 < remaining and fast is not None:
                    logits = fast(token)
                elif index + 1 < remaining:
                    step = torch.tensor([[token]], dtype=torch.long, device=self.device)
                    logits = self.model(input_ids=step, **cached).logits[0, -1].float()
        return "length", None

    def captured(self, cache, length):
        """OVS: the step of one token as one job for the card (below), or None where that cannot be had."""
        if self.device.type != "cuda" or self.step is False:
            return None
        try:
            if self.step is None:
                self.step = CapturedStep(self.model, self.config, self.context, self.cache_keyword)
            self.step.begin(cache, length)
            return self.step
        except Exception as e:  # another version of a library: slower, but it makes music
            log.info("the fast way cannot start ({}: {}); one token at a time instead", type(e).__name__, str(e)[:200])
            self.step = False
            torch.cuda.empty_cache()
            return None


# ==== the makers' code ends ====


class StepCache:
    """What the model remembers, in tensors that never move: a captured step reads and writes the same places each time."""

    def __init__(self, cache, types, rows):
        self.rows, self.layers = rows, []
        for layer, kind in zip(cache.layers, types):
            if kind == "linear_attention":
                self.layers.append([layer.conv_states[0].clone(), layer.recurrent_states[0].clone()])
            else:
                k = layer.keys
                self.layers.append([k.new_zeros(*k.shape[:2], rows, k.shape[3]) for _ in range(2)])
        self.at = torch.zeros(1, dtype=torch.long, device=self.layers[0][0].device)  # where the next token goes
        self.order = torch.arange(rows, device=self.at.device)

    def fill(self, cache, length):
        for (a, b), layer in zip(self.layers, cache.layers):
            if getattr(layer, "conv_states", None):
                a.copy_(layer.conv_states[0])
                b.copy_(layer.recurrent_states[0])
            else:
                a[:, :, :length] = layer.keys
                b[:, :, :length] = layer.values
        self.at.fill_(length)

    # What the layers ask of a cache of Transformers, for one more token.
    def get_conv_state(self, layer, state_idx=0):
        return self.layers[layer][0]

    def get_recurrent_state(self, layer, state_idx=0):
        return self.layers[layer][1]

    def update_recurrent_state(self, state, layer, state_idx=0):
        self.layers[layer][1].copy_(state)

    def is_recording_past(self, layer):
        return False

    def increase_count(self, *_):
        pass

    def update(self, keys, values, layer, **_):
        for whole, new in zip(self.layers[layer], (keys, values)):
            whole.index_copy_(2, self.at, new)
        return self.layers[layer]


class CapturedStep:
    """One token through the model as one captured CUDA graph.

    A token runs 32 layer visits. PyTorch starts each of their many small jobs by itself, and the card waits for the
    processor most of the time (26 tokens a second on an RTX 5090 at a quarter of its power). Captured once and replayed,
    all of them start at once. The layers are Transformers' own, with their arithmetic; only the attention looks over all
    places of the memory and leaves out those not written yet, since a captured step has one shape."""

    def __init__(self, model, config, rows, keyword):
        self.model, self.config, self.rows, self.keyword = model, config, rows, keyword
        self.cache = self.graph = None

    def attend(self, module, query, key, value, mask, scaling, dropout=0.0, **_):
        kv, dim = key.shape[1], key.shape[3]
        scores = torch.matmul(query[0].reshape(kv, -1, dim), key[0].transpose(1, 2)).float() * scaling
        scores = scores.masked_fill(self.cache.order > self.cache.at, float("-inf"))
        weights = torch.softmax(scores, dim=-1).to(value.dtype)
        return torch.matmul(weights, value[0]).reshape(1, 1, -1, dim), None

    def run(self):
        body = self.model.model
        hidden = body.embed_tokens(self.token)
        places = self.cache.at.view(1, 1)
        turn = body.rotary_emb(hidden, places[None].expand(3, 1, 1))
        for layer in body.layers:
            hidden = layer(
                hidden, position_embeddings=turn, attention_mask=None, position_ids=places, **{self.keyword: self.cache}
            )
        self.cache.at.add_(1)
        return body.norm(hidden)[0, -1]

    def begin(self, cache, length):
        if self.graph is None:
            self.cache = StepCache(cache, self.config.layer_types, self.rows)
            self.token = torch.zeros(1, 1, dtype=torch.long, device=self.cache.at.device)
            had = self.config._attn_implementation
            ALL_ATTENTION_FUNCTIONS.register("ovs_step", self.attend)
            self.config._attn_implementation = "ovs_step"
            try:
                self.cache.fill(cache, length)
                stream = torch.cuda.Stream()
                torch.cuda.synchronize()
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self.run()
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        self.hidden = self.run()
                torch.cuda.synchronize()
                self.graph = graph
            finally:
                self.config._attn_implementation = had
        self.cache.fill(cache, length)

    def __call__(self, token):
        self.token.fill_(token)
        self.graph.replay()
        return self.model.lm_head(self.hidden).float()


def load(report):
    if not _STATE:
        started = time.time()
        root = model_dir(REPO)
        report.message("Loading the language model of ACE Music")
        lm = AceMusicFlashTransformersLM(root / "lm", device="cuda", dtype="bfloat16")
        report.message("Loading the audio model of ACE Music")
        dit = AceMusicFlashDiT(root / "dit", "cuda")
        decoder = AceMusicFlashAudioDecoder(root / "decoder", "cuda")
        _STATE.update(lm=lm, dit=dit, decoder=decoder)
        log.info("loaded in {:.1f} s, {:.1f} GB on the card", time.time() - started, torch.cuda.memory_allocated() / 1e9)
    return _STATE


def given(inputs, name):
    value = inputs.get(name)
    return None if value in (None, "", "auto") else value


def generate(inputs, out, report):
    options = validate_options(
        {
            "caption": inputs.get("caption"),
            "lyrics": inputs.get("lyrics") or "",
            "abc": inputs.get("score_first") == "yes",
            "duration": given(inputs, "duration"),
            "bpm": given(inputs, "bpm"),
            "keyscale": given(inputs, "keyscale"),
            "language": given(inputs, "language"),
            "timesignature": given(inputs, "timesignature"),
            "seed": 7 if inputs.get("seed") in (None, "") else int(inputs["seed"]),
        }
    )
    models = load(report)
    torch.cuda.reset_peak_memory_stats()

    # The language model: a plan, a score if wanted, then 25 music tokens for each second.
    found = {"state": None, "tokens": 25 * (options["duration"] or 180)}

    def emit(event, **values):
        if event == "checkpoint":
            found["state"] = values["state"]
        elif event == "metadata":
            found["tokens"] = max(1, 25 * float(values["condition"]["duration_seconds"]))
            log.info("plan: {}", values["metadata"])
        elif event == "lm_progress" and values["stage"] == "music":
            report.progress(0.1 + 0.6 * min(1.0, values["tokens"] / found["tokens"]))
        elif event == "stage_end":
            log.info("{}: {} tokens in {:.1f} s", values["stage"], values.get("tokens", 0), values["seconds"])
        elif event in ("warning", "retry"):
            log.info("{}: {}", event, values)

    report.message("Writing the music")
    report.progress(0.05)
    models["lm"].run_stages({"options": options}, emit)
    state = found["state"]
    if state.get("abc"):
        log.info("score:\n{}", state["abc"])

    # The audio model over the whole song, then the decoder.
    report.message("Playing it")
    report.progress(0.72)
    latent, info = models["dit"].generate(
        state["music_tokens"],
        state["condition"],
        seed=options["seed"],
        steps=options["steps"],
        sampler=options["sampler"],
    )
    log.info("audio model: {} frames, {} passes in {:.1f} s", info["frames"], info["nfe"], info["seconds"])
    report.progress(0.9)
    audio = models["decoder"].decode(latent).cpu().numpy()
    log.info("at most {:.1f} GB of the card", torch.cuda.max_memory_allocated() / 1e9)
    name = "ace-music-%d.wav" % options["seed"]
    write_wav(audio, os.path.join(str(out), name))
    return {"kind": "audio", "files": [name], "seed": options["seed"]}
