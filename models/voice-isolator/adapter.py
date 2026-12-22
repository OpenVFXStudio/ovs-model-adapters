# Copyright 2026 Inworld AI (the network: its layers, their names and order, and the numbers it was made with)
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
#
# Changed: written anew and shorter from src/inworld/voice_isolation/{model,scan}.py of
# https://github.com/inworld-ai/voice-isolator (version 1.5.0, commit 81e8779bb541a3028679caeaa9008ae086d0cc87),
# only what speech needs in one go. Left out: streaming,
# singing (the vocals branch and its stereo exchange), the Triton, Metal, C and mamba-ssm kernels, training.
#
# The makers' NOTICE, as far as it is about what this file uses:
#   Inworld Voice Isolator
#   Copyright 2026 Inworld AI
#
#   The model weights were trained on Inworld's first-party data, including data
#   purchased from vendors under private terms, and on these third-party datasets:
#
#   - VocalSet — CC BY 4.0, https://zenodo.org/records/1442513
#   - IndicVoices-R — CC BY 4.0,
#     https://huggingface.co/datasets/ai4bharat/indicvoices_r
#   - VCTK — ODC-By 1.0, https://datashare.ed.ac.uk/handle/10283/2119
"""Inworld Voice Isolator v1.5 for OVS's Remove noise (capability clean-sound).

In: a WAV of 48 000 Hz, two channels, 32-bit float. Out: the same, as long to the sample, every sample in its place.
The network is made for one channel: left and right are cleaned each by itself, once when they are the same.
"""
import json
import math
import os
import struct
import time

import torch
import torch.nn.functional as F
from torch import nn

REPO = "inworld/voice-isolator-v1.5"
FILE = "denoiser.safetensors"
RATE = 48000
POLICIES = {"main voice": 0, "everyone": 1}  # the rows of policy_embedding: "foreground", "both"
SINGING = ("vocals_", "accompaniment_", "stereo_")  # parts of the file that speech does not use
# The scan prepares its factors for a few steps at once, never more bytes than this.
AT_ONCE = 1 << 28
_STATE = {}


# ---- the network ----

def band_edges(plan, n_fft, rate):
    """[start, end) of the bins of every band; together they are all bins once."""
    bins, hz, edges, start = n_fft // 2 + 1, rate / n_fft, [], 0
    for wide, upto in plan:
        wide, upto = max(1, round(wide / hz)), min(bins, round(upto / hz))
        while start < upto:
            end = min(start + wide, upto)
            edges.append((start, end))
            start = end
    if start < bins:
        edges.append((start, bins))
    return edges


def without_itself(out, value):
    """Each token's attention without the part along its own value ("exclusive" self attention)."""
    o, v = out.float(), value.float()
    k = (o * v).sum(-1, keepdim=True) / (v * v).sum(-1, keepdim=True).clamp_min(1e-6)
    return (o - k * v).to(out.dtype)


def rotate(x):
    """Rotary positions on [rows, heads, frames, size]."""
    half = x.shape[-1] // 2
    inv = 10000.0 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angle = torch.outer(torch.arange(x.shape[-2], device=x.device, dtype=torch.float32), inv)
    c, s = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., :half], x[..., half:]
    return torch.cat((a * c - b * s, a * s + b * c), -1)


def heads_of(qkv, heads):
    rows, n, wide = qkv.shape
    return qkv.view(rows, n, 3, heads, wide // 3 // heads).permute(2, 0, 3, 1, 4).unbind(0)


class TimeAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        q, k, v = heads_of(self.qkv(x), self.heads)
        y = without_itself(F.scaled_dot_product_attention(rotate(q), rotate(k), v), v)
        return self.proj(y.transpose(1, 2).reshape(x.shape))


class TimeBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = TimeAttention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Identity(), nn.Linear(4 * width, width))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class BandBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.linear1 = nn.Linear(width, 4 * width)
        self.linear2 = nn.Linear(4 * width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x):
        a = self.self_attn
        q, k, v = heads_of(F.linear(self.norm1(x), a.in_proj_weight, a.in_proj_bias), a.num_heads)
        x = x + a.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape))
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class Attention(nn.Module):
    """Along time within every band, then across the bands of every frame. Tokens [1, bands, frames, width]."""

    def __init__(self, c):
        super().__init__()
        self.time_transformer = TimeBlock(c["width"], c["num_heads"])
        self.band_transformer = BandBlock(c["width"], c["num_heads"])

    def forward(self, x):
        x = self.time_transformer(x[0])
        return self.band_transformer(x.transpose(0, 1)).transpose(0, 1)[None]


def scan(u, delta, a, b, c, d, z):
    """h_t = exp(delta_t a) h_{t-1} + delta_t b_t u_t;  y_t = (c_t . h_t + d u_t) silu(z_t). In float32.

    u, delta, z [rows, steps, channels]; b, c [rows, steps, states]; a [channels, states]; d [channels].
    """
    u, delta, b, c = u.float(), delta.float(), b.float(), c.float()
    h = u.new_zeros(u.shape[0], u.shape[2], a.shape[1])
    y = torch.empty_like(u)
    some = max(1, min(64, AT_ONCE // (h.numel() * 4)))
    for first in range(0, u.shape[1], some):
        part = slice(first, first + some)
        step = delta[:, part]
        decay = torch.exp(step[..., None] * a)
        driven = (step * u[:, part])[..., None] * b[:, part, None]
        for t in range(step.shape[1]):
            h.mul_(decay[:, t]).add_(driven[:, t])
            y[:, first + t] = torch.einsum("rcs,rs->rc", h, c[:, first + t])
    return (y + u * d) * F.silu(z.float())


class Mamba(nn.Module):
    def __init__(self, c):
        super().__init__()
        width, inner = c["width"], c["mamba_expand"] * c["width"]
        self.states, self.rank = c["mamba_state"], math.ceil(width / 16)
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        self.conv1d = nn.Conv1d(inner, inner, c["mamba_conv"], groups=inner, padding=c["mamba_conv"] - 1)
        self.x_proj = nn.Linear(inner, self.rank + 2 * self.states, bias=False)
        self.dt_proj = nn.Linear(self.rank, inner)
        self.A_log = nn.Parameter(torch.zeros(inner, self.states))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, width, bias=False)

    def forward(self, x):
        u, z = self.in_proj(x).chunk(2, -1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[..., :x.shape[1]]).transpose(1, 2)
        dt, b, c = self.x_proj(u).split([self.rank, self.states, self.states], -1)
        delta = F.softplus(F.linear(dt, self.dt_proj.weight).float() + self.dt_proj.bias.float())
        y = scan(u, delta, -torch.exp(self.A_log.float()), b, c, self.D.float(), z)
        return self.out_proj(y.to(x.dtype))


class BothWays(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.forward_blocks = Mamba(c)
        self.backward_blocks = Mamba(c)
        self.output_proj = nn.Linear(2 * c["width"], c["width"])
        self.norm = nn.LayerNorm(c["width"])

    def forward(self, x):
        on, back = self.forward_blocks(x), self.backward_blocks(x.flip(1)).flip(1)
        return self.norm(self.output_proj(torch.cat((on + x, back + x), -1)))


class StateSpace(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.time_mamba = BothWays(c)
        self.freq_mamba = BothWays(c)

    def forward(self, x):
        x = x[0]
        x = (x + self.time_mamba(x)).transpose(0, 1)
        return (x + self.freq_mamba(x)).transpose(0, 1)[None]


class Decoder(nn.Module):
    """A complex mask and a rest for every bin of every band: [1, bins, frames, 4]."""

    def __init__(self, width, edges):
        super().__init__()
        self.condition = nn.Linear(2, 2 * width)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 4 * (b - a)))
            for a, b in edges)

    def forward(self, x):
        scale, shift = self.condition(x.new_tensor([1.0, 0.0])).chunk(2, -1)
        x = x * (1 + scale) + shift
        return torch.cat([head(x[:, i]).float().unflatten(-1, (-1, 4)) for i, head in enumerate(self.heads)],
                         2).transpose(1, 2)


class Network(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, width = c, c["width"]
        self.edges = band_edges(c["band_plan"], c["n_fft"], c["sample_rate"])
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(2 * (b - a)), nn.Linear(2 * (b - a), width)) for a, b in self.edges)
        self.band_embedding = nn.Parameter(torch.zeros(len(self.edges), width))
        self.blocks = nn.ModuleList({"transformer": Attention, "mamba": StateSpace}[k](c) for k in c["block_types"])
        self.denoise_decoder = Decoder(width, self.edges)
        self.policy_embedding = nn.Embedding(2, width)

    def forward(self, sound, policy, precise):
        """The voice in `sound` [samples], as long; `precise`: float32 all through."""
        c, n = self.c, sound.shape[-1]
        window = torch.hann_window(c["n_fft"], device=sound.device)
        how = dict(n_fft=c["n_fft"], hop_length=c["hop_length"], window=window, center=True)
        pad = "reflect" if n > c["n_fft"] // 2 else "constant"
        spectrum = torch.stft(sound[None], pad_mode=pad, return_complex=True, **how)
        with torch.autocast(sound.device.type, dtype=torch.bfloat16, enabled=not precise):
            parts = torch.view_as_real(spectrum).transpose(1, 2)
            x = torch.stack([e(parts[:, :, a:b].flatten(2)) for (a, b), e in zip(self.edges, self.encoders)], 1)
            x = x + self.band_embedding[None, :, None] + self.policy_embedding.weight[policy]
            for block in self.blocks:
                x = block(x)
            raw = self.denoise_decoder(x).float()
        mask = torch.view_as_complex((2 * torch.tanh(raw[..., :2])).contiguous())
        rest = torch.tanh(raw[..., 2:])
        rest = rest / torch.linalg.vector_norm(rest, dim=-1, keepdim=True).clamp(min=1)
        rest = rest * (c["correction_bound"] * spectrum.abs()[..., None])
        change = spectrum * mask + torch.view_as_complex(rest.contiguous())
        return sound + torch.istft(change, length=n, **how)[0]


def windows(n, long, over):
    """Where each window of `long` samples begins, `over` shared with the next; the last one ends where the sound does."""
    return [0] if n <= long else [*range(0, n - long, long - over), n - long]


def isolate(net, sound, policy, precise, step):
    """`sound` [samples] of any length, window by window, faded into each other; `step()` after every window."""
    n, long, over = sound.shape[-1], int(net.c["chunk_seconds"] * RATE), int(net.c["overlap_seconds"] * RATE)
    if n <= long:
        y = net(sound, policy, precise)
        step()
        return y
    y, starts = torch.zeros_like(sound), windows(n, long, over)
    for i, at in enumerate(starts):
        part = net(sound[at:at + long], policy, precise)
        # Only the seam with the window before it is shared: what lies ahead of the seam is that one's alone.
        seam = starts[i - 1] + long - over if i else at
        if i:
            up = torch.linspace(0, 1, over, device=y.device)
            y[seam:seam + over] = y[seam:seam + over] * (1 - up) + part[seam - at:seam - at + over] * up
            y[seam + over:at + long] = part[seam - at + over:]
        else:
            y[:long] = part
        step()
    return y


# ---- the sound file ----

def read_wav(path):
    """The samples of a 48 000 Hz, two channel, 32-bit float WAV: [2, samples]."""
    with open(path, "rb") as f:
        b = bytearray(f.read())
    if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError("the sound given is not a WAV file")
    at, shape = 12, None
    while at + 8 <= len(b):
        name, size = b[at:at + 4], struct.unpack("<I", b[at + 4:at + 8])[0]
        if name == b"fmt ":
            shape = (*struct.unpack("<HI", b[at + 10:at + 16]), *struct.unpack("<H", b[at + 22:at + 24]))
        elif name == b"data":
            if shape != (2, RATE, 32):
                raise ValueError("the sound given is %s, not 2 channels at %d Hz in 32-bit float" % (shape, RATE))
            many = min(size, len(b) - at - 8) // 8
            if not many:
                break
            return torch.frombuffer(b, dtype=torch.float32, count=2 * many, offset=at + 8).view(-1, 2).T.contiguous()
        at += 8 + size + size % 2
    raise ValueError("the sound given has no samples")


def write_wav(path, x):
    data = bytearray(4 * x.numel())
    torch.frombuffer(data, dtype=torch.float32).copy_(x.T.reshape(-1))
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " +
                struct.pack("<IHHIIHH", 16, 3, 2, RATE, RATE * 8, 8, 32) + b"data" + struct.pack("<I", len(data)))
        f.write(data)


# ---- the run ----

def build(config, weights, device):
    """The network of a file's own description, its weights in place: every one it needs, and none it does not know."""
    want = dict(causal=False, dual_mode=False, exclusive_axes="time", exclusive_self_attention=True, sample_rate=RATE,
                voice_policy_knob=True)
    off = {k: config.get(k) for k, v in want.items() if config.get(k) != v}
    if off:
        raise ValueError("these are not the weights this adapter is made for: %s" % off)
    with torch.device("meta"):
        net = Network(config)
    net.load_state_dict({k: v for k, v in weights.items() if not k.startswith(SINGING)}, strict=True, assign=True)
    return net.to(device).train(False).requires_grad_(False)


def load():
    if "net" not in _STATE:
        from safetensors import safe_open

        from ovs_engine.util import model_dir
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with safe_open(os.path.join(str(model_dir(REPO)), FILE), "pt", device=device) as f:
            config = json.loads(f.metadata()["config"])
            weights = {k: f.get_tensor(k) for k in f.keys() if not k.startswith(SINGING)}
        _STATE["net"] = build(config, weights, device)
    return _STATE["net"]


@torch.inference_mode()
def generate(inputs, out, report):
    given = read_wav(inputs["audio"]["path"])
    policy = POLICIES[inputs.get("keep") or "everyone"]
    net = load()
    device = net.band_embedding.device
    began = time.time()
    n = given.shape[1]
    # The makers run it in bfloat16 on a graphics card and in float32 elsewhere.
    precise = device.type != "cuda" or not torch.cuda.is_bf16_supported()
    sides = [given[0]] if torch.equal(given[0], given[1]) else [given[0], given[1]]
    c = net.c
    total = len(sides) * len(windows(n, int(c["chunk_seconds"] * RATE), int(c["overlap_seconds"] * RATE)))
    done = 0

    def step():
        nonlocal done
        done += 1
        report.progress(done / total)

    made = [isolate(net, s.to(device), policy, precise, step).cpu() if s.abs().max() > 0 else s for s in sides]
    write_wav(os.path.join(out, "clean.wav"), torch.stack((made[0], made[-1])))
    print("[voice-isolator] %.1f s of sound in %.1f s on %s" % (n / RATE, time.time() - began, device))
    return {"kind": "audio", "files": ["clean.wav"]}
