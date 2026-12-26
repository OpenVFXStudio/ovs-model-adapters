# The part between the two lines "the makers' code" is from MOSS-SoundEffect v2's own package: Copyright of its makers,
# https://github.com/OpenMOSS/MOSS-TTS
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
#
# Changed: taken from `moss_soundeffect_v2` (commit 6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0), only what making a sound
# needs: the audio model, the decoder of its sound codec, the cleaning of the text. Left out: diffusers and audiotools,
# torch.compile and Triton, the pictures and videos of the pipeline it grew from, the encoder, training. The steps of
# their pipeline are written anew in `generate`, and the text is cleaned without the package ftfy; the layers they run in
# bfloat16 are kept in it, so they take half the room.
"""MOSS-SoundEffect v2 for OVS: a sound effect or ambience of up to 30 seconds from a description.

Model card: https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0. The card's settings: 100 steps, guidance 4,
shift 5. It always works on 30 seconds, and the asked length is cut from the start.
"""
import json
import os
import time
import wave
import html
import math
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import unicodedata
from einops import rearrange
from torch.nn import RMSNorm
from torch.nn.utils import weight_norm
from typing import Tuple

from ovs_engine.util import device, model_dir

REPO = "OpenMOSS-Team/MOSS-SoundEffect-v2.0"
RATE, FULL, HOP = 48000, 30, 960  # samples a second, seconds it works on, samples in one step of the codec
TOKENS = 512
_STATE = {}


# ==== the makers' code ====

# ---- moss_soundeffect_v2/diffsynth/models/dac_vae.py ----

def WNConv1d(*args, **kwargs):
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs):
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


def snake(x, alpha):
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    x = x.reshape(shape)
    return x


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        # print(f"{x.shape = } {x.device = } {x.dtype = }")
        # print(f"{self.alpha.shape = } {self.alpha.device = } {self.alpha.dtype = }")
        return snake(x, self.alpha)


class ResidualUnit(nn.Module):
    def __init__(self, dim: int = 16, dilation: int = 1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            WNConv1d(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            WNConv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class DecoderBlock(nn.Module):
    def __init__(self, input_dim: int = 16, output_dim: int = 8, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(input_dim),
            WNConvTranspose1d(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
                output_padding=stride % 2,
            ),
            ResidualUnit(output_dim, dilation=1),
            ResidualUnit(output_dim, dilation=3),
            ResidualUnit(output_dim, dilation=9),
        )

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    def __init__(
        self,
        input_channel,
        channels,
        rates,
        d_out: int = 1,
    ):
        super().__init__()

        # Add first conv layer
        layers = [WNConv1d(input_channel, channels, kernel_size=7, padding=3)]

        # Add upsampling + MRF blocks
        for i, stride in enumerate(rates):
            input_dim = channels // 2**i
            output_dim = channels // 2 ** (i + 1)
            layers += [DecoderBlock(input_dim, output_dim, stride)]

        # Add final conv layer
        layers += [
            Snake1d(output_dim),
            WNConv1d(output_dim, d_out, kernel_size=7, padding=3),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


# ---- moss_soundeffect_v2/diffsynth/models/wan_video_dit.py ----

def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int):
    q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
    k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
    v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
    x = F.scaled_dot_product_attention(q, k, v)
    x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (x * (1 + scale) + shift)


def rope_apply(x, freqs, num_heads):
    # Real-valued RoPE: mathematically equivalent to the complex64 / float64
    # formulation, but avoids torch.view_as_complex and float64 casts so the
    # whole forward stays inside a single CUDA Graph under torch.compile.
    out_dtype = x.dtype
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x = x.float().reshape(*x.shape[:-1], -1, 2)            # [b, s, n, d/2, 2]
    x_even, x_odd = x[..., 0], x[..., 1]
    cos = freqs.real.to(x_even.dtype)
    sin = freqs.imag.to(x_even.dtype)
    x_out = torch.stack(
        (x_even * cos - x_odd * sin, x_even * sin + x_odd * cos),
        dim=-1,
    ).flatten(2)                                            # [b, s, n*d]
    return x_out.to(out_dtype)


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return x


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

    def forward(self, x, freqs):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        x = self.attn(q, k, v)
        return self.o(x)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(y))
        v = self.v(y)
        x = self.attn(q, k, v)
        return self.o(x)


class GateModule(nn.Module):
    def __init__(self,):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual


class DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(dim, num_heads, eps)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(
            approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

    def forward(self, x, context, t_mod, freqs):
        # msa: multi-head self-attention  mlp: multi-layer perceptron
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=1)
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x = self.gate(x, gate_msa, self.self_attn(input_x, freqs))
        x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
        return x


# ---- moss_soundeffect_v2/diffsynth/models/wan_audio_dit.py ----

def sinusoidal_embedding_1d(dim, position):
    where, position = position.device, position.cpu()  # not every card counts in float64
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(where, position.dtype)


def precompute_freqs_cis_1d(dim: int, end: int = 16384, theta: float = 10000.0):
    f_freqs_cis = precompute_freqs_cis(dim, end, theta)
    return f_freqs_cis.chunk(3, dim=-1)


def precompute_freqs_cis(dim: int, end: int = 16384, theta: float = 10000.0, s: float = 1.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].double() / dim))
    pos = torch.arange(end, dtype=torch.float64, device=freqs.device) * s
    freqs = torch.outer(pos, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(1)).chunk(2, dim=1)
        x = (self.head(self.norm(x) * (1 + scale) + shift))
        return x


class WanAudioModel(nn.Module):

    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
    ):
        super().__init__()
        self.dim = dim
        self.freq_dim = freq_dim
        self.patch_size = patch_size
        self.patch_embedding = nn.Conv1d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlock(dim, num_heads, ffn_dim, eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads
        freqs = precompute_freqs_cis_1d(head_dim)
        # Register RoPE freqs as buffers so model.to(device) / accelerate move
        # them with the model, and so forward / torch.compile graphs do not
        # mutate Python attributes mid-trace.
        self.register_buffer("freqs_cis_0", freqs[0], persistent=False)
        self.register_buffer("freqs_cis_1", freqs[1], persistent=False)
        self.register_buffer("freqs_cis_2", freqs[2], persistent=False)


    @property
    def freqs(self):
        # Backwards-compatible accessor: external code can still use self.freqs[i].
        return (self.freqs_cis_0, self.freqs_cis_1, self.freqs_cis_2)

    def patchify(self, x: torch.Tensor):
        x = self.patch_embedding(x)
        grid_size = x.shape[2:]
        x = rearrange(x, 'b c f -> b f c').contiguous()
        return x, grid_size  # x, grid_size: (f)

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b f (p c) -> b c (f p)',
            f=grid_size[0],
            p=self.patch_size[0]
        )

    def forward(self,
                x: torch.Tensor,
                timestep: torch.Tensor,
                context: torch.Tensor,
                ):
        # The two time embeddings in full precision, as the makers' pipeline does.
        with torch.autocast(x.device.type, enabled=False):
            t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
            t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        x, (f, ) = self.patchify(x)

        freqs = torch.cat([
            self.freqs[0][:f].view(f, -1).expand(f, -1),
            self.freqs[1][:f].view(f, -1).expand(f, -1),
            self.freqs[2][:f].view(f, -1).expand(f, -1),
        ], dim=-1).reshape(f, 1, -1)

        for block in self.blocks:
            x = block(x, context, t_mod, freqs)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, ))
        return x


# ---- moss_soundeffect_v2/diffsynth/prompters/wan_prompter.py ----

def basic_clean(text):
    text = unicodedata.normalize("NFC", text).translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"'})
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


# ---- moss_soundeffect_v2/diffsynth/pipelines/wan_audio.py ----

_HF_DIT_BLOCK_RENAME = {
    "attn1.norm_k.weight": "self_attn.norm_k.weight",
    "attn1.norm_q.weight": "self_attn.norm_q.weight",
    "attn1.to_k.bias": "self_attn.k.bias",
    "attn1.to_k.weight": "self_attn.k.weight",
    "attn1.to_out.0.bias": "self_attn.o.bias",
    "attn1.to_out.0.weight": "self_attn.o.weight",
    "attn1.to_q.bias": "self_attn.q.bias",
    "attn1.to_q.weight": "self_attn.q.weight",
    "attn1.to_v.bias": "self_attn.v.bias",
    "attn1.to_v.weight": "self_attn.v.weight",
    "attn2.norm_k.weight": "cross_attn.norm_k.weight",
    "attn2.norm_q.weight": "cross_attn.norm_q.weight",
    "attn2.to_k.bias": "cross_attn.k.bias",
    "attn2.to_k.weight": "cross_attn.k.weight",
    "attn2.to_out.0.bias": "cross_attn.o.bias",
    "attn2.to_out.0.weight": "cross_attn.o.weight",
    "attn2.to_q.bias": "cross_attn.q.bias",
    "attn2.to_q.weight": "cross_attn.q.weight",
    "attn2.to_v.bias": "cross_attn.v.bias",
    "attn2.to_v.weight": "cross_attn.v.weight",
    "ffn.net.0.proj.bias": "ffn.0.bias",
    "ffn.net.0.proj.weight": "ffn.0.weight",
    "ffn.net.2.bias": "ffn.2.bias",
    "ffn.net.2.weight": "ffn.2.weight",
    "norm2.bias": "norm3.bias",
    "norm2.weight": "norm3.weight",
    "scale_shift_table": "modulation",
}


_HF_DIT_GLOBAL_RENAME = {
    "condition_embedder.text_embedder.linear_1.bias": "text_embedding.0.bias",
    "condition_embedder.text_embedder.linear_1.weight": "text_embedding.0.weight",
    "condition_embedder.text_embedder.linear_2.bias": "text_embedding.2.bias",
    "condition_embedder.text_embedder.linear_2.weight": "text_embedding.2.weight",
    "condition_embedder.time_embedder.linear_1.bias": "time_embedding.0.bias",
    "condition_embedder.time_embedder.linear_1.weight": "time_embedding.0.weight",
    "condition_embedder.time_embedder.linear_2.bias": "time_embedding.2.bias",
    "condition_embedder.time_embedder.linear_2.weight": "time_embedding.2.weight",
    "condition_embedder.time_proj.bias": "time_projection.1.bias",
    "condition_embedder.time_proj.weight": "time_projection.1.weight",
    "scale_shift_table": "head.modulation",
    "proj_out.bias": "head.head.bias",
    "proj_out.weight": "head.head.weight",
    "patch_embedding.bias": "patch_embedding.bias",
    "patch_embedding.weight": "patch_embedding.weight",
}


def _convert_hf_dit_state_dict(state_dict: dict) -> dict:
    out = {}
    for key, param in state_dict.items():
        if key in _HF_DIT_GLOBAL_RENAME:
            out[_HF_DIT_GLOBAL_RENAME[key]] = param
        elif key.startswith("blocks."):
            parts = key.split(".", 2)
            block_idx, suffix = parts[1], parts[2]
            if suffix in _HF_DIT_BLOCK_RENAME:
                out[f"blocks.{block_idx}.{_HF_DIT_BLOCK_RENAME[suffix]}"] = param
            else:
                out[key] = param
        else:
            out[key] = param
    return out


# ==== the makers' code ends ====


class SoundDecoder(nn.Module):
    """The half of the makers' codec that turns latents into sound."""

    def __init__(self, kwargs):
        super().__init__()
        size = kwargs["latent_dim"]
        self.post_quant_conv = nn.Conv1d(size, size, 1)
        self.decoder = Decoder(size, kwargs["decoder_dim"], kwargs["decoder_rates"])

    def forward(self, z):
        return self.decoder(self.post_quant_conv(z))


def load(report):
    if not _STATE:
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        report.message("Loading MOSS-SoundEffect v2")
        started, root, place = time.time(), model_dir(REPO), device()
        tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
        reader = AutoModel.from_pretrained(root / "text_encoder", dtype=torch.bfloat16).to(place)

        config = json.loads((root / "transformer" / "config.json").read_text(encoding="utf-8"))
        names = "dim in_dim ffn_dim out_dim text_dim freq_dim eps patch_size num_heads num_layers".split()
        with torch.device("meta"):
            model = WanAudioModel(**{n: config[n] for n in names})
        # The turns of the positions are worked out, not in the weights.
        for i, turns in enumerate(precompute_freqs_cis_1d(config["dim"] // config["num_heads"])):
            model.register_buffer("freqs_cis_%d" % i, turns.to(torch.complex64), persistent=False)
        weights = _convert_hf_dit_state_dict(load_file(root / "transformer" / "diffusion_pytorch_model.safetensors"))
        model.load_state_dict(weights, assign=True)
        for part in (model.patch_embedding, model.text_embedding, model.head.head, *model.blocks.modules()):
            if isinstance(part, (nn.Linear, nn.Conv1d, nn.Sequential)):
                part.to(torch.bfloat16)
        model.to(place)

        file = torch.load(root / "vae" / "vae_128d_48k.pth", map_location="cpu", weights_only=True, mmap=True)
        decoder = SoundDecoder(file["metadata"]["kwargs"])
        decoder.load_state_dict({n: w for n, w in file["state_dict"].items() if n.startswith(("decoder.", "post_quant"))})
        decoder.to(place)
        for part in (reader, model, decoder):
            part.train(False).requires_grad_(False)
        _STATE.update(tokenizer=tokenizer, reader=reader, model=model, decoder=decoder, place=place)
        print("[moss-sfx] loaded in %.1f s" % (time.time() - started))
    return _STATE


def read(text):
    """What the text encoder makes of a text: 512 rows, those after its end empty."""
    s = _STATE
    text = whitespace_clean(basic_clean(text))
    given = s["tokenizer"]([text], return_tensors="pt", padding="max_length", truncation=True, max_length=TOKENS)
    ids, mask = given.input_ids.to(s["place"]), given.attention_mask.to(s["place"])
    rows = s["reader"](input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    rows[0, int(mask.sum()):] = 0
    return rows


@torch.inference_mode()
def generate(inputs, out, report):
    prompt = str(inputs.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt (the sound to make) is required")
    seconds = round(max(1.0, min(float(FULL), float(inputs.get("duration") or 5))), 1)
    steps = int(inputs.get("steps") or 100)
    guidance, shift = 4.0, 5.0
    seed = int(inputs.get("seed") or 0)

    s = load(report)
    place = s["place"]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    report.message("Making the sound")
    # From 1 (only noise) to 0 (only sound), slower at the start.
    noise = torch.linspace(1.0, 0.0, steps + 1)
    noise = shift * noise / (1 + (shift - 1) * noise)
    sound = torch.randn((1, 128, RATE * FULL // HOP), generator=torch.Generator("cpu").manual_seed(seed))
    sound = sound.to(torch.bfloat16).to(place)
    with torch.autocast(torch.device(place).type, dtype=torch.bfloat16):
        asked, nothing = read("%s duration: %.1fs" % (prompt, seconds)), read("")
        for i in range(steps):
            report.progress(0.05 + 0.85 * i / steps)
            now = (noise[i : i + 1] * 1000).to(place)
            with_text = s["model"](sound, now, asked).float()
            without = s["model"](sound, now, nothing).float()
            sound = sound + (without + guidance * (with_text - without)) * (noise[i + 1] - noise[i])
    samples = s["decoder"](sound.float())[0, 0, : int(RATE * seconds)].float().cpu().numpy()

    name = "moss-sfx-%d.wav" % seed
    with wave.open(os.path.join(str(out), name), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((samples.clip(-1, 1) * 32767).round().astype("<i2").tobytes())
    print("[moss-sfx] %.1f s of sound in %.1f s, %d steps" % (seconds, time.time() - started, steps))
    if torch.cuda.is_available():
        print("[moss-sfx] at most %.1f GB of the card" % (torch.cuda.max_memory_allocated() / 1e9))
    return {"kind": "audio", "files": [name], "seed": seed}
