# The part between the two lines "the makers' code" is from Fish Audio's own code: Copyright © 39 AI, INC.,
# https://github.com/fishaudio/fish-speech
#
# These Fish Audio Materials are licensed under the Fish Audio Community License, Version 1.0. Copyright © 39 AI, INC.
# All Rights Reserved. The licence is in the file LICENSE beside this one.
#
# Changed: taken from `fish_speech` (commit 0f8a12e8a651062fdee9c33a894bdccd3a8513f1), only what speaking with Drama 3
# needs. The routed experts are read from the int4 weights and stay packed on the card, in place of the FP8 kernel, which
# needs Triton. Left out: more than one card, S2-Pro, the server, training. In the codec the weight norm is folded when
# the file is read, its codebooks are written anew, and masks nobody reads are gone. The head keeps only
# the tokens that can be spoken, and a prompt holds at most 4096 rows. Loading and the loop over the parts of a text are
# ours.
"""Fish Audio Drama 3 (int4) for OVS: acted speech in more than 80 languages, in the voice of a clip. Built with Fish Audio.

Weights: https://huggingface.co/fishaudio/drama-3-int4, or in fewer bits https://huggingface.co/LattifAI/Drama-3-GGUF
"""
import json
import os
import re
import subprocess
import time
import wave
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import typing as tp
from collections import deque
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import fields
from tokenizers import Tokenizer
from torch import Tensor
from torch.types import Device
from typing import Any
from typing import List
from typing import Literal
from typing import Optional
from typing import Union
import numpy as np

from ovs_engine.util import build_settings, ffmpeg, model_dir

REPO = "fishaudio/drama-3-int4"
GGUF_REPO = "LattifAI/Drama-3-GGUF"  # the same network in fewer bits, for smaller cards
CARD = "cuda:0"
_STATE = {}


def told(rounds):
    """The rounds of the speaking loop, each shown to the person: how much is spoken so far."""
    report, part, parts = _STATE["report"], _STATE["part"], _STATE["parts"]
    for i in rounds:
        if i % 20 == 0:
            report.message("Speaking part %d of %d: %.0f s so far" % (part + 1, parts, i * 2048 / 44100))
        yield i


# ==== the makers' code ====

# ---- fish_speech/models/dac/modded_dac.py ----

@dataclass
class VQResult:
    z: torch.Tensor
    codes: torch.Tensor
    latents: torch.Tensor
    codebook_loss: torch.Tensor
    commitment_loss: torch.Tensor
    semantic_distill_z: torch.Tensor | None = None


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


def find_multiple(n: int, k: int) -> int:
    if n % k == 0:
        return n
    return n + k - (n % k)


@dataclass
class ModelArgs:
    block_size: int = 2048
    n_layer: int = 8
    n_head: int = 8
    dim: int = 512
    intermediate_size: int = 1536
    n_local_heads: int = -1
    head_dim: int = 64
    rope_base: float = 10000
    norm_eps: float = 1e-5
    dropout_rate: float = 0.1
    attn_dropout_rate: float = 0.1
    channels_first: bool = True  # to be compatible with conv1d input/output
    pos_embed_type: str = "rope"  # can be "rope" or "conformer"
    max_relative_position: int = 128  # for conformer-style relative position embedding
    window_size: int = 512  # for window limited attention

    def __post_init__(self):
        if self.n_local_heads == -1:
            self.n_local_heads = self.n_head
        if self.intermediate_size is None:
            hidden_dim = 4 * self.dim
            n_hidden = int(2 * hidden_dim / 3)
            self.intermediate_size = find_multiple(n_hidden, 256)
        assert self.pos_embed_type in [
            "rope",
            "conformer",
        ], "pos_embed_type must be either 'rope' or 'conformer'"


class Transformer(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.config = config

        self.layers = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layer)
        )
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)

        # Only compute RoPE frequencies if using RoPE
        if config.pos_embed_type == "rope":
            freqs_cis = precompute_freqs_cis(
                327680, self.config.head_dim, self.config.rope_base
            )
            self.register_buffer("freqs_cis", freqs_cis, persistent=False)
        else:
            self.register_buffer("freqs_cis", None)

        self.max_batch_size = -1
        self.max_seq_length = -1
        self.use_kv_cache = False

    def forward(
        self,
        x: Tensor,
        input_pos: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        if self.config.pos_embed_type == "rope":
            assert (
                self.freqs_cis is not None
            ), "RoPE frequencies must be initialized for RoPE positional embedding"
            # print("MAX", input_pos.max())
            freqs_cis = self.freqs_cis[input_pos]
        else:
            freqs_cis = None

        for i, layer in enumerate(self.layers):
            x = layer(x, input_pos, freqs_cis, mask)
        x = self.norm(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.attention = Attention(config)
        self.feed_forward = FeedForward(config)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.attention_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.attention_layer_scale = LayerScale(config.dim, inplace=True)
        self.ffn_layer_scale = LayerScale(config.dim, inplace=True)

    def forward(
        self,
        x: Tensor,
        input_pos: Tensor,
        freqs_cis: Tensor,
        mask: Tensor,
    ) -> Tensor:
        h = x + self.attention_layer_scale(
            self.attention(self.attention_norm(x), freqs_cis, mask, input_pos)
        )
        out = h + self.ffn_layer_scale(self.feed_forward(self.ffn_norm(h)))
        return out


class Attention(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        assert config.dim % config.n_head == 0

        total_head_dim = (config.n_head + 2 * config.n_local_heads) * config.head_dim
        # key, query, value projections for all heads, but in a batch
        self.wqkv = nn.Linear(config.dim, total_head_dim, bias=False)
        self.wo = nn.Linear(config.head_dim * config.n_head, config.dim, bias=False)
        self.kv_cache = None

        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.n_local_heads = config.n_local_heads
        self.dim = config.dim
        self.attn_dropout_rate = config.attn_dropout_rate
        self.pos_embed_type = config.pos_embed_type

        # Add relative position embedding for conformer-style
        if self.pos_embed_type == "conformer":
            self.max_relative_position = config.max_relative_position
            num_pos_embeddings = 2 * config.max_relative_position + 1
            self.rel_pos_embeddings = nn.Parameter(
                torch.zeros(num_pos_embeddings, self.head_dim)
            )
            nn.init.normal_(self.rel_pos_embeddings, mean=0.0, std=0.02)

    def _compute_conformer_pos_scores(self, q: Tensor, seqlen: int) -> Tensor:
        # q: [B, H, S, D]
        # Returns: [B, H, S, S]
        positions = torch.arange(seqlen, device=q.device)
        relative_positions = positions.unsqueeze(1) - positions.unsqueeze(0)  # [S, S]
        relative_positions = torch.clamp(
            relative_positions + self.max_relative_position,
            0,
            2 * self.max_relative_position,
        )
        rel_embeddings = self.rel_pos_embeddings[relative_positions]  # [S, S, D]

        # Compute attention scores with relative position embeddings
        q = q.transpose(1, 2)  # [B, S, H, D]
        rel_logits = torch.matmul(q, rel_embeddings.transpose(-2, -1))  # [B, S, H, S]
        rel_logits = rel_logits.transpose(1, 2)  # [B, H, S, S]
        return rel_logits

    def forward(
        self,
        x: Tensor,
        freqs_cis: Tensor,
        mask: Tensor,
        input_pos: Optional[Tensor] = None,
    ) -> Tensor:
        bsz, seqlen, _ = x.shape

        kv_size = self.n_local_heads * self.head_dim
        q, k, v = self.wqkv(x).split([kv_size, kv_size, kv_size], dim=-1)
        context_seqlen = seqlen

        q = q.view(bsz, seqlen, self.n_head, self.head_dim)
        k = k.view(bsz, context_seqlen, self.n_local_heads, self.head_dim)
        v = v.view(bsz, context_seqlen, self.n_local_heads, self.head_dim)

        if self.pos_embed_type == "rope":
            q = apply_rotary_emb(q, freqs_cis)
            k = apply_rotary_emb(k, freqs_cis)

        q, k, v = map(lambda x: x.transpose(1, 2), (q, k, v))

        if self.kv_cache is not None:
            k, v = self.kv_cache.update(input_pos, k, v)

        k = k.repeat_interleave(self.n_head // self.n_local_heads, dim=1)
        v = v.repeat_interleave(self.n_head // self.n_local_heads, dim=1)

        if self.pos_embed_type == "conformer":
            # Compute attention scores
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale

            # Add relative position embeddings for conformer-style
            rel_scores = self._compute_conformer_pos_scores(q, seqlen)
            scores = scores + rel_scores

            # Apply attention
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf"))

            attn = F.softmax(scores, dim=-1)
            if self.attn_dropout_rate > 0 and self.training:
                attn = F.dropout(attn, p=self.attn_dropout_rate)

            y = torch.matmul(attn, v)
        else:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_dropout_rate if self.training else 0.0,
                attn_mask=mask,
            )
            # is_causal=True)
        y = (
            y.transpose(1, 2)
            .contiguous()
            .view(bsz, seqlen, self.head_dim * self.n_head)
        )
        y = self.wo(y)
        return y


class FeedForward(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w3 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.dim, bias=False)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(self.dropout(F.silu(self.w1(x)) * self.w3(x)))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class LayerScale(nn.Module):
    def __init__(
        self,
        dim: int,
        init_values: Union[float, Tensor] = 1e-2,
        inplace: bool = False,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class WindowLimitedTransformer(Transformer):
    """
    Transformer with window limited attention, causal.
    """

    def __init__(
        self,
        config: ModelArgs,
        input_dim: int = 512,
        window_size: Optional[int] = None,
        causal: bool = True,
        look_ahead_conv: nn.Module = None,
    ):
        super().__init__(config)
        self.window_size = window_size
        self.causal = causal
        self.channels_first = config.channels_first
        self.look_ahead_conv = (
            look_ahead_conv if look_ahead_conv is not None else nn.Identity()
        )
        self.input_proj = (
            nn.Linear(input_dim, config.dim)
            if input_dim != config.dim
            else nn.Identity()
        )
        self.output_proj = (
            nn.Linear(config.dim, input_dim)
            if input_dim != config.dim
            else nn.Identity()
        )

    def make_window_limited_mask(
        self,
        max_length: int,
        x_lens: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Make mask to form window limited attention.
        """
        if self.causal:
            mask = torch.tril(torch.ones(max_length, max_length))
            row_indices = torch.arange(max_length).view(-1, 1)
            window_size = self.window_size or max_length
            valid_range = (row_indices - window_size + 1).clamp(min=0)
            column_indices = torch.arange(max_length)
            mask = (column_indices >= valid_range) & mask.bool()
        else:
            raise NotImplementedError
        mask = mask.bool()[None, None]
        return mask

    def make_mask(
        self,
        max_length: int,
        x_lens: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Make ordinary mask if window size is not specified.
        """
        if self.causal:
            mask = torch.tril(torch.ones(max_length, max_length))
        else:
            mask = torch.ones(max_length, max_length)
            mask = mask.bool()[None, None]
            for i, x_len in enumerate(x_lens):
                mask[:x_len, i] = 0
        mask = mask.bool()[None, None]
        return mask

    def forward(
        self,
        x: Tensor,
        x_lens: Optional[Tensor] = None,
    ) -> Tensor:
        if self.channels_first:
            x = x.transpose(1, 2)
        x = self.input_proj(x)  # (B, T, D)
        x = self.look_ahead_conv(x)
        input_pos = torch.arange(x.shape[1], device=x.device)
        # construct mask to form window limited attention
        max_length = x.shape[1]
        if self.window_size is not None:
            mask = self.make_window_limited_mask(max_length, x_lens)
        else:
            mask = self.make_mask(max_length, x_lens)
        mask = mask.to(x.device)
        x = super().forward(x, input_pos, mask)
        x = self.output_proj(x)  # (B, T, D)
        if self.channels_first:
            x = x.transpose(1, 2)
        return x


def precompute_freqs_cis(
    seq_len: int, n_elem: int, base: int = 10000, dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    freqs = 1.0 / (
        base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem)
    )
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1)
    return cache.to(dtype=dtype)


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    freqs_cis = freqs_cis.view(1, xshaped.size(1), 1, xshaped.size(3), 2)
    x_out2 = torch.stack(
        [
            xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
            xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
        ],
        -1,
    )

    x_out2 = x_out2.flatten(3)
    return x_out2.type_as(x)


def unpad1d(x: torch.Tensor, paddings: tp.Tuple[int, int]):
    """Remove padding from x, handling properly zero padding. Only for 1d!"""
    padding_left, padding_right = paddings
    assert padding_left >= 0 and padding_right >= 0, (padding_left, padding_right)
    assert (padding_left + padding_right) <= x.shape[-1]
    end = x.shape[-1] - padding_right
    return x[..., padding_left:end]


def get_extra_padding_for_conv1d(
    x: torch.Tensor, kernel_size: int, stride: int, padding_total: int = 0
) -> int:
    """See `pad_for_conv1d`."""
    length = x.shape[-1]
    n_frames = (length - kernel_size + padding_total) / stride + 1
    ideal_length = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total)
    return ideal_length - length


def pad1d(
    x: torch.Tensor,
    paddings: tp.Tuple[int, int],
    mode: str = "zeros",
    value: float = 0.0,
):
    """Tiny wrapper around F.pad, just to allow for reflect padding on small input.
    If this is the case, we insert extra 0 padding to the right
    before the reflection happen.
    """
    length = x.shape[-1]
    padding_left, padding_right = paddings
    assert padding_left >= 0 and padding_right >= 0, (padding_left, padding_right)
    if mode == "reflect":
        max_pad = max(padding_left, padding_right)
        extra_pad = 0
        if length <= max_pad:
            extra_pad = max_pad - length + 1
            x = F.pad(x, (0, extra_pad))
        padded = F.pad(x, paddings, mode, value)
        end = padded.shape[-1] - extra_pad
        return padded[..., :end]
    else:
        return F.pad(x, paddings, mode, value)


class CausalConvNet(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation=1,
        stride=1,
        groups=1,
        padding=None,
    ):
        super(CausalConvNet, self).__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
        )
        self.stride = stride
        self.kernel_size = (kernel_size - 1) * dilation + 1
        self.dilation = dilation
        self.padding = self.kernel_size - self.stride

    def forward(self, x):
        pad = self.padding
        extra_padding = get_extra_padding_for_conv1d(
            x, self.kernel_size, self.stride, pad
        )
        x = pad1d(x, (pad, extra_padding), mode="constant", value=0)
        return self.conv(x).contiguous()


class CausalTransConvNet(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, dilation=1, stride=1, padding=None
    ):
        super(CausalTransConvNet, self).__init__()
        self.conv = nn.ConvTranspose1d(
            in_channels, out_channels, kernel_size, stride=stride, dilation=dilation
        )
        self.stride = stride
        self.kernel_size = kernel_size

    def forward(self, x):
        x = self.conv(x)
        pad = self.kernel_size - self.stride
        padding_right = math.ceil(pad)
        padding_left = pad - padding_right
        x = unpad1d(x, (padding_left, padding_right))
        return x.contiguous()


def CausalWNConv1d(*args, **kwargs):
    return CausalConvNet(*args, **kwargs)


def CausalWNConvTranspose1d(*args, **kwargs):
    return CausalTransConvNet(*args, **kwargs)


class ResidualUnit(nn.Module):
    def __init__(self, dim: int = 16, dilation: int = 1, causal: bool = False):
        super().__init__()
        conv_class = CausalWNConv1d
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            conv_class(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            conv_class(dim, dim, kernel_size=1),
        )
        self.causal = causal

    def forward(self, x):
        y = self.block(x)
        pad = x.shape[-1] - y.shape[-1]
        if pad > 0:
            if self.causal:
                x = x[..., :-pad]
            else:
                x = x[..., pad // 2 : -pad // 2]
        return x + y


class EncoderBlock(nn.Module):
    def __init__(
        self,
        dim: int = 16,
        stride: int = 1,
        causal: bool = False,
        n_t_layer: int = 0,
        transformer_general_config=None,
    ):
        super().__init__()
        conv_class = CausalWNConv1d
        transformer_module = (
            nn.Identity()
            if n_t_layer == 0
            else (
                WindowLimitedTransformer(
                    causal=causal,
                    input_dim=dim,
                    window_size=getattr(transformer_general_config, "window_size", 512),
                    config=transformer_general_config(
                        n_layer=n_t_layer,
                        n_head=dim // 64,
                        dim=dim,
                        intermediate_size=dim * 3,
                    ),
                )
            )
        )
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1, causal=causal),
            ResidualUnit(dim // 2, dilation=3, causal=causal),
            ResidualUnit(dim // 2, dilation=9, causal=causal),
            Snake1d(dim // 2),
            conv_class(
                dim // 2,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            transformer_module,
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        strides: list = [2, 4, 8, 8],
        d_latent: int = 64,
        n_transformer_layers: list = [0, 0, 4, 4],
        transformer_general_config: ModelArgs = None,
        causal: bool = False,
    ):
        super().__init__()
        conv_class = CausalWNConv1d
        # Create first convolution
        self.block = [conv_class(1, d_model, kernel_size=7, padding=3)]

        # Create EncoderBlocks that double channels as they downsample by `stride`
        for stride, n_t_layer in zip(strides, n_transformer_layers):
            d_model *= 2
            self.block += [
                EncoderBlock(
                    d_model,
                    stride=stride,
                    causal=causal,
                    n_t_layer=n_t_layer,
                    transformer_general_config=transformer_general_config,
                )
            ]

        # Create last convolution
        self.block += [
            Snake1d(d_model),
            conv_class(d_model, d_latent, kernel_size=3, padding=1),
        ]

        # Wrap black into nn.Sequential
        self.block = nn.Sequential(*self.block)
        self.enc_dim = d_model

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(
        self,
        input_dim: int = 16,
        output_dim: int = 8,
        stride: int = 1,
        causal: bool = False,
        n_t_layer: int = 0,
        transformer_general_config=None,
    ):
        super().__init__()
        conv_trans_class = CausalWNConvTranspose1d
        self.block = nn.Sequential(
            Snake1d(input_dim),
            conv_trans_class(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            ResidualUnit(output_dim, dilation=1, causal=causal),
            ResidualUnit(output_dim, dilation=3, causal=causal),
            ResidualUnit(output_dim, dilation=9, causal=causal),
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
        causal: bool = False,
        n_transformer_layers: list = [0, 0, 0, 0],
        transformer_general_config=None,
    ):
        super().__init__()
        conv_class = CausalWNConv1d
        # Add first conv layer
        layers = [conv_class(input_channel, channels, kernel_size=7, padding=3)]

        # Add upsampling + MRF blocks
        for i, (stride, n_t_layer) in enumerate(zip(rates, n_transformer_layers)):
            input_dim = channels // 2**i
            output_dim = channels // 2 ** (i + 1)
            layers += [
                DecoderBlock(
                    input_dim,
                    output_dim,
                    stride,
                    causal=causal,
                    n_t_layer=n_t_layer,
                    transformer_general_config=transformer_general_config,
                )
            ]

        # Add final conv layer
        layers += [
            Snake1d(output_dim),
            conv_class(output_dim, d_out, kernel_size=7, padding=3),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class DAC(nn.Module):
    def __init__(
        self,
        encoder_dim: int = 64,
        encoder_rates: List[int] = [2, 4, 8, 8],
        latent_dim: int = None,
        decoder_dim: int = 1536,
        decoder_rates: List[int] = [8, 8, 4, 2],
        quantizer: torch.nn.Module = None,
        sample_rate: int = 44100,
        causal: bool = True,
        encoder_transformer_layers: List[int] = [0, 0, 0, 0],
        decoder_transformer_layers: List[int] = [0, 0, 0, 0],
        overwrite_decoder: torch.nn.Module = None,
        transformer_general_config=None,
    ):
        super().__init__()

        self.encoder_dim = encoder_dim
        self.encoder_rates = encoder_rates
        self.decoder_dim = decoder_dim
        self.decoder_rates = decoder_rates
        self.sample_rate = sample_rate

        if latent_dim is None:
            latent_dim = encoder_dim * (2 ** len(encoder_rates))

        self.latent_dim = latent_dim

        self.hop_length = math.prod(encoder_rates)
        self.encoder = Encoder(
            encoder_dim,
            encoder_rates,
            latent_dim,
            causal=causal,
            n_transformer_layers=encoder_transformer_layers,
            transformer_general_config=transformer_general_config,
        )

        self.quantizer = quantizer

        if overwrite_decoder is not None:
            self.decoder = overwrite_decoder
        else:
            self.decoder = Decoder(
                latent_dim,
                decoder_dim,
                decoder_rates,
                causal=causal,
                n_transformer_layers=decoder_transformer_layers,
                transformer_general_config=transformer_general_config,
            )
        self.sample_rate = sample_rate
        self.frame_length = self.hop_length * 4

    def encode(
        self,
        audio_data: torch.Tensor,
        audio_lengths: torch.Tensor = None,
        n_quantizers: int = None,
        **kwargs,
    ):
        """Encode given audio data and return quantized latent codes

        Parameters
        ----------
        audio_data : Tensor[B x T]
            Audio data to encode
        n_quantizers : int, optional
            Number of quantizers to use, by default None
            If None, all quantizers are used.

        Returns
        -------
        dict
            A dictionary with the following keys:
            "z" : Tensor[B x D x T]
                Quantized continuous representation of input
            "codes" : Tensor[B x N x T]
                Codebook indices for each codebook
                (quantized discrete representation of input)
            "latents" : Tensor[B x N*D x T]
                Projected latents (continuous representation of input before quantization)
            "vq/commitment_loss" : Tensor[1]
                Commitment loss to train encoder to predict vectors closer to codebook
                entries
            "vq/codebook_loss" : Tensor[1]
                Codebook loss to update the codebook
            "length" : int
                Number of samples in input audio
        """
        # pad to multiple of self.frame_length
        if audio_data.ndim == 2:
            audio_data = audio_data.unsqueeze(1)
        length = audio_data.shape[-1]
        right_pad = math.ceil(length / self.frame_length) * self.frame_length - length
        audio_data = nn.functional.pad(audio_data, (0, right_pad))
        if audio_lengths is None:
            audio_lengths = torch.LongTensor([length + right_pad]).to(audio_data.device)

        z = self.encoder(audio_data)
        vq_results = self.quantizer(z, n_quantizers, **kwargs)
        indices = vq_results.codes
        indices_lens = torch.ceil(audio_lengths / self.frame_length).long()
        return indices, indices_lens


    def forward(
        self,
        audio_data: torch.Tensor,
        template: torch.Tensor = None,
        mask: torch.Tensor = None,
        sample_rate: int = None,
        n_quantizers: int = None,
        **kwargs,
    ):
        """Model forward pass

        Parameters
        ----------
        audio_data : Tensor[B x 1 x T]
            Audio data to encode
        sample_rate : int, optional
            Sample rate of audio data in Hz, by default None
            If None, defaults to `self.sample_rate`
        n_quantizers : int, optional
            Number of quantizers to use, by default None.
            If None, all quantizers are used.

        Returns
        -------
        dict
            A dictionary with the following keys:
            "z" : Tensor[B x D x T]
                Quantized continuous representation of input
            "codes" : Tensor[B x N x T]
                Codebook indices for each codebook
                (quantized discrete representation of input)
            "latents" : Tensor[B x N*D x T]
                Projected latents (continuous representation of input before quantization)
            "vq/commitment_loss" : Tensor[1]
                Commitment loss to train encoder to predict vectors closer to codebook
                entries
            "vq/codebook_loss" : Tensor[1]
                Codebook loss to update the codebook
            "length" : int
                Number of samples in input audio
            "audio" : Tensor[B x 1 x length]
                Decoded audio data.
        """
        length = audio_data.shape[-1]
        audio_data = self.preprocess(audio_data, sample_rate)
        vq_results = self.encode(audio_data, n_quantizers, **kwargs)
        z = vq_results[0] if isinstance(vq_results, tuple) else vq_results.z
        x = self.decode(z)
        return x[..., :length], vq_results


# ---- fish_speech/models/dac/rvq.py ----

class VectorQuantize(nn.Module):
    """One codebook of the Descript Audio Codec: nearest by angle, in a small space."""

    def __init__(self, input_dim: int, codebook_size: int, codebook_dim: int):
        super().__init__()
        self.in_proj = nn.Conv1d(input_dim, codebook_dim, 1)
        self.out_proj = nn.Conv1d(codebook_dim, input_dim, 1)
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    def forward(self, z):
        latents = self.in_proj(z)  # (B, d, T)
        book = F.normalize(self.codebook.weight)
        codes = (F.normalize(latents).mT @ book.T).argmax(-1)
        return self.decode(codes), codes, latents

    def decode(self, codes):
        return self.out_proj(self.codebook(codes).mT)


class ResidualVectorQuantize(nn.Module):
    """The codec's row of codebooks, each on what those before it left."""

    def __init__(
        self,
        input_dim: int,
        n_codebooks: int,
        codebook_size: int,
        codebook_dim: int,
        quantizer_dropout: float = 0.0,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.quantizers = nn.ModuleList(
            VectorQuantize(input_dim, codebook_size, codebook_dim)
            for _ in range(n_codebooks)
        )

    def forward(self, z, n_quantizers: int = None):
        total, codes, latents = 0, [], []
        for quantizer in self.quantizers[:n_quantizers]:
            z_q, found, latent = quantizer(z)
            total, z = total + z_q, z - z_q
            codes.append(found)
            latents.append(latent)
        return total, torch.stack(codes, 1), torch.cat(latents, 1), 0.0, 0.0

    def from_codes(self, codes):
        parts = [q.decode(codes[:, i]) for i, q in enumerate(self.quantizers)]
        return (sum(parts),)


class ConvNeXtBlock(nn.Module):
    r"""ConvNeXt Block. There are two equivalent implementations:
    (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> GELU -> 1x1 Conv; all in (N, C, H, W)
    (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> GELU -> Linear; Permute back
    We use (2) as we find it slightly faster in PyTorch
    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.0.
        kernel_size (int): Kernel size for depthwise conv. Default: 7.
        dilation (int): Dilation for depthwise conv. Default: 1.
    """  # noqa: E501

    def __init__(
        self,
        dim: int,
        layer_scale_init_value: float = 1e-6,
        mlp_ratio: float = 4.0,
        kernel_size: int = 7,
        dilation: int = 1,
    ):
        super().__init__()
        convnet_type = CausalConvNet
        self.dwconv = convnet_type(
            dim,
            dim,
            kernel_size=kernel_size,
            # padding=int(dilation * (kernel_size - 1) / 2),
            groups=dim,
            dilation=dilation,
        )  # depthwise conv
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(
            dim, int(mlp_ratio * dim)
        )  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(int(mlp_ratio * dim), dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )

    def forward(self, x, apply_residual: bool = True):
        input = x

        x = self.dwconv(x)
        x = x.permute(0, 2, 1)  # (N, C, L) -> (N, L, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)

        if self.gamma is not None:
            x = self.gamma * x

        x = x.permute(0, 2, 1)  # (N, L, C) -> (N, C, L)

        if apply_residual:
            x = input + x

        return x


class DownsampleResidualVectorQuantize(nn.Module):
    def __init__(
        self,
        input_dim: int = 1024,
        n_codebooks: int = 9,
        codebook_dim: int = 8,
        quantizer_dropout: float = 0.5,
        codebook_size: int = 1024,
        semantic_codebook_size: int = 4096,
        downsample_factor: tuple[int] = (2, 2),
        downsample_dims: tuple[int] | None = None,
        pre_module: nn.Module | None = None,
        post_module: nn.Module | None = None,
        semantic_predictor_module: nn.Module | None = None,
    ):
        super().__init__()

        if downsample_dims is None:
            downsample_dims = [input_dim for _ in range(len(downsample_factor))]

        all_dims = (input_dim,) + tuple(downsample_dims)

        self.semantic_quantizer = ResidualVectorQuantize(
            input_dim=input_dim,
            n_codebooks=1,
            codebook_size=semantic_codebook_size,
            codebook_dim=codebook_dim,
            quantizer_dropout=0.0,
        )

        self.quantizer = ResidualVectorQuantize(
            input_dim=input_dim,
            n_codebooks=n_codebooks,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim,
            quantizer_dropout=quantizer_dropout,
        )

        self.downsample_factor = downsample_factor
        self.downsample_dims = downsample_dims

        convnet_type = CausalConvNet
        transconvnet_type = CausalTransConvNet

        self.downsample = nn.Sequential(
            *[
                nn.Sequential(
                    convnet_type(
                        all_dims[idx],
                        all_dims[idx + 1],
                        kernel_size=factor,
                        stride=factor,
                    ),
                    ConvNeXtBlock(dim=all_dims[idx + 1]),
                )
                for idx, factor in enumerate(downsample_factor)
            ]
        )

        self.upsample = nn.Sequential(
            *[
                nn.Sequential(
                    transconvnet_type(
                        all_dims[idx + 1],
                        all_dims[idx],
                        kernel_size=factor,
                        stride=factor,
                    ),
                    ConvNeXtBlock(dim=all_dims[idx]),
                )
                for idx, factor in reversed(list(enumerate(downsample_factor)))
            ]
        )
        self.pre_module = (
            pre_module if pre_module is not None else nn.Identity()
        )  # leave for transformer, LSTM or Mamba or something else
        self.post_module = post_module if post_module is not None else nn.Identity()
        self.semantic_predictor_module = (
            semantic_predictor_module
            if semantic_predictor_module is not None
            else nn.Identity()
        )

    def forward(
        self, z, n_quantizers: int = None, semantic_len: torch.Tensor = None, **kwargs
    ):
        # z: (B, D, T)
        original_shape = z.shape
        if semantic_len is None:
            semantic_len = torch.LongTensor([z.shape[-1]])
        z = self.downsample(z)
        z = self.pre_module(z)  # B, T, D
        (
            semantic_z,
            semantic_codes,
            semantic_latents,
            semantic_commitment_loss,
            semantic_codebook_loss,
        ) = self.semantic_quantizer(z)
        residual_z = z - semantic_z
        residual_z, codes, latents, commitment_loss, codebook_loss = self.quantizer(
            residual_z, n_quantizers=n_quantizers
        )
        z = semantic_z + residual_z
        commitment_loss = commitment_loss + semantic_commitment_loss
        codebook_loss = codebook_loss + semantic_codebook_loss
        codes = torch.cat([semantic_codes, codes], dim=1)
        latents = torch.cat([semantic_latents, latents], dim=1)
        z = self.post_module(z)
        z = self.upsample(z)
        # z: (B, D, T)

        # semantic distillation (disabled here since only used in training)
        # semantic_distill_z = self.semantic_predictor_module(semantic_z, semantic_len).mT  # wav2vec target is B, T, D

        # Pad or crop z to match original shape
        diff = original_shape[-1] - z.shape[-1]
        right = 0
        left = abs(diff) - right

        if diff > 0:
            z = F.pad(z, (left, right))
        elif diff < 0:
            z = z[..., left:]

        results = VQResult(
            z=z,
            codes=codes,
            latents=latents,
            commitment_loss=commitment_loss,
            codebook_loss=codebook_loss,
        )

        return results

    # def encode(self, z):
    #     z = self.downsample(z)
    #     z = self.pre_module(z)
    #     _, indices, _, _, _ = self.quantizer(z.mT)
    #     indices = rearrange(indices, "g b l r -> b (g r) l")
    #     return indices
    #
    def decode(self, indices: torch.Tensor):
        # indices = rearrange(indices, "b (g r) l -> g b l r", g=self.residual_fsq.groups)
        indices[:, 0] = torch.clamp(
            indices[:, 0], max=self.semantic_quantizer.codebook_size - 1
        )
        indices[:, 1:] = torch.clamp(
            indices[:, 1:], max=self.quantizer.codebook_size - 1
        )

        z_q_semantic = self.semantic_quantizer.from_codes(indices[:, :1])[0]
        z_q_residual = self.quantizer.from_codes(indices[:, 1:])[0]
        z_q = z_q_semantic + z_q_residual
        z_q = self.post_module(z_q)
        z_q = self.upsample(z_q)
        return z_q


# ---- fish_speech/models/text2semantic/errors.py ----

class InvalidInputError(ValueError):
    """The request cannot be served as given: bad text, references or length.

    The API server answers these with 400; every other failure is a 500.
    """


# ---- fish_speech/models/text2semantic/fish_omni/config.py ----

FISH_OMNI_MODEL_TYPE = "fish_omni"


TEXT_MODEL_TYPES = ("fish_omni_text", "qwen3_5_moe_text")


SPEECH_TEMPLATE_VERSION = "reference-bracket-v1"


INT4_QUANT_METHOD = "drama3-int4"


INT4_GROUP_SIZE = 128


FIXED_TEXT_FLAGS = (
    ("rotary_interleaved", False, False),
    ("use_qk_norm", True, True),
    ("attn_output_gate", True, True),
    ("layernorm_zero_centered_gamma", True, True),
    ("shared_expert_gate", True, True),
)


FIXED_AUDIO_DECODER_FLAGS = {
    "decoder_type": "codebook_mtp_shared",
    "rotary_interleaved": True,
    "attention_output_gate": True,
    "layernorm_zero_centered_gamma": True,
    "use_moe": False,
    "mtp_use_swa": False,
    "attention_qkv_bias": False,
    "attention_o_bias": False,
    "dropout": 0.0,
}


@dataclass(kw_only=True)
class FishOmniTextConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    layer_types: list[str]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary_factor: float
    rms_norm_eps: float
    max_position_embeddings: int
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool = True

    def __post_init__(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers or not set(
            self.layer_types
        ) <= {"linear_attention", "full_attention"}:
            raise ValueError(
                "layer_types must name linear_attention / full_attention for each of "
                f"the {self.num_hidden_layers} layers; got {self.layer_types!r}"
            )
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be a multiple of num_key_value_heads"
            )
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError(
                "linear_num_value_heads must be a multiple of linear_num_key_heads"
            )
        if self.num_experts_per_tok > self.num_experts:
            raise ValueError("num_experts_per_tok exceeds num_experts")
        if self.rotary_dim <= 0 or self.rotary_dim % 2:
            raise ValueError(
                f"rotary width must be positive and even; got {self.rotary_dim}"
            )

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FishOmniTextConfig":
        """Parse a fish_omni_text or qwen3_5_moe_text config."""
        if data.get("model_type") not in TEXT_MODEL_TYPES:
            raise ValueError(
                f"text_config.model_type={data.get('model_type')!r}; "
                f"expected one of {TEXT_MODEL_TYPES}"
            )
        if any(t != "moe" for t in data.get("mlp_layer_types") or ()):
            raise NotImplementedError("every text_config.mlp_layer_types must be moe")
        for key, default, required in FIXED_TEXT_FLAGS:
            if data.get(key, default) is not required:
                raise NotImplementedError(
                    f"text_config.{key} must be {required}; got {data.get(key)!r}"
                )
        if data.get("tie_word_embeddings", False):
            raise NotImplementedError("the backbone keeps a separate lm_head")
        rope = data.get("rope_parameters") or data
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            raise NotImplementedError("only the default rope_type is supported")

        num_layers = data["num_hidden_layers"]
        layer_types = data.get("layer_types") or [
            (
                "full_attention"
                if (i + 1) % data["full_attention_interval"] == 0
                else "linear_attention"
            )
            for i in range(num_layers)
        ]
        # Text-only positions are equal on every M-RoPE axis, so an mrope_section
        # reduces to the plain 1-D rotation.
        return cls(
            vocab_size=data["vocab_size"],
            hidden_size=data["hidden_size"],
            num_hidden_layers=num_layers,
            layer_types=list(layer_types),
            num_attention_heads=data["num_attention_heads"],
            num_key_value_heads=data["num_key_value_heads"],
            head_dim=data["head_dim"],
            rope_theta=rope["rope_theta"],
            # Older configs keep the factor at the top level; 0.25 is the HF default.
            partial_rotary_factor=rope.get(
                "partial_rotary_factor", data.get("partial_rotary_factor", 0.25)
            ),
            rms_norm_eps=data["rms_norm_eps"],
            max_position_embeddings=data["max_position_embeddings"],
            linear_conv_kernel_dim=data["linear_conv_kernel_dim"],
            linear_key_head_dim=data["linear_key_head_dim"],
            linear_value_head_dim=data["linear_value_head_dim"],
            linear_num_key_heads=data["linear_num_key_heads"],
            linear_num_value_heads=data["linear_num_value_heads"],
            num_experts=data["num_experts"],
            num_experts_per_tok=data["num_experts_per_tok"],
            moe_intermediate_size=data["moe_intermediate_size"],
            shared_expert_intermediate_size=data["shared_expert_intermediate_size"],
            norm_topk_prob=data.get("norm_topk_prob", True),
        )


@dataclass(kw_only=True, frozen=True)
class AudioDecoderConfig:
    dim: int
    intermediate_size: int
    n_head: int
    n_local_heads: int
    head_dim: int
    norm_eps: float
    rope_base: float
    rotary_percent: float
    vocab_size: int
    num_codebooks: int
    shared_enrichment_layers: int
    vq_backbone_codebooks: int

    def __post_init__(self) -> None:
        if (
            self.n_head % self.n_local_heads
            or not 0 < self.rotary_dim <= self.head_dim
            or self.rotary_dim % 2
        ):
            raise ValueError("invalid tower attention geometry")
        if (
            self.num_codebooks < 2
            or not 0 <= self.vq_backbone_codebooks < self.num_codebooks
        ):
            raise ValueError("invalid codebook counts")
        if self.shared_enrichment_layers < 1:
            raise ValueError("shared_enrichment_layers must be >= 1")

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.rotary_percent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AudioDecoderConfig":
        for key, value in FIXED_AUDIO_DECODER_FLAGS.items():
            if data.get(key, value) != value:
                raise ValueError(
                    f"unsupported audio_decoder_config.{key}={data[key]!r}"
                )
        if data.get("text_dim", data["dim"]) != data["dim"]:
            raise ValueError("audio_decoder_config.text_dim must equal dim")
        if data.get("n_layer") != data["shared_enrichment_layers"]:
            raise ValueError("n_layer must equal shared_enrichment_layers")
        placement = data.get("vq_feature_placement")
        if placement not in ("backbone_partial", "mtp_shared_pre") or (
            placement == "mtp_shared_pre" and data["vq_backbone_codebooks"] != 0
        ):
            raise ValueError(f"unsupported vq_feature_placement {placement!r}")
        return cls(**{f.name: data[f.name] for f in fields(cls)})


@dataclass(kw_only=True)
class FishOmniConfig:
    text: FishOmniTextConfig
    audio_decoder: AudioDecoderConfig
    semantic_start_token_id: int
    semantic_end_token_id: int
    eos_token_id: int

    def __post_init__(self) -> None:
        start, end = self.semantic_start_token_id, self.semantic_end_token_id
        if not 0 <= start <= end < self.text.vocab_size:
            raise ValueError("the semantic band must lie inside the text vocabulary")
        if start <= self.eos_token_id <= end:
            raise ValueError("eos_token_id lies inside the semantic band")
        if self.audio_decoder.dim != self.text.hidden_size:
            raise ValueError("tower and backbone hidden sizes must match")
        if self.audio_decoder.vocab_size != end - start + 1:
            raise ValueError("tower vocabulary must match the semantic token band")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FishOmniConfig":
        if data.get("model_type") != FISH_OMNI_MODEL_TYPE:
            raise ValueError(
                f"model_type={data.get('model_type')!r}; "
                f"expected {FISH_OMNI_MODEL_TYPE!r}"
            )
        if data.get("audio_encoder_config") is not None:
            raise NotImplementedError("audio_encoder_config is not supported")
        if data.get("speech_template_version") != SPEECH_TEMPLATE_VERSION:
            raise NotImplementedError(
                f"speech_template_version={data.get('speech_template_version')!r}; "
                f"only {SPEECH_TEMPLATE_VERSION} is supported"
            )
        quantization = data.get("quantization_config") or {}
        if (quantization.get("quant_method"), quantization.get("group_size")) != (
            INT4_QUANT_METHOD,
            INT4_GROUP_SIZE,
        ):
            raise NotImplementedError(
                f"only {INT4_QUANT_METHOD} weights in groups of {INT4_GROUP_SIZE} are "
                "supported"
            )
        eos = data.get("eos_token_id", data["text_config"].get("eos_token_id"))
        if eos is None:
            raise ValueError("config has no eos_token_id")
        return cls(
            text=FishOmniTextConfig.from_dict(data["text_config"]),
            audio_decoder=AudioDecoderConfig.from_dict(data["audio_decoder_config"]),
            semantic_start_token_id=data["semantic_start_token_id"],
            semantic_end_token_id=data["semantic_end_token_id"],
            eos_token_id=eos,
        )


# ---- fish_speech/models/text2semantic/fish_omni/layers.py ----

GDN_CHUNK_SIZE = 64


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm scaling by 1 + weight, computed in fp32."""

    def __init__(
        self,
        dim: int,
        eps: float,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype, device=device))

    def forward(self, x: Tensor) -> Tensor:
        out = x.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


class GatedRMSNorm(nn.Module):
    """Gated DeltaNet output norm: weight * rmsnorm(x) * silu(gate)."""

    def __init__(
        self,
        dim: int,
        eps: float,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype, device=device))

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        dtype = x.dtype
        out = x.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight * out.to(dtype)
        return (out * F.silu(gate.float())).to(dtype)


def apply_neox_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the first rotary_dim channels of x [B, T, heads, head_dim] (half-split)."""
    rotary_dim = cos.shape[-1]
    rotary, passthrough = x[..., :rotary_dim].float(), x[..., rotary_dim:]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    out = rotary * cos + rotated * sin
    return torch.cat((out.to(x.dtype), passthrough), dim=-1)


def grouped_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    *,
    is_causal: bool = False,
    scale: float | None = None,
) -> Tensor:
    """GQA SDPA: query [B, H, T, D], key / value [B, KVH, S, D], mask [T, S]."""
    batch, heads, length, head_dim = query.shape
    kv_heads = key.shape[1]
    groups = heads // kv_heads
    if groups > 1 and length == 1:
        # Decode: fold each KV head's query heads into rows, so the cache is read
        # once; the [1, S] mask broadcasts over them.
        folded = query.reshape(batch, kv_heads, groups, head_dim)
        out = F.scaled_dot_product_attention(
            folded, key, value, attn_mask=mask, scale=scale
        )
        return out.reshape(batch, heads, 1, head_dim)
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, is_causal=is_causal, scale=scale
    )


@dataclass(kw_only=True)
class LayerContext:
    """Per-forward inputs shared by the layers of one device."""

    input_pos: Tensor  # [T] contiguous positions of the rows
    cos: Tensor
    sin: Tensor
    kv_len: int  # attended cache prefix (last position + 1)
    continue_state: bool  # the rows continue a cached sequence
    use_cache: bool


class FullAttention(nn.Module):
    """Gated softmax attention: GQA, q/k norm, partial RoPE, sigmoid output gate."""

    def __init__(
        self,
        config: FishOmniTextConfig,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        hidden = config.hidden_size
        linear = dict(bias=False, dtype=dtype, device=device)
        # Output rows: each head's [query, gate] pair.
        self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim * 2, **linear)
        self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, **linear)
        self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, **linear)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, **linear)
        norm = dict(dtype=dtype, device=device)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, config.rms_norm_eps, **norm)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, config.rms_norm_eps, **norm)
        self.k_cache: Tensor | None = None
        self.v_cache: Tensor | None = None

    def allocate_cache(
        self, batch_size: int, max_seq_len: int, dtype: torch.dtype, device: Device
    ) -> None:
        shape = (batch_size, self.num_kv_heads, max_seq_len, self.head_dim)
        self.k_cache = torch.zeros(shape, dtype=dtype, device=device)
        self.v_cache = torch.zeros(shape, dtype=dtype, device=device)

    def forward(self, x: Tensor, context: LayerContext) -> Tensor:
        batch, length, _ = x.shape
        query, gate = (
            self.q_proj(x)
            .view(batch, length, self.num_heads, 2 * self.head_dim)
            .chunk(2, dim=-1)
        )
        gate = gate.reshape(batch, length, self.num_heads * self.head_dim)
        query = self.q_norm(query)
        key = self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)
        key = self.k_norm(key)
        value = self.v_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)
        query = apply_neox_rope(query, context.cos, context.sin).transpose(1, 2)
        key = apply_neox_rope(key, context.cos, context.sin).transpose(1, 2)
        value = value.transpose(1, 2)

        if context.use_cache:
            assert self.k_cache is not None and self.v_cache is not None
            self.k_cache[:batch].index_copy_(2, context.input_pos, key)
            self.v_cache[:batch].index_copy_(2, context.input_pos, value)
            key = self.k_cache[:batch, :, : context.kv_len]
            value = self.v_cache[:batch, :, : context.kv_len]
            key_positions = torch.arange(context.kv_len, device=x.device)
            mask = key_positions[None, :] <= context.input_pos[:, None]
            is_causal = False
        else:
            mask = None
            is_causal = length > 1

        attended = grouped_attention(
            query, key, value, mask, is_causal=is_causal, scale=self.head_dim**-0.5
        )
        attended = attended.transpose(1, 2).reshape(
            batch, length, self.num_heads * self.head_dim
        )
        return self.o_proj(attended * torch.sigmoid(gate))


def l2norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def chunk_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
    chunk_size: int = GDN_CHUNK_SIZE,
) -> tuple[Tensor, Tensor]:
    """Gated delta rule over whole chunks, in fp32.

    query / key [B, T, H, dk] (not yet l2-normalized), value [B, T, H, dv], decay
    (log space, <= 0) and beta [B, T, H], initial_state [B, H, dk, dv]. Returns the
    output [B, T, H, dv] in the query dtype and the final fp32 state.
    """
    output_dtype = query.dtype
    batch, length, heads, key_dim = key.shape
    value_dim = value.shape[-1]
    query, key, value, beta, decay = (
        t.transpose(1, 2).to(torch.float32).contiguous()
        for t in (query, key, value, beta, decay)
    )
    query = l2norm(query) * key_dim**-0.5
    key = l2norm(key)

    pad = (chunk_size - length % chunk_size) % chunk_size
    query, key, value = (F.pad(t, (0, 0, 0, pad)) for t in (query, key, value))
    beta, decay = (F.pad(t, (0, pad)) for t in (beta, decay))
    chunk_count = (length + pad) // chunk_size

    value_beta = value * beta.unsqueeze(-1)
    key_beta = key * beta.unsqueeze(-1)
    query, key, key_beta, value_beta = (
        t.reshape(batch, heads, chunk_count, chunk_size, t.shape[-1])
        for t in (query, key, key_beta, value_beta)
    )
    decay = decay.reshape(batch, heads, chunk_count, chunk_size)
    upper = torch.ones(
        chunk_size, chunk_size, dtype=torch.bool, device=query.device
    ).triu(1)
    cumulative = decay.cumsum(dim=-1)
    pairwise = (
        (cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2))
        .masked_fill(upper, float("-inf"))
        .exp()
    )

    system = (key_beta @ key.transpose(-1, -2)) * pairwise
    intra = (query @ key.transpose(-1, -2)) * pairwise
    decayed_key_beta = key_beta * cumulative.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(
        system, value_beta, upper=False, unitriangular=True
    )
    key_cumulative_decay = torch.linalg.solve_triangular(
        system, decayed_key_beta, upper=False, unitriangular=True
    )

    if initial_state is None:
        state = query.new_zeros(batch, heads, key_dim, value_dim)
    else:
        state = initial_state.to(torch.float32)
    output = torch.empty_like(new_values)
    query = query * cumulative.exp().unsqueeze(-1)
    key = key * (cumulative[..., -1:] - cumulative).exp().unsqueeze(-1)
    chunk_decay = cumulative[..., -1].exp()[..., None, None]
    for index in range(chunk_count):
        corrected = new_values[:, :, index] - key_cumulative_decay[:, :, index] @ state
        output[:, :, index] = (
            query[:, :, index] @ state + intra[:, :, index] @ corrected
        )
        state = (
            state * chunk_decay[:, :, index]
            + key[:, :, index].transpose(-1, -2) @ corrected
        )

    output = output.reshape(batch, heads, -1, value_dim)[:, :, :length]
    return output.transpose(1, 2).contiguous().to(output_dtype), state


def recurrent_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Token-by-token gated delta rule; same contract as chunk_gated_delta_rule."""
    output_dtype = query.dtype
    batch, length, heads, key_dim = key.shape
    value_dim = value.shape[-1]
    query, key, value, beta, decay = (
        t.transpose(1, 2).to(torch.float32).contiguous()
        for t in (query, key, value, beta, decay)
    )
    query = l2norm(query) * key_dim**-0.5
    key = l2norm(key)
    if initial_state is None:
        state = value.new_zeros(batch, heads, key_dim, value_dim)
    else:
        state = initial_state.to(torch.float32)
    output = torch.empty_like(value)
    for index in range(length):
        state = state * decay[:, :, index].exp()[..., None, None]
        k_t = key[:, :, index]
        remembered = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (value[:, :, index] - remembered) * beta[:, :, index].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        output[:, :, index] = (state * query[:, :, index].unsqueeze(-1)).sum(dim=-2)
    return output.transpose(1, 2).contiguous().to(output_dtype), state


class GatedDeltaNet(nn.Module):
    def __init__(
        self,
        config: FishOmniTextConfig,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        linear = dict(bias=False, dtype=dtype, device=device)
        # Output rows: query, key, value.
        self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, **linear)
        self.in_proj_z = nn.Linear(hidden, self.value_dim, **linear)
        self.in_proj_b = nn.Linear(hidden, self.num_v_heads, **linear)
        self.in_proj_a = nn.Linear(hidden, self.num_v_heads, **linear)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.dt_bias = nn.Parameter(
            torch.ones(self.num_v_heads, dtype=dtype, device=device)
        )
        self.A_log = nn.Parameter(
            torch.zeros(self.num_v_heads, dtype=dtype, device=device)
        )
        self.norm = GatedRMSNorm(
            self.head_v_dim, config.rms_norm_eps, dtype=dtype, device=device
        )
        self.out_proj = nn.Linear(self.value_dim, hidden, **linear)
        self.conv_state: Tensor | None = None
        self.recurrent_state: Tensor | None = None

    def allocate_cache(
        self, batch_size: int, dtype: torch.dtype, device: Device
    ) -> None:
        self.conv_state = torch.zeros(
            batch_size,
            self.conv_dim,
            self.conv_kernel_size - 1,
            dtype=dtype,
            device=device,
        )
        self.recurrent_state = torch.zeros(
            batch_size,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            dtype=torch.float32,
            device=device,
        )

    def forward(self, x: Tensor, context: LayerContext) -> Tensor:
        batch, length, _ = x.shape
        mixed = self.in_proj_qkv(x).transpose(1, 2)  # [B, C, T]
        history = self.conv_kernel_size - 1
        if context.continue_state:
            assert self.conv_state is not None
            previous = self.conv_state[:batch].to(mixed.dtype)
        else:
            previous = mixed.new_zeros(batch, self.conv_dim, history)
        padded = torch.cat((previous, mixed), dim=-1)
        if context.use_cache:
            assert self.conv_state is not None
            self.conv_state[:batch].copy_(padded[..., -history:])
        mixed = F.silu(F.conv1d(padded, self.conv1d.weight, groups=self.conv_dim))
        query, key, value = mixed.transpose(1, 2).split(
            [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch, length, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch, length, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch, length, self.num_v_heads, self.head_v_dim)
        z = self.in_proj_z(x).reshape(batch, length, self.num_v_heads, self.head_v_dim)
        beta = torch.sigmoid(self.in_proj_b(x).float())
        decay = -self.A_log.float().exp() * F.softplus(
            self.in_proj_a(x).float() + self.dt_bias.float()
        )
        groups = self.num_v_heads // self.num_k_heads
        if groups > 1:
            query = query.repeat_interleave(groups, dim=2)
            key = key.repeat_interleave(groups, dim=2)

        initial_state = None
        if context.continue_state:
            assert self.recurrent_state is not None
            initial_state = self.recurrent_state[:batch]
        rule = (
            recurrent_gated_delta_rule
            if context.continue_state and length == 1
            else chunk_gated_delta_rule
        )
        core, final_state = rule(query, key, value, decay, beta, initial_state)
        if context.use_cache:
            assert self.recurrent_state is not None
            self.recurrent_state[:batch].copy_(final_state)

        core = self.norm(
            core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)
        ).reshape(batch, length, self.value_dim)
        return self.out_proj(core)


# ---- fish_speech/models/text2semantic/fish_omni/moe.py ----

GATHERED_EXPERT_MAX_ROWS = 64


def unpack_int4(qweight: Tensor, scales: Tensor, dtype: torch.dtype) -> Tensor:
    """GPTQ symmetric int4 to dtype.

    qweight int32 [n, K / 8, N] (nibble j of word r is row 8 r + j) and scales
    [n, K / group, N] -> the transposed weights [n, K, N] = (nibble - 8) * scale.
    """
    count, words, columns = qweight.shape
    groups = scales.shape[1]
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=qweight.device)
    nibbles = (qweight.unsqueeze(2) >> shifts.view(1, 1, 8, 1)) & 0xF
    values = nibbles.reshape(count, groups, -1, columns).to(dtype) - 8
    values = values * scales.unsqueeze(2).to(dtype)
    return values.reshape(count, 8 * words, columns)


class DenseMLP(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        linear = dict(bias=False, dtype=dtype, device=device)
        self.gate_proj = nn.Linear(hidden, intermediate, **linear)
        self.up_proj = nn.Linear(hidden, intermediate, **linear)
        self.down_proj = nn.Linear(intermediate, hidden, **linear)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoEExperts(nn.Module):
    """Routed experts stacked per layer: w13 (gate then up) and w2, packed in int4."""

    def __init__(
        self,
        num_experts: int,
        hidden: int,
        intermediate: int,
        *,
        device: Device = None,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden = hidden
        self.intermediate = intermediate
        for name, inputs, outputs in (
            ("w13", hidden, 2 * intermediate),
            ("w2", intermediate, hidden),
        ):
            for part, rows, dtype in (
                ("qweight", inputs // 8, torch.int32),
                ("scales", inputs // INT4_GROUP_SIZE, torch.float16),
            ):
                shape = (num_experts, rows, outputs)
                self.register_buffer(
                    f"{name}_{part}", torch.empty(shape, dtype=dtype, device=device)
                )

    def expert_weights(
        self, index: Tensor | int, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        """Gate-up and down weights of the experts index selects, in dtype."""
        rows = slice(index, index + 1) if isinstance(index, int) else index
        w13 = unpack_int4(self.w13_qweight[rows], self.w13_scales[rows], dtype).mT
        w2 = unpack_int4(self.w2_qweight[rows], self.w2_scales[rows], dtype).mT
        return (w13[0], w2[0]) if isinstance(index, int) else (w13, w2)

    def forward(self, x: Tensor, topk_ids: Tensor, topk_weights: Tensor) -> Tensor:
        """x [N, H], topk_ids / topk_weights [N, k] -> weighted expert sum [N, H]."""
        if topk_ids.numel() <= GATHERED_EXPERT_MAX_ROWS:
            return self.forward_gathered(x, topk_ids, topk_weights)
        return self.forward_grouped(x, topk_ids, topk_weights)

    def forward_gathered(
        self, x: Tensor, topk_ids: Tensor, topk_weights: Tensor
    ) -> Tensor:
        """One batched matmul over every (token, expert) pair; no host sync."""
        tokens, top_k = topk_ids.shape
        w13, w2 = self.expert_weights(topk_ids.reshape(-1), x.dtype)
        rows = x.repeat_interleave(top_k, dim=0).unsqueeze(-1)  # [M, H, 1]
        gate, up = torch.bmm(w13, rows).squeeze(-1).chunk(2, dim=-1)
        hidden = (F.silu(gate) * up).unsqueeze(-1)
        out = torch.bmm(w2, hidden).squeeze(-1)  # [M, H]
        out = out.float() * topk_weights.reshape(-1, 1).float()
        return out.view(tokens, top_k, self.hidden).sum(dim=1).to(x.dtype)

    def forward_grouped(
        self, x: Tensor, topk_ids: Tensor, topk_weights: Tensor
    ) -> Tensor:
        """Loop over the experts the batch hits, each on its own tokens."""
        tokens, top_k = topk_ids.shape
        flat_ids = topk_ids.reshape(-1)
        order = torch.argsort(flat_ids, stable=True)
        token_rows = order // top_k
        pair_weights = topk_weights.reshape(-1)[order]
        counts = torch.bincount(flat_ids, minlength=self.num_experts).tolist()
        out = torch.zeros(tokens, self.hidden, dtype=torch.float32, device=x.device)
        start = 0
        for expert, count in enumerate(counts):
            if count == 0:
                continue
            rows = token_rows[start : start + count]
            weights = pair_weights[start : start + count]
            start += count
            w13, w2 = self.expert_weights(expert, x.dtype)
            gate, up = F.linear(x[rows], w13).chunk(2, dim=-1)
            expert_out = F.linear(F.silu(gate) * up, w2)
            out.index_add_(0, rows, expert_out.float() * weights[:, None].float())
        return out.to(x.dtype)


class SparseMoeBlock(nn.Module):
    """Top-k routed experts plus a sigmoid-gated shared expert."""

    def __init__(
        self,
        config: FishOmniTextConfig,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        linear = dict(bias=False, dtype=dtype, device=device)
        self.gate = nn.Linear(hidden, config.num_experts, **linear)
        self.experts = MoEExperts(
            config.num_experts,
            hidden,
            config.moe_intermediate_size,
            device=device,
        )
        self.shared_expert = DenseMLP(
            hidden, config.shared_expert_intermediate_size, dtype=dtype, device=device
        )
        self.shared_expert_gate = nn.Linear(hidden, 1, **linear)

    def forward(self, x: Tensor) -> Tensor:
        flat = x.reshape(-1, x.shape[-1])
        probabilities = torch.softmax(self.gate(flat).float(), dim=-1)
        topk_weights, topk_ids = probabilities.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        out = self.experts(flat, topk_ids, topk_weights.to(flat.dtype))
        shared_gate = torch.sigmoid(self.shared_expert_gate(flat))
        return (out + shared_gate * self.shared_expert(flat)).view_as(x)


# ---- fish_speech/models/text2semantic/fish_omni/backbone.py ----

class DecoderLayer(nn.Module):
    def __init__(
        self,
        config: FishOmniTextConfig,
        layer_index: int,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_index]
        if self.layer_type == "full_attention":
            self.self_attn = FullAttention(config, dtype=dtype, device=device)
        else:
            self.linear_attn = GatedDeltaNet(config, dtype=dtype, device=device)
        self.mlp = SparseMoeBlock(config, dtype=dtype, device=device)
        norm = dict(dtype=dtype, device=device)
        self.input_layernorm = ZeroCenteredRMSNorm(
            config.hidden_size, config.rms_norm_eps, **norm
        )
        self.post_attention_layernorm = ZeroCenteredRMSNorm(
            config.hidden_size, config.rms_norm_eps, **norm
        )

    def forward(self, x: Tensor, context: LayerContext) -> Tensor:
        """x is the residual stream, possibly wider than the compute dtype."""
        compute_dtype = self.input_layernorm.weight.dtype
        mixer = (
            self.self_attn if self.layer_type == "full_attention" else self.linear_attn
        )
        x = x + mixer(self.input_layernorm(x).to(compute_dtype), context)
        return x + self.mlp(self.post_attention_layernorm(x).to(compute_dtype))


class FishOmniTextModel(nn.Module):
    def __init__(
        self,
        config: FishOmniTextConfig,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, dtype=dtype, device=device
        )
        self.layers = nn.ModuleList(
            DecoderLayer(config, index, dtype=dtype, device=device)
            for index in range(config.num_hidden_layers)
        )
        self.norm = ZeroCenteredRMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device
        )


class FishOmniBackbone(nn.Module):
    """Qwen3.5-MoE hybrid text backbone + lm_head; layers may span several devices."""

    def __init__(
        self,
        config: FishOmniTextConfig,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: Device = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.dtype = dtype
        # The residual stream of this model exceeds the float16 range.
        self.residual_dtype = torch.float32 if dtype == torch.float16 else dtype
        self.model = FishOmniTextModel(
            config, dtype=dtype, device=device
        )
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.max_batch_size = 0
        self.max_seq_len = 0
        self.inverse_frequencies: dict[torch.device, Tensor] = {}

    def setup_caches(self, max_batch_size: int, max_seq_len: int) -> None:
        assert max_seq_len <= self.config.max_position_embeddings
        for layer in self.model.layers:
            device = layer.input_layernorm.weight.device
            if layer.layer_type == "full_attention":
                layer.self_attn.allocate_cache(
                    max_batch_size, max_seq_len, self.dtype, device
                )
            else:
                layer.linear_attn.allocate_cache(max_batch_size, self.dtype, device)
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len

    def embed(self, input_ids: Tensor) -> Tensor:
        embeddings = self.model.embed_tokens
        return embeddings(input_ids.to(self.lm_head.weight.device))

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        input_pos: Tensor | None = None,
        static_kv_len: int | None = None,
    ) -> Tensor:
        """Final-norm hidden states [B, T, H] of B rows at the T positions input_pos.

        With caches, rows at positions > 0 continue the cached sequence; without,
        only a whole sequence from position 0 can run. static_kv_len (CUDA-graph
        decode) attends that many cache rows without a host sync.
        """
        assert (input_ids is None) != (inputs_embeds is None)
        hidden = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        hidden = hidden.to(self.residual_dtype)
        batch, length = hidden.shape[:2]
        if static_kv_len is not None:
            assert input_pos is not None and length == 1
            assert 0 < static_kv_len <= self.max_seq_len
            return self.run_layers(
                hidden,
                input_pos,
                kv_len=static_kv_len,
                continue_state=True,
                use_cache=True,
            )
        if input_pos is None:
            input_pos = torch.arange(length, device=hidden.device)
        assert input_pos.shape == (length,)
        start, end = int(input_pos[0]), int(input_pos[-1]) + 1
        assert start >= 0 and end - start == length, "input_pos must be contiguous"
        use_cache = self.max_seq_len > 0
        if use_cache:
            assert (
                batch <= self.max_batch_size and end <= self.max_seq_len
            ), "rows exceed the caches"
        else:
            assert start == 0, "continuing a sequence needs setup_caches first"
        return self.run_layers(
            hidden, input_pos, kv_len=end, continue_state=start > 0, use_cache=use_cache
        )

    def run_layers(
        self,
        hidden: Tensor,
        input_pos: Tensor,
        *,
        kv_len: int,
        continue_state: bool,
        use_cache: bool,
    ) -> Tensor:
        rotary_dim = self.config.rotary_dim
        contexts: dict[torch.device, LayerContext] = {}
        for layer in self.model.layers:
            device = layer.input_layernorm.weight.device
            if device not in contexts:
                frequencies = self.inverse_frequencies.get(device)
                if frequencies is None:
                    exponents = torch.arange(
                        0, rotary_dim, 2, dtype=torch.float32, device=device
                    )
                    frequencies = 1.0 / (
                        self.config.rope_theta ** (exponents / rotary_dim)
                    )
                    self.inverse_frequencies[device] = frequencies
                positions = input_pos.to(device)
                angles = positions.float()[:, None] * frequencies[None, :]
                angles = torch.cat((angles, angles), dim=-1)
                contexts[device] = LayerContext(
                    input_pos=positions,
                    cos=angles.cos(),
                    sin=angles.sin(),
                    kv_len=kv_len,
                    continue_state=continue_state,
                    use_cache=use_cache,
                )
            hidden = layer(hidden.to(device), contexts[device])
        norm = self.model.norm
        return norm(hidden.to(norm.weight.device)).to(self.dtype)

    def compute_logits(self, hidden: Tensor) -> Tensor:
        return self.lm_head(hidden.to(self.lm_head.weight.device))


# ---- fish_speech/models/text2semantic/fish_omni/tower.py ----

RAS_WINDOW_FRAMES = 16


RAS_TEMPERATURE = 1.0


RAS_TOP_K = 30


RAS_TOP_P = 0.95


MIN_TEMPERATURE = 1e-5


ReferenceSamplingFallback = Literal["argmax", "ras"]


REFERENCE_EPSILON_CUTOFF = 1e-3


RESIDUAL_CODEBOOK_SIZE = 1024


TOWER_CHECKPOINT_PREFIXES = {
    "audio_decoder.codebook_embeddings.": "codebook_embeddings.",
    "audio_decoder_mtp_shared.layers.": "shared_layers.",
    "audio_decoder_mtp.layers.": "residual_layers.",
    "audio_decoder_mtp.heads.": "codebook_heads.",
}


def sample_top_k_top_p(
    logits: Tensor,
    temperature: float | Tensor,
    top_k: int | Tensor,
    top_p: float | Tensor,
    *,
    check_finite: bool = True,
) -> Tensor:
    """One id per row; drops the token crossing top_p, except the highest-ranked one.

    Sampling parameters may be 0-dim device tensors (CUDA graphs); check_finite
    syncs with the host.
    """
    if isinstance(temperature, Tensor):
        temperature = temperature.clamp(min=MIN_TEMPERATURE)
    else:
        temperature = max(temperature, MIN_TEMPERATURE)
    if check_finite and not torch.isfinite(logits).all():
        raise FloatingPointError("non-finite logits; refusing to sample invalid audio")
    values, ids = torch.sort(logits.float() / temperature, descending=True, dim=-1)
    ranks = torch.arange(values.shape[-1], device=values.device)
    dropped = (values.softmax(-1).cumsum(-1) > top_p) | (ranks >= top_k)
    dropped[..., 0] = False
    probabilities = values.masked_fill(dropped, -torch.inf).softmax(-1)
    noise = torch.empty_like(probabilities).exponential_()
    choice = (probabilities / noise).argmax(-1, keepdim=True)
    return ids.gather(-1, choice).squeeze(-1)


def per_row(value: float | Tensor) -> float | Tensor:
    """A per-row [rows] tensor as a column; numbers and 0-dim tensors broadcast as is."""
    return (
        value.unsqueeze(-1) if isinstance(value, Tensor) and value.ndim == 1 else value
    )


def reference_candidates(
    logits: Tensor,
    temperature: float | Tensor,
    top_k: int | Tensor,
    top_p: float | Tensor,
    epsilon_cutoff: float | Tensor,
    legal_column_count: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Scaled logits sorted in descending order, their ids, and the kept mask in that
    order, under the reference sampling rules (see reference_sample)."""
    if isinstance(temperature, Tensor):
        temperature = temperature.clamp(min=MIN_TEMPERATURE)
    else:
        temperature = max(temperature, MIN_TEMPERATURE)
    top_k, top_p, epsilon_cutoff = map(per_row, (top_k, top_p, epsilon_cutoff))
    values, ids = torch.sort(
        logits.float() / per_row(temperature), descending=True, stable=True, dim=-1
    )
    probabilities = values.softmax(-1)
    ranks = torch.arange(values.shape[-1], device=values.device)
    # All rules read the same probabilities; top_k < 1 and top_p >= 1 turn theirs off.
    kept = ((ranks < top_k) | (top_k < 1)).expand(values.shape).clone()
    kept &= (probabilities.cumsum(-1) <= top_p) | (top_p >= 1.0)
    kept &= probabilities >= epsilon_cutoff
    if legal_column_count is None:
        kept[..., 0] = True
    else:
        legal = ids < legal_column_count
        kept &= legal
        kept.scatter_(-1, legal.int().argmax(-1, keepdim=True), True)
    return values, ids, kept


def reference_sample(
    logits: Tensor,
    temperature: float | Tensor,
    top_k: int | Tensor,
    top_p: float | Tensor,
    epsilon_cutoff: float | Tensor,
    *,
    legal_column_count: int | None = None,
    check_finite: bool = True,
) -> Tensor:
    """One id per row under Fish Audio's reference sampling for Drama 3.

    Rank r stays when r < top_k and (r == 0 or (cum[r] <= top_p and p[r] >=
    epsilon_cutoff)) (epsilon sampling, Hewitt et al., 2022); top_k < 1, top_p >= 1
    and epsilon_cutoff <= 0 turn their rule off. legal_column_count then drops later
    ids, keeping the most probable legal one. Parameters may be numbers, 0-dim device
    tensors (CUDA graphs) or per-row tensors; check_finite syncs with the host.
    """
    if check_finite and not torch.isfinite(logits).all():
        raise FloatingPointError("non-finite logits; refusing to sample invalid audio")
    values, ids, kept = reference_candidates(
        logits, temperature, top_k, top_p, epsilon_cutoff, legal_column_count
    )
    probabilities = values.masked_fill(~kept, -torch.inf).softmax(-1)
    # The argmax of p / E with E ~ Exp(1) per column is a draw from p.
    noise = torch.empty_like(probabilities).exponential_()
    choice = (probabilities / noise).argmax(-1, keepdim=True)
    return ids.gather(-1, choice).squeeze(-1)


class TowerAttention(nn.Module):
    """Gated attention over time; checkpoint wqkv rows are [Q | Gate | K | V]."""

    def __init__(
        self,
        config: AudioDecoderConfig,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        self.config = config
        q_width = config.n_head * config.head_dim
        kv_width = config.n_local_heads * config.head_dim
        linear = dict(bias=False, dtype=dtype, device=device)
        norm = dict(dtype=dtype, device=device)
        self.wqkv = nn.Linear(config.dim, 2 * q_width + 2 * kv_width, **linear)
        self.wo = nn.Linear(q_width, config.dim, **linear)
        # Always on, whatever audio_decoder_config.attention_qk_norm says: training runs
        # q/k norm in the audio decoder, but the exporter never writes that field, so
        # released Drama 3 configs carry its default false. Keep the (1 + weight) scale too:
        # exported weights are zero-centered, not pre-shifted by one.
        self.q_norm = ZeroCenteredRMSNorm(config.head_dim, config.norm_eps, **norm)
        self.k_norm = ZeroCenteredRMSNorm(config.head_dim, config.norm_eps, **norm)
        self.k_cache: Tensor | None = None
        self.v_cache: Tensor | None = None
        # CUDA-graph decode attends this many cache rows; the mask hides the rest.
        self.static_kv_len: int | None = None

    def setup_cache(self, max_seq_len: int) -> None:
        shape = (1, self.config.n_local_heads, max_seq_len, self.config.head_dim)
        self.k_cache = self.wqkv.weight.new_zeros(shape)
        self.v_cache = self.wqkv.weight.new_zeros(shape)

    def rotate(self, x: Tensor, positions: Tensor) -> Tensor:
        """Interleaved (non-neox) partial RoPE, computed in fp32."""
        width = self.config.rotary_dim
        exponents = torch.arange(0, width, 2, device=x.device, dtype=torch.float32)
        angles = positions.float()[:, None] * self.config.rope_base ** (
            -exponents / width
        )
        cos, sin = angles.cos()[:, None], angles.sin()[:, None]
        even, odd = x[..., :width:2].float(), x[..., 1:width:2].float()
        rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1)
        return torch.cat((rotated.flatten(-2).to(x.dtype), x[..., width:]), dim=-1)

    def forward(self, x: Tensor, positions: Tensor) -> Tensor:
        cfg = self.config
        length = len(positions)
        q_width, kv_width = cfg.n_head * cfg.head_dim, cfg.n_local_heads * cfg.head_dim
        q, gate, k, v = self.wqkv(x).split((q_width, q_width, kv_width, kv_width), -1)
        q = self.q_norm(q.reshape(length, cfg.n_head, cfg.head_dim))
        k = self.k_norm(k.reshape(length, cfg.n_local_heads, cfg.head_dim))
        q = self.rotate(q, positions).transpose(0, 1).unsqueeze(0)
        k = self.rotate(k, positions).transpose(0, 1).unsqueeze(0)
        v = v.reshape(length, cfg.n_local_heads, cfg.head_dim)
        v = v.transpose(0, 1).unsqueeze(0)
        if self.k_cache is not None:
            if self.static_kv_len is not None:
                end = self.static_kv_len
            else:
                end = int(positions[-1]) + 1
                assert end <= self.k_cache.shape[2], "tower cache capacity exceeded"
            self.k_cache.index_copy_(2, positions, k)
            self.v_cache.index_copy_(2, positions, v)
            k, v = self.k_cache[:, :, :end], self.v_cache[:, :, :end]
            key_positions = torch.arange(end, device=x.device)
        else:
            key_positions = positions
        mask = key_positions[None, :] <= positions[:, None]
        out = grouped_attention(q, k, v, mask)
        out = out.squeeze(0).transpose(0, 1).reshape(length, q_width)
        return self.wo(out * gate.sigmoid())


class FP32OutputLinear(nn.Linear):
    """FP16 GEMM with FP32 output, keeping values beyond the FP16 range."""

    def forward(self, x: Tensor) -> Tensor:
        if x.dtype != torch.float16:
            return super().forward(x)
        if x.is_cuda:
            out = torch.mm(
                x.reshape(-1, self.in_features), self.weight.T, out_dtype=torch.float32
            )
            out = out.reshape(*x.shape[:-1], self.out_features)
        else:
            out = F.linear(x.float(), self.weight.float())
        return out if self.bias is None else out + self.bias.float()


class TowerMLP(nn.Module):
    def __init__(
        self,
        config: AudioDecoderConfig,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        linear = dict(bias=False, dtype=dtype, device=device)
        self.w1 = nn.Linear(config.dim, config.intermediate_size, **linear)
        self.w3 = nn.Linear(config.dim, config.intermediate_size, **linear)
        # The checkpoint's down projections exceed 65504 under FP16.
        self.w2 = FP32OutputLinear(config.intermediate_size, config.dim, **linear)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TowerTransformerLayer(nn.Module):
    def __init__(
        self,
        config: AudioDecoderConfig,
        *,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        args = dict(dtype=dtype, device=device)
        self.attention = TowerAttention(config, **args)
        self.attention_norm = ZeroCenteredRMSNorm(config.dim, config.norm_eps, **args)
        self.ffn_norm = ZeroCenteredRMSNorm(config.dim, config.norm_eps, **args)
        self.feed_forward = TowerMLP(config, **args)

    def forward(self, x: Tensor, positions: Tensor) -> Tensor:
        dtype = self.attention.wqkv.weight.dtype
        residual = x.float() if dtype == torch.float16 else x
        residual = residual + self.attention(
            self.attention_norm(residual).to(dtype), positions
        )
        return residual + self.feed_forward(self.ffn_norm(residual).to(dtype))


class TowerLayer(nn.Module):
    """Mix a code embedding into the hidden state, then one pre-norm block."""

    def __init__(
        self,
        config: AudioDecoderConfig,
        *,
        shared: bool,
        dtype: torch.dtype | None = None,
        device: Device = None,
    ) -> None:
        super().__init__()
        self.shared = shared
        args = dict(dtype=dtype, device=device)
        # Checkpoint name of the embedding differs between shared / residual layers.
        name = "semantic_embedding" if shared else "codebook_embedding"
        self.add_module(name, nn.Embedding(config.vocab_size, config.dim, **args))
        self.enorm = ZeroCenteredRMSNorm(config.dim, config.norm_eps, **args)
        self.hnorm = ZeroCenteredRMSNorm(config.dim, config.norm_eps, **args)
        self.eh_proj = nn.Linear(2 * config.dim, config.dim, bias=False, **args)
        self.transformer_layer = TowerTransformerLayer(config, **args)
        self.final_layernorm = ZeroCenteredRMSNorm(config.dim, config.norm_eps, **args)

    def forward(
        self,
        hidden: Tensor,
        codes: Tensor,
        semantic: Tensor,
        positions: Tensor,
        shared_input: Tensor | None = None,
    ) -> Tensor:
        embedding = self.semantic_embedding if self.shared else self.codebook_embedding
        codes = codes.clamp(0, embedding.num_embeddings - 1)
        e = torch.where(semantic[:, None], embedding(codes), 0.0)
        if shared_input is not None:
            e = e + shared_input
        mixed = self.eh_proj(torch.cat((self.enorm(e), self.hnorm(hidden)), dim=-1))
        out = self.final_layernorm(self.transformer_layer(mixed, positions))
        return out.to(mixed.dtype)


class FishOmniAudioDecoder(nn.Module):
    """Codebook tower: predicts codes 1..N-1 of each frame, attending over time.

    A frame row is [main token id, code 0, ..., code N-1]; code 0 is the main
    token's offset in the semantic band.
    """

    def __init__(
        self,
        config: FishOmniConfig,
        *,
        dtype: torch.dtype = torch.float16,
        device: Device = None,
    ) -> None:
        super().__init__()
        cfg = self.config = config.audio_decoder
        self.semantic_begin = config.semantic_start_token_id
        self.semantic_end = config.semantic_end_token_id
        self.eos_id = config.eos_token_id
        args = dict(dtype=dtype, device=device)
        self.codebook_embeddings = nn.Embedding(
            cfg.vocab_size * cfg.num_codebooks, cfg.dim, **args
        )
        self.shared_layers = nn.ModuleList(
            TowerLayer(cfg, shared=True, **args)
            for _ in range(cfg.shared_enrichment_layers)
        )
        self.residual_layers = nn.ModuleList(
            TowerLayer(cfg, shared=False, **args) for _ in range(cfg.num_codebooks - 1)
        )
        self.codebook_heads = nn.ModuleList(
            nn.Linear(cfg.dim, cfg.vocab_size, bias=False, **args)
            for _ in range(cfg.num_codebooks - 1)
        )
        # Ids the main token is drawn from (eos + the semantic band), built lazily
        # on the tower's device: creating it inside CUDA-graph capture is illegal.
        self.main_candidates: Tensor | None = None
        # The fallback of reference sampling, which then replaces the sampler above;
        # None keeps it. CUDA graphs capture the sampler in use when they are captured.
        self.reference_sampling: ReferenceSamplingFallback | None = None

    @property
    def device(self) -> torch.device:
        return self.codebook_embeddings.weight.device

    def setup_caches(self, max_seq_len: int) -> None:
        for layer in (*self.shared_layers, *self.residual_layers):
            layer.transformer_layer.attention.setup_cache(max_seq_len)

    def is_semantic(self, tokens: Tensor) -> Tensor:
        return (tokens >= self.semantic_begin) & (tokens <= self.semantic_end)

    def embedding_sum(self, frames: Tensor, first: int, end: int) -> Tensor:
        """Summed embeddings of codes first..end-1 per frame."""
        if first == end:
            return self.codebook_embeddings.weight.new_zeros(
                (len(frames), self.config.dim)
            )
        offsets = torch.arange(first, end, device=self.device) * self.config.vocab_size
        rows = frames[:, 1 + first : 1 + end] + offsets
        return F.embedding_bag(rows, self.codebook_embeddings.weight, mode="sum")

    def embed_backbone(self, frames: Tensor, text_embeddings: Tensor) -> Tensor:
        """Backbone input: semantic frames add codes 1..K to the token embedding."""
        frames = frames.to(self.device)
        count = self.config.vq_backbone_codebooks
        extra = self.embedding_sum(frames, 1, 1 + count).to(text_embeddings.device)
        mixed = (text_embeddings + extra) / math.sqrt(1 + count)
        semantic = self.is_semantic(frames[:, 0]).to(text_embeddings.device)
        return torch.where(semantic[:, None], mixed, text_embeddings)

    def run_shared(
        self,
        hidden: Tensor,
        c0: Tensor,
        semantic: Tensor,
        positions: Tensor,
        frames: Tensor,
    ) -> Tensor:
        # The first shared layer also sees the codes the backbone did not.
        unseen = self.embedding_sum(
            frames, 1 + self.config.vq_backbone_codebooks, self.config.num_codebooks
        )
        unseen = torch.where(self.is_semantic(frames[:, 0])[:, None], unseen, 0.0)
        for index, layer in enumerate(self.shared_layers):
            hidden = layer(
                hidden, c0, semantic, positions, unseen if index == 0 else None
            )
        return hidden

    def prefill(
        self, hidden: Tensor, positions: Tensor, frames: Tensor, next_frames: Tensor
    ) -> None:
        """Teacher-force the tower cache; row p is labelled with frame p + 1."""
        semantic = self.is_semantic(next_frames[:, 0])
        hidden = self.run_shared(hidden, next_frames[:, 1], semantic, positions, frames)
        for index, layer in enumerate(self.residual_layers):
            hidden = layer(hidden, next_frames[:, index + 1], semantic, positions)

    def decode_step(
        self,
        logits: Tensor,
        hidden: Tensor,
        positions: Tensor,
        frames: Tensor,
        history: Tensor,
        *,
        temperature: float | Tensor,
        top_k: int | Tensor,
        top_p: float | Tensor,
        epsilon_cutoff: float | Tensor = 0.0,
        check_finite: bool = True,
    ) -> Tensor:
        """Sample the frame after each row; the main token is drawn over eos + semantics.

        Only reference sampling reads epsilon_cutoff.
        """
        if self.main_candidates is None or self.main_candidates.device != self.device:
            eos = torch.tensor([self.eos_id], device=self.device)
            band = torch.arange(
                self.semantic_begin, self.semantic_end + 1, device=self.device
            )
            self.main_candidates = torch.cat((eos, band)).sort().values
        candidates = self.main_candidates
        candidate_logits = logits  # the head here holds only the candidates
        window = history[-RAS_WINDOW_FRAMES:]
        fallback = self.reference_sampling
        if fallback is None:
            first = candidates[
                sample_top_k_top_p(
                    candidate_logits,
                    temperature,
                    top_k,
                    top_p,
                    check_finite=check_finite,
                )
            ]
            retry = candidates[
                sample_top_k_top_p(
                    candidate_logits,
                    RAS_TEMPERATURE,
                    RAS_TOP_K,
                    RAS_TOP_P,
                    check_finite=False,
                )
            ]
            # Only audio tokens are resampled, as in S2: the window starts with prompt
            # rows, which hold the user turn's eos, and a stop must not be redrawn.
            repeated = (window == first[:, None]).any(-1)
            repeated &= self.is_semantic(first)
        else:
            first = candidates[
                reference_sample(
                    candidate_logits,
                    temperature,
                    top_k,
                    top_p,
                    epsilon_cutoff,
                    check_finite=check_finite,
                )
            ]
            # Neither fallback applies the epsilon cutoff.
            if fallback == "argmax":
                retry = candidates[candidate_logits.float().argmax(-1)]
            else:
                retry = candidates[
                    reference_sample(
                        candidate_logits,
                        RAS_TEMPERATURE,
                        RAS_TOP_K,
                        RAS_TOP_P,
                        0.0,
                        check_finite=False,
                    )
                ]
            # Any repeated first draw is replaced, eos included.
            repeated = (window == first[:, None]).any(-1)
        main = torch.where(repeated, retry, first)
        c0 = (main - self.semantic_begin).clamp(0, self.config.vocab_size - 1)
        semantic = self.is_semantic(main)
        hidden = self.run_shared(hidden, c0, semantic, positions, frames)
        codes = [c0]
        for layer, head in zip(self.residual_layers, self.codebook_heads):
            hidden = layer(hidden, codes[-1], semantic, positions)
            if fallback is None:
                code = sample_top_k_top_p(
                    head(hidden), temperature, top_k, top_p, check_finite=check_finite
                )
            else:
                # No epsilon cutoff, and only codes the codec's residual codebooks hold.
                code = reference_sample(
                    head(hidden),
                    temperature,
                    top_k,
                    top_p,
                    0.0,
                    legal_column_count=RESIDUAL_CODEBOOK_SIZE,
                    check_finite=check_finite,
                )
            codes.append(code)
        return torch.stack((main, *codes), dim=-1)


@torch.no_grad()
def load_audio_decoder_weights(
    model: FishOmniAudioDecoder, weights: Iterable[tuple[str, Tensor]]
) -> None:
    """Copy audio_decoder* checkpoint tensors into model, each parameter exactly once."""
    targets = dict(model.named_parameters())
    loaded = set()
    for key, tensor in weights:
        name = next(
            (
                new + key[len(old) :]
                for old, new in TOWER_CHECKPOINT_PREFIXES.items()
                if key.startswith(old)
            ),
            None,
        )
        if name not in targets:
            raise ValueError(f"unknown tower weight {key}")
        if name in loaded:
            raise ValueError(f"tower weight filled twice: {key}")
        target = targets[name]
        if target.shape != tensor.shape:
            raise ValueError(f"{key}: shape {tensor.shape} != {target.shape}")
        value = tensor.to(device=target.device, dtype=target.dtype)
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"{key} cannot be represented in {target.dtype}")
        target.copy_(value)
        loaded.add(name)
    if missing := targets.keys() - loaded:
        raise ValueError(f"tower weights not loaded: {sorted(missing)[:8]}")


# ---- fish_speech/models/text2semantic/fish_omni/model.py ----

class FishOmniModel(nn.Module):
    """Drama 3 TTS model: backbone (over one or more devices) + codebook tower + tokenizer."""

    def __init__(
        self,
        config: FishOmniConfig,
        backbone: FishOmniBackbone,
        audio_decoder: FishOmniAudioDecoder,
        tokenizer: Tokenizer,
    ) -> None:
        super().__init__()
        self.config = config
        self.backbone = backbone
        self.audio_decoder = audio_decoder
        self.tokenizer = tokenizer
        # Decode state reused across requests; managed by fish_omni.generate.
        self.cache_capacity = 0
        self.decode_graphs: "Drama3DecodeGraphs | None" = None

    @property
    def dtype(self) -> torch.dtype:
        return self.backbone.dtype

    @property
    def device(self) -> torch.device:
        """Where frames are sampled and codes come out (the tower's device)."""
        return self.audio_decoder.device


# ---- fish_speech/models/text2semantic/sampling.py ----

DEFAULT_TEMPERATURE = 0.7


DEFAULT_TOP_P = 0.7


DEFAULT_TOP_K = 30


# ---- fish_speech/models/text2semantic/fish_omni/generate.py ----

DRAMA3_TTS_INSTRUCTION = "convert the provided text to speech"


DRAMA3_REFERENCE_INSTRUCTION = (
    "convert the provided text to speech reference to the following:"
)


DRAMA3_MESSAGE_END = "<|im_end|>\n"


DRAMA3_GENERATION_START = "<|im_start|>assistant\n<|voice|>"


DRAMA3_STRUCTURAL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|voice|>",
    "<|text|>",
    "<|interleave|>",
    "<|semantic:",
)


SPEAKER_TAG_PATTERN = re.compile(r"<\|speaker:([0-9]+)\|>")


MAX_SPEAKER_ID = 15


UNICODE_WHITE_SPACE = "".join(
    map(
        chr,
        (*range(0x9, 0xE), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B))
        + (0x2028, 0x2029, 0x202F, 0x205F, 0x3000),
    )
)


DRAMA3_MAX_PROMPT_ROWS = 4096


DRAMA3_DEFAULT_MAX_NEW_TOKENS = 1024


DRAMA3_PREFILL_CHUNK_SIZE = 128


DRAMA3_GRAPH_CAPACITY = DRAMA3_MAX_PROMPT_ROWS + DRAMA3_DEFAULT_MAX_NEW_TOKENS


DRAMA3_GRAPH_KV_BUCKETS = (1024, 2048, 4096, DRAMA3_GRAPH_CAPACITY)


FinishReason = Literal["eos", "length"]


class Drama3PromptTooLongError(InvalidInputError):
    """The prompt has more than DRAMA3_MAX_PROMPT_ROWS rows."""


def validate_drama3_text(text: str, location: str) -> None:
    """Non-empty, no structural tokens, and only canonical speaker tags 0..15."""
    if not text.strip(UNICODE_WHITE_SPACE):
        raise InvalidInputError(f"{location}: text must not be empty")
    for token in DRAMA3_STRUCTURAL_TOKENS:
        if token in text:
            raise InvalidInputError(
                f"{location}: {token} is written by the prompt builder"
            )
    for marker in re.finditer(r"<\|speaker", text):
        tag = SPEAKER_TAG_PATTERN.match(text, marker.start())
        digits = tag.group(1) if tag else ""
        if not digits or str(int(digits)) != digits or int(digits) > MAX_SPEAKER_ID:
            raise InvalidInputError(
                f"{location}: speaker tags must be <|speaker:0|> to "
                f"<|speaker:{MAX_SPEAKER_ID}|>; got {text!r}"
            )


def with_speaker_tag(text: str) -> str:
    """Prefix <|speaker:0|> unless a tag already leads the text after white space."""
    if SPEAKER_TAG_PATTERN.match(text.lstrip(UNICODE_WHITE_SPACE)) is None:
        return f"<|speaker:0|> {text}"
    return text


def build_drama3_prompt(
    text: str,
    tokenizer: Tokenizer,
    config: FishOmniConfig,
    prompt_texts: Sequence[str] = (),
    prompt_tokens: Sequence[torch.Tensor] = (),
    history: Sequence[tuple[str, torch.Tensor]] = (),
) -> torch.Tensor:
    """CPU int64 rows [rows, 1 + num_codebooks] ending in the open assistant voice turn.

    Text rows are [token, 0, ..., 0]; audio rows are [c0 + semantic_start, c0..cN-1].
    Every literal is tokenized on its own: tokenizing the joined string changes ids
    at the seams. history holds earlier (text, codes) chunks, written as completed
    user and assistant voice turns before the current one.
    """
    num_codebooks = config.audio_decoder.num_codebooks
    codebook_size = config.audio_decoder.vocab_size
    for token, expected in (
        ("<|semantic:0|>", config.semantic_start_token_id),
        (f"<|semantic:{codebook_size - 1}|>", config.semantic_end_token_id),
        ("<|im_end|>", config.eos_token_id),
    ):
        if tokenizer.token_to_id(token) != expected:
            raise ValueError(f"tokenizer/config mismatch for {token}")
    if len(prompt_texts) != len(prompt_tokens):
        raise InvalidInputError("every reference needs both a transcript and codes")
    validate_drama3_text(text, "text")

    def check_codes(codes: torch.Tensor, location: str) -> None:
        if (
            codes.dtype.is_floating_point
            or codes.dtype == torch.bool
            or codes.ndim != 2
            or codes.shape[0] != num_codebooks
            or codes.shape[1] == 0
        ):
            raise InvalidInputError(
                f"{location}: codes must be integer [{num_codebooks}, frames >= 1]; "
                f"got {codes.dtype} {tuple(codes.shape)}"
            )
        if codes.min() < 0 or codes.max() >= codebook_size:
            raise InvalidInputError(
                f"{location}: codes must be in [0, {codebook_size})"
            )

    segments: list[str | torch.Tensor] = [
        "<|im_start|>system\n",
        DRAMA3_REFERENCE_INSTRUCTION if prompt_tokens else DRAMA3_TTS_INSTRUCTION,
    ]

    for index, (transcript, codes) in enumerate(zip(prompt_texts, prompt_tokens), 1):
        location = f"reference {index}"
        validate_drama3_text(transcript, location)
        check_codes(codes, location)
        # The tag must follow "Text: " directly; leading white space moves behind it.
        tagged = with_speaker_tag(transcript)
        body = tagged.lstrip(UNICODE_WHITE_SPACE)
        tag = SPEAKER_TAG_PATTERN.match(body)
        leading = tagged[: len(tagged) - len(body)]
        transcript = tag.group(0) + leading + body[tag.end() :]
        segments += [f"\n\n[Reference {index}]\nText: {transcript}\nSpeech: ", codes]
    segments.append(DRAMA3_MESSAGE_END)
    for index, (turn_text, codes) in enumerate(history, 1):
        location = f"history {index}"
        validate_drama3_text(turn_text, location)
        check_codes(codes, location)
        segments += [
            "<|im_start|>user\n",
            with_speaker_tag(turn_text),
            DRAMA3_MESSAGE_END,
            DRAMA3_GENERATION_START,
            codes,
            DRAMA3_MESSAGE_END,
        ]
    segments += [
        "<|im_start|>user\n",
        with_speaker_tag(text),
        DRAMA3_MESSAGE_END,
        DRAMA3_GENERATION_START,
    ]

    rows = []
    for segment in segments:
        if isinstance(segment, str):
            ids = torch.tensor(tokenizer.encode(segment).ids, dtype=torch.long)
            text_rows = torch.zeros((len(ids), 1 + num_codebooks), dtype=torch.long)
            text_rows[:, 0] = ids
            rows.append(text_rows)
        else:
            codes = segment.to(device="cpu", dtype=torch.long)
            main = codes[:1] + config.semantic_start_token_id
            rows.append(torch.cat((main, codes)).T)
    rows = torch.cat(rows)
    if len(rows) > DRAMA3_MAX_PROMPT_ROWS:
        raise Drama3PromptTooLongError(
            f"prompt has {len(rows)} rows; at most {DRAMA3_MAX_PROMPT_ROWS}"
        )
    return rows


@torch.inference_mode()
def generate_drama3(
    model: FishOmniModel,
    prompt: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float = DEFAULT_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
    top_p: float = DEFAULT_TOP_P,
    epsilon_cutoff: float | None = None,
    prefill_chunk_size: int = DRAMA3_PREFILL_CHUNK_SIZE,
) -> tuple[torch.Tensor, FinishReason]:
    """Sample frames after the prompt rows; returns CPU [frames, 1 + N] without EOS.

    The tower cache of prompt row p is filled with frame p + 1 as its label; the
    last prompt row has none yet, so the first decode step writes that slot.
    epsilon_cutoff None leaves it to the tower's sampler (see resolve_epsilon_cutoff).
    """
    backbone, tower = model.backbone, model.audio_decoder
    # The default sampler keeps the top-ranked token whatever top_k is, so top_k < 1
    # would silently turn into greedy decoding; reference sampling reads it as no cap.
    if top_k < 1 and tower.reference_sampling is None:
        raise InvalidInputError(f"top_k must be at least 1; got {top_k}")
    epsilon_cutoff = resolve_epsilon_cutoff(tower.reference_sampling, epsilon_cutoff)
    prompt_rows = len(prompt)
    capacity = prompt_rows + max_new_tokens
    if max_new_tokens < 1 or capacity > model.config.text.max_position_embeddings:
        raise ValueError(
            f"max_new_tokens={max_new_tokens} does not fit after {prompt_rows} "
            "prompt rows"
        )
    graphs = Drama3DecodeGraphs.for_model(model, capacity)
    if graphs is None:
        ensure_drama3_caches(model, capacity)
    frames = torch.zeros(
        (capacity, prompt.shape[1]), dtype=torch.long, device=tower.device
    )
    frames[:prompt_rows] = prompt.to(tower.device)
    positions = torch.arange(capacity, device=tower.device)

    for start in range(0, prompt_rows, prefill_chunk_size):
        end = min(start + prefill_chunk_size, prompt_rows)
        chunk = frames[start:end]
        embeddings = tower.embed_backbone(chunk, backbone.embed(chunk[:, 0]))
        hidden = backbone(
            inputs_embeds=embeddings[None], input_pos=positions[start:end]
        )
        hidden = hidden[0].to(tower.device)
        paired_end = min(end, prompt_rows - 1)
        if paired_end > start:
            tower.prefill(
                hidden[: paired_end - start],
                positions[start:paired_end],
                frames[start:paired_end],
                frames[start + 1 : paired_end + 1],
            )
    hidden = hidden[-1:]
    produced, finish_reason = 0, "length"
    if graphs is not None:
        graphs.start(
            hidden,
            prompt_rows - 1,
            frames[:prompt_rows],
            temperature,
            top_k,
            top_p,
            epsilon_cutoff,
        )
    for step in told(range(max_new_tokens)):
        position = prompt_rows - 1 + step
        if graphs is not None:
            sampled, main = graphs.step(position)
        else:
            logits = backbone.compute_logits(hidden).to(tower.device)
            sampled = tower.decode_step(
                logits,
                hidden,
                positions[position : position + 1],
                frames[position : position + 1],
                frames[: position + 1, 0],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                epsilon_cutoff=epsilon_cutoff,
            )
            main = sampled[0, 0].item()
        if main == model.config.eos_token_id:
            finish_reason = "eos"
            break
        frames[position + 1] = sampled[0]
        produced += 1
        if graphs is None and step + 1 < max_new_tokens:
            embeddings = tower.embed_backbone(sampled, backbone.embed(sampled[:, 0]))
            hidden = backbone(
                inputs_embeds=embeddings[None],
                input_pos=positions[position + 1 : position + 2],
            )[0].to(tower.device)
    return frames[prompt_rows : prompt_rows + produced].cpu(), finish_reason


def resolve_epsilon_cutoff(
    reference_sampling: ReferenceSamplingFallback | None,
    epsilon_cutoff: float | None,
) -> float:
    """The main token's epsilon cutoff for a request, in [0, 1).

    Under reference sampling None means REFERENCE_EPSILON_CUTOFF and 0 turns the
    cutoff off; the default sampler has no cutoff and refuses a non-zero one.
    """
    if epsilon_cutoff is not None and not 0.0 <= epsilon_cutoff < 1.0:
        raise InvalidInputError(
            f"epsilon_cutoff must be in [0, 1); got {epsilon_cutoff}"
        )
    if reference_sampling is None:
        if epsilon_cutoff:
            raise InvalidInputError(
                "epsilon_cutoff needs reference sampling; start with "
                "--reference-sampling"
            )
        return 0.0
    return REFERENCE_EPSILON_CUTOFF if epsilon_cutoff is None else float(epsilon_cutoff)


def ensure_drama3_caches(model: FishOmniModel, capacity: int) -> None:
    """Grow the backbone and tower caches to capacity rows, reused across requests.

    Stale rows past a request's positions are masked out.
    """
    if model.cache_capacity >= capacity:
        return
    if model.decode_graphs is not None:
        # The graphs captured the old cache buffers.
        model.decode_graphs = None
        torch.cuda.empty_cache()
    model.backbone.setup_caches(max_batch_size=1, max_seq_len=capacity)
    model.audio_decoder.setup_caches(capacity)
    model.cache_capacity = capacity


class Drama3DecodeGraphs:
    """CUDA graphs of one decode step: lm_head -> tower (sample a frame) -> backbone.

    Eager decode is bound by kernel launches (thousands of small kernels per step).
    Captured once for a model on a single CUDA device; FISH_DRAMA3_CUDA_GRAPH=0 disables.
    """

    def __init__(self, model: FishOmniModel) -> None:
        backbone, tower = model.backbone, model.audio_decoder
        self.model = model
        device = tower.device
        width = 1 + model.config.audio_decoder.num_codebooks
        hidden_size = model.config.text.hidden_size
        self.hidden = torch.zeros((1, hidden_size), dtype=backbone.dtype, device=device)
        self.next_hidden = torch.zeros_like(self.hidden)
        self.position = torch.zeros(1, dtype=torch.long, device=device)
        self.frame = torch.zeros((1, width), dtype=torch.long, device=device)
        self.sampled = torch.zeros_like(self.frame)
        self.history = torch.full(
            (RAS_WINDOW_FRAMES,), -1, dtype=torch.long, device=device
        )
        self.temperature = torch.zeros((), dtype=torch.float32, device=device)
        self.top_k = torch.zeros((), dtype=torch.long, device=device)
        self.top_p = torch.zeros((), dtype=torch.float32, device=device)
        self.epsilon_cutoff = torch.zeros((), dtype=torch.float32, device=device)
        # The sampler is a Python branch of decode_step, frozen into the graphs.
        self.reference_sampling = tower.reference_sampling
        self.finite = torch.ones((), dtype=torch.bool, device=device)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.pool = torch.cuda.graph_pool_handle()
        capacity = self.graph_capacity(model)
        self.buckets = tuple(
            sorted({min(b, capacity) for b in DRAMA3_GRAPH_KV_BUCKETS})
        )

    @staticmethod
    def graph_capacity(model: FishOmniModel) -> int:
        return min(DRAMA3_GRAPH_CAPACITY, model.config.text.max_position_embeddings)

    @classmethod
    def for_model(
        cls, model: FishOmniModel, capacity: int
    ) -> "Drama3DecodeGraphs | None":
        """The model's graphs (captured on first use), or None to decode eagerly."""
        if os.environ.get("FISH_DRAMA3_CUDA_GRAPH", "1") == "0":
            return None
        if capacity > cls.graph_capacity(model):
            return None
        devices = {p.device for p in model.backbone.parameters()}
        devices.add(model.audio_decoder.device)
        if len(devices) != 1 or next(iter(devices)).type != "cuda":
            return None
        graphs = model.decode_graphs
        if (
            graphs is not None
            and graphs.reference_sampling != model.audio_decoder.reference_sampling
        ):
            # Captured with the other sampler.
            model.decode_graphs = None
            torch.cuda.empty_cache()
        if model.decode_graphs is None:
            # Captured before the first request's prefill, which resets the caches.
            ensure_drama3_caches(model, cls.graph_capacity(model))
            graphs = cls(model)
            with torch.cuda.device(model.audio_decoder.device):
                for kv_len in graphs.buckets:
                    graphs.capture(kv_len)
            model.decode_graphs = graphs
        return model.decode_graphs

    def tower_attentions(self) -> Iterator[TowerAttention]:
        tower = self.model.audio_decoder
        for layer in (*tower.shared_layers, *tower.residual_layers):
            yield layer.transformer_layer.attention

    def run(self, kv_len: int) -> None:
        backbone, tower = self.model.backbone, self.model.audio_decoder
        logits = backbone.compute_logits(self.hidden)
        self.finite.copy_(torch.isfinite(logits).all())
        sampled = tower.decode_step(
            logits,
            self.hidden,
            self.position,
            self.frame,
            self.history,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            epsilon_cutoff=self.epsilon_cutoff,
            check_finite=False,
        )
        self.sampled.copy_(sampled)
        embeddings = tower.embed_backbone(sampled, backbone.embed(sampled[:, 0]))
        hidden = backbone(
            inputs_embeds=embeddings[None],
            input_pos=self.position + 1,
            static_kv_len=kv_len,
        )
        self.next_hidden.copy_(hidden[0])

    def capture(self, kv_len: int) -> None:
        for attention in self.tower_attentions():
            attention.static_kv_len = kv_len
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.run(kv_len)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                self.run(kv_len)
            self.graphs[kv_len] = graph
        finally:
            for attention in self.tower_attentions():
                attention.static_kv_len = None

    def start(
        self,
        hidden: torch.Tensor,
        position: int,
        prompt_frames: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
        epsilon_cutoff: float = 0.0,
    ) -> None:
        """Load the state after prefill: last hidden row, its position and frame."""
        self.hidden.copy_(hidden)
        self.position.fill_(position)
        self.frame.copy_(prompt_frames[-1:])
        window = prompt_frames[-RAS_WINDOW_FRAMES:, 0]
        self.history.fill_(-1)
        self.history[RAS_WINDOW_FRAMES - len(window) :].copy_(window)
        self.temperature.fill_(temperature)
        self.top_k.fill_(top_k)
        self.top_p.fill_(top_p)
        self.epsilon_cutoff.fill_(epsilon_cutoff)

    def step(self, position: int) -> tuple[torch.Tensor, int]:
        """Sample the frame after position and run the backbone on it.

        Returns the frame [1, 1 + N] on the device and its main token.
        """
        kv_len = next(b for b in self.buckets if b >= position + 2)
        self.graphs[kv_len].replay()
        sampled = self.sampled.clone()
        status = torch.stack((sampled[0, 0], self.finite.long()))
        # Inputs of the next step, queued before the host waits on status.
        self.hidden.copy_(self.next_hidden)
        self.frame.copy_(sampled)
        self.history.copy_(torch.cat((self.history[1:], sampled[0, :1])))
        self.position.add_(1)
        main, finite = status.tolist()
        if not finite:
            raise FloatingPointError(
                "non-finite logits; refusing to sample invalid audio"
            )
        return sampled, main


# ---- fish_speech/models/text2semantic/fish_omni/chunking.py ----

DRAMA3_CHUNK_BYTES = 300


DRAMA3_CHUNK_MAX_SPEAKERS = 3


DRAMA3_HISTORY_RECENT_TURNS = 1


SENTENCE_ENDS = frozenset(".!?;。！？；…\n")


CLAUSE_MARKS = frozenset(",:，：、")


SPACES = frozenset(" ")


PROTECTED_SPAN = re.compile(
    r"<\|[^|>]*\|>|<([A-Za-z][\w-]*)\b[^>]*>.*?</\1>|\[[^\[\]]*\]", re.S
)


Piece = tuple[str, bool]  # (text, protected)


HistoryTurn = tuple[str, torch.Tensor]  # (chunk text, codes [num_codebooks, frames])


def utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _protected_pieces(text: str) -> list[Piece]:
    pieces, last = [], 0
    for match in PROTECTED_SPAN.finditer(text):
        if match.start() > last:
            pieces.append((text[last : match.start()], False))
        pieces.append((match.group(0), True))
        last = match.end()
    if last < len(text):
        pieces.append((text[last:], False))
    return pieces


def _breaks_at(text: str, index: int, marks: frozenset[str]) -> bool:
    if text[index] not in marks:
        return False
    # Keep decimals such as 3.14 in one piece.
    return not (
        text[index] == "."
        and 0 < index < len(text) - 1
        and text[index - 1].isdigit()
        and text[index + 1].isdigit()
    )


def _break_at_marks(pieces: list[Piece], length: int, marks: frozenset[str]):
    """Split free pieces longer than length bytes after each mark, keeping it."""
    out = []
    for text, protected in pieces:
        if protected or utf8_len(text) <= length:
            out.append((text, protected))
            continue
        start = 0
        for index in range(len(text)):
            if _breaks_at(text, index, marks):
                out.append((text[start : index + 1], False))
                start = index + 1
        if start < len(text):
            out.append((text[start:], False))
    return out


def _break_by_length(pieces: list[Piece], length: int) -> list[Piece]:
    """Split the free pieces still longer than length on character boundaries."""
    out = []
    for text, protected in pieces:
        if protected or utf8_len(text) <= length:
            out.append((text, protected))
            continue
        current, size = "", 0
        for char in text:
            if current and size + utf8_len(char) > length:
                out.append((current, False))
                current, size = "", 0
            current += char
            size += utf8_len(char)
        out.append((current, False))
    return out


def split_by_length(text: str, length: int = DRAMA3_CHUNK_BYTES) -> list[str]:
    """Chunks of about length bytes, packed sentence by sentence.

    Text is cut at every sentence end; a sentence still longer than length is cut
    at clause marks, then spaces, then on raw length. Adjacent pieces are then
    merged back up to length.
    """
    if not text.strip(UNICODE_WHITE_SPACE):
        return []
    if utf8_len(text) <= length:
        return [text]
    pieces = _break_at_marks(_protected_pieces(text), 0, SENTENCE_ENDS)
    for marks in (CLAUSE_MARKS, SPACES):
        pieces = _break_at_marks(pieces, length, marks)
    pieces = _break_by_length(pieces, length)

    chunks, current = [], ""
    for piece, _ in pieces:
        if current and utf8_len(current + piece) > length:
            chunks.append(current)
            current = ""
        current += piece
    chunks.append(current)
    return [
        chunk.strip(UNICODE_WHITE_SPACE)
        for chunk in chunks
        if chunk.strip(UNICODE_WHITE_SPACE)
    ]


def parse_speaker_segments(text: str) -> list[tuple[str, str]]:
    """(speaker id, text) per tagged segment; text before the first tag is speaker 0."""
    parts = SPEAKER_TAG_PATTERN.split(text)
    segments = [("0", parts[0])] if parts[0].strip(UNICODE_WHITE_SPACE) else []
    for speaker, body in zip(parts[1::2], parts[2::2]):
        if body.strip(UNICODE_WHITE_SPACE):
            segments.append((speaker, body))
    return segments


def split_drama3_text(
    text: str,
    max_bytes: int = DRAMA3_CHUNK_BYTES,
    max_speakers: int = DRAMA3_CHUNK_MAX_SPEAKERS,
) -> list[str]:
    """Generation chunks for text, in order.

    Untagged text is split by length. Tagged text is split into speaker segments
    (long ones cut further, each piece keeping its tag) and regrouped: a new chunk
    starts when a segment would bring in one speaker too many or exceed max_bytes,
    so A, B, A can share a chunk.
    """
    if SPEAKER_TAG_PATTERN.search(text) is None:
        return split_by_length(text, max_bytes)

    segments = []
    for speaker, body in parse_speaker_segments(text):
        for piece in split_by_length(body, max_bytes):
            segments.append((speaker, f"<|speaker:{speaker}|> {piece}"))

    chunks, batch, speakers, size = [], [], [], 0
    for speaker, segment in segments:
        new_speaker = speaker not in speakers
        too_many_speakers = new_speaker and len(speakers) >= max_speakers
        too_long = bool(batch) and size + utf8_len(segment) > max_bytes
        if too_many_speakers or too_long:
            chunks.append("\n".join(batch))
            batch, speakers, size = [], [], 0
            new_speaker = True
        batch.append(segment)
        if new_speaker:
            speakers.append(speaker)
        size += utf8_len(segment)
    if batch:
        chunks.append("\n".join(batch))
    return chunks


class Drama3History:
    """Context for the next chunk: the first chunk stays pinned, plus the latest
    DRAMA3_HISTORY_RECENT_TURNS chunks."""

    def __init__(self, recent_turns: int = DRAMA3_HISTORY_RECENT_TURNS) -> None:
        self.pinned: HistoryTurn | None = None
        self.recent: deque[HistoryTurn] = deque(maxlen=recent_turns)

    def push(self, text: str, codes: torch.Tensor) -> None:
        if self.pinned is None:
            self.pinned = (text, codes)
        else:
            self.recent.append((text, codes))

    def candidates(self) -> Iterator[list[HistoryTurn]]:
        """Histories to try, longest first: drop the oldest recent turns, then the
        pinned one, ending with no history."""
        pinned = [self.pinned] if self.pinned is not None else []
        recent = list(self.recent)
        for start in range(len(recent) + 1):
            yield pinned + recent[start:]
        if pinned:
            yield []


# ==== the makers' code ends ====


def tensors(root, wanted):
    """The tensors whose names begin with one of `wanted`, from the weight files that hold them."""
    from safetensors import safe_open

    places = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    for shard in sorted({file for name, file in places.items() if name.startswith(wanted)}):
        with safe_open(str(root / shard), framework="pt", device="cpu") as file:
            for name in file.keys():
                if name.startswith(wanted):
                    yield name, file.get_tensor(name)


@torch.no_grad()
def fill_backbone(backbone, root, heard):
    """The int4 weights into the backbone: experts stay packed, the other packed layers are unpacked to bfloat16.
    Of the head only the rows of the tokens it is asked for (`heard`)."""
    places = {**dict(backbone.named_parameters()), **dict(backbone.named_buffers())}
    missing = set(places)
    layers, packed = {}, {}  # what waits until it is whole

    def put(name, value):
        if places[name].shape != value.shape:
            raise ValueError("%s is %s in the file, %s here" % (name, tuple(value.shape), tuple(places[name].shape)))
        places[name].copy_(value)
        missing.remove(name)

    expert = re.compile(r"(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.(qweight|scales)")
    for name, value in tensors(root, ("model.", "lm_head.")):
        name = name.replace("model.language_model.", "model.")
        found = expert.fullmatch(name)
        if found:
            layer, number, part, kind = found.groups()
            whole = "%s.%s_%s" % (layer, "w2" if part == "down" else "w13", kind)
            if whole not in layers:
                layers[whole] = [torch.empty_like(places[whole], device="cpu"), 0]
            wait, half = layers[whole][0][int(number)], value.shape[1]
            (wait if part == "down" else wait[:, :half] if part == "gate" else wait[:, half:]).copy_(value)
            layers[whole][1] += value.numel()
            if layers[whole][1] == layers[whole][0].numel():
                put(whole, layers.pop(whole)[0])
            continue
        base, _, kind = name.rpartition(".")
        if kind not in ("qweight", "scales", "qzeros", "g_idx"):
            put(name, value[heard] if base == "lm_head" else value)
            continue
        held = packed.setdefault(base, {})
        held[kind] = value
        if len(held) == 4:
            order = torch.arange(len(held["g_idx"]), dtype=torch.int32) // INT4_GROUP_SIZE
            if not (held["qzeros"] == -0x77777778).all() or not torch.equal(held["g_idx"], order):
                raise ValueError("%s is not packed the way this adapter reads" % base)
            words, scales = held["qweight"][None].to(CARD), held["scales"][None].to(CARD)
            put(base + ".weight", unpack_int4(words, scales, torch.float32)[0].T)
            del packed[base]
    if missing:
        raise ValueError("%d tensors are not in the weights, such as %s" % (len(missing), min(missing)))


# ---- GGUF: ggml's packed blocks, unpacked on the card. The layouts and the tables are those of the package `gguf` of
# ggml-org (MIT, see NOTICE), written anew for torch. A block holds 256 weights: each kind takes the blocks as bytes
# [n, size] and gives whole numbers [n, groups, -1] and what each group is multiplied by [n, groups].


def half(b):
    return b.contiguous().view(torch.float16).float()


def word(b):
    return b.contiguous().view(torch.int16).int() & 0xFFFF


def bits(b, steps, mask):
    """Each number shifted down by each of `steps`, with the bits of `mask` kept, in a new last dimension."""
    tables = _STATE.setdefault("tables", {})
    key = tuple(steps), b.dtype, b.device  # kept: nothing may be copied to the card while a graph is captured
    if key not in tables:
        tables[key] = torch.tensor(steps, dtype=b.dtype, device=b.device)
    return (b.unsqueeze(-1) >> tables[key]) & mask


def table(name, device):
    """A codebook of ggml with every pattern of signs already in it: eight (IQ3_XXS: four) signed bytes in one number."""
    tables = _STATE.setdefault("tables", {})
    if name not in tables:
        from gguf import quants

        bytes7 = torch.frombuffer(bytearray(quants.IQ2_XXS.ksigns), dtype=torch.uint8).int()
        if name == "signs":
            tables[name] = bytes7.to(device)
            return tables[name]
        kind = getattr(quants, name)
        kind.init_grid()
        grid = torch.from_numpy(kind.grid.copy()).view(1, *kind.grid_shape)
        if name == "IQ1_S":  # -1, 0 or 1, moved up or down by an eighth: here in eighths
            made = torch.cat([8 * grid + 1, 8 * grid - 1])
        else:
            signs = {"IQ2_S": torch.arange(256), "IQ3_XXS": torch.arange(16)}.get(name, bytes7)
            made = grid * (1 - 2 * bits(signs.int(), range(grid.shape[-1]), 1)).unsqueeze(1)
        whole = torch.int32 if grid.shape[-1] == 4 else torch.int64
        tables[name] = made.to(torch.int8).contiguous().view(whole).flatten().to(device)
    return tables[name]


def looked_up(name, picks, groups):
    found = table(name, picks.device).index_select(0, picks.flatten())
    return found.view(torch.int8).view(len(picks), groups, -1)


def q3_k(b):
    low, high = bits(b[:, 96:104], (0, 4), 15).mT.flatten(1), bits(b[:, 104:108], (0, 2, 4, 6), 3).mT.flatten(1)
    two = bits(b[:, 32:96].view(-1, 2, 32), (0, 2, 4, 6), 3).mT.flatten(1)
    top = bits(b[:, :32], range(8), 1).mT.flatten(1)
    q = (two | top << 2).view(torch.int8) - 4
    return q.view(-1, 16, 16), half(b[:, 108:]) * ((low | high << 4).float() - 32)


def q6_k(b):
    low = bits(b[:, :128].view(-1, 2, 64), (0, 4), 15).mT.flatten(1)
    high = bits(b[:, 128:192].view(-1, 2, 32), (0, 2, 4, 6), 3).mT.flatten(1)
    q = (low | high << 4).view(torch.int8) - 32
    return q.view(-1, 16, 16), b[:, 192:208].contiguous().view(torch.int8) * half(b[:, 208:])


def q8_0(b):
    return b[:, 2:].contiguous().view(torch.int8).unsqueeze(1), half(b[:, :2])


def iq2_xxs(b):
    words = b[:, 2:].contiguous().view(torch.int32).view(-1, 8, 2)
    picks = b[:, 2:].view(-1, 8, 8)[..., :4].int() | bits(words[..., 1], (0, 7, 14, 21), 127) << 8
    return looked_up("IQ2_XXS", picks, 8), half(b[:, :2]) * 0.25 * (0.5 + (words[..., 1] >> 28 & 15))


def iq2_xs(b):
    return looked_up("IQ2_XS", word(b[:, 2:66]), 16), half(b[:, :2]) * 0.25 * (0.5 + bits(b[:, 66:], (0, 4), 15).flatten(1))


def iq2_s(b):
    picks = b[:, 2:34].int() | bits(b[:, 66:74].int(), (0, 2, 4, 6), 3).flatten(1) << 8 | b[:, 34:66].int() << 10
    return looked_up("IQ2_S", picks, 16), half(b[:, :2]) * 0.25 * (0.5 + bits(b[:, 74:], (0, 4), 15).flatten(1))


def iq3_xxs(b):
    words = b[:, 66:].contiguous().view(torch.int32)
    signs = table("signs", b.device)[bits(words, (0, 7, 14, 21), 127).flatten(1)]
    picks = b[:, 2:66].int() | bits(signs, (0, 4), 15).flatten(1) << 8
    return looked_up("IQ3_XXS", picks, 8), half(b[:, :2]) * 0.5 * (0.5 + (words >> 28 & 15))


def iq1_s(b):
    words = word(b[:, 34:])
    picks = (b[:, 2:34].int() | bits(words, (0, 3, 6, 9), 7).flatten(1) << 8).view(-1, 8, 4) | (words >> 15 << 11).unsqueeze(-1)
    return looked_up("IQ1_S", picks, 8), half(b[:, :2]) * 0.125 * (2 * (words >> 12 & 7) + 1)


def iq1_m(b):
    words = word(b[:, 48:])
    top = words >> 12
    whole = top[:, :1] | top[:, 1:2] << 4 | top[:, 2:3] << 8 | top[:, 3:] << 12
    scale = half(whole.to(torch.int32).view(torch.uint8).view(-1, 4)[:, :2])
    picks = b[:, :32].int() | bits(b[:, 32:48].int(), (0, 4), 15).flatten(1) << 8
    return looked_up("IQ1_S", picks, 16), scale * 0.125 * (2 * bits(words, (0, 3, 6, 9), 7).flatten(1) + 1)


def q4_k(b):
    d, m, both = b[:, 4:8], b[:, 8:12], b[:, 12:16]
    scale = torch.cat([d & 63, both & 15 | d >> 2 & 48], 1) * half(b[:, :2])
    least = torch.cat([m & 63, both >> 4 | m >> 2 & 48], 1) * half(b[:, 2:4])
    q = bits(b[:, 16:].view(-1, 4, 32), (0, 4), 15).mT.reshape(-1, 8, 32)
    return q, scale, least


KINDS = {
    "Q3_K": (q3_k, 110),
    "Q4_K": (q4_k, 144),
    "Q6_K": (q6_k, 210),
    "Q8_0": (q8_0, 34),
    "IQ1_S": (iq1_s, 50),
    "IQ1_M": (iq1_m, 56),
    "IQ2_XXS": (iq2_xxs, 66),
    "IQ2_XS": (iq2_xs, 74),
    "IQ2_S": (iq2_s, 82),
    "IQ3_XXS": (iq3_xxs, 98),
}


def unpack(kind, packed, dtype):
    """Packed rows [..., bytes] -> [..., weights] in dtype."""
    read, size = KINDS[kind]
    whole, scale, *least = read(packed.reshape(-1, size))
    values = whole.to(dtype) * scale.unsqueeze(-1).to(dtype)
    if least:
        values = values - least[0].unsqueeze(-1).to(dtype)
    return values.view(*packed.shape[:-1], -1)


class PackedExperts(MoEExperts):
    """The experts of one layer as the GGUF holds them; only those a token picks are unpacked."""

    def __init__(self, w13, w2):
        nn.Module.__init__(self)
        self.num_experts, self.hidden = w2[1].shape[:2]
        self.kinds = w13[0], w2[0]
        self.register_buffer("w13", w13[1])
        self.register_buffer("w2", w2[1])

    def expert_weights(self, index, dtype):
        return unpack(self.kinds[0], self.w13[index], dtype), unpack(self.kinds[1], self.w2[index], dtype)


class PackedEmbedding(nn.Module):
    """The embeddings as the GGUF holds them; only the rows asked for are unpacked."""

    def __init__(self, kind, rows):
        super().__init__()
        self.kind = kind
        self.register_buffer("rows", rows)

    def forward(self, ids):
        return unpack(self.kind, self.rows[ids], torch.bfloat16)


class Gguf:
    """The tensors of a GGUF file, read when asked for."""

    def __init__(self, file):
        from gguf import GGUFReader

        self.reader = GGUFReader(str(file))
        self.places = {tensor.name: tensor for tensor in self.reader.tensors}

    def packed(self, name, rows=slice(None)):
        """What kind it is, and its rows on the card as they are in the file."""
        tensor = self.places[name]
        return tensor.tensor_type.name, torch.from_numpy(np.array(tensor.data[rows])).to(CARD)

    def whole(self, name, rows=slice(None)):
        kind, data = self.packed(name, rows)
        if kind == "BF16":
            return data.contiguous().view(torch.bfloat16).float()
        return data.float() if kind in ("F32", "F16") else unpack(kind, data, torch.float32)


# Names in the GGUF: what llama.cpp calls the parts of this network.
GGUF_LAYER = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "post_attention_norm",
    "mlp.gate": "ffn_gate_inp",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
    "mlp.shared_expert_gate": "ffn_gate_inp_shexp",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_z": "attn_gate",
    "linear_attn.in_proj_b": "ssm_beta",
    "linear_attn.in_proj_a": "ssm_alpha",
    "linear_attn.conv1d": "ssm_conv1d",
    "linear_attn.norm": "ssm_norm",
    "linear_attn.out_proj": "ssm_out",
}
GGUF_TOWER = {
    "semantic_embedding": "embd",
    "codebook_embedding": "embd",
    "enorm": "enorm",
    "hnorm": "hnorm",
    "eh_proj": "eh_proj",
    "final_layernorm": "out_norm",
    "transformer_layer.attention.wo": "attn_out",
    "transformer_layer.attention.q_norm": "attn_q_norm",
    "transformer_layer.attention.k_norm": "attn_k_norm",
    "transformer_layer.attention_norm": "ln1",
    "transformer_layer.ffn_norm": "ln2",
    "transformer_layer.feed_forward.w1": "ffn_gate",
    "transformer_layer.feed_forward.w2": "ffn_down",
    "transformer_layer.feed_forward.w3": "ffn_up",
}


def put(place, value, name):
    if place.numel() != value.numel():
        raise ValueError("%s is %s in the file, %s here" % (name, tuple(value.shape), tuple(place.shape)))
    place.copy_(value.view(place.shape))


@torch.no_grad()
def fill_backbone_gguf(backbone, file, heard):
    """The GGUF into the backbone: experts and embeddings stay as packed as they are, the rest is unpacked to bfloat16."""
    head = backbone.lm_head.weight
    put(head, file.whole("output.weight", heard), "output")
    put(backbone.model.norm.weight, file.whole("output_norm.weight") - 1, "output_norm")
    backbone.model.embed_tokens = PackedEmbedding(*file.packed("token_embd.weight"))
    for i, layer in enumerate(backbone.model.layers):
        at = "blk.%d." % i
        gate, up = (file.packed(at + "ffn_%s_exps.weight" % part) for part in ("gate", "up"))
        if gate[0] != up[0]:
            raise ValueError("the experts of layer %d are not packed the way this adapter reads" % i)
        w13 = gate[0], torch.cat([gate[1], up[1]], 1)
        layer.mlp.experts = PackedExperts(w13, file.packed(at + "ffn_down_exps.weight"))
        for name, place in layer.named_parameters():
            part, _, kind = name.rpartition(".")
            if kind == "dt_bias":
                value = file.whole(at + "ssm_dt.bias")
            elif kind == "A_log":
                value = (-file.whole(at + "ssm_a")).log()
            else:
                value = file.whole(at + GGUF_LAYER[part] + "." + kind)
                if part.endswith(("_layernorm", "q_norm", "k_norm")):
                    value = value - 1  # llama.cpp keeps 1 + weight
            if part.startswith("linear_attn"):
                value = heads_back(layer.linear_attn, part.rpartition(".")[2], value)
            put(place, value, at + name)


def heads_back(mixer, part, value):
    """llama.cpp lays the value heads out as 0, 2, 4 .. 1, 3, 5 ..: back to 0, 1, 2 .."""
    if part == "norm":
        return value
    each = mixer.num_v_heads // mixer.num_k_heads
    if part == "out_proj":
        return value.view(len(value), each, mixer.num_k_heads, -1).transpose(1, 2).flatten(1)
    keys = len(value) - mixer.value_dim if part in ("in_proj_qkv", "conv1d") else 0
    heads = value[keys:].reshape(each, mixer.num_k_heads, -1).transpose(0, 1).reshape(value[keys:].shape)
    return torch.cat([value[:keys], heads])


@torch.no_grad()
def fill_tower_gguf(tower, file):
    """The network that speaks the codes, from the file beside the GGUF."""
    at = "a.gen.code."
    books = tower.codebook_embeddings.weight.chunk(len(tower.codebook_heads) + 1)
    for i, place in enumerate(books):  # one at a time, as a small card has little room left
        put(place, file.whole(at + "embd.weight", i), "embd")
    for i, head in enumerate(tower.codebook_heads):
        put(head.weight, file.whole(at + "head.weight", i), "head")
    for i, layer in enumerate([*tower.shared_layers, *tower.residual_layers]):
        for name, place in layer.named_parameters():
            part, _, _ = name.rpartition(".")
            if part.endswith("wqkv"):
                value = torch.cat([file.whole("%sblk.%d.attn_%s.weight" % (at, i, p)) for p in ("q", "gate", "k", "v")])
            else:
                value = file.whole("%sblk.%d.%s.weight" % (at, i, GGUF_TOWER[part]))
            put(place, value - 1 if part.endswith("norm") else value, name)


def load_codec(file):
    """The codec of modded_dac_vq.yaml, in float32."""
    weights = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
    weights = {n.removeprefix("generator."): v for n, v in weights.get("state_dict", weights).items()}
    weights = {n: v for n, v in weights.items() if not n.endswith(("freqs_cis", "causal_mask"))}
    for old, new in ((".parametrizations.weight.original0", ".parametrizations.weight.original1"), (".weight_g", ".weight_v")):
        for name in [n for n in weights if n.endswith(old)]:
            layer = name.removesuffix(old)
            weights[layer + ".weight"] = torch._weight_norm(weights.pop(layer + new).float(), weights.pop(name).float(), 0)

    def turner():
        config = ModelArgs(n_layer=8, n_head=16, dim=1024, intermediate_size=3072)
        return WindowLimitedTransformer(config, input_dim=1024, window_size=128)

    def small(**sizes):
        return ModelArgs(block_size=8192, **sizes)

    with torch.device("meta"):
        books = DownsampleResidualVectorQuantize(pre_module=turner(), post_module=turner())
        codec = DAC(quantizer=books, encoder_transformer_layers=[0, 0, 0, 4], transformer_general_config=small)
    codec.load_state_dict(weights, assign=True)
    for part in codec.modules():
        if isinstance(part, WindowLimitedTransformer):  # worked out, not in the weights
            turns = precompute_freqs_cis(327680, part.config.head_dim, part.config.rope_base)
            part.register_buffer("freqs_cis", turns, persistent=False)
    codec.to(CARD, torch.float32).train(False).requires_grad_(False)
    hearing(codec, "cpu")
    return codec


def hearing(codec, device):
    """The half of the codec that hears a clip: on the card only while it does."""
    for part in (codec.encoder, codec.quantizer.downsample, codec.quantizer.pre_module):
        part.to(device)
    torch.cuda.empty_cache()


def load(report, clip=None):
    """The network, the codec and the codes of the clip, which is heard first: that needs room of its own on the card."""
    if "codec" not in _STATE:
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False  # the codec in full float32
        _STATE.update(codec=load_codec(model_dir(REPO) / "codec.pth"), voices={})
    voice = hear(_STATE["codec"], clip) if clip else None
    if "model" not in _STATE:
        from tokenizers import Tokenizer

        report.message("Loading Drama 3")
        started, root = time.time(), model_dir(REPO)
        settings = json.loads((root / "config.json").read_text(encoding="utf-8"))
        name = build_settings().get("gguf")
        file = Gguf(model_dir(GGUF_REPO) / name) if name else None
        if file:  # some of the files leave out the experts that are picked least
            settings["text_config"]["num_experts"] = file.places["blk.0.ffn_gate_inp.weight"].data.shape[0]
        config = FishOmniConfig.from_dict(settings)
        with torch.device("meta"):
            backbone = FishOmniBackbone(config.text, dtype=torch.bfloat16)
            tower = FishOmniAudioDecoder(config, dtype=torch.bfloat16)
            heard = [config.eos_token_id, *range(tower.semantic_begin, tower.semantic_end + 1)]  # in the tower's order
            backbone.lm_head = nn.Linear(config.text.hidden_size, len(heard), bias=False, dtype=torch.bfloat16)
        if file:
            backbone.model.embed_tokens = nn.Identity()
            for layer in backbone.model.layers:
                layer.mlp.experts = nn.Identity()
            backbone.to_empty(device=CARD)
            fill_backbone_gguf(backbone, file, sorted(heard))
            tower.to_empty(device=CARD)
            fill_tower_gguf(tower, Gguf(model_dir(GGUF_REPO) / "mmproj-drama3-q8_0.gguf"))
        else:
            backbone.to_empty(device=CARD)
            fill_backbone(backbone, root, sorted(heard))
            tower.to_empty(device=CARD)
            load_audio_decoder_weights(tower, tensors(root, ("audio_decoder",)))
        tower.reference_sampling = "argmax"  # the makers' own way of drawing, with its settings below
        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        model = FishOmniModel(config, backbone, tower, tokenizer).train(False).requires_grad_(False)
        _STATE["model"] = model
        print("[drama3] loaded in %.1f s, %.1f GB" % (time.time() - started, torch.cuda.memory_allocated() / 1e9))
    return _STATE["model"], _STATE["codec"], voice


def hear(codec, file):
    """The codes of a clip, of which 30 seconds are heard."""
    key = (file, os.path.getmtime(file))
    if key not in _STATE["voices"]:
        ask = [ffmpeg(), "-nostdin", "-v", "error", "-i", file, "-vn", "-ac", "1", "-ar", "44100", "-t", "30", "-f", "f32le", "-"]
        done = subprocess.run(ask, capture_output=True, creationflags=0x08000000 if os.name == "nt" else 0)
        if done.returncode or not done.stdout:
            raise ValueError("no sound could be read from the voice clip")
        sound = torch.frombuffer(bytearray(done.stdout), dtype=torch.float32).to(CARD)
        hearing(codec, CARD)
        codes, lengths = codec.encode(sound[None, None], torch.tensor([len(sound)], device=CARD))
        hearing(codec, "cpu")
        _STATE["voices"] = {key: codes[0, :, : int(lengths[0])].cpu()}
    return _STATE["voices"][key]


def sounded(codec, codes, step=256, before=64):
    """The sound of the codes, a few seconds at a time. The decoder looks back only, and by less than before."""
    hidden, sound = codec.quantizer.decode(codes), []
    for start in range(0, hidden.shape[-1], step):
        lead = min(start, before)
        piece = codec.decoder(hidden[..., start - lead : start + step])[0, 0]
        sound.append(piece[lead * codec.hop_length :].float().cpu())
    return torch.cat(sound)


def prompt_for(model, text, voice, history):
    """The prompt of one part, with as much of what was spoken before as fits."""
    for turns in history.candidates():
        try:
            return build_drama3_prompt(text, model.tokenizer, model.config, *voice, history=turns)
        except Drama3PromptTooLongError as error:
            too_long = error
    raise too_long


def number(inputs, name, plain):
    value = inputs.get(name)
    return plain if value in (None, "") else float(value)


@torch.inference_mode()
def generate(inputs, out, report):
    text = str(inputs.get("text") or "").strip()
    if not text:
        raise ValueError("text is required")
    clip, words = inputs.get("reference") or None, str(inputs.get("reference_text") or "").strip()
    if isinstance(clip, dict):
        clip = clip.get("path")
    if clip and not words:
        raise ValueError("reference_text is required with a voice clip: the exact words spoken in it")
    seed = int(inputs.get("seed") or 7)
    settings = {"temperature": number(inputs, "temperature", 1.0), "top_p": number(inputs, "top_p", 1.0)}
    settings["top_k"] = int(number(inputs, "top_k", 0))
    longest = max(8, min(DRAMA3_DEFAULT_MAX_NEW_TOKENS, int(number(inputs, "max_seconds", 45) * 44100 / 2048)))

    model, codec, heard = load(report, str(clip) if clip else None)
    voice = ([words], [heard]) if clip else ([], [])
    parts, history, sound = split_drama3_text(text) or [text], Drama3History(), []
    _STATE.update(report=report, parts=len(parts))
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    torch.manual_seed(seed)
    for i, part in enumerate(parts):
        _STATE["part"] = i
        prompt = prompt_for(model, part, voice, history)
        room = Drama3DecodeGraphs.graph_capacity(model) - len(prompt)
        frames, end = generate_drama3(model, prompt, max_new_tokens=min(longest, room), **settings)
        if end != "eos":
            print("[drama3] part %d reached its longest length: its end may be missing" % (i + 1))
        if len(frames):
            codes = frames[:, 1:].T.contiguous()
            history.push(part, codes)
            torch.cuda.empty_cache()
            sound.append(sounded(codec, codes[None].to(CARD)))
        report.progress(0.1 + 0.85 * (i + 1) / len(parts))
    if not sound:
        raise RuntimeError("the model made no sound for this text; try another seed")
    samples = torch.cat(sound).numpy()

    name = "drama3-%d.wav" % seed
    with wave.open(os.path.join(str(out), name), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(44100)
        file.writeframes((samples.clip(-1, 1) * 32767).round().astype("<i2").tobytes())
    took = time.time() - started
    print("[drama3] %.2f s of speech in %.1f s, %d parts" % (len(samples) / 44100, took, len(parts)))
    print("[drama3] at most %.1f GB of the card" % (torch.cuda.max_memory_allocated() / 1e9))
    return {"kind": "audio", "files": [name], "seed": seed}
