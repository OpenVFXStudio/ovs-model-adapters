"""MiniMax H3 (FL2VA): a video of 4.5 to 14 s with its own stereo sound, from words, from a first picture, from a last
one, or on the way from one to the other.

It runs in diffusers' own MiniMaxH3Blocks, with the makers' settings (30 steps, their schedule). Two parts are read from
Unsloth's GGUF files: the transformer, pruned (a table of 1025 rows stands where a timestep was turned into each block's
modulation), and the first 50 layers of Qwen3-VL-32B, which read the prompt. The decoders are MiniMax's own files.
Sources: https://huggingface.co/MiniMaxAI/MiniMax-H3, https://huggingface.co/unsloth/MiniMax-H3-GGUF
"""

import hashlib
import json
import os
import re
import subprocess
import time
import wave

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

ID = "minimax-h3"
PARTS = ("text_encoder", "transformer", "vae", "audio_vae")
FPS = 24
STEPS = 30  # the model card's
SHIFT, SOUND_SHIFT = 12.0, 3.0  # the checkpoint's own schedules
FRAMES = [17 * n + 5 for n in range(6, 21)]  # what the video decoder takes: 107 to 345 frames, 4.46 to 14.38 s
ASPECTS = {"9:16": (9, 16), "16:9": (16, 9), "1:1": (1, 1), "3:4": (3, 4), "4:3": (4, 3), "21:9": (21, 9)}

CLASSES = {
    "transformer": "diffusers:MiniMaxH3Transformer3DModel",
    "text_encoder": "transformers:Qwen3VLForConditionalGeneration",
    "vae": "diffusers:AutoencoderKLMiniMaxH3",
    "audio_vae": "diffusers:AutoencoderKLMiniMaxH3Audio",
}

# MiniMaxAI/MiniMax-H3 transformer/config.json
TRANSFORMER_CONFIG = {
    "num_attention_heads": 56, "attention_head_dim": 128, "hidden_size": 5376, "num_layers": 50,
    "num_refiner_layers": 2, "ffn_dim": 14336, "in_channels": 24, "audio_in_channels": 32, "patch_size": [1, 2, 2],
    "text_dim": 5120, "freq_dim": 256, "time_embed_hidden_dim": 5376, "time_embed_dim": 2688, "rope_freq_dim": 16,
    "rope_theta": 10000.0, "norm_eps": 1e-05, "qk_norm_eps": 1e-05, "final_norm_eps": 1e-05,
}
# MiniMaxAI/MiniMax-H3 text_encoder/config.json (Qwen3-VL-32B; the GGUF holds its first 50 decoder layers)
TEXT_ENCODER_CONFIG = {
    "architectures": ["Qwen3VLForConditionalGeneration"], "image_token_id": 151655, "model_type": "qwen3_vl",
    "text_config": {
        "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 151643, "dtype": "bfloat16",
        "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu", "hidden_size": 5120,
        "initializer_range": 0.02, "intermediate_size": 25600, "max_position_embeddings": 262144,
        "model_type": "qwen3_vl_text", "num_attention_heads": 64, "num_hidden_layers": 64, "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"},
        "rope_theta": 5000000, "use_cache": False, "vocab_size": 151936,
    },
    "tie_word_embeddings": False, "video_token_id": 151656,
    "vision_config": {
        "deepstack_visual_indexes": [8, 16, 24], "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
        "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 4304, "model_type": "qwen3_vl",
        "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 5120, "patch_size": 16,
        "spatial_merge_size": 2, "temporal_patch_size": 2,
    },
    "vision_end_token_id": 151653, "vision_start_token_id": 151652,
}
TE_LAYERS = 50  # MiniMax-H3 reads hidden_states[50]


def log(msg):
    print(("[%s] " % ID + msg).encode("ascii", "replace").decode("ascii"), flush=True)


def _dev():
    from ovs_engine.util import device
    return torch.device(device())


def _gguf_file(path, variant):
    """Exactly the variant's own file, never the first .gguf a search finds."""
    want = (variant or {}).get("file")
    if not want:
        raise RuntimeError("the variant names no GGUF file")
    if os.path.isfile(path):
        if os.path.basename(path) == os.path.basename(want):
            return path
    elif os.path.isfile(os.path.join(path, want)):
        return os.path.join(path, want)
    raise FileNotFoundError("%s not found under %s" % (want, path))


def _sub(path, part):
    """The folder `part` of the makers' repository. OVS hands over <snapshot>/<name of the part here>, which is another
    folder when the makers call it differently (vae_diffusers for the part vae)."""
    for d in (os.path.join(path, part), os.path.join(os.path.dirname(path), part), path):
        if os.path.isfile(os.path.join(d, "config.json")):
            return d
    raise FileNotFoundError("no %s/config.json near %s" % (part, path))


# ---------------------------------------------------------------- weights

def _load_gguf(file):
    """The file's tensors as views of the memory-mapped file: loading takes no RAM of its own, and OVS points the
    weights back at the file when it parks the part. diffusers' own reader copies every tensor."""
    import warnings
    import gguf
    from diffusers.quantizers.gguf.utils import SUPPORTED_GGUF_QUANT_TYPES, GGUFParameter
    plain = (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # "the given NumPy array is not writable": never written
        for t in gguf.GGUFReader(file).tensors:
            q = t.tensor_type
            if q not in plain and q not in SUPPORTED_GGUF_QUANT_TYPES:
                raise ValueError("%s: quantization %s is not supported" % (t.name, q))
            w = torch.from_numpy(t.data)
            out[t.name] = w if q in plain else GGUFParameter(w, quant_type=q)
    return out


def _plain(sd, keep):
    """Quantized weights of Linears (`keep`) stay as they are; every other tensor becomes an ordinary one."""
    import gguf
    from diffusers.quantizers.gguf.utils import GGUFParameter, dequantize_gguf_tensor
    whole = {gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32}
    out = {}
    for k, v in sd.items():
        if isinstance(v, GGUFParameter) and (v.quant_type in whole or not keep(k, v)):
            v = dequantize_gguf_tensor(v)
        out[k] = v
    return out


def _install(model, sd, dtype_of):
    """Puts `sd` into a model built on the meta device: GGUF weights as they are, the rest as dtype_of(name)."""
    from diffusers.quantizers.gguf.utils import GGUFParameter
    missing = {k for k, p in model.named_parameters() if p.device.type == "meta"}
    for k, v in sd.items():
        where, _, name = k.rpartition(".")
        mod = model.get_submodule(where) if where else model
        if name in mod._parameters:
            if isinstance(v, GGUFParameter):
                v.requires_grad_(False)
                mod._parameters[name] = v
            else:
                v = v.reshape(mod._parameters[name].shape).to(dtype_of(k))
                mod._parameters[name] = nn.Parameter(v.contiguous(), requires_grad=False)
            missing.discard(k)
        elif name in mod._buffers:
            mod._buffers[name] = v.reshape(mod._buffers[name].shape).to(mod._buffers[name].dtype)
        else:
            raise RuntimeError("unexpected weight %s" % k)
    left = sorted(missing) + [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if left:
        raise RuntimeError("weights missing from the file: %s" % ", ".join(left[:8]))


class _TimeTable(nn.Module):
    """The pruned file keeps the timestep's path into the blocks as a table: 1025 rows over t in [0, 1], read between
    two rows. It stands where the model turns a timestep into its features."""

    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table.float(), persistent=False)

    def forward(self, t):
        n = self.table.shape[0] - 1
        x = t.float().clamp(0, 1) * n
        low = x.floor().long().clamp(0, n)
        w = (x - low.float()).unsqueeze(-1)
        return self.table[low] * (1 - w) + self.table[(low + 1).clamp(max=n)] * w


class _Pass(nn.Module):
    """Stands in for the timestep MLP, which the table already holds."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)  # the model asks it for its dtype

    def forward(self, x):
        return x.float()


class _Modulation(nn.Module):
    """A block's shift, scale and gate, from the table's few numbers."""

    def __init__(self, rank, hidden_size, kinds):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(rank, 6 * hidden_size * kinds, bias=True)

    def forward(self, temb):
        out = self.linear(temb.to(self.linear.weight.dtype))
        return out.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class _Out(nn.Module):
    def __init__(self, norm, rank, hidden_size):
        super().__init__()
        self.norm = norm
        self.linear = nn.Linear(rank, 2 * hidden_size, bias=True)

    def forward(self, hidden_states, temb, timestep_indices):
        shift, scale = self.linear(temb.to(self.linear.weight.dtype)).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)


CHUNK_ROWS = 8192


def _in_slices(ff):
    """The feed-forward in slices of rows: its 28672-wide middle would take 2.4 GB at 6 s of 768p video and 6 GB at
    14 s, which pushes a 32 GB card into shared memory. The result is the same."""
    whole = ff.forward

    def forward(hidden_states, *a, **k):
        n = hidden_states.shape[-2]
        if n <= CHUNK_ROWS:
            return whole(hidden_states, *a, **k)
        return torch.cat([whole(hidden_states[..., i:i + CHUNK_ROWS, :], *a, **k) for i in range(0, n, CHUNK_ROWS)], dim=-2)
    ff.forward = forward


def load_transformer(file):
    from accelerate import init_empty_weights
    from diffusers.loaders.single_file_utils import convert_minimax_h3_transformer_checkpoint_to_diffusers
    from diffusers.quantizers.gguf.utils import _replace_with_gguf_linear
    t0 = time.time()
    sd = _load_gguf(file)
    table = sd.pop("adaln_t_table").float()
    if table.shape[0] != 1025:  # some files have it the other way round
        table = table.t().contiguous()
    from diffusers import MiniMaxH3Transformer3DModel
    cfg = dict(TRANSFORMER_CONFIG)
    sd = convert_minimax_h3_transformer_checkpoint_to_diffusers(sd, cfg, qkv_layout="stacked")
    with init_empty_weights():
        model = MiniMaxH3Transformer3DModel(**cfg)
    sd = _plain(sd, lambda k, v: k.endswith(".weight") and v.dim() == 2)
    # The table and what reads it are real and small; their weights come from the file with the rest.
    rank, width = table.shape[1], cfg["hidden_size"]
    model.time_proj, model.time_embedder = _TimeTable(table), _Pass()
    for block in model.transformer_blocks:
        block.adaln_proj = _Modulation(rank, width, 3)  # text, picture, sound
    model.norm_out = _Out(model.norm_out.norm, rank, width)
    for block in [*model.transformer_blocks, *model.token_refiner.refiner_blocks]:
        _in_slices(block.ff)
    _replace_with_gguf_linear(model, torch.bfloat16, sd)
    _install(model, sd, lambda k: torch.float32 if any(s in k for s in ("proj_in", "proj_out", "rope")) else torch.bfloat16)
    model.eval().requires_grad_(False)
    log("transformer %s loaded in %.0f s" % (os.path.basename(file), time.time() - t0))
    return model


def load_text_encoder(file):
    """Qwen3-VL-32B's first 50 layers: H3 reads what comes out of the 50th."""
    from accelerate import init_empty_weights
    from diffusers.quantizers.gguf.utils import _replace_with_gguf_linear
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    t0 = time.time()
    cfg = Qwen3VLConfig.from_dict(json.loads(json.dumps(TEXT_ENCODER_CONFIG)))
    cfg.text_config.num_hidden_layers = TE_LAYERS
    with init_empty_weights():
        te = Qwen3VLForConditionalGeneration(cfg)
    te.model.language_model.norm = nn.Identity()  # the 50th layer's output, before any norm
    te.lm_head = nn.Identity()
    sd = {}
    for k, v in _load_gguf(file).items():
        if k.startswith("model."):
            sd["model.language_model." + k[len("model."):]] = v
        elif k.startswith("visual."):
            sd["model." + k] = v
        else:
            raise RuntimeError("unexpected text encoder weight %s" % k)
    sd = _plain(sd, lambda k, v: k.endswith(".weight") and v.dim() == 2 and "embed_tokens" not in k and "pos_embed" not in k)
    _replace_with_gguf_linear(te, torch.bfloat16, sd)
    _install(te, sd, lambda k: torch.bfloat16)
    te.config.text_config.num_hidden_layers = 64  # diffusers looks for the whole model's number
    te.eval().requires_grad_(False)
    log("text encoder %s loaded in %.0f s" % (os.path.basename(file), time.time() - t0))
    return te


# ---------------------------------------------------------------- the parts taking turns on the graphics card

# This run: its report, its steps. The hooks below stay on a part for as long as it is loaded and read it here.
_RUN = {}


def _turn(part):
    """`part` alone on the card: the others go back to RAM (a GGUF one to its file, without a copy)."""
    r = _RUN["report"]
    for other in PARTS:
        if other != part and r.on_gpu(other):
            r.park(other)
    r.use(part)


def _retry(part, call, vae=None):
    """`call()`; short of graphics memory, once more with the cache emptied, then a VAE in tiles."""
    for tiles in (False, True):
        try:
            return call()
        except torch.OutOfMemoryError as e:
            log("%s is short of memory: %s" % (part, str(e).splitlines()[0][:200]))
        _turn(part)
        torch.cuda.empty_cache()
        if not tiles:
            continue
        if vae is None or getattr(vae, "use_tiling", False) or not callable(getattr(vae, "enable_tiling", None)):
            break  # H3's own VAEs work in tiles from the start
        _RUN["report"].message("In tiles: short of graphics memory")
        vae.enable_tiling()
        try:
            return call()
        finally:
            vae.disable_tiling()
    raise RuntimeError("Not enough graphics memory for the %s, even alone on the card. Close other programs that use the "
                       "card, or make it smaller or shorter." % part.replace("_", " "))


class _Last:
    """What the text model gives, with only the layer H3 reads: all 51 of them took 12 GB with pictures in the prompt."""

    def __init__(self, last):
        self.last_hidden_state = last
        self.hidden_states = self

    def __getitem__(self, i):
        if i not in (TE_LAYERS, -1):
            raise IndexError("only hidden_states[%d] is kept" % TE_LAYERS)
        return self.last_hidden_state


def _digest(inputs):
    h = hashlib.sha256()
    for name in sorted(inputs):
        v = inputs[name]
        h.update(name.encode())
        if torch.is_tensor(v):
            v = v.detach().cpu()
            h.update(repr((tuple(v.shape), v.dtype)).encode())
            v = (v.float() if v.is_floating_point() else v).contiguous().numpy().tobytes()
        h.update(v if isinstance(v, bytes) else repr(v).encode())
    return h.hexdigest()


def _hook_text_encoder(te):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    inner, whole = te.model, te.model.forward

    def forward(**k):
        if not _RUN:  # used by a pipeline of its own (kit.pipe), not by `run`
            return whole(**k)
        r = _RUN["report"]
        r.phase("prompt")
        k["output_hidden_states"] = False

        def encode():
            r.message("Reading the prompt")
            _turn("text_encoder")
            # PyTorch's own pick here is its plain kernel, which takes 10 GB more with pictures in the prompt.
            with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
                out = _retry("text_encoder", lambda: whole(**k).last_hidden_state)
            r.park("text_encoder")
            return out.cpu()
        # The same prompt again (a new seed, a retake) skips the encoder.
        return _Last(r.cached("prompt", (_digest(k),), encode))
    inner.forward = forward


def _hook_transformer(tr):
    def before(module, args, kwargs):
        if not _RUN:
            return
        r = _RUN["report"]
        if not _RUN["step"]:
            _turn("transformer")
            r.attention("transformer", sum(v.shape[1] for k, v in kwargs.items() if k.endswith("hidden_states") and v is not None))
            r.phase("steps")
        r.check()
        _RUN["step"] += 1
        r.message("Step %d of %d" % (_RUN["step"], _RUN["steps"]))

    def after(module, args, kwargs, out):
        if not _RUN:
            return
        r = _RUN["report"]
        r.step()
        r.progress(0.05 + 0.85 * _RUN["step"] / _RUN["steps"])
    tr.register_forward_pre_hook(before, with_kwargs=True)
    tr.register_forward_hook(after, with_kwargs=True)


def _hook_vae(part, vae, tells):
    encode, decode = vae.encode, vae.decode

    def enc(x, *a, **k):
        if not _RUN:
            return encode(x, *a, **k)
        _turn(part)
        x = x.to(device=_dev(), dtype=torch.float32)
        with torch.no_grad():
            return _retry(part, lambda: encode(x, *a, **k), vae)

    def dec(z, *a, **k):
        if not _RUN:
            return decode(z, *a, **k)
        r = _RUN["report"]
        _turn(part)
        if not _RUN["decoding"]:
            _RUN["decoding"] = True
            r.phase("decode")
        r.message(tells)
        z = z.to(device=_dev(), dtype=torch.float32)
        with torch.no_grad():
            return _retry(part, lambda: decode(z, *a, **k), vae)
    vae.encode, vae.decode = enc, dec


def _once(part, hook):
    """`build` runs again on parts that are already loaded: a hook goes on once."""
    if not getattr(part, "_ovs_hooked", False):
        part._ovs_hooked = True
        hook(part)


def _picture(v):
    path = v.get("path") if isinstance(v, dict) else v
    # A phone writes beside the picture which way up it is.
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB") if path else None


def _fits(report):
    """Its parts go onto the card whole, one after another: said before minutes of reading the prompt."""
    for part in PARTS:
        if report.place(part) == "offload":
            raise RuntimeError("The graphics card is too small for the version of the %s that is installed. Install a smaller one."
                               % part.replace("_", " "))


def _snap(x):
    return max(32, round(int(x) / 32) * 32)


def load_part(part, variant, path):
    if part == "transformer":
        return load_transformer(_gguf_file(path, variant))
    if part == "text_encoder":
        return load_text_encoder(_gguf_file(path, variant))
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
    cls = AutoencoderKLMiniMaxH3 if part == "vae" else AutoencoderKLMiniMaxH3Audio
    m = cls.from_pretrained(_sub(path, part), torch_dtype=torch.float32)
    if part == "vae":
        m.enable_layerwise_casting(storage_dtype=torch.float16, compute_dtype=torch.float32)  # 5 GB instead of 10
    return m.eval().requires_grad_(False)


def build(parts, files):
    from diffusers import MiniMaxH3Blocks, MiniMaxH3Scheduler
    from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
    shared = files["shared"]
    pipe = MiniMaxH3Blocks().init_pipeline()

    class MiniMaxH3(type(pipe)):
        _execution_device = property(lambda self: _dev())  # its parts wait in RAM until their turn
        min_duration = property(lambda self: 4.0)  # the model card: 4 to 15 s
    pipe.__class__ = MiniMaxH3
    pipe.update_components(
        **{name: parts[name] for name in PARTS},
        tokenizer=Qwen2TokenizerFast.from_pretrained(os.path.join(shared, "tokenizer")),
        processor=Qwen3VLProcessor.from_pretrained(os.path.join(shared, "processor")),
        scheduler=MiniMaxH3Scheduler.from_pretrained(os.path.join(shared, "scheduler")),
        audio_scheduler=MiniMaxH3Scheduler.from_pretrained(os.path.join(shared, "audio_scheduler")),
    )
    _once(parts["text_encoder"], _hook_text_encoder)
    _once(parts["transformer"], _hook_transformer)
    _once(parts["vae"], lambda m: _hook_vae("vae", m, "Making the pictures"))
    _once(parts["audio_vae"], lambda m: _hook_vae("audio_vae", m, "Making the sound"))
    return pipe


def _cover(im, w, h):
    """`im` filling w x h, its middle: never stretched."""
    s = max(w / im.width, h / im.height)
    rw, rh = max(w, round(im.width * s)), max(h, round(im.height * s))
    left, top = (rw - w) // 2, (rh - h) // 2
    return im.resize((rw, rh), Image.LANCZOS).crop((left, top, left + w, top + h))


def _size(inputs, first, last):
    if inputs.get("width") and inputs.get("height"):  # OVS's small test
        return _snap(inputs["width"]), _snap(inputs["height"])
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import resolve_canvas_size
    ref, aspect = first or last, str(inputs.get("aspect") or "auto")
    ratio = ref.size if aspect == "auto" and ref else ASPECTS.get(aspect, (16, 9))
    wide = min(4.0, max(0.25, ratio[0] / ratio[1]))  # the shapes H3 knows; the picture is cropped to them
    h, w = resolve_canvas_size(wide, 1.0, 32, 768, 768 * 1344)
    return w, h


def layout(prompt, first, last, frames, sound="", music=""):
    """`prompt` in the layout H3 was trained on (docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md of the model): what happens,
    what is heard, the music, and before them where the given pictures stand. A prompt already in it stays as it is."""
    p = prompt.strip()
    if "integrated_multimodal_description" not in p:
        shots = p if p.startswith("[Shot") else "[Shot 1] " + p
        heard = sound.strip() or "Natural ambient sound that matches the scene and the action."
        p = "integrated_multimodal_description: %s\n\noverall_soundscape: %s\n\nnon_diegetic_music: %s" % (shots, heard, music.strip() or "N/A")
    if p.startswith(("How the reference pictures", "For the target video")):
        return p
    end = max([int(s) for s in re.findall(r"\[Shot (\d+)\]", p)] or [1])
    secs = "%.2f" % (frames / FPS)
    align = "How the reference pictures align with the target video \u2014 "
    if first and last:
        return align + ("Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot %d) "
                        "aligns with the %s-second mark of the target video.\n\n" % (end, secs)) + p
    if first:
        return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n" + p
    if last:
        return align + "<Picture 1> (from [Shot %d]) aligns with the %s-second mark of the target video.\n\n" % (end, secs) + p
    return p


def _write(frames, sound, rate, dest):
    """frames (n, h, w, 3) and sound (channels, samples), both of floats, into an mp4 with OVS's ffmpeg."""
    from ovs_engine.frames import to_709
    from ovs_engine.generic import CODECS
    from ovs_engine.util import ffmpeg
    wav, (n, h, w, _) = dest + ".wav", frames.shape
    with wave.open(wav, "wb") as f:
        f.setnchannels(sound.shape[0])
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(sound.T, -1, 1) * 32767).astype("<i2").tobytes())
    data = (np.clip(frames, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()
    flags = 0x08000000 if os.name == "nt" else 0  # no console window
    try:
        for codec in CODECS:
            codec = ["40M" if a == "12M" else a for a in codec]  # nearly without loss: it is edited further
            args = [ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h),
                    "-r", str(FPS), "-i", "-", "-i", wav, *codec, *to_709(codec), "-c:a", "aac", "-b:a", "256k", "-shortest",
                    "-movflags", "+faststart", dest]
            done = subprocess.run(args, input=data, capture_output=True, check=False, creationflags=flags)
            if done.returncode == 0:
                return
            why = done.stderr.decode("utf-8", "replace").strip()[-300:]
            log("ffmpeg %s: %s" % (codec[1], why))
    finally:
        os.remove(wav)
    raise RuntimeError("Could not write the video: %s" % why)


def run(pipe, inputs, out, report):
    prompt = str(inputs.get("prompt") or "").strip()
    if not prompt:
        raise RuntimeError("MiniMax H3 needs a prompt")
    _fits(report)
    first, last = _picture(inputs.get("first_frame")), _picture(inputs.get("last_frame"))
    w, h = _size(inputs, first, last)
    want = int(inputs.get("frames") or round(float(inputs.get("seconds") or 5) * FPS))
    frames = min(FRAMES, key=lambda n: abs(n - want))
    steps = max(2, int(inputs.get("steps") or STEPS))
    seed = int(inputs.get("seed") or 0)
    pipe.scheduler.set_shift(SHIFT)
    pipe.audio_scheduler.set_shift(SOUND_SHIFT)
    prompt = layout(prompt, first, last, frames, str(inputs.get("sound") or ""), str(inputs.get("music") or ""))
    asked = dict(prompt=prompt, height=h, width=w, num_frames=frames, generator=torch.Generator("cpu").manual_seed(seed),
                 num_inference_steps=steps + 1, output_type="np")  # diffusers counts the end of the schedule as one
    if first:
        asked["image"] = _cover(first, w, h)
    if last:
        asked["last_image"] = _cover(last, w, h)
    log("%dx%d, %d frames, %d steps, first picture %s, last %s, seed %d" % (w, h, frames, steps, bool(first), bool(last), seed))
    _RUN.clear()
    _RUN.update(report=report, steps=steps, step=0, decoding=False)
    try:
        made = pipe(**asked, output=["videos", "audio", "sampling_rate"])
        for part in PARTS:  # the card is empty for whatever comes next
            if report.on_gpu(part):
                report.park(part)
    finally:
        _RUN.clear()
    video = made["videos"]
    video = np.asarray(video[0] if isinstance(video, (list, tuple)) else video)
    video = video[0] if video.ndim == 5 else video
    sound = made["audio"][0]
    sound = sound.float().cpu().numpy() if torch.is_tensor(sound) else np.asarray(sound)
    report.message("Writing the video")
    name = "minimax-h3-%d.mp4" % seed
    _write(video, sound, int(made["sampling_rate"]), os.path.join(str(out), name))
    report.progress(1.0)
    return {"kind": "video", "files": [name], "seed": seed}
