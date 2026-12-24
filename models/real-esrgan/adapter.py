"""Real-ESRGAN general x4v3 for OVS's job `upscale-video` (contract 1): a small network that draws every frame four times
as large by itself; the result is brought to the size wanted.

The network's layers follow the makers' own (realesrgan/archs/srvgg_arch.py of https://github.com/xinntao/Real-ESRGAN), so
that its weights fit by name. Real-ESRGAN: BSD 3-Clause License, Copyright (c) 2021, Xintao Wang.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

#: The makers' two sets of weights, which they mix: one that cleans, one that leaves the noise.
CLEANS, LEAVES = "realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth"
HIDDEN = 0x08000000 if os.name == "nt" else 0
#: Colour and light are put back over areas of so many pixels of the source.
AREA = 16


class Net(nn.Module):
    def __init__(self, wide=64, layers=32, scale=4):
        super().__init__()
        body = [nn.Conv2d(3, wide, 3, 1, 1), nn.PReLU(wide)]
        for _ in range(layers):
            body += [nn.Conv2d(wide, wide, 3, 1, 1), nn.PReLU(wide)]
        self.body = nn.ModuleList([*body, nn.Conv2d(wide, 3 * scale**2, 3, 1, 1)])
        self.scale = scale

    def forward(self, x):
        y = x
        for layer in self.body:
            y = layer(y)
        return F.pixel_shuffle(y, self.scale) + F.interpolate(x, scale_factor=self.scale, mode="nearest")


def load(clean: float, dev: str) -> Net:
    from ovs_engine.util import model_file

    a, b = (torch.load(model_file(f), map_location="cpu", weights_only=True)["params"] for f in (CLEANS, LEAVES))
    net = Net()
    net.load_state_dict({k: clean * a[k] + (1 - clean) * b[k] for k in a}, strict=True)
    return net.to(dev).train(False)


def video_size(path: str) -> tuple[int, int]:
    from ovs_engine.util import ffmpeg

    out = subprocess.run(
        [ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path, "-map", "0:v:0", "-frames:v", "1", "-c:v", "png",
         "-f", "image2pipe", "-"],
        capture_output=True, check=False, creationflags=HIDDEN,
    )  # fmt: skip
    head = out.stdout[:24]
    if len(head) < 24 or not head.startswith(b"\x89PNG"):
        raise RuntimeError(f"Could not read the video: {out.stderr.decode(errors='replace').strip()[:300]}")
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def means(x, size):
    """`adaptive_avg_pool2d`, which PyTorch does on Apple's graphics only where the sizes divide: there the same means by hand."""
    if x.device.type != "mps" or not (x.shape[2] % size[0] or x.shape[3] % size[1]):
        return F.adaptive_avg_pool2d(x, size)
    for dim, few in ((2, size[0]), (3, size[1])):
        many = x.shape[dim]
        at = torch.arange(few)[:, None]
        k = torch.arange(many)[None]
        of = ((k >= at * many // few) & (k < -(-(at + 1) * many // few))).float()
        of = (of / of.sum(1, keepdim=True)).to(x)
        x = of @ x if dim == 2 else x @ of.T
    return x


def own_colours(big, x):
    """`big` with the colour and light of `x`: the network shifts both a little."""
    h, w = x.shape[2:]
    few = (max(1, h // AREA), max(1, w // AREA))
    off = means(x, few) - means(means(big, (h, w)), few)
    return big + F.interpolate(off, size=big.shape[2:], mode="bilinear", align_corners=False)


def generate(inputs, out, report):
    from ovs_engine.util import device, ffmpeg

    path = inputs["video"]["path"]
    wide, high = int(inputs["width"]), int(inputs["height"])
    w, h = video_size(path)
    clean = inputs.get("clean")
    dev = device()
    report.message("Loading the model…")
    net = load(min(100, max(0, 50 if clean is None else int(clean))) / 100, dev)
    report.progress(0.05)
    total = int(inputs.get("frames") or 0)
    source = subprocess.Popen(
        [ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
         "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, creationflags=HIDDEN,
    )  # fmt: skip
    file = Path(out) / "result.mkv"
    to = subprocess.Popen(
        [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{wide}x{high}",
         "-framerate", "30", "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", str(file)],
        stdin=subprocess.PIPE, creationflags=HIDDEN,
    )  # fmt: skip
    done = 0
    try:
        with torch.inference_mode():
            while len(raw := source.stdout.read(w * h * 3)) == w * h * 3:
                x = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(h, w, 3).to(dev).permute(2, 0, 1)[None].float() / 255
                made = net(x)
                if made.shape[2:] != (high, wide):
                    made = F.interpolate(made, size=(high, wide), mode="bicubic", antialias=True, align_corners=False)
                made = own_colours(made, x)[0]
                to.stdin.write((made.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy().tobytes())
                done += 1
                report.progress(0.05 + 0.93 * min(1.0, done / total if total else done / (done + 60)))
    finally:
        source.kill()
        to.stdin.close()
        failed = to.wait()
    if failed or not done:
        raise RuntimeError("The larger video could not be written.")
    return {"kind": "video", "files": [file.name]}
