"""RIFE 4.26 for OVS's job `frames-between` (contract 1): pictures between two frames of a video, any part of the way.

The network's layers follow the makers' own file in the weights' zip (IFNet_HDv3.py, of
https://github.com/hzwer/Practical-RIFE), so that its weights fit by name; written anew for this alone. RIFE: MIT License,
Copyright (c) 2021 hzwer (Zhewei Huang).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

REPO = "hzwer/RIFE"
ZIP, WEIGHTS = "RIFEv4.26_0921.zip", "RIFEv4.26_0921/flownet.pkl"
#: How much smaller each step looks at the picture, and how wide it is.
STEPS = ((16, 192), (8, 128), (4, 96), (2, 64), (1, 32))
#: From this many pixels on, the motion is looked for at half the size, as the makers advise for 4K: it goes too far there
#: for the network. The picture itself keeps its size.
LARGE = 2560 * 1600


def conv(a: int, b: int):
    return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.LeakyReLU(0.2))


class Head(nn.Module):
    """What the network knows of one picture, at its full size."""

    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)

    def forward(self, x):
        for layer in (self.cnn0, self.cnn1, self.cnn2):
            x = F.leaky_relu(layer(x), 0.2)
        return self.cnn3(x)


class Res(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones(1, c, 1, 1))

    def forward(self, x):
        return F.leaky_relu(self.conv(x) * self.beta + x, 0.2)


class Step(nn.Module):
    """Makes the motion better, seen at one size."""

    def __init__(self, takes: int, c: int):
        super().__init__()
        self.conv0 = nn.Sequential(conv(takes, c // 2), conv(c // 2, c))
        self.convblock = nn.Sequential(*[Res(c) for _ in range(8)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow, scale: float):
        x = resized(x, 1 / scale)
        if flow is not None:
            x = torch.cat([x, resized(flow, 1 / scale) / scale], 1)
        x = resized(self.lastconv(self.convblock(self.conv0(x))), scale)
        return x[:, :4] * scale, x[:, 4:5], x[:, 5:]


def resized(x, by: float):
    return x if by == 1 else F.interpolate(x, scale_factor=by, mode="bilinear", align_corners=False)


def moved(x, flow):
    """`x` as seen along `flow`, its edge going on past the edge: kept inside here, as not every card has that padding."""
    h, w = x.shape[2:]
    down, right = torch.meshgrid(
        torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype), torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype), indexing="ij"
    )
    grid = torch.stack([right + flow[:, 0] * 2 / (w - 1), down + flow[:, 1] * 2 / (h - 1)], -1)
    return F.grid_sample(x, grid.clamp(-1, 1), mode="bilinear", padding_mode="zeros", align_corners=True)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = Head()
        for i, (_, c) in enumerate(STEPS):
            # Two pictures, what is known of them and the time; later also the mix, what the step before says and the motion.
            setattr(self, f"block{i}", Step(15 if i == 0 else 28, c))

    def forward(self, a, b, fa, fb, t: float, scale: float):
        time = torch.full_like(a[:, :1], t)
        flow = mix = more = None
        wa, wb, ga, gb = a, b, fa, fb
        for i, (size, _) in enumerate(STEPS):
            block = getattr(self, f"block{i}")
            seen = [wa, wb, ga, gb, time] if flow is None else [wa, wb, ga, gb, time, mix, more]
            change, mix, more = block(torch.cat(seen, 1), flow, size / scale)
            flow = change if flow is None else flow + change
            wa, wb = moved(a, flow[:, :2]), moved(b, flow[:, 2:])
            if i < len(STEPS) - 1:
                ga, gb = moved(fa, flow[:, :2]), moved(fb, flow[:, 2:])
        mix = mix.sigmoid()
        return wa * mix + wb * (1 - mix)


def load(dev) -> Net:
    from ovs_engine.util import model_dir

    with zipfile.ZipFile(model_dir(REPO) / ZIP) as z:
        packed = z.read(WEIGHTS)
    # The file is a pickle: only its numbers are read, never code.
    state = torch.load(io.BytesIO(packed), map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    # What only its training used.
    state = {k: v for k, v in state.items() if not k.startswith(("teacher.", "caltime."))}
    net = Net()
    net.load_state_dict(state, strict=True)
    return net.to(dev).train(False)


HIDDEN = 0x08000000 if os.name == "nt" else 0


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


class Frames:
    """The video's frames, one after the other."""

    def __init__(self, path: str, size: tuple[int, int]):
        from ovs_engine.util import ffmpeg

        self.w, self.h = size
        self.at = -1
        self.program = subprocess.Popen(
            [ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            stdout=subprocess.PIPE, creationflags=HIDDEN,
        )  # fmt: skip

    def go(self, k: int):
        """Frame `k`, never one before the last asked for."""
        raw = b""
        while self.at < k:
            raw = self.program.stdout.read(self.w * self.h * 3)
            if len(raw) < self.w * self.h * 3:
                raise RuntimeError(f"The video has {self.at + 1} frames, and frame {k} was asked for.")
            self.at += 1
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(self.h, self.w, 3)


def generate(inputs, out, report):
    from ovs_engine.util import device, ffmpeg

    path = inputs["video"]["path"]
    wanted = json.loads(inputs["between"])
    size = w, h = video_size(path)
    scale = 0.5 if w * h >= LARGE else 1.0
    dev = device()
    report.progress(0.02)
    net = load(dev)
    report.progress(0.05)
    # The smallest size the network looks at must come out whole.
    over = round(128 / scale)
    pad = (0, -w % over, 0, -h % over)

    def ready(frame):
        x = F.pad(frame.to(dev).permute(2, 0, 1)[None].float() / 255, pad, mode="replicate")
        return x, net.encode(x)

    frames = Frames(path, size)
    file = Path(out) / "between.mkv"
    to = subprocess.Popen(
        [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate",
         "30", "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", str(file)],
        stdin=subprocess.PIPE, creationflags=HIDDEN,
    )  # fmt: skip
    first, one, two = -1, None, None
    try:
        with torch.inference_mode():
            for k, (a, t) in enumerate(wanted):
                if a != first:
                    one = two if first >= 0 and a == first + 1 else ready(frames.go(a))
                    two = ready(frames.go(a + 1))
                    first = a
                made = net(one[0], two[0], one[1], two[1], float(t), scale)[0, :, :h, :w]
                to.stdin.write((made.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy().tobytes())
                report.progress(0.05 + 0.93 * (k + 1) / len(wanted))
    finally:
        frames.program.kill()
        to.stdin.close()
        failed = to.wait()
    if failed:
        raise RuntimeError("The frames could not be written.")
    return {"kind": "video", "files": [file.name]}
