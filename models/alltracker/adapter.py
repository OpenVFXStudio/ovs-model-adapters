"""AllTracker for OVS's job `track-points` (contract 1): where given points of one frame are on every other frame.

The network's layers follow https://github.com/aharley/alltracker (nets/alltracker.py, nets/blocks.py at commit
e7553135), so that its weights fit by name; written anew for following alone. AllTracker: MIT License, Copyright (c) 2025
Adam W. Harley.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

REPO = "aharley/alltracker"
WEIGHTS = "alltracker.pth"
DIM = 128
#: Frames looked at together, and how far that window goes on each time.
WINDOW, STRIDE = 16, 8
LEVELS, RADIUS = 5, 4
ITERS = 4
#: A point counts as seen from this product of the two outputs (visible, sure) on, as in the makers' own measuring.
SEEN = 0.6
#: The longer side the network works at. The makers' own tests use 512 to 1024.
SIDE = 768
#: The most it takes of side times side, as in a 4:3 picture: the likeness maps grow with the square of the area (measured
#: on the card: 6 GB for 4:3, 3.7 GB for 16:9, and 10.5 GB for a square one without this).
AREA = 0.7


class Permute(nn.Module):
    def __init__(self, *order: int):
        super().__init__()
        self.order = order

    def forward(self, x):
        return x.permute(*self.order)


class Norm2d(nn.LayerNorm):
    """Over the channels of a picture."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Space(nn.Module):
    """A ConvNeXt block: what is around a place."""

    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 7, padding=3, groups=dim),
            Permute(0, 2, 3, 1),
            nn.LayerNorm(dim, eps=1e-6),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
            Permute(0, 3, 1, 2),
        )
        self.layer_scale = nn.Parameter(torch.ones(dim, 1, 1) * 1e-6)

    def forward(self, x, frames: int = 1):  # noqa: ARG002 - called like Time
        return x + self.layer_scale * self.block(x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(dim, 2 * dim)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        k, v = self.to_kv(x).chunk(2, dim=-1)
        q, k, v = (t.view(b, n, self.heads, c // self.heads).transpose(1, 2) for t in (self.to_q(x), k, v))
        return self.to_out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Attend(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, 8)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Time(nn.Module):
    """One place looked at over the frames of the window."""

    def __init__(self, dim: int):
        super().__init__()
        self.block = Attend(dim)
        self.layer_scale = nn.Parameter(torch.ones(dim, 1) * 1e-6)

    def forward(self, x, frames: int):
        _, c, h, w = x.shape
        line = x.view(-1, frames, c, h * w).permute(0, 3, 1, 2).reshape(-1, frames, c)
        # In parts: the fast attention takes 65535 rows at the most on some cards.
        line = torch.cat([p + self.layer_scale[:, 0] * self.block(p) for p in line.split(16384)])
        return line.view(-1, h * w, frames, c).permute(0, 2, 3, 1).reshape(-1, c, h, w)


class Encoder(nn.Module):
    """ConvNeXt-Tiny's first three stages, the third kept at an eighth of the picture."""

    def __init__(self):
        super().__init__()

        def stage(dim: int, n: int):
            return nn.Sequential(*[Space(dim) for _ in range(n)])

        self.features = nn.Sequential(
            nn.Sequential(nn.Conv2d(3, 96, 4, stride=4), Norm2d(96, eps=1e-6)),
            stage(96, 3),
            nn.Sequential(Norm2d(96, eps=1e-6), nn.Conv2d(96, 192, 2, stride=2)),
            stage(192, 3),
            nn.Sequential(Norm2d(192, eps=1e-6), nn.Conv2d(192, 384, 3, padding=2, dilation=2)),
            stage(384, 9),
        )

    def forward(self, x):
        return self.features(x)


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.convc1 = nn.Conv2d(LEVELS * (2 * RADIUS + 1) ** 2, DIM * 4, 1)
        self.convc2 = nn.Conv2d(DIM * 4, DIM + DIM // 2, 3, padding=1)
        self.convf1 = nn.Conv2d(2, DIM * 2, 5, padding=2)
        self.convf2 = nn.Conv2d(DIM * 2, DIM // 2, 3, padding=1)
        self.conv = nn.Conv2d(DIM * 2, DIM - 2, 3, padding=1)

    def forward(self, flow, corr):
        c = F.relu(self.convc2(F.relu(self.convc1(corr))))
        f = F.relu(self.convf2(F.relu(self.convf1(flow))))
        return torch.cat([F.relu(self.conv(torch.cat([c, f], 1))), flow], 1)


class Update(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion_encoder = Motion()
        self.compressor = nn.Conv2d(3 * DIM + 2, DIM, 1)
        self.refine = nn.ModuleList([b for _ in range(3) for b in (Time(DIM), Space(DIM))])
        self.final_conv = nn.Conv2d(DIM, DIM, 1)

    def forward(self, feat, context, visible, corr, flow, frames: int):
        x = self.compressor(torch.cat([feat, context, self.motion_encoder(flow, corr), visible], 1))
        for block in self.refine:
            x = block(x, frames)
        return self.final_conv(x)


def head(out: int):
    return nn.Sequential(nn.Conv2d(DIM, 2 * DIM, 3, padding=1), nn.ReLU(), nn.Conv2d(2 * DIM, out, 3, padding=1))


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


def likeness(one, many):
    """How like every place of `one` is to every place of each of `many`, at five sizes of `many`."""
    n, c, h, w = many.shape
    one = one.expand(n, -1, -1, -1).flatten(2).transpose(1, 2)
    out = []
    for level in range(LEVELS):
        if level:
            many = means(many, (many.shape[2] // 2, many.shape[3] // 2))
        out.append(((one @ many.flatten(2)) / math.sqrt(c)).view(n * h * w, 1, *many.shape[2:]))
    return out


def between(maps, grid):
    """The values of `maps` at `grid` (-1..1), the edge going on past the edge: kept inside here, as not every card has
    that way of padding."""
    return F.grid_sample(maps, grid.clamp(-1, 1), align_corners=True, padding_mode="zeros")


def look(levels, at):
    """The likeness in a small window around the places `at`."""
    n, _, h, w = at.shape
    line = torch.linspace(-RADIUS, RADIUS, 2 * RADIUS + 1, device=at.device, dtype=at.dtype)
    # The first index of a window goes along x, as in the network's training.
    window = torch.stack(torch.meshgrid(line, line, indexing="ij"), -1)[None]
    at = at.permute(0, 2, 3, 1).reshape(-1, 1, 1, 2)
    out = []
    for level, like in enumerate(levels):
        size = torch.tensor([max(like.shape[3] - 1, 1), max(like.shape[2] - 1, 1)], device=at.device, dtype=at.dtype)
        grid = (at / 2**level + window) * 2 / size - 1
        out.append(between(like, grid).view(n, h, w, -1))
    return torch.cat(out, -1).permute(0, 3, 1, 2)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = Encoder()
        self.dot_conv = nn.Conv2d(384, 2 * DIM, 1)
        self.upsample_weight = nn.Sequential(nn.Conv2d(DIM, 2 * DIM, 3, padding=1), nn.ReLU(), nn.Conv2d(2 * DIM, 64 * 9, 1))
        self.flow_head = head(2)
        self.visconf_head = head(2)
        self.update_block = Update()
        place = torch.arange(WINDOW, dtype=torch.double)[:, None] / 10000 ** (torch.arange(DIM // 2) / (DIM / 2.0))
        self.register_buffer("time_emb", torch.cat([place.sin(), place.cos()], 1)[None].float())

    def features(self, frames):
        return self.dot_conv(self.cnn(frames))

    @staticmethod
    def larger(small, weight):
        """An eighth back to the full size, each pixel mixed from the nine places around it."""
        n, _, h, w = small.shape
        mix = weight.view(n, 1, 9, 8, 8, h, w).softmax(2)
        near = F.unfold(8 * small, 3, padding=1).view(n, 2, 9, 1, 1, h, w)
        return (mix * near).sum(2).permute(0, 1, 4, 2, 5, 3).reshape(n, 2, 8 * h, 8 * w)

    def window(self, anchor, feats, flow, visible, iters: int):
        """One window: `flow` and `visible` (an eighth of the size) made better, and both at full size."""
        n, _, h, w = feats.shape
        levels = likeness(anchor, feats)
        feat, context = anchor.expand(n, -1, -1, -1).split([DIM, DIM], 1)
        context = context + self.time_emb[0, :, :, None, None].to(context.dtype)
        y, x = torch.meshgrid(torch.arange(h, device=feats.device), torch.arange(w, device=feats.device), indexing="ij")
        here = torch.stack([x, y])[None].to(feats.dtype)
        for _ in range(iters):
            corr = look(levels, here + flow)
            feat = self.update_block(feat, context, visible, corr, flow, n)
            flow = flow + self.flow_head(feat)
            visible = visible + self.visconf_head(feat)
        weight = 0.25 * self.upsample_weight(feat)
        return flow, visible, self.larger(flow, weight), self.larger(visible, weight).sigmoid()


def pick(maps, points):
    """The values of `maps` (n, 2, h, w) at `points` (m, 2), between pixels: (n, m, 2)."""
    h, w = maps.shape[2:]
    size = torch.tensor([w - 1, h - 1], device=maps.device, dtype=maps.dtype)
    grid = (points.to(maps.dtype) * 2 / size - 1)[None, None].expand(len(maps), 1, -1, -1)
    return between(maps, grid)[:, :, 0].transpose(1, 2)


def onward(net: Net, frames, points, pad, iters: int, step):
    """From the first of `frames` (bytes, n x 3 x h x w) to the last: where each point is, and how surely it is seen."""
    dev = net.time_emb.device
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
    total = len(frames)

    def features(which):
        # Past the end the last frame stands still.
        some = frames[[min(i, total - 1) for i in which]].to(dev).float() / 255
        return net.features(F.pad((some - mean) / std, pad, mode="replicate"))

    at = points.to(dev) + torch.tensor([pad[0], pad[2]], device=dev)
    anchor = features([0])
    places = torch.zeros(total, len(points), 2)
    sure = torch.zeros(total, len(points))
    flow = visible = feats = None
    start = done = 0
    while done < total:
        if feats is None:
            feats = features(range(WINDOW))
            flow = visible = feats.new_zeros(WINDOW, 2, *feats.shape[2:])
        else:
            feats = torch.cat([feats[STRIDE:], features(range(start + STRIDE, start + WINDOW))])
            flow, visible = (torch.cat([t[STRIDE:], t[-1:].expand(STRIDE, -1, -1, -1)]) for t in (flow, visible))
        flow, visible, move, seen = net.window(anchor, feats, flow, visible, iters)
        end = min(start + WINDOW, total)
        new = slice(done - start, end - start)
        places[done:end] = (points.to(dev) + pick(move[new], at)).cpu()
        sure[done:end] = pick(seen[new], at).prod(-1).cpu()
        step(end - done)
        done, start = end, start + STRIDE
    return places, sure


def read_video(path: str, size: tuple[int, int]):
    """Every frame of the video at `size`, as bytes n x 3 x h x w."""
    from ovs_engine.util import ffmpeg

    w, h = size
    hidden = 0x08000000 if os.name == "nt" else 0
    out = subprocess.run(
        [ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
         "-vf", f"scale={w}:{h}:flags=bilinear", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        capture_output=True, check=False, creationflags=hidden,
    )  # fmt: skip
    if out.returncode or not out.stdout:
        raise RuntimeError(f"Could not read the video: {out.stderr.decode(errors='replace').strip()[:300]}")
    return torch.frombuffer(bytearray(out.stdout), dtype=torch.uint8).view(-1, h, w, 3).permute(0, 3, 1, 2)


def video_size(path: str) -> tuple[int, int]:
    from ovs_engine.util import ffmpeg

    hidden = 0x08000000 if os.name == "nt" else 0
    out = subprocess.run(
        [ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path, "-map", "0:v:0", "-frames:v", "1", "-c:v", "png",
         "-f", "image2pipe", "-"],
        capture_output=True, check=False, creationflags=hidden,
    )  # fmt: skip
    head = out.stdout[:24]
    if len(head) < 24 or not head.startswith(b"\x89PNG"):
        raise RuntimeError(f"Could not read the video: {out.stderr.decode(errors='replace').strip()[:300]}")
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def settings() -> dict:
    """What this PC's build sets (recipe.json `builds`)."""
    try:
        from ovs_engine.util import build_settings
    except ImportError:
        return {}
    return build_settings() or {}


def load() -> Net:
    from ovs_engine.util import device, model_dir

    # The file is a pickle: only its numbers are read, never code.
    state = torch.load(model_dir(REPO) / WEIGHTS, map_location="cpu", weights_only=True)
    net = Net()
    net.load_state_dict(state["model"], strict=True)
    return net.to(device()).train(False)


def follow(net: Net, frames, points, first: int, iters: int, step):
    """Both ways from frame `first`: places in the pixels of `frames`, and how surely each is seen."""
    h, w = frames.shape[2:]
    over = lambda n: -n % 64  # noqa: E731
    pad = (over(w) // 2, over(w) - over(w) // 2, over(h) // 2, over(h) - over(h) // 2)
    places, sure = onward(net, frames[first:], points, pad, iters, step)
    if first:
        back, back_sure = onward(net, frames[: first + 1].flip(0), points, pad, iters, step)
        places = torch.cat([back.flip(0)[:-1], places])
        sure = torch.cat([back_sure.flip(0)[:-1], sure])
    return places, sure


def generate(inputs, out, report):
    path = inputs["video"]["path"]
    given = torch.tensor(json.loads(inputs["points"]), dtype=torch.float32).view(-1, 2)
    first = int(inputs["atFrame"])
    own = settings()
    w, h = video_size(path)
    side = int(own.get("side", SIDE))
    scale = min(side / max(w, h), side * (AREA / (w * h)) ** 0.5)
    size = tuple(max(8, round(v * scale / 8) * 8) for v in (w, h))
    # A pixel's middle lies at a whole number for the network, half a pixel in from the edge for OVS.
    by = torch.tensor([size[0] / w, size[1] / h])
    report.progress(0.02)
    frames = read_video(path, size)
    if not 0 <= first < len(frames):
        raise RuntimeError(f"atFrame is {first}, and the video has {len(frames)} frames.")
    net = load()
    report.progress(0.1)
    total = len(frames) + (1 if first else 0)
    done = 0

    def step(n: int):
        nonlocal done
        done += n
        report.progress(0.1 + 0.88 * done / total)

    with torch.inference_mode():
        places, sure = follow(net, frames, given * by - 0.5, first, int(own.get("iters", ITERS)), step)
    places = (places + 0.5) / by
    inside = ((places >= 0) & (places <= torch.tensor([float(w), float(h)]))).all(-1)
    seen = (sure >= SEEN) & inside
    # On their own frame they are where they were given.
    places[first], seen[first] = given, True
    rows = [[[round(x, 2), round(y, 2), s] for (x, y), s in zip(p, q, strict=True)] for p, q in zip(places.tolist(), seen.tolist(), strict=True)]
    (Path(out) / "points.json").write_text(json.dumps({"points": rows}), encoding="utf-8")
    return {"kind": "points", "files": ["points.json"]}
