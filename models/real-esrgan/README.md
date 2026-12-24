<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Real-ESRGAN (fast)

Makes a video larger and its edges cleaner, quickly and on small graphics cards.

**Licence of the model:** BSD-3-Clause · **Download:** about 10 MB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model Real-ESRGAN (fast) (`ovs.real-esrgan`) from the model library, then make my clip larger and sharper.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | 2 s of 854 x 480 film (48 frames) made 1920 x 1080, from the button in OVS to the finished clip, 9.9 s (2026-12-23, RTX 5090, Windows, driver 621.24). The time holds starting Python and the model and OVS's own previews of the new file. One undo brings the small clip back. The colours stay as they were.<br>About 1.2 GB of the card's memory. Fine cloth and skin come out a little smoother than filmed.<br>2 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Tried | 1 s of 640 x 360 film made 1920 x 1080, in OVS, 12.9 s (2026-12-24, Apple M1 Pro with 32 GB, macOS). 1.4 GB of memory. The pictures are those of the processor, 1 of 255 apart at most. The time holds starting Python and the model.<br>2 GB of memory. |
| No card | Tried | 0.5 s of 240 x 134 film made twice as large, in OVS, 7.6 s (2026-12-23, AMD Ryzen 7 9800X3D 8-Core Processor, three threads, Windows). The time holds starting Python and the model.<br>Slow: for short clips.<br>2 GB of memory. |

## Good to know

Real-ESRGAN general x4v3 (Xintao Wang and others, 2022, BSD 3-Clause), the makers' small network for any kind of picture. OVS runs it from Upscale and from upscale_clip, which say the size; there is no prompt. It draws every frame four times as large by itself, then brings it to the size asked for; each frame's colour and light are kept from the source. The makers publish two sets of weights and mix them: "clean" 100 takes out the most noise and compression and can look smooth, 0 leaves the grain. 50 is the usual one. What to expect, measured by us on clips of 1920x1080: about 2 to 5 seconds for 49 frames and under 1 GB of memory on an RTX 5090; drawn pictures and lettering gain the most; faces and small detail are sharpened, not made anew. It is made for speed: a badly damaged or very old video needs a larger model. Sources: https://github.com/xinntao/Real-ESRGAN , https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0 , https://arxiv.org/abs/2107.10833

## What is downloaded

- [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0), its makers' release v0.2.5.0: realesr-general-x4v3.pth
- [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0), its makers' release v0.2.5.0: realesr-general-wdn-x4v3.pth

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
