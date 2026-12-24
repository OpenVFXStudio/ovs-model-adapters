<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# RIFE 4.26

Makes the frames between two frames, so slow motion does not stutter. Small and quick.

**Licence of the model:** MIT · **Download:** about 23 MB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model RIFE 4.26 (`ovs.rife`) from the model library, then make my slow motion smooth.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | 3 s of 1920 x 1080 film at a quarter speed (12 s made), in OVS, 31.5 s (2026-12-23, RTX 5090, Windows, driver 621.24). Six clips of 24 and 30 frames a second at half and a quarter speed, one with a cut and one with fast motion, 27.6 to 49.1 s each: every real picture stays in its place, the cut stays clean, preview and export are the same.<br>About 3 GB of the card's memory. A face or a hand that moves very fast close to the camera smears at its edge for a few frames.<br>3 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Tried | 1 s of 1920 x 1080 film at a quarter speed (4 s made), in OVS, 31 s (2026-12-24, Apple M1 Pro with 32 GB, macOS). 2.6 GB of memory. The time holds starting Python and the model.<br>3 GB of memory. |
| No card | Tried | 1 s of 480 x 270 film at a quarter speed (4 s made), in OVS, 17.6 s (2026-12-23, AMD Ryzen 7 9800X3D 8-Core Processor, three threads, Windows). The time holds starting Python and the model.<br>Slow: for short pieces.<br>3 GB of memory. |

## Good to know

Made for OVS's Smooth in the Speed tab (set_speed with smooth: true), which gives it the real frames and says which moments between them are wanted; it makes no media by itself. It can make any moment, not only the middle. It looks for the motion at the picture's own size, from 2560 x 1600 pixels on at half of it, as its makers advise for 4K. Weak at: hands and thin things that move fast or cross, which smear a little; the slower the clip is filmed (24 or 30 frames a second), the more. Sources: https://github.com/hzwer/Practical-RIFE , https://huggingface.co/hzwer/RIFE and https://arxiv.org/abs/2011.06294

## What is downloaded

- [hzwer/RIFE](https://huggingface.co/hzwer/RIFE/tree/01fdc7e97404120c243c3ea7b427046e5dc7643e) at `01fdc7e97404`: RIFEv4.26_0921.zip

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
