<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# LaMa (big)

Paints an object out of a video. Frame by frame: busy backgrounds may flicker. Weights: TorchScript port of advimman/lama.

**Licence of the model:** Apache-2.0 · **Download:** about 200 MB

## Use it

OVS has the connection already; the model is downloaded when you install it. In Open VFX Studio, open the model library and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model LaMa (big) (`big-lama`) from the model library, then remove the thing I point at from my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA | Tried | Removing a thing from a video (2026-12-07, RTX 5090, Windows). The driver and the time were not written down.<br>A sign removed from 10 s of 1920x1080 at 24 frames a second, following it with SAM 2.1 included, 158.4 s (2026-12-23, RTX 5090, Windows, driver 621.24). Starting included.<br>The card's memory grows with the picture: 3.2 GB at 1920x1080, about 10 GB at 3840x2160.<br>4 GB of graphics memory. |
| AMD | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac | Not tried yet | 4 GB of memory. |
| No card | Tried | The short run OVS makes after installing it (2026-12-16, processor, with the graphics card hidden, Windows). It took 2 to 20 seconds; the processor and the exact time were not written down.<br>Much slower than with a graphics card.<br>4 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS says so and asks before it installs. Removing a model takes its files with it.

## Good to know

Give the clip and the mask of what to remove (make it with make_mask). It paints each frame on its own, so busy or moving backgrounds may flicker; it works best on small objects over plain backgrounds. The graphics memory grows with the picture: about 3 GB at 1920x1080, 10 GB at 3840x2160. Source: https://github.com/advimman/lama

## What is downloaded

- [JosephCatrambone/big-lama-torchscript](https://huggingface.co/JosephCatrambone/big-lama-torchscript/tree/7dfbdc6dc27602d370909e8688f8f84404a1f995) at `7dfbdc6dc276`: lama.pt

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
