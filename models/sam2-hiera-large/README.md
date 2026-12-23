<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# SAM 2.1 (large)

Picks an object by a click and follows it. A box works too. The mask is for cut-outs, titles behind people and object removal.

**Licence of the model:** Apache-2.0 · **Download:** about 900 MB

## Use it

OVS has the connection already; the model is downloaded when you install it. In Open VFX Studio, open the model library and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model SAM 2.1 (large) (`sam2-hiera-large`) from the model library, then cut out the thing I point at in my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | A mask of a thing in a video, followed through the clip (2026-12-07, RTX 5090, Windows). The driver and the time were not written down.<br>A person followed through 10 s of 1920x1080 at 24 frames a second, 53.6 s (2026-12-23, RTX 5090, Windows, driver 621.24). Starting included. 1.6 GB of the card's memory, 0.1 GB of it for the last 7 seconds; the PC's own memory grows by about 70 MB a second of clip.<br>4 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Not tried yet | 4 GB of memory. |
| No card | Tried | The short run OVS makes after installing it (2026-12-16, processor, with the graphics card hidden, Windows). It took 2 to 20 seconds; the processor and the exact time were not written down.<br>Much slower than with a graphics card.<br>4 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS says so and asks before it installs. Removing a model takes its files with it.

## Good to know

Pick an object with a click on it (a positive point) or a box around it; add negative clicks to leave parts out; one object per mask. On a clip it follows the object through the frames from where you picked it. Source: https://huggingface.co/facebook/sam2.1-hiera-large

## What is downloaded

- [facebook/sam2.1-hiera-large](https://huggingface.co/facebook/sam2.1-hiera-large/tree/665f8e2ad61cf5f53d65644ff27c8ee525124610) at `665f8e2ad61c`: config.json, model.safetensors, preprocessor_config.json, processor_config.json, video_preprocessor_config.json

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
