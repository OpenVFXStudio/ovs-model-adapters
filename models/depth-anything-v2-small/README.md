<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Depth Anything V2 (small)

Makes a depth picture from an image or video. Near is bright. For a depth ControlNet, or to find surface directions (normals).

**Licence of the model:** Apache-2.0 · **Download:** about 100 MB

## Use it

OVS has the connection already; the model is downloaded when you install it. In Open VFX Studio, open the model library and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model Depth Anything V2 (small) (`depth-anything-v2-small`) from the model library, then make a depth picture of my clip.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | A depth picture (2026-12-07, RTX 5090, Windows). The driver and the time were not written down.<br>Depth of one picture of 1920x1080, 7.7 s (2026-12-23, RTX 5090, Windows, driver 621.24). Starting included. 1.2 GB of the card's memory.<br>2 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Not tried yet | 2 GB of memory. |
| No card | Tried | The short run OVS makes after installing it (2026-12-16, processor, with the graphics card hidden, Windows). It took 2 to 20 seconds; the processor and the exact time were not written down.<br>Much slower than with a graphics card.<br>2 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS says so and asks before it installs. Removing a model takes its files with it.

## Good to know

Input: an image or a video. Output: a grey picture where near things are bright and far things dark (relative depth, not metres). Only the small model is free for commercial use; the Base, Large and Giant versions are non-commercial and are not used. Source: https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf

## What is downloaded

- [depth-anything/Depth-Anything-V2-Small-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99) at `5426e4f0f365`: config.json, model.safetensors, preprocessor_config.json

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
