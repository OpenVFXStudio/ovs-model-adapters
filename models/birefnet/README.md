<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# BiRefNet

Cuts out people and the main subject, hair included.

**Licence of the model:** MIT · **Download:** about 500 MB

## Use it

OVS has the adapter already; the model is downloaded when you install it. In Open VFX Studio, open the model library and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model BiRefNet (`birefnet`) from the model library, then remove the background of my clip.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | One picture of 1280x720 cut out (the middle one of 99), 0.11 s (2026-12-23, RTX 5090, Windows, driver 621.24). 3.0 GB of the card's memory. The masks are those of the makers' own code, but for the rounding of half precision.<br>4 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Tried | A one-second clip cut out, from the button in OVS (60 frames with the room at both ends), 89 s (2026-12-24, Apple M1 Pro with 32 GB, macOS). About 1.5 s a frame. The masks are those of the processor but for the rounding of half precision.<br>6 GB of memory. |
| No card | Tried | One picture of 1920x1080 cut out (the middle one of 3), 20.6 s (2026-12-23, AMD Ryzen 7 9800X3D 8-Core Processor, Windows). The masks are those of the makers' own code, at most 1 of 255 apart.<br>Much slower than with a graphics card.<br>4 GB of memory. |

## Good to know

No prompt: it cuts out the main subject of the picture (people, hair included); the card's model works at 1024x1024 internally. To cut out one particular object among several, use SAM 2.1 with a click or a box instead. Source: https://huggingface.co/ZhengPeng7/BiRefNet

## What is downloaded

- [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet/tree/e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4) at `e2bf8e4460fc`: model.safetensors

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
