<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Z-Image Turbo

Images in a few seconds, with readable lettering. Photoreal or illustrated; letters in English and Chinese.

**Licence of the model:** Apache-2.0 · **Download:** about 33 GB

## Use it

OVS has the adapter already; the model is downloaded when you install it. In Open VFX Studio, open the model library and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model Z-Image Turbo (`z-image-turbo`) from the model library, then make a picture for my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | A picture from words (2026-12-07, RTX 5090, Windows). The driver and the time were not written down.<br>20 GB of graphics memory. |
| AMD (ROCm) | Does not run | It needs an NVIDIA card. |
| Intel (XPU) | Does not run | It needs an NVIDIA card. |
| Mac (MPS) | Tried | One picture of 1024×1024 with lettering, quality Balanced (transformer Q8, text encoder bf16), 298 s (2026-12-27, Apple M1 Pro, macOS, driver macOS 27.3). The time holds 18 seconds of loading; a second run took 298 seconds. At most 25 GB of memory.<br>Slow: about 30 seconds a step on an M1 Pro, nine steps a picture. Takes about 25 GB of memory on a Mac; a Mac with less than 32 GB was not tried.<br>20 GB of memory. |
| No card | Does not run | It needs a graphics card. |

## Good to know

Prompt: one long, detailed description in natural sentences (subject, setting, lighting, style, composition), as the official example does, in English or Chinese. It renders English and Chinese lettering accurately, so write the exact words to show. Turbo runs without guidance (0, per the card), so a negative prompt has no effect: describe what you want instead. OVS uses the card's settings (9 steps = 8 denoising passes). Pick aspect 16:9, 9:16 or 1:1; keep the seed to change one thing at a time. Source: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo

## What is downloaded

- [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) at `f332072aa78b`: model_index.json, scheduler/*, tokenizer/*, transformer/config.json

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.1 or newer.
