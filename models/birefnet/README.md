<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# BiRefNet

Cuts out people and the main subject, hair included. Runs its own code from the download (reviewed by OVS, pinned).

**Licence of the model:** MIT · **Download:** about 500 MB

## Use it

OVS has the connection already; the model is downloaded when you install it. In Open VFX Studio, open the model library and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model BiRefNet (`birefnet`) from the model library, then remove the background of my clip.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA | Tried | A cut-out of the subject (2026-12-07, RTX 5090, Windows). The driver and the time were not written down.<br>The person cut out of 10 s of 1920x1080 at 24 frames a second, 64.9 s (2026-12-23, RTX 5090, Windows, driver 621.24). Starting included. 3.5 GB of the card's memory.<br>4 GB of graphics memory. |
| AMD | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac | Not tried yet | 4 GB of memory. |
| No card | Tried | The short run OVS makes after installing it (2026-12-16, processor, with the graphics card hidden, Windows). It took 2 to 20 seconds; the processor and the exact time were not written down.<br>Much slower than with a graphics card.<br>4 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS says so and asks before it installs. Removing a model takes its files with it.

## Good to know

No prompt: it cuts out the main subject of the picture (people, hair included); the card's model works at 1024x1024 internally. To cut out one particular object among several, use SAM 2.1 with a click or a box instead. Source: https://huggingface.co/ZhengPeng7/BiRefNet

## What is downloaded

- [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet/tree/e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4) at `e2bf8e4460fc`: BiRefNet_config.py, birefnet.py, config.json, model.safetensors

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
