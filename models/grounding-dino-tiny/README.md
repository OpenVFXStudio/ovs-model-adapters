<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Grounding DINO (tiny)

Finds things by words, like "trash can". Gives their boxes, so a click is not needed to pick them.

**Licence of the model:** Apache-2.0 · **Download:** about 700 MB

## Use it

OVS has the connection already; the model is downloaded when you install it. In Open VFX Studio, open the model library and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model Grounding DINO (tiny) (`grounding-dino-tiny`) from the model library, then find what I describe in my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | Finding a thing in a video by words (2026-12-07, RTX 5090, Windows). The driver and the time were not written down.<br>"open sign" found in one picture of 1920x1080, 13.1 s (2026-12-23, RTX 5090, Windows, driver 621.24). Starting included. 2.9 GB of the card's memory.<br>3 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Not tried yet | 3 GB of memory. |
| No card | Tried | The short run OVS makes after installing it (2026-12-16, processor, with the graphics card hidden, Windows). It took 2 to 20 seconds; the processor and the exact time were not written down.<br>Much slower than with a graphics card.<br>3 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS says so and asks before it installs. Removing a model takes its files with it.

## Good to know

Query: short English noun phrases for what to find ("man in a red shirt", "trash can"); several things separated by periods. The card says queries must be lowercase and end with a period: OVS does that for you. It returns boxes with scores; give a box to make_mask (SAM 2.1) for the exact shape. Source: https://huggingface.co/IDEA-Research/grounding-dino-tiny

## What is downloaded

- [IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) at `a2bb814dd30d`: added_tokens.json, config.json, model.safetensors, preprocessor_config.json, special_tokens_map.json, tokenizer.json, tokenizer_config.json, vocab.txt

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
