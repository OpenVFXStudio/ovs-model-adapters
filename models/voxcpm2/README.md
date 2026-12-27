<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# VoxCPM2

Speech in 30 languages, in a voice you describe in words or one it hears in a short clip.

**Licence of the model:** Apache-2.0 · **Download:** about 4.96 GB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model VoxCPM2 (`ovs.voxcpm2`) from the model library, then say this line in my video: Good evening.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | 5.8 seconds of speech from a voice described in words, 14.7 s (2026-12-27, RTX 5090, Windows, driver 621.24). The time holds 9 seconds of loading; the next line of 4 seconds took 2.9 seconds. Copying a voice from a clip ran too; how alike it is was not judged. At most 5.9 GB of the card.<br>Made for cards with 8 GB or more. On a smaller card it is much slower or stops.<br>7 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Tried | 6.7 seconds of speech from a voice described in words, 36.6 s (2026-12-27, Apple M1 Pro, macOS, driver macOS 27.3). The time holds 12 seconds of loading; a second run took 35.0 seconds. At most 14 GB of memory.<br>Takes about 14 GB of memory on a Mac. Tried with 32 GB.<br>14 GB of memory. |
| No card | Not tried yet | Slow without a card. Not measured yet.<br>7 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS offers to test it after the install, and your agent can mend one that fails. Removing a model takes its files with it.

## Good to know

VoxCPM2 (OpenBMB, 2B, Apache-2.0) speaks text in 30 languages at 48 kHz; no language tag is needed. Three ways to choose the voice, from the model card: (1) Voice design: describe the voice in words (the 'voice' input), e.g. 'A young woman, gentle and sweet voice'; OVS puts it in parentheses before the text, as the card does. Results vary between runs: try 1-3 seeds and keep the one you like, then reuse it as a reference. (2) Cloning: give a short clean clip of the voice ('reference', an audio asset of the project); 'voice' then steers the style only ('slightly faster, cheerful tone'). (3) Same voice across many lines: always pass the same reference clip and the same seed. Settings: cfg 2.0 and 10 steps are the card's defaults (12 is a little cleaner). Write full sentences with punctuation; spell out numbers, dates and symbols. Long text: one or two sentences per call keeps the pacing natural; join the takes on the timeline. Check every take by listening (or with a speech-to-text model): a take can drop or repeat a word; try another seed. The denoiser and the text normalizer of the repository are not used. Model card: https://huggingface.co/openbmb/VoxCPM2 ; code and docs: https://github.com/OpenBMB/VoxCPM , https://voxcpm.readthedocs.io . The adapter holds the speaking part of the makers' package voxcpm 2.0.3.

## What is downloaded

- [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2/tree/7936080b41163874f38610f46f438e2c0757f9fd) at `7936080b4116`: audiovae.pth, config.json, model.safetensors, special_tokens_map.json, tokenizer.json, tokenizer_config.json

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
