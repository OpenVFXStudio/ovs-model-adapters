<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Whisper large-v3 turbo

Captions from speech, timed to each word. About 100 languages, Korean and English included.

**Licence of the model:** MIT · **Download:** about 1.62 GB

## Use it

OVS has the connection already; the model is downloaded when you install it. In Open VFX Studio, open the model library and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model Whisper large-v3 turbo (`whisper-turbo`) from the model library, then make captions for my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | Captions from speech (2026-12-07, RTX 5090, Windows). The driver and the time were not written down.<br>20 s of speech written down with the time of every word, 11.4 s (2026-12-23, RTX 5090, Windows, driver 621.24). Starting included; 8.5 to 13.6 s for four recordings of 10 to 20 s, English and Korean. About 5.5 GB of the card's memory.<br>6 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Not tried yet | 6 GB of memory. |
| No card | Tried | The short run OVS makes after installing it (2026-12-16, processor, with the graphics card hidden, Windows). It took 2 to 20 seconds; the processor and the exact time were not written down.<br>Much slower than with a graphics card.<br>6 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS says so and asks before it installs. Removing a model takes its files with it.

## Good to know

Input: an audio or video asset. Set the language when you know it; otherwise it detects it (per the card). OVS times each word. As the card warns, it can invent or repeat text over silence or music: read the captions back and fix them. Take it first for Korean, for a language you do not know and for all that Cohere Transcribe 2 does not have; for Japanese and English Cohere made fewer mistakes in our tries. Source: https://huggingface.co/openai/whisper-large-v3-turbo

## What is downloaded

- [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) at `41f01f3fe87f`: added_tokens.json, config.json, generation_config.json, merges.txt, model.safetensors, normalizer.json, preprocessor_config.json, special_tokens_map.json, tokenizer.json, tokenizer_config.json, vocab.json

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
