<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Cohere Transcribe 2

Captions from speech, timed to each word. Fewer wrong words in Japanese, and it stays quiet where nobody speaks. 14 languages, Korean and English included.

**Licence of the model:** Apache-2.0 · **Download:** about 4.31 GB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model Cohere Transcribe 2 (`ovs.cohere-transcribe-2`) from the model library, then make captions for my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | captions from 80 s of Japanese speech, in OVS, 15.8 s (2026-12-23, RTX 5090, Windows, driver 621.24). Also 76 s of Korean in 34.3 s (the first run) and 69 s of English in 15.5 s. The times hold starting Python and the model. Made voices without noise: 1 wrong character in 428 of Japanese, none in 408 of Korean, none in 814 of English.<br>About 5.4 GB of the card's memory at most.<br>6 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Tried | 6.8 s of Korean speech, in OVS, 12 s (2026-12-24, Apple M1 Pro with 32 GB, macOS). 23 s the first time. 5.6 s of English in 9 s. Every word right, each with its time; the times were not compared with known ones. 6.3 GB of memory.<br>7 GB of memory. |
| No card | Tried | 13 s of Korean speech, in OVS, 23.9 s (2026-12-23, AMD Ryzen 7 9800X3D 8-Core Processor, three threads, Windows). The time holds starting Python and the model.<br>Slow, and needs about 9 GB of memory.<br>6 GB of memory. |

## Good to know

Input: an audio or video asset. 14 languages: ar de el en es fr it ja ko nl pl pt vi zh; for any other take Whisper. Take it first for Japanese and English (fewer mistakes, closer word times, half the memory); for Korean take Whisper first, because behind other voices this one left whole sentences out. Set the language when you know it: left at auto it finds one for each piece of up to 29 s, and where two languages meet inside a piece it can leave some words out. Against Whisper large-v3 turbo on the same recordings (ours, 2026-12-23): level in clean Korean and English, about 1 wrong character in 400 of clean Japanese against 10, word starts within about 0.02 s against 0.05 s, and no invented text over silence, noise or music. Weak at: several people talking at once, or loud voices behind the speaker: it can leave whole sentences out, or write down the voices behind; read the captions back, and use Remove noise first. It writes numbers as digits. About 1 s for 50 s of sound on an RTX 5090. Sources: https://huggingface.co/CohereLabs/cohere-transcribe-2.0

## What is downloaded

- [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201) at `e7a14c47621a`: alignment_tokenizer/tokenizer.json, alignment_tokenizer/tokenizer_config.json, chat_template.jinja, config.json, generation_config.json, model.safetensors, processor_config.json, special_tokens_map.json, tokenizer.json, tokenizer_config.json

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
