<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Z-Image Turbo

Images in a few seconds, with readable lettering. Photoreal or illustrated; letters in English and Chinese.

**Licence of the model:** Apache-2.0 · **Download:** about 33 GB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model Z-Image Turbo (`z-image-turbo`) from the model library, then make a picture for my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | A picture from words (2026-12-07, RTX 5090, Windows). The driver and the time were not written down.<br>20 GB of graphics memory. |
| AMD (ROCm) | Not with this connection | It needs an NVIDIA card. |
| Intel (XPU) | Not with this connection | It needs an NVIDIA card. |
| Mac (MPS) | Tried | One picture of 1024×1024 with lettering, quality Balanced (transformer Q8, text encoder bf16), 298 s (2026-12-27, Apple M1 Pro, macOS, driver macOS 27.3). The time holds 18 seconds of loading; a second run took 298 seconds. At most 25 GB of memory.<br>Slow: about 30 seconds a step on an M1 Pro, nine steps a picture. Takes about 25 GB of memory on a Mac; a Mac with less than 32 GB was not tried.<br>20 GB of memory. |
| No card | Not with this connection | It needs a graphics card. |

It has several parts, and OVS takes the largest size of each that your card holds. You or your agent can choose others.

| Part | Size | Graphics memory | Download |
| --- | --- | --- | --- |
| text_encoder | bf16 | 8 GB | 8.05 GB |
| text_encoder | fp8 | 4 GB | 8.05 GB |
| transformer | bf16 | 12.5 GB | 24.62 GB |
| transformer | fp8 | 6.3 GB | 24.62 GB |
| transformer | q8 | 7.95 GB | 7.22 GB |
| transformer | q6 | 5.93 GB | 5.39 GB |
| transformer | q4 | 4.24 GB | 3.85 GB |
| vae | bf16 | 0.4 GB | 0.17 GB |

## Good to know

Prompt: one long, detailed description in natural sentences (subject, setting, lighting, style, composition), as the official example does, in English or Chinese. It renders English and Chinese lettering accurately, so write the exact words to show. Turbo runs without guidance (0, per the card), so a negative prompt has no effect: describe what you want instead. OVS uses the card's settings (9 steps = 8 denoising passes). Pick aspect 16:9, 9:16 or 1:1; keep the seed to change one thing at a time. Source: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo

## What is downloaded

- [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) at `f332072aa78b`: model_index.json, scheduler/scheduler_config.json, tokenizer/merges.txt, tokenizer/tokenizer.json, tokenizer/tokenizer_config.json, tokenizer/vocab.json, transformer/config.json
- For the part text_encoder, one of:
  - [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) at `f332072aa78b`: text_encoder/config.json, text_encoder/generation_config.json, text_encoder/model-00001-of-00003.safetensors, text_encoder/model-00002-of-00003.safetensors, text_encoder/model-00003-of-00003.safetensors, text_encoder/model.safetensors.index.json
  - [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) at `f332072aa78b`: text_encoder/config.json, text_encoder/generation_config.json, text_encoder/model-00001-of-00003.safetensors, text_encoder/model-00002-of-00003.safetensors, text_encoder/model-00003-of-00003.safetensors, text_encoder/model.safetensors.index.json
- For the part transformer, one of:
  - [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) at `f332072aa78b`: transformer/config.json, transformer/diffusion_pytorch_model-00001-of-00003.safetensors, transformer/diffusion_pytorch_model-00002-of-00003.safetensors, transformer/diffusion_pytorch_model-00003-of-00003.safetensors, transformer/diffusion_pytorch_model.safetensors.index.json
  - [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) at `f332072aa78b`: transformer/config.json, transformer/diffusion_pytorch_model-00001-of-00003.safetensors, transformer/diffusion_pytorch_model-00002-of-00003.safetensors, transformer/diffusion_pytorch_model-00003-of-00003.safetensors, transformer/diffusion_pytorch_model.safetensors.index.json
  - [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF/tree/b40f712c569ecfff42f2307dcc43399ae1d71318) at `b40f712c569e`: z-image-turbo-Q8_0.gguf
  - [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF/tree/b40f712c569ecfff42f2307dcc43399ae1d71318) at `b40f712c569e`: z-image-turbo-Q6_K.gguf
  - [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF/tree/b40f712c569ecfff42f2307dcc43399ae1d71318) at `b40f712c569e`: z-image-turbo-Q4_K_M.gguf
- For the part vae, one of:
  - [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) at `f332072aa78b`: vae/config.json, vae/diffusion_pytorch_model.safetensors

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.2 or newer.
