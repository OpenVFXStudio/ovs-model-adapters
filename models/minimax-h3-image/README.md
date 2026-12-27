<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# MiniMax H3-Image

Pictures from words, and one to three pictures changed as you say: restored, coloured, turned to night, put together.

**Licence of the model:** MiniMax H3-Image Community License, not for commercial use · **Download:** about 37 GB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model MiniMax H3-Image (`ovs.minimax-h3-image`) from the model library, then make a picture for my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | a picture from words, 2752x1536, 6 steps, 43.1 s (2026-12-27, RTX 5090, Windows, driver 621.24). The time holds the loading; the next picture took 19.8 seconds, changing a picture 52.2. At most 21.1 GB of the card.<br>20 GB of graphics memory. |
| AMD (ROCm) | Not with this connection | Written for NVIDIA cards. |
| Intel (XPU) | Not with this connection | Written for NVIDIA cards. |
| Mac (MPS) | Not with this connection | Written for NVIDIA cards. |
| No card | Not with this connection | Too large for the processor. |

It has several parts, and OVS takes the largest size of each that your card holds. You or your agent can choose others.

| Part | Size | Graphics memory | Download |
| --- | --- | --- | --- |
| text_encoder | q4_k_m | 18.4 GB | 18.22 GB |
| text_encoder | q2_k_m | 13.3 GB | 13.1 GB |
| transformer | q6_k | 20.6 GB | 16.6 GB |
| transformer | q5_k_m | 18.6 GB | 14.6 GB |
| transformer | q4_k_m | 16.7 GB | 12.72 GB |
| vae | fp32 | 1.17 GB | 2.34 GB |

## Good to know

MiniMax H3-Image makes and changes pictures with one model, in the 6 steps it was made for (that is its full quality; no negative prompt, no guidance). PROMPT: English, the whole picture in detail (who and what, the place, light, camera, style); a few words work and give less. To change pictures, give them and write what to do, naming them <Picture 1>, <Picture 2> ... in their order, what changes and what stays ('Turn <Picture 1> into the same scene at night: keep the cabin, the lake and the camera exactly; stars, warm light in the windows'). SIZE: auto = the first picture's shape when one is given, else 16:9. 4 megapixels, or 16, its best and slower. Needs an NVIDIA card of 24 GB, or 20 GB with the smallest version, and 32 GB of RAM or more. Goes well with MiniMax H3: make the first and the last picture here, the video there. Licence: MiniMax's community licence. It is free, also for paid work of companies under 1 million US dollars a year that show the name "MiniMax-H3-Image"; in the EU, the UK, South Korea and the USA it asks for MiniMax's own permission first (ask at https://platform.minimax.io/console/license). So does a service that lets others use the model. Model card: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image . Smaller weights: https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF .

## What is downloaded

- [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d) at `8ced60068623`: processor/chat_template.json, processor/merges.txt, processor/preprocessor_config.json, processor/tokenizer.json, processor/tokenizer_config.json, processor/video_preprocessor_config.json, processor/vocab.json, scheduler/scheduler_config.json, tokenizer/merges.txt, tokenizer/tokenizer.json, tokenizer/tokenizer_config.json, tokenizer/vocab.json
- For the part text_encoder, one of:
  - [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) at `babc040eff00`: qwen3vl_32b_minimax_h3-Q4_K_M.gguf
  - [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) at `babc040eff00`: qwen3vl_32b_minimax_h3-Q2_K_M.gguf
- For the part transformer, one of:
  - [unsloth/MiniMax-H3-Image-GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/tree/0d25c7349e007529691bbc0f4426b579fce7de01) at `0d25c7349e00`: minimax_h3_image_pruned-Q6_K.gguf
  - [unsloth/MiniMax-H3-Image-GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/tree/0d25c7349e007529691bbc0f4426b579fce7de01) at `0d25c7349e00`: minimax_h3_image_pruned-Q5_K_M.gguf
  - [unsloth/MiniMax-H3-Image-GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/tree/0d25c7349e007529691bbc0f4426b579fce7de01) at `0d25c7349e00`: minimax_h3_image_pruned-Q4_K_M.gguf
- For the part vae, one of:
  - [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d) at `8ced60068623`: vae_diffusers/config.json, vae_diffusers/diffusion_pytorch_model.safetensors

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.2 or newer.
