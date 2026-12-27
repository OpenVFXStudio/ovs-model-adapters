<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# MiniMax H3

Video with its own sound, 4.5 to 14 seconds: from words, from a first picture, or on the way from a first picture to a last one.

**Licence of the model:** MiniMax H3 Community License, not for commercial use · **Download:** about 46 GB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model MiniMax H3 (`ovs.minimax-h3`) from the model library, then make a five second clip for my video: waves at sunset.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Not tried yet | 24 GB of graphics memory. |
| AMD (ROCm) | Does not run | Written for NVIDIA cards. |
| Intel (XPU) | Does not run | Written for NVIDIA cards. |
| Mac (MPS) | Does not run | Written for NVIDIA cards. |
| No card | Does not run | Too large for the processor. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS offers to test it after the install, and your agent can mend one that fails. Removing a model takes its files with it.

It has several parts, and OVS takes the largest size of each that your card holds. You or your agent can choose others.

| Part | Size | Graphics memory | Download |
| --- | --- | --- | --- |
| text_encoder | q4_k_m | 18.4 GB | 18.22 GB |
| text_encoder | q2_k_m | 13.3 GB | 13.1 GB |
| transformer | q8_0 | 32 GB | 21.44 GB |
| transformer | q6_k | 27.2 GB | 16.59 GB |
| transformer | q5_0 | 24.5 GB | 13.92 GB |
| transformer | q4_k | 22 GB | 11.42 GB |
| vae | fp32 | 5.2 GB | 10.42 GB |
| audio_vae | fp32 | 0.61 GB | 0.61 GB |

## Good to know

MiniMax H3, the checkpoint for words and for first and last pictures (FL2VA). Output: 768p (the short edge; 9:16 is 768x1344), 24 fps, 32 kHz stereo sound made with the picture. The length goes to the nearest of 4.46, 5.17, 5.88, 6.58, 7.29, 8.0 ... 14.38 s. PICTURES: none = from words; first_frame = the video starts on it; last_frame = it ends on it; both = one continuous way from the first to the last (best as a single shot). They are cropped to the aspect, never stretched; aspect auto takes the picture's own shape. PROMPT: English, as H3's own guide says: a timeline of [Shot 1] ... with the style first (Live-action, cinematic / 2D animation, ...), who and what, the actions in order, the camera in words (The camera pushes in with small amplitude at slow speed), speech as (S1) says: <d>[English] line</d>. Put the sounds into 'sound' (1 to 4 sentences) and the music into 'music' (instruments, tempo; empty = none). OVS puts plain words into H3's layout and says where the pictures stand; a prompt already in the layout (integrated_multimodal_description / overall_soundscape / non_diegetic_music) stays as it is. For first and last pictures describe the way between them, not the two pictures again. There is no negative prompt and no guidance. SIZE: 30 steps, the makers' number. Fewer are faster and worse: ask the user first. Needs an NVIDIA card of 24 GB or more and 32 GB of RAM or more. Licence: MiniMax's community licence. It is free, also for paid work of companies under 20 million US dollars a year that show the name; in the EU, the UK, South Korea and the USA it asks for MiniMax's own permission first (their form: https://platform.minimax.io/h3-license). Prompt guide: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md . Model card: https://huggingface.co/MiniMaxAI/MiniMax-H3 . Smaller weights: https://huggingface.co/unsloth/MiniMax-H3-GGUF .

## What is downloaded

- [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) at `12253298adb8`: audio_scheduler/scheduler_config.json, processor/chat_template.json, processor/merges.txt, processor/preprocessor_config.json, processor/tokenizer.json, processor/tokenizer_config.json, processor/video_preprocessor_config.json, processor/vocab.json, scheduler/scheduler_config.json, tokenizer/merges.txt, tokenizer/tokenizer.json, tokenizer/tokenizer_config.json, tokenizer/vocab.json
- For the part text_encoder, one of:
  - [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) at `babc040eff00`: qwen3vl_32b_minimax_h3-Q4_K_M.gguf
  - [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) at `babc040eff00`: qwen3vl_32b_minimax_h3-Q2_K_M.gguf
- For the part transformer, one of:
  - [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) at `babc040eff00`: minimax_h3_fl2va_pruned-Q8_0.gguf
  - [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) at `babc040eff00`: minimax_h3_fl2va_pruned-Q6_K.gguf
  - [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) at `babc040eff00`: minimax_h3_fl2va_pruned-Q5_0.gguf
  - [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) at `babc040eff00`: minimax_h3_fl2va_pruned-Q4_K.gguf
- For the part vae, one of:
  - [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) at `12253298adb8`: vae/config.json, vae/diffusion_pytorch_model-00001-of-00003.safetensors, vae/diffusion_pytorch_model-00002-of-00003.safetensors, vae/diffusion_pytorch_model-00003-of-00003.safetensors, vae/diffusion_pytorch_model.safetensors.index.json
- For the part audio_vae, one of:
  - [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) at `12253298adb8`: audio_vae/config.json, audio_vae/diffusion_pytorch_model.safetensors

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.2 or newer.
