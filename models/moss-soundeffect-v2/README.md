<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# MOSS-SoundEffect v2

Sound effects and ambience of up to 30 seconds from a description: weather, animals, machines, steps, doors.

**Licence of the model:** Apache-2.0 · **Download:** about 11.23 GB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model MOSS-SoundEffect v2 (`ovs.moss-soundeffect-v2`) from the model library, then make the sound of rain for my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | 8 seconds of rain on a tin roof, 100 steps, 17.2 s (2026-12-27, RTX 5090, Windows, driver 621.24). The time holds 5 seconds of loading; the next sound took 9.7 seconds. At most 9.2 GB of the card.<br>Made for cards with 12 GB or more; close other programs on a 10 GB card. On a smaller card it is much slower or stops.<br>10 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Tried | 5 seconds of rain on a tin roof with thunder, 100 steps, 505 s (2026-12-27, Apple M1 Pro, macOS, driver macOS 27.3). The time holds 7 seconds of loading; 50 steps took 252 seconds. At most 12.2 GB of memory. Judged by its picture, nobody has listened yet.<br>Slow on a Mac: about 5 seconds a step on an M1 Pro, whatever the length, so over 8 minutes for a sound.<br>12.5 GB of memory. |
| No card | Not tried yet | Slow without a card. Not measured yet.<br>10 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS offers to test it after the install, and your agent can mend one that fails. Removing a model takes its files with it.

## Good to know

Describe the sound in one plain sentence, in English (or Chinese): the source, the action, the place and how it sounds, e.g. 'A dog barking loudly in a park.', 'Heavy rain on a tin roof with distant thunder.', 'An old VHS tape deck clicking and whirring as a cassette loads.' One sound or scene per clip works best; it makes non-speech audio (no words, no songs). Length is up to 30 seconds (OVS adds the model's ' duration: Xs' tag itself). The card's settings are used: 100 flow-matching steps, guidance 4.0, shift 5.0; fewer steps (40-60) are faster and a little rougher. Output is 48 kHz mono WAV. Card: https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0 (Apache-2.0); code: https://github.com/OpenMOSS/MOSS-TTS (moss_soundeffect_v2 at commit 6d24d68; the adapter holds the part that makes a sound)

## What is downloaded

- [OpenMOSS-Team/MOSS-SoundEffect-v2.0](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/tree/517659da401f2702565ddafda9379efc7ccfc6ab) at `517659da401f`: text_encoder/config.json, text_encoder/model-00001-of-00002.safetensors, text_encoder/model-00002-of-00002.safetensors, text_encoder/model.safetensors.index.json, tokenizer/merges.txt, tokenizer/tokenizer.json, tokenizer/tokenizer_config.json, tokenizer/vocab.json, transformer/config.json, transformer/diffusion_pytorch_model.safetensors, vae/vae_128d_48k.pth

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
