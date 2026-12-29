<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# ACE Music v1 Flash

Whole songs with singing in many languages, or instrumental music, up to 10 minutes, from a description and lyrics.

**Licence of the model:** ACE Music v1 Flash Community License · **Download:** about 10.55 GB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model ACE Music v1 Flash (`ovs.ace-music-v1-flash`) from the model library, then make calm music for my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | 20 seconds of instrumental music, 34.8 s (2026-12-27, RTX 5090, Windows, driver 621.24). The time holds 6 seconds of loading. A song with lyrics of about 20 seconds took 38.3 seconds. At most 12.6 GB of the card.<br>3 minutes 35 seconds of instrumental music, 73 s (2026-12-30, RTX 5090, Windows, driver 621.24). The time holds some 6 seconds of loading; a song with lyrics of 60 seconds took 30 seconds. At most 13.2 GB of the card.<br>Made for cards with 16 GB or more. On a smaller card it is much slower or stops.<br>14 GB of graphics memory. |
| AMD (ROCm) | Not with this connection | OVS has no PyTorch for this card yet. |
| Intel (XPU) | Not with this connection | OVS has no PyTorch for this card yet. |
| Mac (MPS) | Not with this connection | This adapter runs on NVIDIA cards only. |
| No card | Not with this connection | This adapter runs on NVIDIA cards only. |

## Good to know

ACE Music V1 Flash (Dec 2026), run here with the makers' own code (their package acemusic 0.3.3, commit 9354d79) and full BF16 weights, two loop passes, midpoint sampler with 16 steps (the evaluated defaults), the whole song rendered in one pass, decoder in float32. Output: 48 kHz stereo 24-bit WAV, levelled to -16 LUFS by the official export. DESCRIPTION: say what a listener would hear, in English, one or two concrete sentences or a tag list (typically about 350 characters). In order of effect: genre/style, voice (or 'instrumental'), the instruments that carry it, mood and how the energy changes, production, tempo. No artist names; no contradictions ('slow, high-energy'). INSTRUMENTAL / FILM CUE: leave lyrics empty and say 'Instrumental' and 'No vocals'. A list of section tags with no sung lines sets the structure: [Intro - Sub Drone], [Build - Low Strings], [Outro - Held Note]. LYRICS: one sung phrase per line, in the song's language, sections with tags and a short arrangement note: [Chorus - Full Band, Stacked Harmonies]. Write repeated choruses out. Background vocals in (parentheses). Description and lyrics together at most 4096 characters. EXACT VALUES: set length, bpm, key and beats per bar in their fields; words in the description are only hints. The piece can end a little before the length asked for. When a prompt is nearly right, try a few seeds before rewriting it. LANGUAGE: the model finds the lyrics' language itself; name it in its field when the singing comes out in another one. LICENCE: ACE Music v1 Flash Community License, on the model page; free for commercial use up to 500,000 USD of revenue a year. The code is Apache-2.0. Made by ACE Music: https://acemusic.ai . Model: https://huggingface.co/ACE-Music/ACE-Music-V1-Flash , prompting: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/PROMPTING.md

## What is downloaded

- [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/24af681c6be59f85cca8213a898de2e0b854ea04) at `24af681c6be5`: LICENSE, config.json, decoder/config.json, decoder/weights.safetensors, dit/config.json, dit/tokenizer/merges.txt, dit/tokenizer/tokenizer.json, dit/tokenizer/tokenizer_config.json, dit/tokenizer/vocab.json, dit/weights.safetensors, lm/chat_template.jinja, lm/config.json, lm/loop/config.json, lm/loop/weights.safetensors, lm/model.safetensors, lm/preprocessor_config.json, lm/processor_config.json, lm/tokenizer.json, lm/tokenizer_config.json

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
