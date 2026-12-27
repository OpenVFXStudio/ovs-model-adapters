<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Fish Audio Drama 3

Acted speech in more than 80 languages: laughs, whispers and moods from short notes in the text, in the voice of a clip you give.

**Licence of the model:** Fish Audio Community License v1.0 · **Download:** about 24 GB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model Fish Audio Drama 3 (`ovs.drama3`) from the model library, then say this line in my video: Good evening.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA), int4 | Tried | 22 seconds of speech from a paragraph, in two parts, 18.6 s (2026-12-27, RTX 5090, Windows, driver 621.24). Loading takes 11 seconds more. Six lines, among them Korean, a whisper in the voice of a clip and two speakers, were written down again by a listening model without a wrong word; how alike a copied voice is was not judged. At most 26.4 GB of the card, about 28 GB with what PyTorch holds.<br>Fish Audio's own int4 weights: the best quality. For a card with 32 GB.<br>28 GB of graphics memory. 24 GB to download. |
| NVIDIA (CUDA), 4-bit | Tried | 28.7 seconds of speech in six lines, held to 23.9 GB of the card, 37.1 s (2026-12-27, RTX 5090, Windows, driver 621.24). Not run on a card with 24 GB: a 5090 was held to that much. It took 23.4 GB. The six lines, among them Korean, a whisper in the voice of a clip and two speakers, were written down again by a listening model without a wrong word; how it sounds was not judged.<br>For a card with 24 GB, which it nearly fills: close other programs that use the card. Slower than int4.<br>23 GB of graphics memory. 21.4 GB to download. |
| NVIDIA (CUDA), 2-bit | Tried | 28.7 seconds of speech in six lines, held to 15.4 GB of the card, 27 s (2026-12-27, RTX 5090, Windows, driver 621.24). Not run on a card with 16 GB: a 5090 was held to that much. It took 14.9 GB. The six lines, among them Korean, a whisper in the voice of a clip and two speakers, were written down again by a listening model without a wrong word; how it sounds was not judged.<br>For a card with 16 GB, which it nearly fills: close other programs that use the card. A quarter of its experts are left out and the rest strongly packed, so rare languages and fine acting can suffer.<br>15 GB of graphics memory. 12.7 GB to download. |
| AMD (ROCm) | Not with this connection | OVS has no PyTorch for this card yet. |
| Intel (XPU) | Not with this connection | OVS has no PyTorch for this card yet. |
| Mac (MPS) | Not with this connection | This adapter runs on NVIDIA cards only. |
| No card | Not with this connection | This adapter runs on NVIDIA cards only. |

It comes in several versions, the best first. OVS takes the first one your card holds; you or your agent can choose another.

## Good to know

Fish Audio Drama 3 (Oct 2026; 35B mixture-of-experts, 3B active; leads open-weights TTS on the Artificial Analysis arena), run here with the makers' own code, from their int4 weights or, on a smaller card, from LattifAI's 4-bit or 2-bit ones (OVS takes the best one the card holds). Speaks 80+ languages at 44.1 kHz mono and acts: emotion, laughs, sighs, whispers. Built with Fish Audio. VOICE: give 'reference' (an audio asset: a clean 5-15 s clip of one speaker; up to 30 s is read) AND 'reference_text' (the exact words spoken in that clip; required with a reference: get them with a speech-to-text model if you do not have them). The output copies the reference's sound and bandwidth, so use a clean 44.1 kHz clip; a 16 kHz clip gives duller speech. Without a reference the model picks a voice itself. Same voice across many lines: always the same clip, the same reference_text and a fixed seed (default 7). DELIVERY (inline, free natural language; no fixed list, any short description works): (1) Style prefix at the start of a line sets the whole line: '[with bright eager excitement] We won!', '[icy calm, as if you already accepted it] Fine.', '[amused] ...', '[suspenseful, low and slow] ...'. (2) Point tags where an event or pause should land: [laughs], [laughing], [sighs], [gasps], [pause], [hesitates], [clears throat], [whispering], [softly], [serious], [to herself]. Example: 'Well [sighs] fine, you win. [laughs]'. (3) Scoped tags around words: 'Promise me <whisper>you won't tell her</whisper>.', also <slow>...</slow> and <emphasis>...</emphasis>. (4) Director's note: 'Direction: icy calm, as if you already accepted it. Put the rise on "goodbye". Line: So this is goodbye.' (5) Several speakers in one text: <\|speaker:0\|> ... <\|speaker:1\|> ... (only speaker 0 takes the reference voice here). Language hint (not spoken): '... [language: en]'. Tags are never read aloud; keep them short and in English. WRITING: whole sentences with punctuation; one call can be a line or a paragraph (text over about 300 bytes is split at sentence ends and generated in chunks that see the earlier chunks, so the voice stays the same). 'max_seconds' caps one chunk (default 45). SETTINGS: the defaults are what Fish Audio recommends with its own way of drawing: temperature 1.0, top_p 1.0, top_k 0 (no cap). Lower the temperature (0.7) if takes drift: steadier, but flatter; raise it (up to about 1.1) for more acting. CHECK EVERY TAKE (listen or speech-to-text): with tags a take occasionally cuts its last words or adds a sound; make it again with another seed. The first call after a while also loads the model. LICENCE: Fish Audio Community License v1.0: free for research and non-commercial use, and for commercial use up to 500,000 USD of revenue a year; no hosted speech service; never the voice of an identifiable real person without their consent; do not train other speech models with what it makes. Built with Fish Audio. Model: https://huggingface.co/fishaudio/drama-3 , int4 weights: https://huggingface.co/fishaudio/drama-3-int4 , 4-bit and 2-bit weights: https://huggingface.co/LattifAI/Drama-3-GGUF , report: https://arxiv.org/abs/2610.18010 , code: https://github.com/fishaudio/fish-speech

## What is downloaded

- For NVIDIA, int4:
  - [fishaudio/drama-3-int4](https://huggingface.co/fishaudio/drama-3-int4/tree/a6f588691a13b6607cb09f9800556487ab7aa0fe) at `a6f588691a13`: codec.pth, config.json, model-00001-of-00012.safetensors, model-00002-of-00012.safetensors, model-00003-of-00012.safetensors, model-00004-of-00012.safetensors, model-00005-of-00012.safetensors, model-00006-of-00012.safetensors, model-00007-of-00012.safetensors, model-00008-of-00012.safetensors, model-00009-of-00012.safetensors, model-00010-of-00012.safetensors, model-00011-of-00012.safetensors, model-00012-of-00012.safetensors, model.safetensors.index.json, tokenizer.json
- For NVIDIA, 4-bit:
  - [fishaudio/drama-3-int4](https://huggingface.co/fishaudio/drama-3-int4/tree/a6f588691a13b6607cb09f9800556487ab7aa0fe) at `a6f588691a13`: codec.pth, config.json, tokenizer.json
  - [LattifAI/Drama-3-GGUF](https://huggingface.co/LattifAI/Drama-3-GGUF/tree/d29e871a09fbf4eb5250a509dfcda69537877967) at `d29e871a09fb`: drama3-4bpw-k256.gguf, mmproj-drama3-q8_0.gguf
- For NVIDIA, 2-bit:
  - [fishaudio/drama-3-int4](https://huggingface.co/fishaudio/drama-3-int4/tree/a6f588691a13b6607cb09f9800556487ab7aa0fe) at `a6f588691a13`: codec.pth, config.json, tokenizer.json
  - [LattifAI/Drama-3-GGUF](https://huggingface.co/LattifAI/Drama-3-GGUF/tree/d29e871a09fbf4eb5250a509dfcda69537877967) at `d29e871a09fb`: drama3-2bpw-k192.gguf, mmproj-drama3-q8_0.gguf

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.1 or newer.
