<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Voice Isolator v1.5

Takes noise, music and other sounds out of speech and keeps the room it was said in. Keeps everyone who talks, or the main voice only.

**Licence of the model:** Apache-2.0 · **Download:** about 530 MB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model Voice Isolator v1.5 (`ovs.voice-isolator`) from the model library, then remove the noise from the clip I have selected.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | 60 s of speech, two channels alike, 7.5 s (2026-12-23, RTX 5090, Windows, driver 621.24). 30 sounds, English and Korean voices made by computers, clean and with a fan, street noise and key clicks: 11 to 24 dB nearer to the clean speech, the voice within 0.2 dB, noise in the pauses 36 dB down or more.<br>Up to 3.6 GB of the card's memory. A stereo sound takes twice as long. Judged by measuring only, nobody has listened yet.<br>4 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Tried | 13.9 s of speech with a steady fan and hum, 69 s (2026-12-24, Apple M1 Pro with 32 GB, macOS). On the processor. 15.6 dB near to the clean speech, from 3.8. 4 GB of memory. The time holds starting Python and the model. Measured only; the voice was a computer's.<br>Runs on the processor, not on Apple's graphics: about five times as long as the sound itself. Judged by measuring only, nobody has listened yet.<br>4 GB of memory. |
| No card | Not tried yet | Slow: several times as long as the sound itself. Not measured yet.<br>4 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS offers to test it after the install, and your agent can mend one that fails. Removing a model takes its files with it.

## Good to know

Inworld Voice Isolator v1.5 (Inworld AI, 2026-12-22, Apache-2.0), its speech network only (64.0M of 130.9M parameters). OVS runs it from Remove noise in the Sound tab and from remove_noise; there is nothing else to set. 'everyone' is the makers' policy 'both', 'main voice' their 'foreground': when two people speak at once the louder one stays, one a few dB quieter goes, two about as loud usually both stay (model card). It works in windows of 8 s that share 2 s, on one channel: a stereo sound takes twice as long, left and right each by itself. It rebuilds nothing the recording lost, such as missing high notes, and the room's reverberation stays. Not for songs: singing and the music go through another part of these weights that this adapter leaves out. The makers' figures come from their own test set, which is not public; measured by us on 30 sounds, it does as well on Korean speech as on English (the voices were made by computers). Sources: https://huggingface.co/inworld/voice-isolator-v1.5 , https://github.com/inworld-ai/voice-isolator

## What is downloaded

- [inworld/voice-isolator-v1.5](https://huggingface.co/inworld/voice-isolator-v1.5/tree/d01dcf8dcb51e6661e38eab3669df9829017af57) at `d01dcf8dcb51`: denoiser.safetensors

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
