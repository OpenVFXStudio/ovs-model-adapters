<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# DPDFNet-8 48 kHz

Takes noise out of speech on the processor. Very small, so it suits a PC without a graphics card. Keeps everyone who talks.

**Licence of the model:** Apache-2.0 · **Download:** about 20 MB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model DPDFNet-8 48 kHz (`ovs.dpdfnet`) from the model library, then remove the noise from the clip I have selected.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | 60 s of speech, two channels alike, 16.4 s (2026-12-23, RTX 5090 (not used), Windows, driver 621.24). The same 30 sounds as Voice Isolator's: 9 to 23 dB nearer to the clean speech, the voice within 1.1 dB, noise in the pauses 36 dB down or more. 0.5 GB of memory.<br>Runs on the processor: a card brings it nothing. In one of our 30 test sounds (a strong fan) the voice came out 1.03 dB quieter, just over our limit of 1 dB; under strong noise its high notes get up to 3 dB quieter. Judged by measuring only, nobody has listened yet. A very deep voice (under about 100 Hz) can come out thinner.<br>0 GB of graphics memory. |
| AMD (ROCm) | Without the card | This model has no part for a graphics card; it runs on the processor. |
| Intel (XPU) | Without the card | This model has no part for a graphics card; it runs on the processor. |
| Mac (MPS) | Tried | 13.9 s of speech with a steady fan and hum, 8 s (2026-12-24, Apple M1 Pro with 32 GB, macOS). On the processor. 15.1 dB near to the clean speech, from 3.8. 0.15 GB of memory. Measured only; the voice was a computer's.<br>Runs on the processor, which is quick enough. Judged by measuring only, nobody has listened yet.<br>0 GB of memory. |
| No card | Tried | 60 s of speech, two channels alike, 16.4 s (2026-12-23, AMD Ryzen 7 9800X3D 8-Core Processor, one core, Windows, driver none). The same 30 sounds as Voice Isolator's: 9 to 23 dB nearer to the clean speech, the voice within 1.1 dB, noise in the pauses 36 dB down or more. 0.5 GB of memory.<br>In one of our 30 test sounds (a strong fan) the voice came out 1.03 dB quieter, just over our limit of 1 dB; under strong noise its high notes get up to 3 dB quieter. Judged by measuring only, nobody has listened yet. A very deep voice (under about 100 Hz) can come out thinner.<br>0 GB of memory. |

## Good to know

DPDFNet (Ceva, 2025-12, Apache-2.0), the 48 kHz model with 8 blocks (3.6M parameters), run as ONNX on the processor as the makers recommend. OVS runs it from Remove noise in the Sound tab and from remove_noise; there is nothing else to set. Made for noise around speech: it does not take other people's voices out, so it cannot keep the main voice alone, and it is no tool for songs. It hears only what came before (made for live calls), so expect less than from a big model that hears what follows as well. One channel at a time: a stereo sound takes twice as long. Measured by us on 30 sounds, it does as well on Korean speech as on English (the voices were made by computers). It makes what lies under about 100 Hz quieter, so a very deep voice can come out thinner. Sources: https://huggingface.co/Ceva-IP/DPDFNet , https://github.com/ceva-ip/DPDFNet , https://arxiv.org/abs/2512.16420

## What is downloaded

- [Ceva-IP/DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet/tree/dd6818d00f50c836fed43a6243ebe49116de5964) at `dd6818d00f50`: onnx/dpdfnet8_48khz_hr.onnx

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
