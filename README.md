<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Models for Open VFX Studio

[한국어](README.ko.md)

Models that are ready to use in [Open VFX Studio](https://github.com/OpenVFXStudio/Open-VFX-Studio) (OVS). Each folder here holds only the
small connection between OVS and a model. The model itself comes from the people who made it, from Hugging Face or GitHub, when you install it.

<!-- notice -->
> **From OVS 0.2.0 on, which is not out yet.** OVS 0.1.9 cannot install from here. The signed list that OVS reads comes with 0.2.0;
> until then this page shows what is being made ready.
<!-- /notice -->

## Install

1. In OVS, open the model library, pick a model and press **Install**. OVS takes the files for your graphics card and leaves the rest.
2. Or find the model below and give your agent the one sentence on its page.
3. Nothing here fits? Ask your agent for the model you want. It connects it on your PC.

## Models

| For | Models |  |
| --- | --: | --- |
| [Clean up sound](jobs/clean-up-sound.md) | 2 | DPDFNet-8 48 kHz, Voice Isolator v1.5 |
| [Follow points](jobs/follow-points.md) | 1 | AllTracker |
| [Cut out things](jobs/cut-out-things.md) | 1 | SAM 2.1 (large) |
| [Remove the background](jobs/remove-the-background.md) | 1 | BiRefNet |
| [Find things by words](jobs/find-things-by-words.md) | 1 | Grounding DINO (tiny) |
| [Remove things](jobs/remove-things.md) | 1 | LaMa (big) |
| [Upscale](jobs/upscale.md) | 1 | Real-ESRGAN (fast) |
| [Smooth slow motion](jobs/smooth-slow-motion.md) | 1 | RIFE 4.26 |
| [Depth and pose](jobs/depth-and-pose.md) | 3 | Depth Anything V2 (small), DWPose (body, hands and face), ViTPose (body pose) |
| [Captions](jobs/captions.md) | 2 | Cohere Transcribe 2, Whisper large-v3 turbo |
| [Pictures](jobs/pictures.md) | 1 | Z-Image Turbo |

## How this list is kept

- ✓ is written only from a real run, with its date and card. The model's page shows it.
- Every file is pinned to one version and checked by its SHA-256 when it is downloaded. The list is signed, and OVS refuses a changed one.
- Updates are offered in the library. OVS never takes one by itself.

The connections are [AGPL-3.0](LICENSE), like OVS. Where one follows its makers' code, their LICENSE lies beside it. Each model
keeps the licence of its makers, named above.
