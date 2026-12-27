<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Model adapters for Open VFX Studio

[한국어](README.ko.md)

An adapter is the small piece of code that lets [Open VFX Studio](https://github.com/OpenVFXStudio/Open-VFX-Studio) (OVS) run an AI model
on your PC. **There are no models in here.** When you install one, OVS takes its adapter from this page and downloads the model itself from
the people who made it, on Hugging Face or GitHub.

## Install

1. In OVS, open the model library, pick a model and press **Install**. OVS takes the adapter for your graphics card and leaves the rest.
2. Or find the model below and give your agent the one sentence on its page.
3. Nothing here fits? Ask your agent for the model you want. It writes an adapter for it on your PC.

## Models

| For | Adapters |  |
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
| [Pictures](jobs/pictures.md) | 2 | MiniMax H3-Image, Z-Image Turbo |
| [Video](jobs/video.md) | 1 | MiniMax H3 |
| [Speech](jobs/speech.md) | 2 | Fish Audio Drama 3, VoxCPM2 |
| [Music](jobs/music.md) | 1 | ACE Music v1 Flash |
| [Sound effects](jobs/sound-effects.md) | 1 | MOSS-SoundEffect v2 |

## How this list is kept

- ✓ is written only from a real run, with its date and card. The model's page shows it.
- Every file is pinned to one version and checked by its SHA-256 when it is downloaded. The list is signed, and OVS refuses a changed one.
- Updates are offered in the library. OVS never takes one by itself.

The adapters are [AGPL-3.0](LICENSE), like OVS. Where one follows its makers' code, their LICENSE lies beside it. Each model
keeps the licence of its makers, named on its page.
