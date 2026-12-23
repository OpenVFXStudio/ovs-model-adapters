<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Models for Open VFX Studio

[한국어](README.ko.md)

Models that are ready to use in [Open VFX Studio](https://github.com/OpenVFXStudio/Open-VFX-Studio) (OVS). Each folder here holds only the
small connection between OVS and a model. The model itself comes from the people who made it, from Hugging Face or GitHub, when you install it.

> **From OVS 0.2.0 on, which is not out yet.** OVS 0.1.9 cannot install from here. The signed list that OVS reads comes with 0.2.0;
> until then this page shows what is being made ready.

## Install

1. In OVS, open the model library, pick a model and press **Install**. OVS takes the files for your graphics card and leaves the rest.
2. Or open the model's page below and give your agent the one sentence on it.
3. Nothing here fits? Ask your agent for the model you want. It connects it on your PC.

## Models

✓ tried on a real PC (its page says which) · ○ made for it, not tried yet: OVS asks before it installs · CPU: works without the card, slower · – does not run

| For | Model | NVIDIA | AMD | Intel | Mac | No card | Licence |
| --- | --- | :-: | :-: | :-: | :-: | :-: | --- |
| Clean up sound | [DPDFNet-8 48 kHz](models/dpdfnet/README.md)<br><sub>Takes noise out of speech on the processor.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| Clean up sound | [Voice Isolator v1.5](models/voice-isolator/README.md)<br><sub>Takes noise, music and other sounds out of speech and keeps the room it was said in.</sub> | ✓ | CPU | CPU | ○ | ○ | Apache-2.0 |
| Follow points | [AllTracker](models/alltracker/README.md)<br><sub>Follows points through a whole video, forwards and back from the frame they are on, and says when one is hidden.</sub> | ✓ | CPU | CPU | ○ | ○ | MIT |
| Cut out things | [SAM 2.1 (large)](models/sam2-hiera-large/README.md)<br><sub>Picks an object by a click and follows it. OVS has the connection; the model is downloaded.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| Remove the background | [BiRefNet](models/birefnet/README.md)<br><sub>Cuts out people and the main subject, hair included. OVS has the connection; the model is downloaded.</sub> | ✓ | CPU | CPU | ○ | ✓ | MIT |
| Find things by words | [Grounding DINO (tiny)](models/grounding-dino-tiny/README.md)<br><sub>Finds things by words, like "trash can". OVS has the connection; the model is downloaded.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| Remove things | [LaMa (big)](models/big-lama/README.md)<br><sub>Paints an object out of a video. OVS has the connection; the model is downloaded.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| Upscale | [Real-ESRGAN (fast)](models/real-esrgan/README.md)<br><sub>Makes a video larger and its edges cleaner, quickly and on small graphics cards.</sub> | ✓ | CPU | CPU | ○ | ✓ | BSD-3-Clause |
| Smooth slow motion | [RIFE 4.26](models/rife/README.md)<br><sub>Makes the frames between two frames, so slow motion does not stutter.</sub> | ✓ | CPU | CPU | ○ | ✓ | MIT |
| Depth and pose | [Depth Anything V2 (small)](models/depth-anything-v2-small/README.md)<br><sub>Makes a depth picture from an image or video. OVS has the connection; the model is downloaded.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| Depth and pose | [ViTPose (body pose)](models/vitpose/README.md)<br><sub>Finds people and their body joints. OVS has the connection; the model is downloaded.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| Depth and pose | [DWPose (body, hands and face)](models/dwpose/README.md)<br><sub>Finds people and their body, hand and face points. OVS has the connection; the model is downloaded.</sub> | ○ | CPU | CPU | ○ | ✓ | COCO-WholeBody (CC BY-NC 4.0) training data (not for commercial use) |
| Captions | [Cohere Transcribe 2](models/cohere-transcribe-2/README.md)<br><sub>Captions from speech, timed to each word.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| Captions | [Whisper large-v3 turbo](models/whisper-turbo/README.md)<br><sub>Captions from speech, timed to each word. OVS has the connection; the model is downloaded.</sub> | ✓ | CPU | CPU | ○ | ✓ | MIT |
| Pictures | [Z-Image Turbo](models/z-image-turbo/README.md)<br><sub>Images in a few seconds, with readable lettering. OVS has the connection; the model is downloaded.</sub> | ✓ | – | – | ○ | – | Apache-2.0 |

## How this list is kept

- ✓ is written only from a real run, with its date and card. The model's page shows it.
- Every file is pinned to one version and checked by its SHA-256 when it is downloaded. The list is signed, and OVS refuses a changed one.
- Updates are offered in the library. OVS never takes one by itself.

The connections are [AGPL-3.0](LICENSE), like OVS. Where one follows its makers' code, their LICENSE lies beside it. Each model
keeps the licence of its makers, named above.
