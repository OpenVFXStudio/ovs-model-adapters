<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# ViTPose (body pose)

Finds people and their body joints. 17 points, to guide a ControlNet with their pose.

**Licence of the model:** Apache-2.0 · **Download:** about 520 MB

## Use it

OVS has the connection already; the model is downloaded when you install it. In Open VFX Studio, open the model library and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model ViTPose (body pose) (`vitpose`) from the model library, then find the pose of the person in my clip.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | Pose of one picture of 1920x1080, a person walking; ten pictures one after the other, 9.5 s (2026-12-23, RTX 5090, Windows, driver 621.24). 9 to 12 s each, starting included. The joints were on the body in all ten; once it drew a second skeleton on a ponytail. 1.2 GB of the card's memory.<br>2 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Not tried yet | 2 GB of memory. |
| No card | Tried | The short run OVS makes after installing it (2026-12-16, processor, with the graphics card hidden, Windows). It took 2 to 20 seconds; the processor and the exact time were not written down.<br>Much slower than with a graphics card.<br>2 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS says so and asks before it installs. Removing a model takes its files with it.

## Good to know

Input: an image or a video frame. It finds each person (RT-DETR) and then their body joints (ViTPose, COCO-17: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles). OVS adds the neck as the midpoint of the shoulders and draws the OpenPose-style picture a pose ControlNet expects; the joints stay as data so they can be moved. Body only: no hands or face. Python packages: transformers, accelerate, pillow, numpy and scipy (BSD-3-Clause), which transformers' ViTPose image processor needs. Sources: https://huggingface.co/usyd-community/vitpose-base-simple and https://huggingface.co/PekingU/rtdetr_r50vd

## What is downloaded

- [usyd-community/vitpose-base-simple](https://huggingface.co/usyd-community/vitpose-base-simple/tree/a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45) at `a93ac0c67e0b`: config.json, model.safetensors, preprocessor_config.json
- [PekingU/rtdetr_r50vd](https://huggingface.co/PekingU/rtdetr_r50vd/tree/df939e661d8c52e80608d1ec566561aabd25a4e7) at `df939e661d8c`: config.json, model.safetensors, preprocessor_config.json

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
