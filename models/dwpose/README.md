<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# DWPose (body, hands and face)

Finds people and their body, hand and face points. For a finer pose guide. Non-commercial: its training data (COCO-WholeBody) is CC BY-NC.

**Licence of the model:** apache-2.0 (weights); COCO-WholeBody CC BY-NC data, not for commercial use · **Download:** about 350 MB

## Use it

OVS has the adapter already; the model is downloaded when you install it. In Open VFX Studio, open the model library and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model DWPose (body, hands and face) (`dwpose`) from the model library, then find the pose, hands and face of the person in my clip.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Not tried yet | 1 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Tried | One picture, from OVS, 1.5 s (2026-12-24, Apple M1 Pro with 32 GB, macOS). 3.6 s the first time. It runs on the processor. Its person finder passed over a drawn person; with the place given by hand the joints were right. Not tried with a photo.<br>1 GB of memory. |
| No card | Tried | The short run OVS makes after installing it (2026-12-16, processor, with the graphics card hidden, Windows). It took 2 to 20 seconds; the processor and the exact time were not written down.<br>Much slower than with a graphics card.<br>1 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS offers to test it after the install, and your agent can mend one that fails. Removing a model takes its files with it.

## Good to know

Input: an image or a video frame. DWPose finds each person (YOLOX) and then body, hand and face points (133 points, whole body). The weights repository says Apache-2.0, but the model was trained on COCO-WholeBody, whose annotations are CC BY-NC 4.0, so OVS treats a picture made with it as non-commercial and says so on anything made with it. For commercial work use ViTPose. Sources: https://github.com/IDEA-Research/DWPose and https://huggingface.co/yzd-v/DWPose

## What is downloaded

- [yzd-v/DWPose](https://huggingface.co/yzd-v/DWPose/tree/1a7144101628d69ee7a3768d1ee3a094070dc388) at `1a7144101628`: dw-ll_ucoco_384.onnx, yolox_l.onnx

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
