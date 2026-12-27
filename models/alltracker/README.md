<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# AllTracker

Follows points through a whole video, forwards and back from the frame they are on, and says when one is hidden.

**Licence of the model:** MIT · **Download:** about 66 MB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model AllTracker (`ovs.alltracker`) from the model library, then follow the point I pick in my video.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA (CUDA) | Tried | 32 frames of 320x240 at side 768, 9 points, 4.6 s (2026-12-23, RTX 5090, Windows, driver 621.24). Middle distance 0.1 px, 95 % within 0.24 px; 10 of 51 covered places called seen. 6.0 GB of the card's memory.<br>Says of about one covered point in five that it is seen.<br>7 GB of graphics memory. |
| AMD (ROCm) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel (XPU) | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac (MPS) | Tried | Something followed through 3 s of 1280 x 720 film, with SAM 2.1, in OVS, 58 s (2026-12-24, Apple M1 Pro with 32 GB, macOS). Middle distance 0.3 px, 95 % within 0.8 px (of 1920 across). Works in 9 GB of memory, not in 8. Nothing passed in front of it, so covered places were not tried.<br>9 GB of memory. |
| No card | Not tried yet | Slow: for short pieces. Works at 512 pixels on the longer side instead of 768.<br>6 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS offers to test it after the install, and your agent can mend one that fails. Removing a model takes its files with it.

## Good to know

Made for OVS's Follow object (track_object), which gives it the points and reads the answer; it makes no media by itself. It follows every point of the picture in windows of 16 frames and refines them 4 times, as its makers' own example does, at 768 pixels on the longer side (512 in the processor build). A point counts as seen when what the model says of "visible" times "sure" is 0.6 or more, the makers' own measure. Weak at: things without pattern, very fast motion blur, and something hidden for more than about a window of frames, after which it may hold on to a neighbour. Sources: https://github.com/aharley/alltracker and https://arxiv.org/abs/2506.07310

## What is downloaded

- [aharley/alltracker](https://huggingface.co/aharley/alltracker/tree/c8ba31225828cab9ec512d0627f0f826e641a877) at `c8ba31225828`: alltracker.pth

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
