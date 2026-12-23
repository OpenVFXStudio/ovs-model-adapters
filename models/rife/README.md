<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# RIFE 4.26

Makes the frames between two frames, so slow motion does not stutter. Small and quick.

**Licence of the model:** MIT · **Download:** about 23 MB

## Use it

In Open VFX Studio, open the model library, pick it and press **Install**. Or give your agent this sentence:

> In Open VFX Studio, install the model RIFE 4.26 (`ovs.rife`) from the model library, then make my slow motion smooth.

## On your PC

| Graphics card | State | |
| --- | --- | --- |
| NVIDIA | Not tried yet | 3 GB of graphics memory. |
| AMD | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Intel | Without the card | OVS has no PyTorch for this card yet; the model runs on the processor. |
| Mac | Not tried yet | 3 GB of memory. |
| No card | Not tried yet | Slow: for short pieces.<br>3 GB of memory. |

*Not tried yet*: it is made for that card, and nobody has written down a run there. OVS says so and asks before it installs. Removing a model takes its files with it.

## Good to know

Made for OVS's Smooth in the Speed tab (set_speed with smooth: true), which gives it the real frames and says which moments between them are wanted; it makes no media by itself. It can make any moment, not only the middle. It looks for the motion at the picture's own size, from 2560 x 1600 pixels on at half of it, as its makers advise for 4K. Weak at: hands and thin things that move fast or cross, which smear a little; the slower the clip is filmed (24 or 30 frames a second), the more. Sources: https://github.com/hzwer/Practical-RIFE , https://huggingface.co/hzwer/RIFE and https://arxiv.org/abs/2011.06294

## What is downloaded

- [hzwer/RIFE](https://huggingface.co/hzwer/RIFE/tree/01fdc7e97404120c243c3ea7b427046e5dc7643e) at `01fdc7e97404`: RIFEv4.26_0921.zip

Each file's SHA-256 is in [recipe.json](recipe.json). Needs Open VFX Studio 0.2.0 or newer.
