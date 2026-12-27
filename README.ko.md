<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Open VFX Studio 모델 어댑터

[English](README.md)

어댑터는 [Open VFX Studio](https://github.com/OpenVFXStudio/Open-VFX-Studio)(OVS)가 내 PC에서 AI 모델을 돌릴 수 있게 이어 주는 작은 코드예요.
**모델은 여기 없어요.** 설치를 누르면 OVS가 어댑터는 여기서, 모델은 만든 사람들의 Hugging Face나 GitHub 페이지에서 받아요.

## 설치

1. OVS에서 모델 라이브러리를 열고, 모델을 골라 **설치**를 누르세요. 내 그래픽카드에 맞는 어댑터만 받아요.
2. 또는 아래에서 모델 페이지를 열고, 거기 있는 한 문장을 에이전트에게 그대로 전해 주세요.
3. 맞는 모델이 없으면 에이전트에게 원하는 모델을 말하세요. 내 PC에서 어댑터를 직접 만들어 줘요.

## 모델

| 하는 일 | 어댑터 수 |  |
| --- | --: | --- |
| [소리 깨끗하게](jobs/clean-up-sound.ko.md) | 2 | DPDFNet-8 48 kHz, Voice Isolator v1.5 |
| [점 따라가기](jobs/follow-points.ko.md) | 1 | AllTracker |
| [물체 오려내기](jobs/cut-out-things.ko.md) | 1 | SAM 2.1 (large) |
| [배경 지우기](jobs/remove-the-background.ko.md) | 1 | BiRefNet |
| [말로 물체 찾기](jobs/find-things-by-words.ko.md) | 1 | Grounding DINO (tiny) |
| [물체 지우기](jobs/remove-things.ko.md) | 1 | LaMa (big) |
| [화질 높이기](jobs/upscale.ko.md) | 1 | Real-ESRGAN (fast) |
| [부드러운 슬로 모션](jobs/smooth-slow-motion.ko.md) | 1 | RIFE 4.26 |
| [깊이와 포즈](jobs/depth-and-pose.ko.md) | 3 | Depth Anything V2 (small), DWPose (body, hands and face), ViTPose (body pose) |
| [자막](jobs/captions.ko.md) | 2 | Cohere Transcribe 2, Whisper large-v3 turbo |
| [그림](jobs/pictures.ko.md) | 2 | MiniMax H3-Image, Z-Image Turbo |
| [영상](jobs/video.ko.md) | 1 | MiniMax H3 |
| [말소리](jobs/speech.ko.md) | 2 | Fish Audio Drama 3, VoxCPM2 |
| [음악](jobs/music.ko.md) | 1 | ACE Music v1 Flash |
| [효과음](jobs/sound-effects.ko.md) | 1 | MOSS-SoundEffect v2 |

## 이 목록은 이렇게 관리해요

- ✓는 실제로 돌려 본 뒤에만 적어요. 날짜와 그래픽카드는 모델 페이지에 있어요.
- 파일마다 버전을 고정하고, 받을 때 SHA-256으로 확인해요. 목록에는 서명이 있어서, 누가 바꾼 목록은 OVS가 받지 않아요.
- 업데이트는 라이브러리에서 알려만 줘요. OVS가 마음대로 바꾸지 않아요.

어댑터는 OVS와 같은 [AGPL-3.0](LICENSE)이에요. 만든 사람들의 코드를 따른 어댑터에는 그 LICENSE를 함께 넣어요.
모델은 저마다 만든 사람들의 라이선스를 따르고, 모델 페이지에 적혀 있어요.
