<!-- Made from the entries by scripts/collection.mjs in OpenVFXStudio/Open-VFX-Studio. Change recipe.json, not this page. -->
# Open VFX Studio 모델 모음

[English](README.md)

[Open VFX Studio](https://github.com/OpenVFXStudio/Open-VFX-Studio)(OVS)에서 바로 쓸 수 있는 모델이에요. 여기에는 OVS와 모델을 잇는
작은 파일만 있어요. 모델은 설치할 때 만든 사람들의 Hugging Face나 GitHub 페이지에서 받아요.

> **OVS 0.2.0부터 쓸 수 있어요. 0.2.0은 아직 나오지 않았어요.** 0.1.9에서는 여기 있는 모델을 설치할 수 없어요. OVS가 읽는 서명된 목록은 0.2.0과
> 함께 나와요. 그때까지는 준비 중인 내용이에요.

## 설치

1. OVS에서 모델 라이브러리를 열고, 모델을 골라 **설치**를 누르세요. 내 그래픽카드에 맞는 파일만 받아요.
2. 또는 아래에서 모델 페이지를 열고, 거기 있는 한 문장을 에이전트에게 그대로 전해 주세요.
3. 맞는 모델이 없으면 에이전트에게 원하는 모델을 말하세요. 내 PC에서 직접 연결해 줘요.

## 모델

✓ 실제 PC에서 써 봤어요(어떤 PC인지는 모델 페이지에) · ○ 맞게 만들었지만 아직 써 보지 않았어요(설치하기 전에 OVS가 물어봐요) · CPU: 그래픽카드 없이 돌아가요(느려요) · – 안 돌아가요

| 하는 일 | 모델 | NVIDIA | AMD | Intel | Mac | 그래픽카드 없음 | 라이선스 |
| --- | --- | :-: | :-: | :-: | :-: | :-: | --- |
| 소리 깨끗하게 | [DPDFNet-8 48 kHz](models/dpdfnet/README.md)<br><sub>말소리에서 잡음을 지워요.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| 소리 깨끗하게 | [Voice Isolator v1.5](models/voice-isolator/README.md)<br><sub>말소리에서 잡음과 음악 같은 다른 소리를 지우고, 말한 곳의 울림은 그대로 둬요.</sub> | ✓ | CPU | CPU | ○ | ○ | Apache-2.0 |
| 점 따라가기 | [AllTracker](models/alltracker/README.md)<br><sub>영상 속 점들이 앞뒤로 어디에 있는지 끝까지 따라가고, 가려진 때도 알려 줘요.</sub> | ✓ | CPU | CPU | ○ | ○ | MIT |
| 물체 오려내기 | [SAM 2.1 (large)](models/sam2-hiera-large/README.md)<br><sub>클릭한 물체를 골라 클립 내내 따라가요. 연결부만 OVS에 있고, 모델은 설치할 때 받아요.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| 배경 지우기 | [BiRefNet](models/birefnet/README.md)<br><sub>사람과 주인공을 머리카락까지 오려내요. 연결부만 OVS에 있고, 모델은 설치할 때 받아요.</sub> | ✓ | CPU | CPU | ○ | ✓ | MIT |
| 말로 물체 찾기 | [Grounding DINO (tiny)](models/grounding-dino-tiny/README.md)<br><sub>"쓰레기통"처럼 말로 물체를 찾아요. 연결부만 OVS에 있고, 모델은 설치할 때 받아요.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| 물체 지우기 | [LaMa (big)](models/big-lama/README.md)<br><sub>영상에서 물체를 지워요. 연결부만 OVS에 있고, 모델은 설치할 때 받아요.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| 화질 높이기 | [Real-ESRGAN (fast)](models/real-esrgan/README.md)<br><sub>영상을 키우고 윤곽을 깨끗하게 해요.</sub> | ✓ | CPU | CPU | ○ | ✓ | BSD-3-Clause |
| 부드러운 슬로 모션 | [RIFE 4.26](models/rife/README.md)<br><sub>두 프레임 사이의 프레임을 만들어 슬로 모션이 끊기지 않게 해요.</sub> | ✓ | CPU | CPU | ○ | ✓ | MIT |
| 깊이와 포즈 | [Depth Anything V2 (small)](models/depth-anything-v2-small/README.md)<br><sub>그림이나 영상에서 깊이 그림을 만들어요. 연결부만 OVS에 있고, 모델은 설치할 때 받아요.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| 깊이와 포즈 | [ViTPose (body pose)](models/vitpose/README.md)<br><sub>사람을 찾아 몸의 관절을 알려줘요. 연결부만 OVS에 있고, 모델은 설치할 때 받아요.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| 깊이와 포즈 | [DWPose (body, hands and face)](models/dwpose/README.md)<br><sub>사람의 몸, 손, 얼굴 위치를 찾아요. 연결부만 OVS에 있고, 모델은 설치할 때 받아요.</sub> | ○ | CPU | CPU | ○ | ✓ | COCO-WholeBody (CC BY-NC 4.0) training data (상업적으로 쓸 수 없어요) |
| 자막 | [Cohere Transcribe 2](models/cohere-transcribe-2/README.md)<br><sub>말소리로 자막을 만들고, 단어마다 시간을 맞춰요.</sub> | ✓ | CPU | CPU | ○ | ✓ | Apache-2.0 |
| 자막 | [Whisper large-v3 turbo](models/whisper-turbo/README.md)<br><sub>말소리로 자막을 만들고, 단어마다 시간을 맞춰요. 연결부만 OVS에 있고, 모델은 설치할 때 받아요.</sub> | ✓ | CPU | CPU | ○ | ✓ | MIT |
| 그림 | [Z-Image Turbo](models/z-image-turbo/README.md)<br><sub>몇 초 만에 이미지를 만들고, 글자도 잘 써요. 연결부만 OVS에 있고, 모델은 설치할 때 받아요.</sub> | ✓ | – | – | ○ | – | Apache-2.0 |

## 이 목록은 이렇게 관리해요

- ✓는 실제로 돌려 본 뒤에만 적어요. 날짜와 그래픽카드는 모델 페이지에 있어요.
- 파일마다 버전을 고정하고, 받을 때 SHA-256으로 확인해요. 목록에는 서명이 있어서, 누가 바꾼 목록은 OVS가 받지 않아요.
- 업데이트는 라이브러리에서 알려만 줘요. OVS가 마음대로 바꾸지 않아요.

연결 파일은 OVS와 같은 [AGPL-3.0](LICENSE)이에요. 만든 사람들의 코드를 따른 연결에는 그 LICENSE를 함께 넣어요.
모델은 저마다 만든 사람들의 라이선스를 따르고, 위 표에 적혀 있어요.
