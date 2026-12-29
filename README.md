<h1 align="center">
  <picture><source srcset="https://github.com/user-attachments/assets/4b987236-d7c0-453a-84f3-e036446bd2e4"><img src="docs/brand/mugenmorph.jpg" width="100%" alt="MugenMorph"></picture>
</h1>

<p align="center">
  <a href="https://huggingface.co/spaces/aftdf/MugenMorph"><picture><source srcset="https://github.com/user-attachments/assets/906618d5-d873-4655-9d48-a7581ba08dba"><img src="docs/brand/online-demo.svg" height="38" alt="Online Demo"></picture></a>
  &nbsp;
  <a href="https://mugen3d.sumeruai.com/api"><picture><source srcset="https://github.com/user-attachments/assets/3eb4c861-a877-496c-b046-8d30c08e0849"><img src="docs/brand/mugen3d-api.svg" height="38" alt="Mugen3D API"></picture></a>
</p>

<p align="center">
  <strong>English</strong> &nbsp;·&nbsp; <a href="README.zh-CN.md" lang="zh-CN">简体中文</a>
</p>

<p align="center">
  MugenMorph is a lightweight animation engine for 2D and 3D avatars in videos and real-time conversations.
  It pairs precise lip sync with facial expressions and head movements that follow the rhythm of speech.
</p>

<table>
<tr>
<td width="50%" valign="top">
<strong>🧩 Multiple avatar formats</strong><br>
Animate 2D portraits, 3D meshes, and 3DGS avatars.
</td>
<td width="50%" valign="top">
<strong>🪶 Lightweight model</strong><br>
73.1M parameters in the motion generator.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<strong>⚡ Real-time conversations</strong><br>
Animate avatars in sync with live speech.
</td>
<td width="50%" valign="top">
<strong>🎭 Precise emotion control</strong><br>
Bring the same line to life with 7 distinct emotions.
</td>
</tr>
</table>

This repository provides offline inference code for generating 2D talking-head videos from a portrait and a speech recording.

## Video demos

MugenMorph brings still portraits and 3D avatars to life with speech.

### Emotion control in 2D portraits

A single portrait can deliver the same line with different emotions, all from one recording.

<table>
<tr>
<td width="50%">

https://github.com/user-attachments/assets/17a1331f-d9e8-40e5-9c02-b317ae4be472

</td>
<td width="50%">

https://github.com/user-attachments/assets/b36791c7-4291-4584-bcf7-34cbad4b4d5a

</td>
</tr>
</table>

### Motion stability in long 2D videos

MugenMorph is an autoregressive model for speech-driven facial animation.
It can generate long talking-head videos with natural head movements
and facial expressions, without autoregressive drift.

<table>
<tr>
<td width="50%">

https://github.com/user-attachments/assets/95ef70f4-7352-40ce-b17a-4890aaa202d9

</td>
<td width="50%">

https://github.com/user-attachments/assets/1f1db482-8960-4198-96ec-fc41d744bfdc

</td>
</tr>
</table>

### 3D facial animation

MugenMorph can also animate 3D mesh avatars by generating ARKit blendshape coefficients from speech.
[Try the Mugen3D API](https://mugen3d.sumeruai.com/api)

#### Real-time conversations

The avatar responds in real time with synchronized lip movements, facial expressions, and head motion.

<table align="center">
<tr>
<td align="center" width="820">

https://github.com/user-attachments/assets/f0e103c4-ecf9-4477-be2b-3cc0668761c9

</td>
</tr>
</table>

#### Expressive narration

A single voice recording drives multiple avatars, each delivering the same lines with different emotions.

<table align="center">
<tr>
<td align="center" width="560">

https://github.com/user-attachments/assets/69cabf17-0e71-467d-880c-b2f1af359f63

</td>
</tr>
</table>

## Quick start

### Requirements

Linux · Python 3.11 · NVIDIA GPU (driver supporting CUDA 13.0) · FFmpeg (`libx264`, `aac`)

Peak VRAM on an RTX 4090 (512 × 512 video)

- **Example portrait** — 5.5 GiB
- **Custom portrait** — 10.9 GiB on the first run, 5.5 GiB when reusing the same portrait

### One-command setup

```bash
git clone https://github.com/SumeruAI/MugenMorph.git
cd MugenMorph
bash scripts/setup.sh --full
```

### Run the example

```bash
bash scripts/video.sh
```

The example writes a 512 × 512 video at 30 fps to `output/video.mp4`.

### Custom inputs

Edit [`scripts/video.sh`](scripts/video.sh) with your input paths and [emotion preset](#emotion-presets).

| Option | Example |
| --- | --- |
| `--portrait` | `portrait.jpg` |
| `--audio` | `speech.wav` |
| `--style` | `happy` |

```bash
bash scripts/video.sh
```

## Emotion presets

| Emotion | `--style` |
| :--- | :--- |
| Neutral · 平静 (default) | `neutral` |
| Happy · 开心 | `happy` |
| Angry · 愤怒 | `angry` |
| Sad · 悲伤 | `sad` |
| Fear · 恐惧 | `fear` |
| Disgust · 厌恶 | `disgust` |
| Surprise · 惊讶 | `surprise` |

## Credits

- **Motion generation** — The design of our motion generator is inspired by [Puppeteer](https://puppeteer.pickford.ai/) and [Model See Model Do (MSMD)](https://github.com/ubisoft/ubisoft-laforge-msmd).
- **Speech features** — [HuBERT](https://huggingface.co/facebook/hubert-large-ls960-ft) extracts speech features from the recording.
- **Portrait preparation** — [YuNet](https://huggingface.co/opencv/face_detection_yunet) locates the face. [PersonaLive](https://github.com/GVCLab/PersonaLive) creates the neutral portrait.
- **Offline 2D animation** — [LIA-X](https://github.com/wyhsirius/LIA-X) renders the portrait using the generated motion.

The original MugenMorph code, motion weights and emotion presets are available for
non-commercial use under [CC BY-NC 4.0](LICENSE.md).
[Third-party components and demo assets](licenses/README.md) retain their own terms.

If you use MugenMorph in a paper, demo or video, please consider [citing this repository](CITATION.cff).
