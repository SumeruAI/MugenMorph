<h1 align="center">
  <picture><source srcset="https://github.com/user-attachments/assets/4b987236-d7c0-453a-84f3-e036446bd2e4"><img src="docs/brand/mugenmorph.jpg" width="100%" alt="MugenMorph"></picture>
</h1>

<p align="center">
  <a href="https://huggingface.co/spaces/aftdf/MugenMorph"><picture><source srcset="https://github.com/user-attachments/assets/906618d5-d873-4655-9d48-a7581ba08dba"><img src="docs/brand/online-demo.svg" height="38" alt="Online Demo"></picture></a>
  &nbsp;
  <a href="https://mugen3d.sumeruai.com/api"><picture><source srcset="https://github.com/user-attachments/assets/3eb4c861-a877-496c-b046-8d30c08e0849"><img src="docs/brand/mugen3d-api.svg" height="38" alt="Mugen3D API"></picture></a>
</p>

<p align="center">
  <a href="README.md" lang="en">English</a> &nbsp;·&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  MugenMorph 是一款轻量级数字人动画引擎，支持 2D 和 3D 数字人的口播视频生成与实时对话。
  数字人的口型与语音同步，表情和头部动作随语气和节奏自然变化。
</p>

<table>
<tr>
<td width="50%" valign="top">
<strong>🧩 多种数字人形态</strong><br>
支持驱动 2D 人像、3D 网格和 3DGS 数字人。
</td>
<td width="50%" valign="top">
<strong>🪶 轻量模型</strong><br>
动作生成模型的参数量仅为 73.1M。
</td>
</tr>
<tr>
<td width="50%" valign="top">
<strong>⚡ 实时对话</strong><br>
数字人的口型和表情随实时语音同步变化。
</td>
<td width="50%" valign="top">
<strong>🎭 精确情绪控制</strong><br>
同一句话，可以用 7 种不同的情绪演绎。
</td>
</tr>
</table>

本仓库提供 2D 口播视频的离线推理代码。只需一张人像照片和一段录音，即可在本地生成视频。

## 效果展示

MugenMorph 可以用语音驱动静态人像和 3D 数字人。

### 2D 人像情绪控制

使用同一张照片和同一段录音，只改变情绪预设，人物就能用不同的表情说出同一句话。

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

### 2D 长视频的动作稳定性

MugenMorph 是一个由语音驱动的自回归面部动画模型。生成长时间口播视频时，
人物的头部动作和面部表情依然自然、稳定，不会出现自回归漂移。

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

### 3D 数字人面部动画

MugenMorph 还能通过语音生成 ARKit 表情系数，驱动 3D 网格数字人。[体验 Mugen3D API](https://mugen3d.sumeruai.com/api)

#### 实时对话

数字人开口回应时，口型、表情和头部动作随语音节奏实时变化。

<table align="center">
<tr>
<td align="center" width="820">

https://github.com/user-attachments/assets/f0e103c4-ecf9-4477-be2b-3cc0668761c9

</td>
</tr>
</table>

#### 多情绪口播

同一段录音可以驱动不同的数字人，用多种情绪演绎同一段台词。

<table align="center">
<tr>
<td align="center" width="560">

https://github.com/user-attachments/assets/69cabf17-0e71-467d-880c-b2f1af359f63

</td>
</tr>
</table>

## 快速开始

### 环境要求

Linux · Python 3.11 · NVIDIA 显卡（驱动支持 CUDA 13.0）· FFmpeg（`libx264`、`aac`）

RTX 4090 上生成 512 × 512 视频时的显存峰值

- **示例照片** — 5.5 GiB
- **自定义照片** — 首次使用 10.9 GiB，再次使用同一张照片 5.5 GiB

### 一键部署

```bash
git clone https://github.com/SumeruAI/MugenMorph.git
cd MugenMorph
bash scripts/setup.sh --full
```

### 运行示例

```bash
bash scripts/video.sh
```

生成的视频保存在 `output/video.mp4`，分辨率为 512 × 512，帧率为 30 fps。

### 使用自己的照片和音频

在 [`scripts/video.sh`](scripts/video.sh) 中设置照片路径、音频路径和[情绪预设](#情绪预设)。

| 参数 | 示例 |
| --- | --- |
| `--portrait` | `portrait.jpg` |
| `--audio` | `speech.wav` |
| `--style` | `happy` |

```bash
bash scripts/video.sh
```

## 情绪预设

| 情绪 | `--style` |
| :--- | :--- |
| 平静（默认） | `neutral` |
| 开心 | `happy` |
| 愤怒 | `angry` |
| 悲伤 | `sad` |
| 恐惧 | `fear` |
| 厌恶 | `disgust` |
| 惊讶 | `surprise` |

## 致谢

- **动作生成** — 动作生成模型的设计灵感来自 [Puppeteer](https://puppeteer.pickford.ai/) 和 [Model See Model Do (MSMD)](https://github.com/ubisoft/ubisoft-laforge-msmd)。
- **语音特征提取** — 使用 [HuBERT](https://huggingface.co/facebook/hubert-large-ls960-ft) 从录音中提取语音特征。
- **人像预处理** — 使用 [YuNet](https://huggingface.co/opencv/face_detection_yunet) 定位人脸，再由 [PersonaLive](https://github.com/GVCLab/PersonaLive) 生成中性表情人像。
- **离线 2D 动画** — 使用 [LIA-X](https://github.com/wyhsirius/LIA-X) 根据生成的动作渲染人像。

MugenMorph 的原创代码、动作模型权重和情绪预设采用 [CC BY-NC 4.0](LICENSE.md) 许可，仅供非商业使用。
[第三方组件和演示素材](licenses/README.md) 遵循各自的许可条款。

如果你在论文、演示或视频中使用了 MugenMorph，欢迎[引用本项目](CITATION.cff)。
