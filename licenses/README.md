# Third-party notices

[CC BY-NC 4.0](../LICENSE.md) covers the original MugenMorph code, [`weights/model.pt`](https://huggingface.co/aftdf/MugenMorph/resolve/main/weights/model.pt?download=true)
and [`weights/emotions.npz`](https://huggingface.co/aftdf/MugenMorph/resolve/main/weights/emotions.npz?download=true). Upstream code and model files retain their own terms.
Check the license of each component you use.

## Included code

| Project and reference revision | License | Use and changes |
| --- | --- | --- |
| [LIA-X](https://github.com/wyhsirius/LIA-X/tree/6ec550a9c858d24908f99ba6ec23b8620f37e311) | [CC BY-NC 4.0](portrait-network.md) | Offline rendering with local imports and native PyTorch operations. |
| [StyleGAN2-PyTorch](https://github.com/rosinality/stylegan2-pytorch/tree/bef283a1c24087da704d16c30abc8e36e63efa0e) | [MIT](stylegan2-pytorch.txt) | Rendering layers used by LIA-X. The inference path uses PyTorch for filtering and activation. |
| [PersonaLive](https://github.com/GVCLab/PersonaLive/tree/e82e4eeb11601abab2751479f22cee4facdea762) | [Apache 2.0](PersonaLive.txt) | Neutral portrait preparation with local imports, configuration and checkpoint loading. Modified upstream files carry notices. |
| [LivePortrait](https://github.com/KlingAIResearch/LivePortrait/tree/9b294b3d0536135442ea73cb01e6cb3ca7029dd3) | [MIT and upstream notice](liveportrait.txt) | Motion extraction in the portrait preparation pipeline. Face detection uses YuNet. |

## Models downloaded during setup

The installer retrieves these files from their upstream repositories.
[Source URLs and revisions](sources.json) and [SHA-256 checksums](../ASSETS.sha256)
identify the files. The license column reports the terms stated by each model provider.

| Component | Source | License |
| --- | --- | --- |
| HuBERT speech features | [facebook/hubert-large-ls960-ft @ ece5fabb](https://huggingface.co/facebook/hubert-large-ls960-ft/tree/ece5fabbf034c1073acae96d5401b25be96709d8) | Apache 2.0 |
| Portrait renderer | [YaohuiW/LIA-X @ 8dec46ff](https://huggingface.co/YaohuiW/LIA-X/tree/8dec46fff37d24c473e80c8a12a4fc71d37b19ef) | Apache 2.0 |
| YuNet face detection | [opencv/face_detection_yunet @ 3cc26e7f](https://huggingface.co/opencv/face_detection_yunet/tree/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310) | [MIT](yunet.txt) |
| Neutral portrait preparation | [huaichang/PersonaLive @ b247581c](https://huggingface.co/huaichang/PersonaLive/tree/b247581c0361b8bee0aa7232eea6e3fdd6e38e60) | Apache 2.0 |
| Image encoder and U-Net configuration | [lambda/sd-image-variations-diffusers @ 42bc0ee1](https://huggingface.co/lambda/sd-image-variations-diffusers/tree/42bc0ee1726b141d49f519a6ea02ccfbf073db2e) | CreativeML Open RAIL-M |
| Image autoencoder | [stabilityai/sd-vae-ft-mse @ 31f26fde](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493) | MIT |

### Custom portraits

MugenMorph automatically runs PersonaLive the first time it prepares a new photo.
The bundled example and preprocessed portraits skip this step.

PersonaLive’s [license](PersonaLive.txt) and
[model card](https://huggingface.co/huaichang/PersonaLive/tree/b247581c0361b8bee0aa7232eea6e3fdd6e38e60)
list Apache 2.0. Its [README](https://github.com/GVCLab/PersonaLive/blob/e82e4eeb11601abab2751479f22cee4facdea762/README.md)
specifies academic research only.

## Example media

The sample portraits, neutral driving image, sample audio and narration in the
2D and 3D videos are synthetic. MugenMorph uses the neutral driving image
to prepare new portraits. The bundled neutral portrait was prepared from the
sample photo.

MugenMorph generated the facial motion in the [demo videos](../docs/demos)
from speech. The project license does not grant rights to third-party images,
voices or character designs.

In the [real-time conversation](../docs/demos/3d-mesh-talking.mp4), a 3D mesh
avatar responds to recorded questions with synthesized speech.

The [expressive narration video](../docs/demos/arkit-emotions.mp4) shows a [MetaHuman](https://www.metahuman.com/en-US/license)
preset, a custom ARKit head and
[AvatarSample_A with Perfect Sync by hinzka](https://hub.vroid.com/en/characters/2287322741607496883/models/1995551907338074831).
See the [VRoid sample model conditions](https://vroid.pixiv.help/hc/en-us/articles/4402394424089-VRoidPreset-A-Z).

## Media permissions and feedback

Use portraits and recordings you have permission to animate and share.
Label generated videos as synthetic when you publish them.
For questions about the demo media or attribution, [open an issue](https://github.com/SumeruAI/MugenMorph/issues).
