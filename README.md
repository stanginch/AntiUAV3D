<h1 align="center">AntiUAV3D: A Large-Scale Benchmark for Monocular 3D UAV Detection in the Wild</h1>

<p align="center">
  <strong>Accepted at AAAI 2027</strong> · <a href="https://arxiv.org/abs/2612.18553"><strong>Paper (arXiv)</strong></a><br>
  <strong>English</strong> | <a href="README_zh-CN.md">简体中文</a>
</p>

<p align="center">
  Shuai Tang<sup>1,2</sup>, Muye Li<sup>1</sup>, Jiale Wang<sup>3</sup>, Shenghui Huang<sup>1</sup>,
  Hai Wu<sup>2,*</sup>, Qingyao Wu<sup>1,*</sup>, Ke Chen<sup>2</sup><br>
  <sup>1</sup> South China University of Technology &nbsp; <sup>2</sup> Pengcheng Laboratory &nbsp; <sup>3</sup> University of Michigan<br>
  <sup>*</sup> Corresponding authors
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/stanginch/AntiUAV3D"><strong>Download Dataset</strong></a> ·
  <a href="docs/antiuav3d-real/README.md"><strong>Dataset Guide</strong></a> ·
  <a href="#dataset-demo">Dataset Demo</a> ·
  <a href="#monouav3d">Method</a> ·
  <a href="#main-results">Results</a> ·
  <a href="#checkpoints">Checkpoints</a> ·
  <a href="#getting-started">Get Started</a> ·
  <a href="#citation">BibTeX</a> ·
  <a href="#code-license">Code License</a>
</p>

**AntiUAV3D** benchmarks how accurately a detector can recover a UAV's 3D position, size, and orientation from a single RGB image. The paper covers **154,480 real frames** and **600,000 simulated frames**. This repository contains the **MonoUAV3D** detector, training code, and evaluation tools.

> **[AntiUAV3D-real dataset guide](docs/antiuav3d-real/README.md)** · [Data collection and statistics](docs/antiuav3d-real/README.md#data-collection-and-statistics) · [Load a frame](docs/antiuav3d-real/README.md#load-a-frame)

## Dataset Demo

The clips are ordered by mean depth, from nearest to farthest. The first five show the DJI M4E. Against the power lines, its projected box averages just 39 × 17 pixels in the original 1920 × 1080 frames. The final clip shows the DJI M400 against dense foliage.

<table>
  <tr>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-clouds.gif"><img src="docs/antiuav3d-real/demo-clouds.gif" alt="A backlit M4E rolls against a bright bank of clouds." width="100%"></a><br>
      <strong>Backlit clouds</strong><br>M4E · 9.1–11.8 m
    </td>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-hillside.gif"><img src="docs/antiuav3d-real/demo-hillside.gif" alt="An M4E banks and pitches in front of a wooded hillside." width="100%"></a><br>
      <strong>Forested hillside</strong><br>M4E · 36.6–44.6 m
    </td>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-urban.gif"><img src="docs/antiuav3d-real/demo-urban.gif" alt="An M4E flies from right to left across apartment blocks and rooftops." width="100%"></a><br>
      <strong>Urban rooftops</strong><br>M4E · 117.6–125.0 m
    </td>
  </tr>
  <tr>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-crossing.gif"><img src="docs/antiuav3d-real/demo-crossing.gif" alt="An M4E turns in front of rows of high-rise windows and flies across a wooded hillside." width="100%"></a><br>
      <strong>Hillside high-rise</strong><br>M4E · 138.5–152.7 m
    </td>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-powerlines.gif"><img src="docs/antiuav3d-real/demo-powerlines.gif" alt="An M4E recedes toward the left of the frame against a transmission tower and overhead power lines." width="100%"></a><br>
      <strong>Power lines</strong><br>M4E · 156.6–164.4 m
    </td>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-canopy.gif"><img src="docs/antiuav3d-real/demo-canopy.gif" alt="A distant M400 banks to the left against dense treetops." width="100%"></a><br>
      <strong>Distant canopy</strong><br>M400 · 230.7–233.2 m
    </td>
  </tr>
</table>

Each eight-second clip shows a **ground-truth 3D box** projected using the camera intrinsics for each frame. The gold outline marks the front face. The labels give depth in meters and roll, pitch, and yaw in degrees.

[Recreate the demo](#visualize-the-annotations) · [Read the annotation format](docs/antiuav3d-real/README.md#annotation-format)

### Public release

**AntiUAV3D-real is an anonymized subset of the dataset used in the paper.** The public version contains **127,650 unique frames**. We replaced the original sequence identifiers and removed source video paths, source frame indices, and recording timestamps from the annotations. We retained camera calibration, 2D boxes, and oriented 3D boxes.

| AntiUAV3D-real | Train | Validation | Test | Unique frames |
|:--|--:|--:|--:|--:|
| Paper | 103,077 | 25,770 | 25,633 | 154,480 |
| Public version | 81,831 | 21,918 | 23,901 | 127,650 |

> **The AntiUAV3D dataset is for non-commercial academic research only. Commercial use is prohibited.** [Dataset terms](docs/antiuav3d-real/LICENSE)

**[Download AntiUAV3D-real from Hugging Face](https://huggingface.co/datasets/stanginch/AntiUAV3D)**

The [dataset guide](docs/antiuav3d-real/README.md) covers the splits, file layout, and coordinate systems and includes a Python example.

## MonoUAV3D

A UAV can bank or pitch without changing its physical dimensions. This changes its height in the image and can bias a depth estimate based on a fixed object height.

![MonoUAV3D framework, 2D–3D encoder, Rotation-Aware Depth module, and geometric depth residual](assets/monouav3d.png)

**Figure 4 of the paper.** A ResNet-50 backbone and cascaded 2D and 3D decoders produce depth-aware object queries. The [Rotation-Aware Depth module](lib/models/monouav3d/rotation_aware_depth.py) estimates the vertical extent of the rotated box from its dimensions, roll, and pitch. It uses this extent and the camera focal length to estimate depth, then predicts a correction from local image features and the uncertainty of the geometric estimate.

## Main Results

**AntiUAV3D-real test set · Table 2 of the paper.** Without simulated pretraining, MonoUAV3D improves 3D AP by **9.83 points** and reduces translation error by **1.91 m** compared with MonoDGP. Pretraining on AntiUAV3D-sim raises 3D AP to **41.62**.

| Method | Venue | AOE (°) ↓ | ATE (m) ↓ | ASE (cm) ↓ | 3D AP ↑ | UDS ↑ |
|:--|:--|--:|--:|--:|--:|--:|
| GUPNet | ICCV 2021 | 19.91 | 13.25 | 2.31 | 15.88 | 37.98 |
| DEVIANT | ECCV 2022 | 28.21 | 11.74 | 2.73 | 12.19 | 33.61 |
| Omni3D | CVPR 2023 | 46.81 | 7.62 | 16.10 | 6.18 | 19.06 |
| MonoDETR | ICCV 2023 | 20.14 | 11.15 | 9.92 | 23.03 | 40.14 |
| MonoCD | CVPR 2024 | 25.12 | 7.38 | 2.13 | 17.27 | 38.00 |
| MonoDGP | CVPR 2025 | **14.35** | 7.14 | 2.67 | 30.74 | 48.11 |
| MonoCoP | CVPR 2026 | 15.23 | 7.88 | 2.48 | 28.82 | 46.86 |
| **MonoUAV3D** | AAAI 2027 | 16.98 | **5.23** | 0.70 | 40.57 | 52.85 |
| **MonoUAV3D†** | AAAI 2027 | 15.41 | 5.25 | **0.45** | **41.62** | **53.87** |

† denotes pretraining on AntiUAV3D-sim. Bold numbers mark the best result in each column.

<details>
<summary><strong>Test results by distance</strong> · Table 2</summary>

Distances are in meters. Each column reports a separate interval of 3D center distance from the camera.

| Method | AP 0–100 | AP 100–200 | AP 200–300 | UDS 0–100 | UDS 100–200 | UDS 200–300 |
|:--|--:|--:|--:|--:|--:|--:|
| GUPNet | 14.62 | 18.53 | 6.27 | 34.04 | 40.71 | 27.86 |
| DEVIANT | 14.56 | 12.29 | 2.85 | 33.86 | 33.57 | 27.62 |
| Omni3D | 10.34 | 4.52 | 1.74 | 18.71 | 18.54 | 12.69 |
| MonoDETR | 26.95 | 25.12 | 2.61 | 39.27 | 42.55 | 24.15 |
| MonoCD | 16.70 | 23.99 | 2.14 | 35.14 | 42.73 | 27.10 |
| MonoDGP | 35.03 | 31.90 | 6.09 | 47.72 | 50.43 | 31.97 |
| MonoCoP | 32.97 | 31.79 | 5.58 | 47.30 | 49.58 | 30.29 |
| **MonoUAV3D** | 50.06 | **41.45** | 6.72 | 58.29 | 54.66 | 32.16 |
| **MonoUAV3D†** | **53.47** | 40.95 | **6.92** | **62.13** | **54.72** | **32.45** |

</details>

<details>
<summary><strong>Validation accuracy and computational cost</strong> · Table 4(b)</summary>

| Method | 3D AP ↑ | UDS ↑ | Parameters (M) | GFLOPs |
|:--|--:|--:|--:|--:|
| MonoDETR | 32.78 | 47.21 | 37.40 | 66.71 |
| MonoDGP | 41.88 | 54.75 | 41.90 | 76.07 |
| MonoCoP | 39.45 | 53.23 | 42.45 | 76.41 |
| **MonoUAV3D** | **47.75** | **56.18** | 41.59 | 78.58 |

</details>

**How to read the scores.** 3D AP is the mean of the AP values at 3D center-distance thresholds of 1, 2, 4, and 8 m. AOE, ATE, and ASE measure average orientation, translation, and size errors for matches with projected 2D IoU of at least 0.1. The UAV Detection Score (UDS) combines 3D AP, detection recall, and normalized error scores.

> These results come from the original paper splits. The public subset has a different frame list. The original Table 2 experiment also used an earlier calculation for rotated-height uncertainty. The implementation here follows Eq. (10). Report the dataset version, split, and sampling interval with any new scores.

![Qualitative comparison of RGB input, MonoDETR, MonoDGP, MonoCoP, and MonoUAV3D](assets/comparison.png)

**Figure 5 of the paper.** Red boxes show ground truth and blue boxes show predictions on the original test set.

## Checkpoints

Download the [MonoUAV3D checkpoints](https://huggingface.co/stanginch/MonoUAV3D) for the validation and test splits of the public dataset. Both files are named `checkpoint_best.pth`. Keep them in separate directories.

| Evaluation split | Configuration | Local checkpoint path | Download |
|:--|:--|:--|:--|
| Validation | [Real / val](configs/monouav3d_real_val.yaml) | `outputs/monouav3d/monouav3d_val/checkpoint_best.pth` | [Download](https://huggingface.co/stanginch/MonoUAV3D/resolve/main/val/checkpoint_best.pth) |
| Test | [Real / test](configs/monouav3d_real_test.yaml) | `outputs/monouav3d/monouav3d_test/checkpoint_best.pth` | [Download](https://huggingface.co/stanginch/MonoUAV3D/resolve/main/test/checkpoint_best.pth) |

<details>
<summary>Verify both files with SHA-256</summary>

Run from the repository root after downloading the files.

```bash
sha256sum --check <<'SHA256'
6cc727565f5ae4739f61292ef8b4cbb203604a04c9e99e7467337e0ec17d5ff9  outputs/monouav3d/monouav3d_val/checkpoint_best.pth
ac7168d5804180d4591f5a0a79eb773ee12617f535b3c57c66bc39f243b886e6  outputs/monouav3d/monouav3d_test/checkpoint_best.pth
SHA256
```

</details>

## Getting Started

Run the commands below from the repository root. The reference environment uses Python 3.12, PyTorch 2.10, and torchvision 0.25.

### Install

Install PyTorch and torchvision for your hardware. Then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

For GPU training or evaluation, make sure PyTorch can see the GPU and that the CUDA toolkit matches your PyTorch build. Compile the multi-scale deformable attention extension.

```bash
python -m pip install --no-build-isolation ./lib/models/monouav3d/ops
```

CPU evaluation uses the slower PyTorch implementation automatically. To evaluate a full checkpoint offline, set `model.pretrained` to `false` in the evaluation configuration to skip the initial ResNet-50 download.

### Prepare the data

Place `train/`, `val/`, `trainval/`, and `test/` directly under `data/antiuav3d-real/`. If you keep the dataset elsewhere, set `dataset.root_dir` in each configuration you use. See the [dataset guide](docs/antiuav3d-real/README.md#directory-layout) for the full layout. Load PKL files and checkpoints only from trusted sources.

### Visualize the annotations

The [demo script](tools/dataset_demo.py) reads JSON annotations and JPEG images. It runs without PyTorch, CUDA, or model weights.

```bash
# Render all six GIFs to docs/antiuav3d-real/.
python tools/dataset_demo.py

# Optionally save the first, middle, and last frames of the urban clip as a grid.
python tools/dataset_demo.py --split train --indices 40160 40260 40358 --output outputs/urban.png
```

The six clips use the training, validation, and test splits. See the [frame indices](docs/antiuav3d-real/README.md#dataset-demo) for each clip. Use `--gifs DIR` to write the GIFs to another directory or `--root` to specify the dataset root.

### Evaluate

Place the [checkpoints](#checkpoints) at the paths above. The `--ckpt` argument selects a run directory under `outputs/monouav3d/`. The YAML selects the evaluation split.

Both configurations evaluate every record in their respective public splits (`SAMPLED_INTERVAL` is `1`). If you increase the interval for a faster run, report it with your scores.

```bash
# Validation
python tools/train.py --config configs/monouav3d_real_val.yaml --ckpt monouav3d_val --evaluate-only

# Test
python tools/train.py --config configs/monouav3d_real_test.yaml --ckpt monouav3d_test --evaluate-only
```

The log reports 3D AP as `final_mAP` and UDS as `final_UDS`. The evaluator writes `overall/overall_metric.csv` and `range_overall/overall_range_metric.csv` under `outputs/monouav3d/<run>/outputs/data/`.

### Train

Use a new run name to keep the downloaded weights intact. Training selects the checkpoint with the highest validation UDS and saves it as `outputs/monouav3d/real_train/checkpoint_best.pth`.

```bash
python tools/train.py --config configs/monouav3d_real_val.yaml --ckpt real_train
```

The validation configuration trains on the full training split for 45 epochs with AdamW. The initial learning rate is 0.0002 and halves at epochs 15, 25, 35, and 40. The default batch size is 16 per process. For the eight-GPU command below, first set `dataset.batch_size` to `2` to keep the total batch size at 16.

```bash
torchrun --nproc_per_node=8 tools/train.py --config configs/monouav3d_real_val.yaml --ckpt real_ddp
```

<details>
<summary><strong>Optional pretraining on AntiUAV3D-sim</strong></summary>

The [simulation configuration](configs/monouav3d_sim.yaml) expects `train_info.pkl` and `test_info.pkl` in `data/antiuav3d-sim/`. Each record's `relative_im_path` points to an image under that directory.

```bash
python tools/train.py --config configs/monouav3d_sim.yaml
```

Set `trainer.pretrain_model` in the real training configuration to `outputs/monouav3d/sim_pretrain/checkpoint_best.pth`. The loader transfers parameters with matching shapes.

```bash
python tools/train.py --config configs/monouav3d_real_val.yaml --ckpt real_finetuned
```

</details>

## Citation

If you use AntiUAV3D or MonoUAV3D in your research, please cite our paper.

```bibtex
@inproceedings{tang2027antiuav3d,
  title     = {{AntiUAV3D}: A Large-Scale Benchmark for Monocular {3D} {UAV} Detection in the Wild},
  author    = {Tang, Shuai and Li, Muye and Wang, Jiale and Huang, Shenghui and Wu, Hai and Wu, Qingyao and Chen, Ke},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Code license

The [AntiUAV3D license](LICENSE) permits use of our original code and configuration files **only for non-commercial academic research**. Commercial use is prohibited, including use for commercial product development or paid services.

You may modify and share the code for the same research purpose. Include the license, retain the original notices, and identify your changes. Third-party components retain their own licenses. The dataset has [separate terms of use](docs/antiuav3d-real/LICENSE). The code license does not cover model checkpoints.

## Acknowledgments

MonoUAV3D builds on [MonoDGP](https://github.com/PuFanqi23/MonoDGP), [DETR](https://github.com/facebookresearch/detr), and [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR). We thank their authors for releasing the code. The [MonoDGP license](third_party/MonoDGP-LICENSE.txt) and [Apache 2.0 license](third_party/Apache-2.0.txt) cover the corresponding third-party components.
