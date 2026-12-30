<h1 align="center">AntiUAV3D · 面向真实场景的大规模单目三维无人机检测基准</h1>

<p align="center">
  <strong>论文已被 AAAI 2027 接收</strong> · <a href="https://arxiv.org/abs/2612.18553"><strong>论文（arXiv）</strong></a><br>
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  Shuai Tang<sup>1,2</sup>, Muye Li<sup>1</sup>, Jiale Wang<sup>3</sup>, Shenghui Huang<sup>1</sup>,
  Hai Wu<sup>2,*</sup>, Qingyao Wu<sup>1,*</sup>, Ke Chen<sup>2</sup><br>
  <sup>1</sup> 华南理工大学 &nbsp; <sup>2</sup> 鹏城实验室 &nbsp; <sup>3</sup> 密歇根大学<br>
  <sup>*</sup> 通讯作者
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/stanginch/AntiUAV3D"><strong>下载数据集</strong></a> ·
  <a href="docs/antiuav3d-real/README_zh-CN.md"><strong>数据集指南</strong></a> ·
  <a href="#数据集演示">数据集演示</a> ·
  <a href="#monouav3d">方法</a> ·
  <a href="#主要结果">主要结果</a> ·
  <a href="#模型权重">模型权重</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#引用">引用</a> ·
  <a href="#代码许可">代码许可</a>
</p>

**AntiUAV3D** 用于评估检测器从单张 RGB 图像估计无人机三维位置、尺寸和姿态的准确性。论文使用了 **154,480 帧真实图像**和 **600,000 帧仿真图像**。本仓库提供 **MonoUAV3D** 检测器、训练代码和评测工具。

> **[AntiUAV3D-real 数据集指南](docs/antiuav3d-real/README_zh-CN.md)** · [数据采集与统计](docs/antiuav3d-real/README_zh-CN.md#数据采集与统计) · [读取单帧](docs/antiuav3d-real/README_zh-CN.md#读取单帧)

## 数据集演示

六段动图按平均深度从近到远排列。前五段展示 DJI M4E。在输电线路场景中，M4E 的投影框在 1920 × 1080 的原图上平均仅占 39 × 17 像素。最后一段展示了以茂密树冠为背景的 DJI M400。

<table>
  <tr>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-clouds.gif"><img src="docs/antiuav3d-real/demo-clouds.gif" alt="逆光下，M4E 在明亮的云层前滚转。" width="100%"></a><br>
      <strong>逆光云层</strong><br>M4E · 9.1–11.8 m
    </td>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-hillside.gif"><img src="docs/antiuav3d-real/demo-hillside.gif" alt="M4E 在林木覆盖的山坡前侧倾并改变俯仰角。" width="100%"></a><br>
      <strong>林木山坡</strong><br>M4E · 36.6–44.6 m
    </td>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-urban.gif"><img src="docs/antiuav3d-real/demo-urban.gif" alt="M4E 从右向左飞过住宅楼和屋顶。" width="100%"></a><br>
      <strong>城市楼群</strong><br>M4E · 117.6–125.0 m
    </td>
  </tr>
  <tr>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-crossing.gif"><img src="docs/antiuav3d-real/demo-crossing.gif" alt="M4E 在高楼的密集窗格前转向，飞向林木覆盖的山坡。" width="100%"></a><br>
      <strong>楼宇与山林</strong><br>M4E · 138.5–152.7 m
    </td>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-powerlines.gif"><img src="docs/antiuav3d-real/demo-powerlines.gif" alt="M4E 向画面左侧飞离相机，背景中可见输电塔和架空导线。" width="100%"></a><br>
      <strong>输电线路</strong><br>M4E · 156.6–164.4 m
    </td>
    <td width="33%" align="center">
      <a href="docs/antiuav3d-real/demo-canopy.gif"><img src="docs/antiuav3d-real/demo-canopy.gif" alt="远处的 M400 在茂密的树冠前向左侧倾。" width="100%"></a><br>
      <strong>远处树冠</strong><br>M400 · 230.7–233.2 m
    </td>
  </tr>
</table>

每段动图时长 8 秒。放大图中的**三维真值框**使用每帧对应的相机内参投影，金色轮廓标出机头所在的前侧面。下方依次显示机型、深度（米）、滚转角、俯仰角和偏航角（度）。

[生成演示动图](#标注可视化) · [查看标注格式](docs/antiuav3d-real/README_zh-CN.md#标注格式)

### 公开数据集

**AntiUAV3D-real 公开版是论文所用真实数据集的脱敏子集**，去重后共 **127,650 帧**。我们替换了原始序列标识，从标注中移除了源视频路径、原始帧索引和采集时间戳，并保留了相机标定参数、二维框和带朝向的三维框。

| AntiUAV3D-real | 训练集 | 验证集 | 测试集 | 去重总帧数 |
|:--|--:|--:|--:|--:|
| 论文原版 | 103,077 | 25,770 | 25,633 | 154,480 |
| 公开版 | 81,831 | 21,918 | 23,901 | 127,650 |

> **AntiUAV3D 数据集仅限非商业学术研究使用，禁止任何商业用途。** [数据集使用条款](docs/antiuav3d-real/LICENSE)

**[从 Hugging Face 下载 AntiUAV3D-real](https://huggingface.co/datasets/stanginch/AntiUAV3D)**

[数据集指南](docs/antiuav3d-real/README_zh-CN.md)介绍了数据划分、目录结构和坐标系，并提供 Python 示例。

## MonoUAV3D

无人机在侧倾或俯仰时，机身的实际尺寸保持不变，但它在图像中的高度会发生变化。此时，用固定的物体高度估算深度可能产生偏差。

![MonoUAV3D 整体架构、二维与三维编码器、旋转感知深度模块和几何深度残差](assets/monouav3d.png)

**论文图 4 · MonoUAV3D 框架**　ResNet-50 骨干网络与级联的二维、三维解码器生成包含深度信息的目标查询向量。[旋转感知深度模块](lib/models/monouav3d/rotation_aware_depth.py)根据目标尺寸、滚转角和俯仰角，计算旋转后三维框沿相机竖直方向的高度。该模块结合这一高度与相机焦距估算几何深度，再利用局部图像特征和几何深度的不确定性预测修正量。

## 主要结果

**AntiUAV3D-real 测试集 · 论文表 2**　未使用仿真数据预训练时，MonoUAV3D 相比 MonoDGP 的 3D AP 提升 **9.83 个百分点**，平均平移误差降低 **1.91 米**。在 AntiUAV3D-sim 上预训练后，3D AP 进一步提升至 **41.62**。

| 方法 | 发表会议 | AOE (°) ↓ | ATE (m) ↓ | ASE (cm) ↓ | 3D AP ↑ | UDS ↑ |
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

† 表示在 AntiUAV3D-sim 上进行过预训练。每列最优结果以粗体标出。

<details>
<summary><strong>不同距离区间的测试结果</strong> · 论文表 2</summary>

按三维框中心到相机的距离分组，距离单位为米。各列分别给出对应区间的评测结果。

| 方法 | AP 0–100 | AP 100–200 | AP 200–300 | UDS 0–100 | UDS 100–200 | UDS 200–300 |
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
<summary><strong>验证集精度与计算开销</strong> · 论文表 4(b)</summary>

| 方法 | 3D AP ↑ | UDS ↑ | 参数量 (M) | GFLOPs |
|:--|--:|--:|--:|--:|
| MonoDETR | 32.78 | 47.21 | 37.40 | 66.71 |
| MonoDGP | 41.88 | 54.75 | 41.90 | 76.07 |
| MonoCoP | 39.45 | 53.23 | 42.45 | 76.41 |
| **MonoUAV3D** | **47.75** | **56.18** | 41.59 | 78.58 |

</details>

**评测指标**　3D AP 是三维中心距离阈值分别取 1、2、4、8 米时的 AP 均值。计算平均姿态误差（AOE）、平均平移误差（ATE）和平均尺寸误差（ASE）时，预测框与真值框的二维投影 IoU 需至少达到 0.1。无人机检测得分（UDS）综合了 3D AP、检测召回率和归一化误差得分。

> 上述结果来自论文的原始数据划分，公开子集的帧列表有所变化。论文表 2 的实验采用了较早版本的旋转高度不确定性计算方式，本仓库按论文公式（10）实现。报告新结果时，请注明数据集版本、评测划分和采样间隔。

![RGB 输入及 MonoDETR、MonoDGP、MonoCoP 和 MonoUAV3D 的检测结果对比](assets/comparison.png)

**论文图 5 · 定性对比**　图像来自论文的原始测试集。红框为真值框，蓝框为预测框。

## 模型权重

可从 [Hugging Face](https://huggingface.co/stanginch/MonoUAV3D) 下载两份 MonoUAV3D 权重，分别用于公开版验证集和测试集的评测。两个文件均命名为 `checkpoint_best.pth`，请存放在不同的目录中。

| 评测划分 | 配置文件 | 本地权重路径 | 下载 |
|:--|:--|:--|:--|
| 验证集 | [真实数据 / val](configs/monouav3d_real_val.yaml) | `outputs/monouav3d/monouav3d_val/checkpoint_best.pth` | [下载](https://huggingface.co/stanginch/MonoUAV3D/resolve/main/val/checkpoint_best.pth) |
| 测试集 | [真实数据 / test](configs/monouav3d_real_test.yaml) | `outputs/monouav3d/monouav3d_test/checkpoint_best.pth` | [下载](https://huggingface.co/stanginch/MonoUAV3D/resolve/main/test/checkpoint_best.pth) |

<details>
<summary>使用 SHA-256 校验两份权重</summary>

下载完成后，在项目根目录执行以下命令。

```bash
sha256sum --check <<'SHA256'
6cc727565f5ae4739f61292ef8b4cbb203604a04c9e99e7467337e0ec17d5ff9  outputs/monouav3d/monouav3d_val/checkpoint_best.pth
ac7168d5804180d4591f5a0a79eb773ee12617f535b3c57c66bc39f243b886e6  outputs/monouav3d/monouav3d_test/checkpoint_best.pth
SHA256
```

</details>

## 快速开始

以下命令均在项目根目录运行。参考环境为 Python 3.12、PyTorch 2.10 和 torchvision 0.25。

### 安装

请根据硬件环境安装 PyTorch 和 torchvision，再安装其余依赖。

```bash
python -m pip install -r requirements.txt
```

使用 GPU 训练或评测时，请确认 PyTorch 可以识别 GPU，且 CUDA 工具包与当前 PyTorch 版本匹配。随后编译多尺度可变形注意力扩展。

```bash
python -m pip install --no-build-isolation ./lib/models/monouav3d/ops
```

在 CPU 上评测时，程序会自动使用速度较慢的 PyTorch 实现。若要离线评测完整权重，请在评测配置中将 `model.pretrained` 设为 `false`，跳过初始化时下载 ResNet-50 权重的步骤。

### 准备数据

将 `train/`、`val/`、`trainval/` 和 `test/` 直接放在 `data/antiuav3d-real/` 下。如果数据集存放在其他位置，请在所用的各份配置文件中设置 `dataset.root_dir`。完整目录结构见[数据集指南](docs/antiuav3d-real/README_zh-CN.md#目录结构)。请只加载来源可信的 PKL 文件和模型权重。

### 标注可视化

[演示脚本](tools/dataset_demo.py)读取 JSON 标注和 JPEG 图像，运行时无需 PyTorch、CUDA 或模型权重。

```bash
# Render all six GIFs to docs/antiuav3d-real/.
python tools/dataset_demo.py

# Optionally save the first, middle, and last frames of the urban clip as a grid.
python tools/dataset_demo.py --split train --indices 40160 40260 40358 --output outputs/urban.png
```

六段动图分别取自训练集、验证集和测试集。每段对应的[帧索引](docs/antiuav3d-real/README_zh-CN.md#数据集演示)可在数据集指南中查看。使用 `--gifs DIR` 可指定 GIF 的输出目录，使用 `--root` 可指定数据集根目录。

### 评测

请将[模型权重](#模型权重)放在上表指定的路径。`--ckpt` 指定 `outputs/monouav3d/` 下的实验目录，YAML 配置文件指定评测所用的数据划分。

两份配置默认评测各自划分中的全部记录，`SAMPLED_INTERVAL` 为 `1`。若增大采样间隔以加快评测，请在报告结果时注明实际使用的间隔。

```bash
# Validation
python tools/train.py --config configs/monouav3d_real_val.yaml --ckpt monouav3d_val --evaluate-only

# Test
python tools/train.py --config configs/monouav3d_real_test.yaml --ckpt monouav3d_test --evaluate-only
```

日志中的 `final_mAP` 对应 3D AP，`final_UDS` 对应 UDS。评测程序在 `outputs/monouav3d/<run>/outputs/data/` 下生成 `overall/overall_metric.csv` 和 `range_overall/overall_range_metric.csv`。

### 训练

请使用新的实验名称，以免覆盖已下载的权重。训练时，程序会将验证集 UDS 最高的模型保存为 `outputs/monouav3d/real_train/checkpoint_best.pth`。

```bash
python tools/train.py --config configs/monouav3d_real_val.yaml --ckpt real_train
```

验证集配置使用完整训练集和 AdamW 优化器，训练 45 个 epoch。初始学习率为 0.0002，在第 15、25、35、40 个 epoch 分别减半。默认每个进程的批大小为 16。使用下方的 8 卡训练命令时，先将 `dataset.batch_size` 改为 `2`，使总批大小保持为 16。

```bash
torchrun --nproc_per_node=8 tools/train.py --config configs/monouav3d_real_val.yaml --ckpt real_ddp
```

<details>
<summary><strong>可选步骤 · 在 AntiUAV3D-sim 上预训练</strong></summary>

[仿真数据配置](configs/monouav3d_sim.yaml)默认从 `data/antiuav3d-sim/` 读取 `train_info.pkl` 和 `test_info.pkl`。每条记录中的 `relative_im_path` 指向该目录下的图像。

```bash
python tools/train.py --config configs/monouav3d_sim.yaml
```

将真实数据训练配置中的 `trainer.pretrain_model` 设为 `outputs/monouav3d/sim_pretrain/checkpoint_best.pth`，加载器会迁移形状匹配的参数。

```bash
python tools/train.py --config configs/monouav3d_real_val.yaml --ckpt real_finetuned
```

</details>

## 引用

若研究中使用了 AntiUAV3D 或 MonoUAV3D，请引用以下论文。

```bibtex
@inproceedings{tang2027antiuav3d,
  title     = {{AntiUAV3D}: A Large-Scale Benchmark for Monocular {3D} {UAV} Detection in the Wild},
  author    = {Tang, Shuai and Li, Muye and Wang, Jiale and Huang, Shenghui and Wu, Hai and Wu, Qingyao and Chen, Ke},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 代码许可

根据 [AntiUAV3D 许可证](LICENSE)，本项目的原创代码和配置文件**仅限非商业学术研究使用**。禁止将其用于商业产品研发、收费服务等任何商业用途。

在上述研究范围内，可以修改和分发代码。分发时须附上许可证，保留原有版权和署名声明，并注明所做的修改。第三方组件沿用各自的许可条款。数据集适用[独立的使用条款](docs/antiuav3d-real/LICENSE)。本代码许可证不涵盖模型权重。

## 致谢

MonoUAV3D 基于 [MonoDGP](https://github.com/PuFanqi23/MonoDGP)、[DETR](https://github.com/facebookresearch/detr) 和 [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR) 开发。感谢原作者开源代码。相关第三方组件分别适用 [MonoDGP 许可证](third_party/MonoDGP-LICENSE.txt) 和 [Apache 2.0 许可证](third_party/Apache-2.0.txt)。
