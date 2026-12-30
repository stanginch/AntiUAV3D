# AntiUAV3D-real

[English](README.md) | **简体中文** · [返回项目首页](../../README_zh-CN.md) · **[从 Hugging Face 下载数据集](https://huggingface.co/datasets/stanginch/AntiUAV3D)**

> **AntiUAV3D 数据集仅限非商业学术研究使用，禁止任何商业用途。** 该限制涵盖图像、标注及数据集的任何子集。禁止使用这些数据为商业目的训练、微调或评测模型。 [数据集使用条款](LICENSE)

**AntiUAV3D-real** 是 AAAI 2027 论文 *AntiUAV3D: A Large-Scale Benchmark for Monocular 3D UAV Detection in the Wild* 中真实场景数据集的脱敏公开版。

公开版包含 **127,650 帧 RGB 图像**，分辨率为 **1920 × 1080**。每帧标注一架无人机，提供二维框、带朝向的三维框、轨迹 ID 和相机标定参数。评测时统一使用 `MAV` 类别，细粒度标签则区分 DJI M4E（120,454 帧）和 DJI M400（7,196 帧）。

[数据采集与统计](#数据采集与统计) · [目录结构](#目录结构) · [读取单帧](#读取单帧) · [标注格式](#标注格式) · [数据集演示](#数据集演示) · [引用](#引用)

## 公开版与论文数据集的区别

论文使用了 154,480 帧真实图像。我们选取其中一部分对外发布，将原始序列名替换为 `train_seq_0001`、`test_seq_0001` 等匿名标识，并从标注中移除了源视频路径、原始帧索引和采集时间戳。公开版保留了将三维框投影到图像上所需的几何信息。

| 数据划分 | 论文帧数 | 公开版帧数 | 公开版序列数 | 图像目录 |
|:--|--:|--:|--:|:--|
| `train` | 103,077 | 81,831 | 19 | `trainval/images/` |
| `val` | 25,770 | 21,918 | 18 | `trainval/images/` |
| `trainval` | 128,847 | 103,749 | 19 | `trainval/images/` |
| `test` | 25,633 | 23,901 | 5 | `test/images/` |
| **去重合计** | **154,480** | **127,650** | **24** | |

- **验证集**与训练集取自部分相同的序列。两者使用不同的视频片段，没有重复帧。
- **训练验证集**（`trainval`）是训练集与验证集的并集。统计总帧数时只计入一次。
- **测试集**包含 5 个训练和验证阶段均未见过的序列。请将这些图像留作最终评测。

报告结果时，请注明使用的是 **AntiUAV3D-real 公开子集**，并给出评测所用的数据划分和采样间隔。论文中的结果基于原始帧列表。

## 数据采集与统计

[![图 2 展示 SHR-PT500 平台、两款搭载 RTK 的无人机和八组带标注的场景样例](figure-2-data-collection.png)](figure-2-data-collection.png)

**论文图 2 · 采集设备与场景样例**　图（a）展示了 SHR-PT500 光电平台，以及搭载实时动态差分定位（RTK）系统的 DJI M4E 和 M400。图（b）给出八组样例，涵盖输电线路、雨天和日落等场景与条件。局部放大图展示了三维框在图像上的投影。

[![图 3 展示论文原始数据集的划分，以及姿态、距离和二维框尺寸的分布](figure-3-dataset-statistics.png)](figure-3-dataset-statistics.png)

**论文图 3 · 原始数据集统计**　图中统计了论文使用的 **154,480 帧**，脱敏公开版包含 **127,650 帧**。图（a）为原始数据划分。图（b）至（d）依次展示滚转角、俯仰角和偏航角的分布，横轴单位为弧度，[标注文件](#标注格式)中的角度单位为度。图（e）展示目标到相机的距离分布，单位为米。图（f）和（g）分别展示二维框的宽度和高度分布，单位为像素。

## 目录结构

数据集根目录直接包含以下四个子目录。MonoUAV3D 默认从 `data/antiuav3d-real/` 读取数据。如果解压后多了一层 `AntiUAV3D/` 目录，可以将 `dataset.root_dir` 指向该目录，或将其中的四个子目录直接放在默认路径下。

```text
antiuav3d-real/
├── train/
│   ├── data_info.json
│   └── data_info.pkl
├── val/
│   ├── data_info.json
│   └── data_info.pkl
├── trainval/
│   ├── data_info.json
│   ├── data_info.pkl
│   └── images/<seq_id>/<frame_id>
└── test/
    ├── data_info.json
    ├── data_info.pkl
    └── images/<seq_id>/<frame_id>
```

每个数据划分都提供 JSON 和 Python pickle 两种格式，两者的记录内容和顺序相同。浏览标注时可以使用 JSON，MonoUAV3D 的数据加载器读取 PKL 文件。请只对来源可信的文件执行反序列化。

## 读取单帧

在数据集根目录运行以下示例，需要 Python 和 Pillow。修改 `split` 和 `index` 即可读取其他记录。`index` 从 0 开始，表示记录在该划分标注列表中的位置。

```python
import json
from pathlib import Path

from PIL import Image

root = Path(".")
split, index = "val", 0
with (root / split / "data_info.json").open(encoding="utf-8") as f:
    record = json.load(f)[index]

image_split = "test" if split == "test" else "trainval"
path = root / image_split / "images" / record["seq_id"] / record["frame_id"]
with Image.open(path) as image:
    print(path, image.size)

annos = record["annos"]
print(annos["fine_class"][0], annos["box"][0])
```

验证集第一条记录对应 `trainval/images/train_seq_0001/002918.jpg`，图中 DJI M4E 的光轴深度约为 **176.41 米**。文件名已包含 `.jpg` 扩展名。使用 `(seq_id, frame_id)` 这一对标识即可唯一确定一帧。

## 标注格式

`data_info.json` 的每条记录对应一帧图像。`annos` 中各数组的相同下标指向同一个目标。

| 字段 | 含义 |
|:--|:--|
| `seq_id`、`frame_id` | 匿名序列目录名和图像文件名 |
| `annos.box[i]` | 按 `[X, Y, Z, length, width, height, roll, pitch, yaw]` 排列的九个数值 |
| `annos.box2d[i]` | 原图中的像素坐标 `[x_min, y_min, x_max, y_max]` |
| `annos.coarse_class[i]` | 评测类别 `MAV` |
| `annos.fine_class[i]` | 机型 `drone_M4E` 或 `drone_M400` |
| `annos.track[i]` | 字符串形式的轨迹标识 |
| `annos.diff[i]` | 整数形式的难度标签 |
| `image_info.image_w`、`image_info.image_h` | 原始图像的宽度和高度，单位为像素 |
| `image_info.intrinsic` | 每帧的 3 × 3 针孔相机内参矩阵，焦距和主点坐标以像素为单位 |
| `image_info.extrinsic` | 本次发布中为 4 × 4 单位矩阵 |
| `image_info.fov_deg` | 相机视场角，单位为度 |

### 坐标系

- **相机坐标系**中的三维框中心 `(X, Y, Z)` 以米为单位。X 轴向右，Y 轴向下，Z 轴向前。Z 表示沿光轴的深度。分距离评测使用框中心到相机原点的欧氏距离。
- **目标坐标系**的三个轴依次指向机体前方、右方和上方。长、宽、高分别对应三个轴上的完整边长，单位为米。
- **姿态角**按滚转角、俯仰角、偏航角的顺序存储，单位为度。对列向量使用旋转矩阵 `Rz(yaw) @ Ry(pitch) @ Rx(roll)`。数据加载器会将角度转换为弧度。
- **图像坐标系**以左上角为原点。拍摄过程中相机会变焦，投影时请使用当前帧的内参矩阵。

### 投影三维框

在目标坐标系中，分别取长、宽、高的一半，通过正负号组合得到八个角点相对框中心的偏移量。旋转后，将每个偏移量 `(a, b, c)` 映射为相机坐标系下的 `(b, -c, a)`，再加上框中心并用内参矩阵投影。标注中的框中心已经位于相机坐标系中。

以下示例接续[读取单帧](#读取单帧)中的代码，需要 NumPy 和 SciPy。

```python
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

box = np.asarray(annos["box"][0], dtype=float)
K = np.asarray(record["image_info"]["intrinsic"], dtype=float)
corners = np.array(list(product((-1, 1), repeat=3))) * box[3:6] / 2
rotation = Rotation.from_euler("xyz", box[6:9], degrees=True)
a, b, c = rotation.apply(corners).T
camera_points = np.column_stack((b, -c, a)) + box[:3]
pixels = camera_points @ K.T
uv = pixels[:, :2] / pixels[:, 2:3]
print(uv.round(2))
```

## 数据集演示

<table>
  <tr>
    <td width="33%" align="center">
      <a href="demo-clouds.gif"><img src="demo-clouds.gif" alt="逆光下，M4E 在明亮的云层前滚转。" width="100%"></a><br>
      <strong>逆光云层</strong><br>M4E · 9.1–11.8 m
    </td>
    <td width="33%" align="center">
      <a href="demo-hillside.gif"><img src="demo-hillside.gif" alt="M4E 在林木覆盖的山坡前侧倾并改变俯仰角。" width="100%"></a><br>
      <strong>林木山坡</strong><br>M4E · 36.6–44.6 m
    </td>
    <td width="33%" align="center">
      <a href="demo-urban.gif"><img src="demo-urban.gif" alt="M4E 从右向左飞过住宅楼和屋顶。" width="100%"></a><br>
      <strong>城市楼群</strong><br>M4E · 117.6–125.0 m
    </td>
  </tr>
  <tr>
    <td width="33%" align="center">
      <a href="demo-crossing.gif"><img src="demo-crossing.gif" alt="M4E 在高楼的密集窗格前转向，飞向林木覆盖的山坡。" width="100%"></a><br>
      <strong>楼宇与山林</strong><br>M4E · 138.5–152.7 m
    </td>
    <td width="33%" align="center">
      <a href="demo-powerlines.gif"><img src="demo-powerlines.gif" alt="M4E 向画面左侧飞离相机，背景中可见输电塔和架空导线。" width="100%"></a><br>
      <strong>输电线路</strong><br>M4E · 156.6–164.4 m
    </td>
    <td width="33%" align="center">
      <a href="demo-canopy.gif"><img src="demo-canopy.gif" alt="远处的 M400 在茂密的树冠前向左侧倾。" width="100%"></a><br>
      <strong>远处树冠</strong><br>M400 · 230.7–233.2 m
    </td>
  </tr>
</table>

白框标出局部放大的区域。放大图显示真实三维标注框的投影，金色轮廓标出机头所在的前侧面。**R**、**P**、**Y** 分别代表滚转角、俯仰角和偏航角，单位为度。深度为框中心的 Z 坐标，单位为米。

六段动图按平均深度从近到远排列。每段循环播放 8 秒，包含 100 帧，播放帧率为 12.5 fps。索引对应各划分 `data_info.json` 中的原始记录顺序。步长为 2 时每隔一帧取一帧，其余片段使用连续帧。

| 片段 | 数据划分 | 序列 | 从 0 开始的索引 | 首帧与末帧 |
|:--|:--|:--|:--|:--|
| 逆光云层 | `test` | `test_seq_0005` | `range(21084, 21284, 2)` | `005875.jpg` – `006073.jpg` |
| 林木山坡 | `val` | `train_seq_0016` | `range(17090, 17190)` | `002296.jpg` – `002395.jpg` |
| 城市楼群 | `train` | `train_seq_0008` | `range(40160, 40360, 2)` | `013721.jpg` – `013919.jpg` |
| 楼宇与山林 | `test` | `test_seq_0002` | `range(12836, 13036, 2)` | `008210.jpg` – `008408.jpg` |
| 输电线路 | `train` | `train_seq_0004` | `range(19343, 19543, 2)` | `006708.jpg` – `006906.jpg` |
| 远处树冠 | `train` | `train_seq_0022` | `range(81228, 81328)` | `004088.jpg` – `004187.jpg` |

[安装依赖](../../README_zh-CN.md#安装)后，在**项目根目录**运行以下命令。

```bash
# Render all six GIFs to docs/antiuav3d-real/.
python tools/dataset_demo.py

# Inspect the first validation record.
python tools/dataset_demo.py --split val --indices 0 --output outputs/val-0.png
```

如需读取其他位置的数据，请使用 `--root /path/to/antiuav3d-real`。生成全部六段 GIF 需要训练集、验证集和测试集的 JSON 标注，以及 `trainval/images/` 和 `test/images/` 下对应的 JPEG 图像。此过程无需模型权重。

## 引用

```bibtex
@inproceedings{tang2027antiuav3d,
  title     = {{AntiUAV3D}: A Large-Scale Benchmark for Monocular {3D} {UAV} Detection in the Wild},
  author    = {Tang, Shuai and Li, Muye and Wang, Jiale and Huang, Shenghui and Wu, Hai and Wu, Qingyao and Chen, Ke},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
