# AntiUAV3D-real

**English** | [简体中文](README_zh-CN.md) · [Project overview](../../README.md) · **[Download from Hugging Face](https://huggingface.co/datasets/stanginch/AntiUAV3D)**

> **The AntiUAV3D dataset is for non-commercial academic research only. Commercial use is prohibited.** This restriction covers images, annotations, and subsets of the dataset. You may not use them to train, fine-tune, or evaluate models for commercial purposes. [Dataset terms](LICENSE)

**AntiUAV3D-real** is the anonymized public version of the real-world dataset introduced in *AntiUAV3D: A Large-Scale Benchmark for Monocular 3D UAV Detection in the Wild* (AAAI 2027).

The release contains **127,650 RGB frames** at **1920 × 1080** pixels. Each frame has one annotated UAV, a 2D box, an oriented 3D box, a track ID, and camera calibration. The benchmark evaluates one category, `MAV`. The fine-grained labels distinguish the DJI M4E (120,454 frames) and DJI M400 (7,196 frames).

[Data collection and statistics](#data-collection-and-statistics) · [Directory layout](#directory-layout) · [Load a frame](#load-a-frame) · [Annotation format](#annotation-format) · [Dataset demo](#dataset-demo) · [Citation](#citation)

## What changed for the public release?

The paper reports 154,480 real frames. We selected a subset for public distribution, replaced the original sequence names with anonymous identifiers such as `train_seq_0001` and `test_seq_0001`, and removed source video paths, source frame indices, and recording timestamps from the annotations. The public records retain the geometric information needed to project the 3D boxes into each image.

| Split | Paper frames | Public frames | Public sequences | Image directory |
|:--|--:|--:|--:|:--|
| `train` | 103,077 | 81,831 | 19 | `trainval/images/` |
| `val` | 25,770 | 21,918 | 18 | `trainval/images/` |
| `trainval` | 128,847 | 103,749 | 19 | `trainval/images/` |
| `test` | 25,633 | 23,901 | 5 | `test/images/` |
| **Unique total** | **154,480** | **127,650** | **24** | |

- **Validation** uses separate clips from sequences also present in training. The two splits share no frames.
- **Trainval** is the union of training and validation. Count it only once when reporting the dataset size.
- **Test** uses five unseen sequences. Keep these frames separate from model development.

When reporting results, identify the **AntiUAV3D-real public subset**, evaluation split, and sampling interval. The paper's scores refer to the original frame lists.

## Data collection and statistics

[![Figure 2. The SHR-PT500 platform, two RTK-equipped UAVs and eight annotated scenes](figure-2-data-collection.png)](figure-2-data-collection.png)

**Figure 2 from the paper.** Panel (a) shows the SHR-PT500 camera platform and the DJI M4E and M400, both equipped with real-time kinematic (RTK) positioning. Panel (b) shows eight examples, including flights against power lines, in rain and at sunset. The insets show the projected 3D boxes.

[![Figure 3. Split sizes and distributions of orientation, distance and 2D box dimensions for the original 154,480 frames](figure-3-dataset-statistics.png)](figure-3-dataset-statistics.png)

**Figure 3 from the paper.** These distributions cover the **154,480 original frames**. The public release contains **127,650 frames**. Panel (a) shows the original splits. Panels (b–d) plot roll, pitch and yaw in radians, while the [annotation files](#annotation-format) store degrees. Panel (e) shows distance from the camera in meters. Panels (f–g) show 2D box width and height in pixels.

## Directory layout

The dataset root is the directory containing the four split folders. The default path in the MonoUAV3D repository is `data/antiuav3d-real/`. If the extracted archive has an outer `AntiUAV3D/` folder, use that folder as `dataset.root_dir` or place its four split folders directly in the default path.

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

Each split provides the same ordered list of records in JSON and Python pickle format. Use JSON for inspection. The MonoUAV3D data loader reads the PKL files. Only unpickle files from a trusted source.

## Load a frame

Run this example from the dataset root with Python and Pillow. Change `split` and `index` to inspect another record. The index is the zero-based position in the split's annotation list.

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

The first validation record resolves to `trainval/images/train_seq_0001/002918.jpg`. It shows a DJI M4E at a camera depth of approximately **176.41 m**. The filename already includes `.jpg`. Use the pair `(seq_id, frame_id)` to identify a frame.

## Annotation format

Each entry in `data_info.json` is a frame record. Within `annos`, the same index refers to the same object across all arrays.

| Field | Meaning |
|:--|:--|
| `seq_id`, `frame_id` | Anonymized sequence directory and image filename |
| `annos.box[i]` | Nine values in the order `[X, Y, Z, length, width, height, roll, pitch, yaw]` |
| `annos.box2d[i]` | Pixel coordinates `[x_min, y_min, x_max, y_max]` in the original image |
| `annos.coarse_class[i]` | Evaluation category, `MAV` |
| `annos.fine_class[i]` | Aircraft model, `drone_M4E` or `drone_M400` |
| `annos.track[i]` | Track identifier stored as a string |
| `annos.diff[i]` | Integer difficulty label |
| `image_info.image_w`, `image_info.image_h` | Original width and height in pixels |
| `image_info.intrinsic` | Per-frame 3 × 3 pinhole camera matrix in pixels |
| `image_info.extrinsic` | 4 × 4 identity matrix in this release |
| `image_info.fov_deg` | Camera field of view in degrees |

### Coordinate systems

- **Camera frame.** The 3D box center `(X, Y, Z)` is in meters. X points right, Y down, and Z forward. Z is optical depth. The distance used for range-based evaluation is the Euclidean norm of the center.
- **Object frame.** The local axes point forward, right, and up. Length, width, and height are full side lengths in meters along these axes.
- **Orientation.** Roll, pitch, and yaw are stored in degrees. For column vectors, apply `Rz(yaw) @ Ry(pitch) @ Rx(roll)`. The data loader converts the angles to radians.
- **Image plane.** Pixel coordinates start at the top left. The camera zoom changes during recording, so use the intrinsic matrix from the same frame.

### Project a 3D box

Start with the eight combinations of signed half-lengths in the object frame. After rotation, map each offset `(a, b, c)` to camera axes as `(b, -c, a)`, add the box center, and project through the intrinsic matrix. The center is already in camera coordinates.

This example continues from [Load a frame](#load-a-frame) and requires NumPy and SciPy.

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

## Dataset Demo

<table>
  <tr>
    <td width="33%" align="center">
      <a href="demo-clouds.gif"><img src="demo-clouds.gif" alt="A backlit M4E rolls against a bright bank of clouds." width="100%"></a><br>
      <strong>Backlit clouds</strong><br>M4E · 9.1–11.8 m
    </td>
    <td width="33%" align="center">
      <a href="demo-hillside.gif"><img src="demo-hillside.gif" alt="An M4E banks and pitches in front of a wooded hillside." width="100%"></a><br>
      <strong>Forested hillside</strong><br>M4E · 36.6–44.6 m
    </td>
    <td width="33%" align="center">
      <a href="demo-urban.gif"><img src="demo-urban.gif" alt="An M4E flies from right to left across apartment blocks and rooftops." width="100%"></a><br>
      <strong>Urban rooftops</strong><br>M4E · 117.6–125.0 m
    </td>
  </tr>
  <tr>
    <td width="33%" align="center">
      <a href="demo-crossing.gif"><img src="demo-crossing.gif" alt="An M4E turns in front of rows of high-rise windows and flies across a wooded hillside." width="100%"></a><br>
      <strong>Hillside high-rise</strong><br>M4E · 138.5–152.7 m
    </td>
    <td width="33%" align="center">
      <a href="demo-powerlines.gif"><img src="demo-powerlines.gif" alt="An M4E recedes toward the left of the frame against a transmission tower and overhead power lines." width="100%"></a><br>
      <strong>Power lines</strong><br>M4E · 156.6–164.4 m
    </td>
    <td width="33%" align="center">
      <a href="demo-canopy.gif"><img src="demo-canopy.gif" alt="A distant M400 banks to the left against dense treetops." width="100%"></a><br>
      <strong>Distant canopy</strong><br>M400 · 230.7–233.2 m
    </td>
  </tr>
</table>

The white rectangle marks the region enlarged in the inset. The inset shows the projected ground-truth 3D box, with its front face outlined in gold. **R**, **P**, and **Y** give roll, pitch, and yaw in degrees. Depth is the box center's Z coordinate in meters.

The clips are ordered by mean depth, from nearest to farthest. Each eight-second loop shows 100 frames at 12.5 fps. The indices refer to the original order in each split's `data_info.json`. A step of 2 selects every other frame. The other clips use consecutive frames.

| Clip | Split | Sequence | Zero-based indices | First and last images |
|:--|:--|:--|:--|:--|
| Backlit clouds | `test` | `test_seq_0005` | `range(21084, 21284, 2)` | `005875.jpg` – `006073.jpg` |
| Forested hillside | `val` | `train_seq_0016` | `range(17090, 17190)` | `002296.jpg` – `002395.jpg` |
| Urban rooftops | `train` | `train_seq_0008` | `range(40160, 40360, 2)` | `013721.jpg` – `013919.jpg` |
| Hillside high-rise | `test` | `test_seq_0002` | `range(12836, 13036, 2)` | `008210.jpg` – `008408.jpg` |
| Power lines | `train` | `train_seq_0004` | `range(19343, 19543, 2)` | `006708.jpg` – `006906.jpg` |
| Distant canopy | `train` | `train_seq_0022` | `range(81228, 81328)` | `004088.jpg` – `004187.jpg` |

After [installing the dependencies](../../README.md#install), run these commands from the **repository root**.

```bash
# Render all six GIFs to docs/antiuav3d-real/.
python tools/dataset_demo.py

# Inspect the first validation record.
python tools/dataset_demo.py --split val --indices 0 --output outputs/val-0.png
```

Use `--root /path/to/antiuav3d-real` to read an external copy. To render all six GIFs, provide the training, validation, and test JSON files, together with the corresponding JPEGs under `trainval/images/` and `test/images/`. No model weights are needed.

## Citation

```bibtex
@inproceedings{tang2027antiuav3d,
  title     = {{AntiUAV3D}: A Large-Scale Benchmark for Monocular {3D} {UAV} Detection in the Wild},
  author    = {Tang, Shuai and Li, Muye and Wang, Jiale and Huang, Shenghui and Wu, Hai and Wu, Qingyao and Chen, Ke},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
