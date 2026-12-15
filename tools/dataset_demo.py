"""Render AntiUAV3D-real ground-truth boxes as animated clips or a still grid."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib import patheffects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch, Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.datasets.antiuav3d_real.image_geometry import _object_corners, _offsets_to_camera


DEMO_DIR = Path("docs/antiuav3d-real")

# Group clips by split to read each JSON file once. Crops are (left, top, width) in pixels.
CLIPS = {
    "powerlines": ("train", range(19343, 19543, 2), (0, 385, 801)),
    "urban": ("train", range(40160, 40360, 2), (232, 112, 1450)),
    "canopy": ("train", range(81228, 81328), (0, 239, 1040)),
    "hillside": ("val", range(17090, 17190), (243, 120, 1030)),
    "crossing": ("test", range(12836, 13036, 2), (864, 101, 621)),
    "clouds": ("test", range(21084, 21284, 2), (427, 113, 1070)),
}


def load_split(root, split):
    annotations = root / split / "data_info.json"
    if not annotations.is_file():
        raise FileNotFoundError(f"Missing {annotations}. Set --root to the directory containing the split folders.")
    with annotations.open(encoding="utf-8") as f:
        records = json.load(f)
    images = root / ("test" if split == "test" else "trainval") / "images"
    return records, images


def project_corners(record):
    """Project the eight corners of the annotated UAV using this frame's intrinsics."""
    box = np.asarray(record["annos"]["box"][0], dtype=float)
    corners = _object_corners(*box[3:6])
    camera = _offsets_to_camera(corners, *np.deg2rad(box[6:9])) + box[:3]
    pixels = camera @ np.asarray(record["image_info"]["intrinsic"]).T
    return pixels[:, :2] / pixels[:, 2:]


def draw_sample(ax, image, record, uv, *, inset_width=None, viewport=None, inset_right=False):
    x, y = (uv.min(axis=0) + uv.max(axis=0)) / 2
    left = not inset_right if viewport else x > image.width / 2
    inset_left = 0.022 if left else 0.578
    inset_span = 0.40
    zoom = ax.inset_axes([inset_left, 0.44, inset_span, 0.52])
    for view in (ax, zoom):
        view.set_xticks([])
        view.set_yticks([])
        view.imshow(image, interpolation="bicubic")
        for spine in view.spines.values():
            spine.set_visible(view is zoom)
            spine.set_color("white")
            spine.set_linewidth(1.3)

    w = inset_width or max(np.ptp(uv[:, 0]) * 1.44, np.ptp(uv[:, 1]) * 1.27 / 0.70)
    h = w * 0.70
    if viewport:
        left_px, top, width = viewport
        ax.set_xlim(left_px, left_px + width)
        ax.set_ylim(top + width / 1.86, top)
    else:
        # Keep the camera readout outside the still image when possible.
        top = max(0, min(134, y - h / 2 - 8))
        margin = max(0, min((image.width - (image.height - top) * 1.86) / 2,
                            x - w / 2 - 8, image.width - x - w / 2 - 8))
        ax.set_xlim(margin, image.width - margin)
        ax.set_ylim(image.height, top)
    zoom.set_xlim(x - w / 2, x + w / 2)
    zoom.set_ylim(y + h / 2, y - h / 2)
    outline = [patheffects.withStroke(linewidth=2.5, foreground="#13203399")]
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False,
                           edgecolor="white", linewidth=1.5, path_effects=outline))
    if viewport and left:
        # Follow the UAV along the bottom of the inset without crossing the target.
        anchor = np.clip(((x - left_px) / width - inset_left) / inset_span, 0, 1)
        start, end = (anchor, 0), (x, y - h / 2)
    else:
        start, end = (int(left), 0.12), (x + (-w if left else w) / 2, y)
    ax.add_artist(ConnectionPatch(
        start, end,
        zoom.transAxes, ax.transData, color="white", lw=1, path_effects=outline,
    ))

    # The face at +length/2 marks the front of the aircraft.
    for indices, color in [
        ([0, 3, 2, 1], "#54F9FF"),
        ([4, 7, 6, 5], "#54F9FF"),
        ([3, 7], "#54F9FF"),
        ([2, 6], "#54F9FF"),
        ([0, 1, 5, 4, 0], "#FFD157"),
    ]:
        zoom.plot(*uv[indices].T, color=color, lw=2.2, solid_capstyle="round",
                  path_effects=[patheffects.withStroke(linewidth=3.8, foreground="#102038AA")])

    model = record["annos"]["fine_class"][0].removeprefix("drone_")
    _, _, z, _, _, _, roll, pitch, yaw = record["annos"]["box"][0]
    angles = [f"{axis} {round(angle)}°" for axis, angle in zip("RPY", (roll, pitch, yaw))]
    for col, label in enumerate([model, f"{z:.1f} m", *angles]):
        ax.text((col + 0.5) / 5, -0.078, label, transform=ax.transAxes,
                color="#54F9FF" if col == 1 else "white", size=17 if inset_width else 19,
                weight="bold" if col < 2 else "normal", ha="center", va="center")


def render_clip(records, images, split, indices, viewport, output):
    if indices[-1] >= len(records):
        raise ValueError(f"Missing frames in {split}. Use the public AntiUAV3D-real subset.")
    clip = [records[i] for i in indices]
    frame_ids = [int(Path(r["frame_id"]).stem) for r in clip]
    if len({r["seq_id"] for r in clip}) != 1 or not np.all(np.diff(frame_ids) == indices.step):
        raise ValueError(f"Discontinuous clip in {split}. Check the dataset version.")

    # Use one magnification for the whole clip and the actual calibration of each frame.
    corners = np.stack([project_corners(r) for r in clip])
    width, height = np.ptp(corners, axis=1).max(axis=0)
    inset_width = max(width * 1.48, height * 1.25 / 0.70)
    # Keep the inset on the right when the entire flight stays in the left half.
    centers_x = (corners[:, :, 0].min(axis=1) + corners[:, :, 0].max(axis=1)) / 2
    inset_right = centers_x.max() + inset_width / 2 < viewport[0] + viewport[2] / 2
    fig = Figure(figsize=(6.4, 4), dpi=90, facecolor="#101E30")
    canvas = FigureCanvasAgg(fig)
    frames = []
    for record, uv in zip(clip, corners):
        fig.clear()
        ax = fig.add_axes([0.006, 0.14, 0.988, 0.85])
        with Image.open(images / record["seq_id"] / record["frame_id"]) as image:
            draw_sample(ax, image, record, uv, inset_width=inset_width, viewport=viewport,
                        inset_right=inset_right)
        canvas.draw()
        frames.append(Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB"))

    # Share a palette across frames to reduce flicker and keep the GIF small.
    samples = np.vstack([np.asarray(frame)[::6, ::6] for frame in frames])
    palette = Image.fromarray(samples).quantize(colors=124)
    # Reserve the exact cyan, gold, navy, and white used by the overlay.
    palette.putpalette(palette.getpalette()[:124 * 3] + [84, 249, 255, 255, 209, 87, 16, 30, 48, 255, 255, 255])
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    output.parent.mkdir(exist_ok=True, parents=True)
    # GIF delays use centiseconds. Round frame boundaries to keep every loop at eight seconds.
    boundaries = np.linspace(0, 800, len(frames) + 1).round().astype(int)
    delays_ms = (np.diff(boundaries) * 10).tolist()
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=delays_ms, loop=0, disposal=1)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/antiuav3d-real"))
    parser.add_argument("--gifs", type=Path, metavar="DIR",
                        help=f"Write all README animations to DIR (default: {DEMO_DIR}).")
    parser.add_argument("--split", choices=["train", "val", "trainval", "test"])
    parser.add_argument("--indices", type=int, nargs="+",
                        help="Zero-based record indices in the split's data_info.json.")
    parser.add_argument("--output", type=Path, help="Output path for a still grid.")
    args = parser.parse_args()
    still = args.split or args.indices or args.output
    if args.gifs and still:
        parser.error("--gifs renders all README clips. Use --split, --indices and --output for stills only.")
    try:
        if not still:
            directory = args.gifs or DEMO_DIR
            loaded_split = None
            for name, (split, indices, viewport) in CLIPS.items():
                if split != loaded_split:
                    records, images = load_split(args.root, split)
                    loaded_split = split
                render_clip(records, images, split, indices, viewport, directory / f"demo-{name}.gif")
            return
        args.split = args.split or "val"
        args.indices = args.indices or [0]
        args.output = args.output or Path("outputs/dataset-demo.png")
        records, images = load_split(args.root, args.split)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    cols = min(len(args.indices), 3)
    rows = (len(args.indices) + cols - 1) // cols
    fig = Figure(figsize=(7.2 * cols, 4.5 * rows), dpi=100, facecolor="#101E30")
    for n, index in enumerate(args.indices):
        if not 0 <= index < len(records):
            parser.error(f"Index {index} is outside the {args.split} split (0–{len(records) - 1}).")
        row, col = divmod(n, cols)
        ax = fig.add_axes([(col + 0.006) / cols, (rows - row - 0.86) / rows, 0.988 / cols, 0.85 / rows])
        record = records[index]
        with Image.open(images / record["seq_id"] / record["frame_id"]) as image:
            draw_sample(ax, image, record, project_corners(record))

    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
