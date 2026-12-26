"""Render a pair of training curves and qualitative predictions from two runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from main import ROOT, DATA, IRSTD_Dataset, load_model
from utils.metric import match_regions

RED, BLUE, YELLOW = "#ff2828", "#148cff", "#ffdc00"


def curves(runs, out):
    fig = Figure(figsize=(10, 3.4), layout="constrained")
    for ax, run, title in zip(fig.subplots(1, 2), runs, ["(a) IoU Loss", "(b) SLS Loss"]):
        with (run / "loss.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        epochs = [int(row["epoch"]) for row in rows]
        for key, style, color, label in [
            ("train_loss", "-", "#165a94", "Train loss"),
            ("test_loss", "--", "#c24717", "Test loss"),
        ]:
            ax.plot(epochs, [float(row[key]) for row in rows], style, color=color, lw=1.1,
                    label=label, marker="o" if len(rows) == 1 else None)
        ax.set(xlabel="Epoch", ylabel="Loss", title=title)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False)
    fig.savefig(out / "loss_comparison.png", dpi=400)


def draw_panel(ax, pixels, truth, prediction, name):
    ax.imshow(pixels, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_axis_off()
    pairs, extras = match_regions(truth, prediction)
    pairs.sort(key=lambda item: item[0].centroid[1])
    for region in extras:
        y0, x0, y1, x1 = region.bbox
        ax.add_patch(Rectangle((x0-4.5, y0-4.5), x1-x0+8, y1-y0+8,
                               ec=YELLOW, fill=False, lw=1.0, clip_on=False))
    w = min(0.33, 0.93 / max(len(pairs), 1))
    for i, (target, hit) in enumerate(pairs):
        y, x = target.centroid
        dx, dy = (20, 16) if len(pairs) == 1 else (16, 12)
        x0 = int(np.clip(round(x+0.5-dx/2), 0, truth.shape[1]-dx))
        y0 = int(np.clip(round(y+0.5-dy/2), 0, truth.shape[0]-dy))
        color = RED if hit is not None else BLUE
        ax.add_patch(Rectangle((x0-0.5, y0-0.5), dx, dy, lw=1, ec=color,
                               fill=False, clip_on=False))
        h = w * dy / dx
        left = 0.99 - (len(pairs)-i)*(w+0.012) + 0.012
        zoom = ax.inset_axes([left, 0.99-h, w, h])
        zoom.imshow(pixels[y0:y0+dy, x0:x0+dx], cmap="gray", vmin=0, vmax=1,
                    interpolation="nearest")
        zoom.set_xticks([])
        zoom.set_yticks([])
        for spine in zoom.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.1)
    if name:
        ax.text(0.02, 0.96, name, transform=ax.transAxes, va="top", fontsize=8,
                color="white", bbox=dict(fc="black", ec="none", alpha=0.65, pad=1.5))


@torch.inference_mode()
def predictions(args, runs):
    models = [load_model(run / "last.pkl", args.device) for run in runs]
    ds = IRSTD_Dataset(args, mode="val")
    fig = Figure(figsize=(8, len(args.samples)*2 + 0.3))
    axes = fig.subplots(len(args.samples), 4, squeeze=False)
    fig.subplots_adjust(left=0.004, right=0.996, top=1-0.25/fig.get_figheight(),
                        bottom=0.005, hspace=0.045, wspace=0.03)
    for ax, title in zip(axes[0], ["Infrared Image", "Ground Truth", "IoU Loss", "SLS Loss"]):
        ax.set_title(title, fontsize=11, fontfamily="serif", pad=4)
    for row, name in zip(axes, args.samples):
        if name not in ds.names:
            raise ValueError(f"{name} is not in test.txt")
        tensor, label = ds[ds.names.index(name)]
        truth = label[0].numpy() > 0
        with Image.open(args.dataset_dir / "img" / (name + ".png")) as im:
            original = np.asarray(im.convert("RGB").resize(
                (args.base_size, args.base_size), Image.Resampling.BILINEAR))
        draw_panel(row[0], original, truth, truth, name)
        draw_panel(row[1], truth, truth, truth, None)
        for ax, model in zip(row[2:], models):
            logits = model(tensor[None].to(args.device), True)[1]
            prediction = (logits[0, 0] > 0).cpu().numpy()
            draw_panel(ax, prediction, truth, prediction, None)
    fig.savefig(args.output_dir / "predictions.png", dpi=400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iou", type=Path, required=True, help="IoU run folder")
    parser.add_argument("--sls", type=Path, required=True, help="SLS run folder")
    parser.add_argument("--dataset-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "comparison")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--samples", nargs="+", default=["XDU648", "XDU46", "XDU743"])
    parser.add_argument("--curves-only", action="store_true")
    args = parser.parse_args()
    args.base_size = args.crop_size = 256
    runs = [args.iou, args.sls]
    for run, expected in zip(runs, ["iou", "sls"]):
        if (run / "config.json").exists():
            cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
            if cfg["loss"] != expected:
                parser.error(f"Wrong run for --{expected}")
        if not args.curves_only and (run / "last.json").exists():
            meta = json.loads((run / "last.json").read_text(encoding="utf-8"))
            if not meta["multi_scale"]:
                parser.error("Run is still in warm-up. Use --curves-only or train longer.")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    curves(runs, args.output_dir)
    if not args.curves_only:
        predictions(args, runs)
    print("Saved to", args.output_dir)


if __name__ == "__main__":
    main()
