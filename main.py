"""MSHNet training and evaluation on IRSTD-1K."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.MSHNet import MSHNet
from model.loss import AverageMeter, SLSIoULoss
from plot_loss import record_epoch, save_final_plot
from utils.data import IRSTD_Dataset
from utils.metric import Metrics

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "IRSTD-1K"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--dataset-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--loss", type=str.lower, choices=["iou", "sls"], default="sls")
    parser.add_argument("--weight-path", type=Path, help="Weights for test mode")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--warm-epoch", type=int, default=5)
    parser.add_argument("--base-size", type=int, default=256)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.mode == "test" and not (args.weight_path and args.weight_path.is_file()):
        parser.error("Test mode requires --weight-path pointing to an existing file")
    if args.mode == "train" and args.weight_path:
        parser.error("Use --mode test with --weight-path. Training starts from scratch.")
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        parser.error("epochs, batch-size and lr must be positive")
    for size in (args.base_size, args.crop_size):
        if size < 16 or size % 16:
            parser.error("Image sizes must be positive multiples of 16")
    return args


def load_model(path, device):
    model = MSHNet(3)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(device).eval()


def batch_loss(criterion, outputs, labels, args, epoch):
    # IoU uses the original unsmoothed branch for every epoch.
    # Both groups use the same multi-scale supervision schedule.
    step = epoch if args.loss == "sls" else 0
    warm = args.warm_epoch if args.loss == "sls" else 0
    masks, prediction = outputs
    loss = criterion(prediction, labels, warm, step)
    for j, mask in enumerate(masks):
        if j:
            labels = torch.nn.functional.max_pool2d(labels, 2)
        loss = loss + criterion(mask, labels, warm, step)
    return loss / (len(masks) + 1)


def run_epoch(model, loader, args, epoch, optimizer=None, use_head=None):
    training = optimizer is not None
    model.train(training)
    metrics = Metrics()
    losses = AverageMeter()
    criterion = SLSIoULoss()
    if use_head is None:
        use_head = epoch > args.warm_epoch
    stage = "Train" if training else "Test"
    with torch.set_grad_enabled(training):
        for image, labels in tqdm(loader, desc=f"{stage} {epoch+1}", leave=False):
            image, labels = image.to(args.device), labels.to(args.device)
            outputs = model(image, use_head)
            if args.mode == "train":
                loss = batch_loss(criterion, outputs, labels, args, epoch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch+1}")
                losses.update(loss.item(), image.size(0))
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            else:
                metrics.update(outputs[1], labels)
    return losses.avg, metrics.values()


def report(values):
    iou, pd, fa = values
    print(f"IoU {iou:.2%} | Pd {pd:.2%} | Fa {fa:.4f} (x 1e-6)")


def main():
    args = parse_args()
    test = DataLoader(IRSTD_Dataset(args, mode="val"), batch_size=1)
    if args.mode == "test":
        model = load_model(args.weight_path, args.device)
        # Short runs ending in warm-up need the single output head.
        config = args.weight_path.with_suffix(".json")
        use_head = True
        if config.exists():
            metadata = json.loads(config.read_text(encoding="utf-8"))
            use_head = metadata["multi_scale"]
        _, values = run_epoch(model, test, args, 0, use_head=use_head)
        report(values)
        return

    train = DataLoader(IRSTD_Dataset(args, mode="train"), batch_size=args.batch_size,
                       shuffle=True, drop_last=True)
    if not len(train) or not len(test):
        raise ValueError("Empty loader. Check dataset splits and batch size.")
    model = MSHNet(3).to(args.device)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=args.lr)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = args.output_dir / f"MSHNet-{args.loss.upper()}-{stamp}"
    run.mkdir(parents=True)
    print("Run directory:", run)
    (run / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    best_iou = -1.0
    with (run / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "iou", "pd", "fa_per_million"])
        for epoch in range(args.epochs):
            train_loss, _ = run_epoch(model, train, args, epoch, optimizer)
            test_loss, scores = run_epoch(model, test, args, epoch)
            record_epoch(run, epoch + 1, train_loss, test_loss)
            writer.writerow([epoch + 1, *scores])
            f.flush()
            report(scores)
            paths = ["last"]
            if scores[0] > best_iou:
                best_iou = scores[0]
                paths.append("weight")
            for stem in paths:
                torch.save(model.state_dict(), run / f"{stem}.pkl")
                info = {"epoch": epoch + 1, "multi_scale": epoch > args.warm_epoch}
                (run / f"{stem}.json").write_text(json.dumps(info), encoding="utf-8")
    save_final_plot(run)


if __name__ == "__main__":
    main()
