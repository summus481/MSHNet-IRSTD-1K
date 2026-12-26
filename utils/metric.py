"""Single-threshold IRSTD evaluation shared by test and visualization."""
import numpy as np
from skimage.measure import label, regionprops


def match_regions(truth, prediction):
    """Match 8-connected components one-to-one in scan order, distance < 3 px."""
    targets = regionprops(label(truth > 0, connectivity=2))
    remaining = list(regionprops(label(prediction > 0, connectivity=2)))
    pairs = []
    for target in targets:
        center = np.asarray(target.centroid)
        for i, region in enumerate(remaining):
            if np.linalg.norm(center - region.centroid) < 3:
                pairs.append((target, remaining.pop(i)))
                break
        else:
            pairs.append((target, None))
    return pairs, remaining


class Metrics:
    """One fresh accumulator per epoch. Inputs have shape (N, 1, H, W)."""
    def __init__(self):
        self.intersection = self.union = self.pixels = 0
        self.detected = self.targets = self.false_pixels = 0

    def update(self, logits, masks):
        predictions = (logits.detach() > 0).cpu().numpy()
        truths = (masks.detach() > 0).cpu().numpy()
        if predictions.shape != truths.shape or predictions.shape[1] != 1:
            raise ValueError("Expected matching single-channel predictions and masks")
        for pred, truth in zip(predictions[:, 0], truths[:, 0]):
            self.intersection += np.count_nonzero(pred & truth)
            self.union += np.count_nonzero(pred | truth)
            self.pixels += truth.size
            pairs, extras = match_regions(truth, pred)
            self.targets += len(pairs)
            self.detected += sum(region is not None for _, region in pairs)
            self.false_pixels += sum(int(region.area) for region in extras)

    def values(self):
        return (self.intersection / max(self.union, 1),
                self.detected / max(self.targets, 1),
                self.false_pixels * 1e6 / max(self.pixels, 1))
