"""
Segmentation and classification metrics for binary tumour mask evaluation.

Standalone metric functions accept:
  preds   : raw logits tensor  [B, 1, H, W]  OR probability tensor
  targets : binary mask tensor [B, 1, H, W]  (float, 0 or 1)
  threshold: decision boundary (default 0.5)

SegmentationMetricTracker accumulates global TP/FP/TN/FN across batches
and optionally tracks classification accuracy for (benign / malignant).
"""

import torch
import numpy as np


def _binarise(preds: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Convert logits / probabilities to binary predictions."""
    probs = torch.sigmoid(preds) if preds.min() < 0 or preds.max() > 1 else preds
    return (probs >= threshold).float()


# ──────────────────────────────────────────────
# Core metrics (batch-wise, return Python scalars)
# ──────────────────────────────────────────────

def dice_coefficient(preds, targets, threshold=0.5, smooth=1.0):
    """Dice / F1 score: 2TP / (2TP + FP + FN)."""
    pred_b = _binarise(preds, threshold).view(-1)
    tgt    = targets.view(-1)
    intersection = (pred_b * tgt).sum()
    return ((2.0 * intersection + smooth) / (pred_b.sum() + tgt.sum() + smooth)).item()


def iou_score(preds, targets, threshold=0.5, smooth=1.0):
    """Intersection over Union (Jaccard index): TP / (TP + FP + FN)."""
    pred_b = _binarise(preds, threshold).view(-1)
    tgt    = targets.view(-1)
    intersection = (pred_b * tgt).sum()
    union = pred_b.sum() + tgt.sum() - intersection
    return ((intersection + smooth) / (union + smooth)).item()


def pixel_accuracy(preds, targets, threshold=0.5):
    """Fraction of correctly classified pixels."""
    pred_b  = _binarise(preds, threshold)
    correct = (pred_b == targets).float().sum()
    return (correct / targets.numel()).item()


def sensitivity(preds, targets, threshold=0.5, smooth=1e-6):
    """Recall / True Positive Rate: TP / (TP + FN)."""
    pred_b = _binarise(preds, threshold).view(-1)
    tgt    = targets.view(-1)
    TP = (pred_b * tgt).sum()
    FN = (tgt * (1 - pred_b)).sum()
    return ((TP + smooth) / (TP + FN + smooth)).item()


def specificity(preds, targets, threshold=0.5, smooth=1e-6):
    """True Negative Rate: TN / (TN + FP)."""
    pred_b = _binarise(preds, threshold).view(-1)
    tgt    = targets.view(-1)
    TN = ((1 - pred_b) * (1 - tgt)).sum()
    FP = ((1 - tgt) * pred_b).sum()
    return ((TN + smooth) / (TN + FP + smooth)).item()


def precision(preds, targets, threshold=0.5, smooth=1e-6):
    """Positive Predictive Value: TP / (TP + FP)."""
    pred_b = _binarise(preds, threshold).view(-1)
    tgt    = targets.view(-1)
    TP = (pred_b * tgt).sum()
    FP = ((1 - tgt) * pred_b).sum()
    return ((TP + smooth) / (TP + FP + smooth)).item()


def hausdorff_distance(preds, targets, threshold=0.5):
    """
    95th-percentile Hausdorff distance (HD95) between prediction and GT contours.
    Returns NaN if either mask is empty.
    """
    from scipy.ndimage import binary_erosion, distance_transform_edt

    pred_b = _binarise(preds, threshold).cpu().numpy().astype(bool)
    tgt    = targets.cpu().numpy().astype(bool)

    hd_list = []
    for b in range(pred_b.shape[0]):
        pred_mask = pred_b[b, 0]
        tgt_mask  = tgt[b, 0]
        if not pred_mask.any() or not tgt_mask.any():
            continue

        pred_surface = pred_mask ^ binary_erosion(pred_mask)
        tgt_surface  = tgt_mask  ^ binary_erosion(tgt_mask)
        if not pred_surface.any():
            pred_surface = pred_mask
        if not tgt_surface.any():
            tgt_surface = tgt_mask

        dist_to_tgt  = distance_transform_edt(~tgt_surface)
        dist_to_pred = distance_transform_edt(~pred_surface)
        surface_distances = np.concatenate(
            [dist_to_tgt[pred_surface], dist_to_pred[tgt_surface]]
        )
        hd_list.append(np.percentile(surface_distances, 95))

    return float(np.mean(hd_list)) if hd_list else float("nan")


# ──────────────────────────────────────────────
# Aggregator for training loops
# ──────────────────────────────────────────────

class SegmentationMetricTracker:
    """
    Accumulates global TP, FP, TN, FN over batches for epoch-level metrics.
    Optionally tracks binary classification accuracy (benign / malignant).
    """

    def __init__(self, threshold: float = 0.5, smooth: float = 1e-7):
        self.threshold = threshold
        self.smooth    = smooth
        self.reset()

    def reset(self):
        # Segmentation counters
        self.tp = self.fp = self.tn = self.fn = 0.0
        # Classification counters (optional)
        self.cls_tp = self.cls_fp = self.cls_tn = self.cls_fn = 0.0
        self.loss_sum   = 0.0
        self.loss_count = 0

    def update(
        self,
        preds,
        targets,
        loss=None,
        cls_preds=None,   # [B, 1] raw cls logits
        cls_targets=None, # [B] float, -1 = skip
    ):
        with torch.no_grad():
            # ── Segmentation ──
            pred_b = (torch.sigmoid(preds) > self.threshold).float().view(-1)
            tgt    = (targets > 0.5).float().view(-1)

            self.tp += ((pred_b == 1) & (tgt == 1)).sum().item()
            self.fp += ((pred_b == 1) & (tgt == 0)).sum().item()
            self.tn += ((pred_b == 0) & (tgt == 0)).sum().item()
            self.fn += ((pred_b == 0) & (tgt == 1)).sum().item()

            if loss is not None:
                self.loss_sum   += float(loss)
                self.loss_count += 1

            # ── Classification (optional) ──
            if cls_preds is not None and cls_targets is not None:
                valid = cls_targets >= 0
                if valid.any():
                    cp = (torch.sigmoid(cls_preds[valid]).squeeze(1) > 0.5).float()
                    ct = cls_targets[valid]
                    self.cls_tp += ((cp == 1) & (ct == 1)).sum().item()
                    self.cls_tn += ((cp == 0) & (ct == 0)).sum().item()
                    self.cls_fp += ((cp == 1) & (ct == 0)).sum().item()
                    self.cls_fn += ((cp == 0) & (ct == 1)).sum().item()

    def compute(self) -> dict:
        tp, fp, tn, fn = self.tp, self.fp, self.tn, self.fn
        s = self.smooth

        metrics = {
            "dice":        (2 * tp + s) / (2 * tp + fp + fn + s),
            "iou":         (tp + s) / (tp + fp + fn + s),
            "accuracy":    (tp + tn + s) / (tp + tn + fp + fn + s),
            "sensitivity": (tp + s) / (tp + fn + s),
            "specificity": (tn + s) / (tn + fp + s),
            "precision":   (tp + s) / (tp + fp + s),
        }

        if self.loss_count > 0:
            metrics["loss"] = self.loss_sum / self.loss_count

        # Classification accuracy (only reported when data was seen)
        cls_total = self.cls_tp + self.cls_tn + self.cls_fp + self.cls_fn
        if cls_total > 0:
            metrics["cls_accuracy"] = (self.cls_tp + self.cls_tn) / cls_total

        return metrics
